"""Gauge-invariant low-rank spectral math for CRISP-LoRA.

All operators work directly on low-rank factor pairs (B, A) where:
  B has shape (d_out, r)
  A has shape (r, d_in)
  effective delta W = scaling * (B @ A)

Dense d_out x d_in matrices are NEVER materialized inside QR-SVD or effective-rank routines.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch


@dataclass(frozen=True)
class CanonicalSVD:
    """Bi-orthogonal canonical SVD triplet of scaling * (B @ A)."""

    U: torch.Tensor      # (d_out, k), orthonormal columns
    s: torch.Tensor      # (k,), descending non-negative singular values
    V: torch.Tensor      # (d_in, k), orthonormal columns (right singular vectors)
    scaling: float = 1.0

    def to_balanced_factors(
        self,
        rank: int,
        dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert back to balanced (B, A) with B = U * sqrt(s/scaling), A = sqrt(s/scaling) * V^T."""
        target_dtype = dtype or self.U.dtype
        k = min(rank, self.s.numel())
        eff_s = (self.s[:k].clamp(min=0.0) / max(self.scaling, 1e-12)).sqrt()
        b = (self.U[:, :k] * eff_s.unsqueeze(0)).to(target_dtype)
        a = (eff_s.unsqueeze(1) * self.V[:, :k].transpose(0, 1)).to(target_dtype)
        if k < rank:
            pad = rank - k
            b = torch.cat([b, b.new_zeros((b.shape[0], pad))], dim=1)
            a = torch.cat([a, a.new_zeros((pad, a.shape[1]))], dim=0)
        return b, a


def canonical_svd_from_factors(
    lora_b: torch.Tensor,
    lora_a: torch.Tensor,
    scaling: float = 1.0,
) -> CanonicalSVD:
    """Exact reduced QR-SVD of scaling * (B @ A) without forming the dense matrix.

    Strictly invariant under any invertible gauge transform (B Q, Q^-1 A).
    """
    work_dtype = torch.float64 if lora_b.dtype == torch.float64 else torch.float32
    b = lora_b.to(work_dtype) * float(scaling)
    a = lora_a.to(work_dtype)
    q_b, r_b = torch.linalg.qr(b, mode="reduced")
    q_a, r_a = torch.linalg.qr(a.transpose(0, 1), mode="reduced")
    core = r_b @ r_a.transpose(0, 1)
    u_c, s, vh_c = torch.linalg.svd(core, full_matrices=False)
    u = q_b @ u_c
    v = q_a @ vh_c.transpose(0, 1)
    return CanonicalSVD(U=u, s=s.clamp(min=0.0), V=v, scaling=float(scaling))


def effective_rank_erank(svals: torch.Tensor, eps: float = 1e-12) -> float:
    """Roy-Vetterli Shannon effective rank exp(H(s / sum(s))). Strictly gauge-invariant."""
    s = svals.detach().float()
    s = s[s > eps]
    if s.numel() == 0:
        return 0.0
    p = s / s.sum()
    entropy = -(p * p.clamp(min=eps).log()).sum().item()
    return float(math.exp(entropy))


def stable_rank(svals: torch.Tensor, eps: float = 1e-12) -> float:
    """Stable rank ||W||_F^2 / ||W||_2^2."""
    s = svals.detach().float()
    if s.numel() == 0:
        return 0.0
    s_max = float(s.max().item())
    if s_max <= eps:
        return 0.0
    return float((s.square().sum().item()) / (s_max * s_max))


def factorize_low_rank_sum(
    terms: Sequence[tuple[torch.Tensor, torch.Tensor]],
    rank: int,
    scaling: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact rank-r QR-SVD retraction of sum_k (B_k @ A_k) without dense materialization."""
    out_dtype = terms[0][0].dtype
    work_dtype = torch.float64 if any(t[0].dtype == torch.float64 for t in terms) else torch.float32
    rows, cols = terms[0][0].shape[0], terms[0][1].shape[1]

    joined_b = torch.cat([b.to(work_dtype) for b, _ in terms], dim=1)
    joined_a = torch.cat([a.to(work_dtype) for _, a in terms], dim=0)
    q_b, r_b = torch.linalg.qr(joined_b, mode="reduced")
    q_a, r_a = torch.linalg.qr(joined_a.transpose(0, 1), mode="reduced")
    u_c, s, vh_c = torch.linalg.svd(r_b @ r_a.transpose(0, 1), full_matrices=False)
    keep = min(rank, s.numel(), rows, cols)

    u_final = q_b @ u_c[:, :keep]
    v_final = q_a @ vh_c[:keep, :].transpose(0, 1)
    svd = CanonicalSVD(U=u_final, s=s[:keep].clamp(min=0.0), V=v_final, scaling=float(scaling))
    return svd.to_balanced_factors(rank=rank, dtype=out_dtype)


def matrix_sqrt_psd(mat: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Symmetric positive semi-definite matrix square root via eigendecomposition."""
    m = 0.5 * (mat.float() + mat.float().transpose(0, 1))
    evals, evecs = torch.linalg.eigh(m)
    evals = evals.clamp(min=eps).sqrt()
    return (evecs * evals.unsqueeze(0)) @ evecs.transpose(0, 1)


def bures_conflict_score(cov_a: torch.Tensor, cov_b: torch.Tensor, eps: float = 1e-8) -> float:
    """Normalized squared Bures distance in [0, 1] between two tiny r x r PSD covariances."""
    a = 0.5 * (cov_a.float() + cov_a.float().transpose(0, 1))
    b = 0.5 * (cov_b.float() + cov_b.float().transpose(0, 1))
    tr_sum = float(torch.trace(a).item() + torch.trace(b).item())
    if tr_sum <= eps:
        return 0.0
    a_sqrt = matrix_sqrt_psd(a, eps=eps)
    inner = 0.5 * (a_sqrt @ b @ a_sqrt + (a_sqrt @ b @ a_sqrt).transpose(0, 1))
    inner_sqrt = matrix_sqrt_psd(inner, eps=eps)
    d2 = max(0.0, tr_sum - 2.0 * float(torch.trace(inner_sqrt).item()))
    return float(min(1.0, d2 / (tr_sum + eps)))
