"""Lightweight first-order activation x response-gradient circuit attribution for CRISP-LoRA.

Computes per-singular-mode input overlap, directional gradient alignment, and
layer-level Bures covariance conflict strictly in O(r * (d_in + d_out)) per token
without materializing dense d_out x d_in matrices.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple

import torch

from .spectral_math import CanonicalSVD, bures_conflict_score

InputSketchMap = Dict[str, Tuple[torch.Tensor, torch.Tensor]]
DEFAULT_SPARE_REL_TOL: float = 0.05


@dataclass
class LayerCircuitProfile:
    """Per-layer attribution of historical canonical singular modes against incoming task t.

    `bures_conflict` measures normalized squared Bures spectral distribution shift
    (in-manifold input-covariance mismatch) inside the canonical r-dim V subspace in [0, 1].
    Disjoint/orthogonal incoming activations inside V yield 1.0 to enforce maximal B-basis
    conservatism during consolidation.
    """

    layer_name: str
    singular_values: torch.Tensor   # (r,)
    input_overlap: torch.Tensor     # (r,) normalized energy along v_i
    grad_alignment: torch.Tensor    # (r,) -E[(u_i^T g)(v_i^T x)]
    cos_alignment: torch.Tensor     # (r,) in [-1, 1]
    bures_conflict: float           # in [0, 1]
    synergistic_mask: torch.Tensor  # (r,) bool
    protected_mask: torch.Tensor    # (r,) bool
    spare_mask: torch.Tensor        # (r,) bool

    def to_summary_dict(self) -> dict[str, float | int]:
        return {
            "n_synergistic": int(self.synergistic_mask.sum().item()),
            "n_protected": int(self.protected_mask.sum().item()),
            "n_spare": int(self.spare_mask.sum().item()),
            "bures_conflict": round(float(self.bures_conflict), 4),
            "mean_cos_alignment": round(float(self.cos_alignment.mean().item()), 4),
            "max_input_overlap": round(
                float(self.input_overlap.max().item()) if self.input_overlap.numel() else 0.0,
                4,
            ),
        }


def classify_modes(
    layer_name: str,
    svd: CanonicalSVD,
    input_overlap: torch.Tensor,
    grad_alignment: torch.Tensor,
    cos_alignment: torch.Tensor,
    bures_conflict: float,
    *,
    overlap_threshold: float = 0.5,
    synergy_cos_threshold: float = 0.05,
    spare_rel_tol: float = DEFAULT_SPARE_REL_TOL,
) -> LayerCircuitProfile:
    """Partition canonical modes into synergistic (reuse), protected (isolate), and spare.

    `bures_conflict` is recorded on the profile for continuous layer-wise trust-region
    modulation during consolidation rather than applied as a brittle hard gate.
    """
    s = svd.s.detach().float().cpu()
    ov = input_overlap.detach().float().cpu()
    ga = grad_alignment.detach().float().cpu()
    ca = cos_alignment.detach().float().cpu()
    r = s.numel()

    if r == 0 or float(s.max().item()) <= 1e-10:
        zeros = torch.zeros(r, dtype=torch.bool)
        ones = torch.ones(r, dtype=torch.bool)
        return LayerCircuitProfile(
            layer_name=layer_name,
            singular_values=s,
            input_overlap=ov,
            grad_alignment=ga,
            cos_alignment=ca,
            bures_conflict=float(bures_conflict),
            synergistic_mask=zeros,
            protected_mask=zeros,
            spare_mask=ones,
        )

    s_max = float(s[0].item())
    spare_mask = s <= (spare_rel_tol * s_max)
    active_mask = ~spare_mask
    synergistic_mask = active_mask & (ov >= overlap_threshold) & (ca >= synergy_cos_threshold)
    protected_mask = active_mask & (~synergistic_mask)
    return LayerCircuitProfile(
        layer_name=layer_name,
        singular_values=s,
        input_overlap=ov,
        grad_alignment=ga,
        cos_alignment=ca,
        bures_conflict=float(bures_conflict),
        synergistic_mask=synergistic_mask,
        protected_mask=protected_mask,
        spare_mask=spare_mask,
    )


class OnlineCircuitAccumulator:
    """Streaming O(r * d) accumulator for activation energy, gradient alignment, and r x r Bures conflict."""

    def __init__(
        self,
        svds: Dict[str, CanonicalSVD],
        hist_input_sketches: Optional[InputSketchMap] = None,
    ) -> None:
        self.svds = svds
        self._hist_sketches: InputSketchMap = hist_input_sketches or {}
        self._n_tokens: dict[str, float] = {k: 0.0 for k in svds}
        self._x_norm_sq: dict[str, float] = {k: 0.0 for k in svds}
        self._v_x_sq: dict[str, torch.Tensor] = {k: torch.zeros(v.s.numel(), dtype=torch.float64) for k, v in svds.items()}
        self._u_g_sq: dict[str, torch.Tensor] = {k: torch.zeros(v.s.numel(), dtype=torch.float64) for k, v in svds.items()}
        self._align: dict[str, torch.Tensor] = {k: torch.zeros(v.s.numel(), dtype=torch.float64) for k, v in svds.items()}
        self._proj_cov_cur: dict[str, torch.Tensor] = {
            k: torch.zeros((v.s.numel(), v.s.numel()), dtype=torch.float64) for k, v in svds.items()
        }

    @torch.no_grad()
    def observe(
        self,
        layer_name: str,
        x_in: torch.Tensor,      # (N, d_in)
        grad_out: torch.Tensor,  # (N, d_out)
    ) -> None:
        if layer_name not in self.svds or x_in.numel() == 0:
            return
        svd = self.svds[layer_name]
        dev = x_in.device
        u = svd.U.to(device=dev, dtype=torch.float32)  # (d_out, r)
        v = svd.V.to(device=dev, dtype=torch.float32)  # (d_in, r)

        xf = x_in.detach().float()
        gf = grad_out.detach().float()
        active = gf.norm(dim=-1) > 1e-10
        if not bool(active.any().item()):
            return
        xf = xf[active]
        gf = gf[active]

        n = float(xf.shape[0])
        vx = xf @ v  # (N, r)
        ug = gf @ u  # (N, r)

        self._n_tokens[layer_name] += n
        self._x_norm_sq[layer_name] += float(xf.square().sum().item())
        self._v_x_sq[layer_name] += vx.square().sum(dim=0).double().cpu()
        self._u_g_sq[layer_name] += ug.square().sum(dim=0).double().cpu()
        self._align[layer_name] += (-(ug * vx).sum(dim=0)).double().cpu()
        self._proj_cov_cur[layer_name] += (vx.transpose(0, 1) @ vx).double().cpu()

    def finalize(
        self,
        *,
        overlap_threshold: float = 0.5,
        synergy_cos_threshold: float = 0.05,
        spare_rel_tol: float = DEFAULT_SPARE_REL_TOL,
    ) -> Dict[str, LayerCircuitProfile]:
        profiles: Dict[str, LayerCircuitProfile] = {}
        for name, svd in self.svds.items():
            n = max(self._n_tokens[name], 1.0)
            d_in = float(svd.V.shape[0])
            iso_energy = max((self._x_norm_sq[name] / n) / max(d_in, 1.0), 1e-12)
            v_x_mean = self._v_x_sq[name] / n
            u_g_mean = self._u_g_sq[name] / n
            align_mean = self._align[name] / n

            overlap = (v_x_mean / iso_energy).float()
            denom = (v_x_mean * u_g_mean).clamp(min=0.0).sqrt() + 1e-12
            cos_align = (align_mean / denom).clamp(-1.0, 1.0).float()

            # Compare historical and incoming input covariances inside the same r-dim V coordinates
            cur_cov = self._proj_cov_cur[name] / n
            cur_tr = float(torch.trace(cur_cov).item())
            sketch = self._hist_sketches.get(name)
            if sketch is not None and sketch[0].shape[1] > 0:
                q_h = sketch[0].detach().double().cpu()
                s_h = sketch[1].detach().double().cpu()
                if s_h.numel() != q_h.shape[1]:
                    s_h = torch.ones(q_h.shape[1], dtype=torch.float64) / math.sqrt(q_h.shape[1])
                v_cpu = svd.V.detach().double().cpu()
                m_proj = (v_cpu.transpose(0, 1) @ q_h) * s_h.unsqueeze(0)  # (r, k)
                hist_cov = m_proj @ m_proj.transpose(0, 1)                 # (r, r) PSD
                hist_tr = float(torch.trace(hist_cov).item())
                if hist_tr > 1e-12:
                    if cur_tr <= 1e-12:
                        conflict = 1.0
                    else:
                        conflict = bures_conflict_score(hist_cov / hist_tr, cur_cov / cur_tr)
                else:
                    conflict = 0.0
            else:
                conflict = 0.0

            profiles[name] = classify_modes(
                layer_name=name,
                svd=svd,
                input_overlap=overlap,
                grad_alignment=align_mean.float(),
                cos_alignment=cos_align,
                bures_conflict=conflict,
                overlap_threshold=overlap_threshold,
                synergy_cos_threshold=synergy_cos_threshold,
                spare_rel_tol=spare_rel_tol,
            )
        return profiles
