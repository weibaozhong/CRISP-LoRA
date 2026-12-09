"""CRISP-LoRA: Circuit-Reuse and Isolated Superposition Packing for Single-LoRA Continual Learning.

Maintains ONE frozen-base, fixed-rank-r LoRA adapter across sequential tasks with:
  1. Gauge-invariant canonical QR-SVD coordinates (zero dense matrix materialization).
  2. Fused base-model (W_0) format-decoupled causal circuit probe + scale-invariant per-layer gate.
  3. Rank-preserving right-null-space superposition backed by an O(1) equal-task-weight BF16 covariance sketch.
  4. Parameter-free harmonic-sublinear trust-region consolidation (continuous dual masses N_prot, N_syn;
     non-exponential >= 1/T retention lower bound under exact right-null isolation, modulo O(1) sketch residual).

Deployment overhead: strictly 0% inference routing latency, 0% replay data, 1 standard rank-r LoRA.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import pathlib
import time
from typing import Dict, Optional, Tuple

import torch

from .circuit_probe import LayerCircuitProfile
from .engine_base import (
    AdapterState,
    BaseSingleLoRAEngine,
    TaskSpec,
    TrainStats,
    compute_adapter_rank_diagnostics,
    select_probe_examples,
)
from .spectral_math import CanonicalSVD, canonical_svd_from_factors, factorize_low_rank_sum


def compute_protected_trust_step(
    loss_base: float,
    loss_hist: float,
    bures_conflict: float,
    protected_mass: float = 1.0,
    eps: float = 1e-6,
) -> float:
    """Parameter-free harmonic precision-weighted trust step for protected output basis B[:, prot]:

        kappa_t = max(0, (L_t(W_hist) - L_t(W_0)) / (|L_t(W_0)| + eps))
        beta_prot(l, t) = 1 / (N_prot * (1 + kappa_t + d_Bures(l)))

    Acts as a conservative lower bound (<= 1 / N_prot) on conjugate Gaussian precision accumulation
    with conflict-inflated observation variance, yielding a non-exponential >= 1/T telescoping
    retention factor on the initial response under exact right-null isolation (modulo O(1) sketch
    truncation residual when cumulative task subspaces exceed the column cap K).
    """
    kappa = max(0.0, (float(loss_hist) - float(loss_base)) / (abs(float(loss_base)) + eps))
    d_bures = max(0.0, min(1.0, float(bures_conflict)))
    n_prot = max(1.0, float(protected_mass))
    return max(0.0, min(1.0, 1.0 / (n_prot * (1.0 + kappa + d_bures))))


def compute_synergistic_trust_step(
    bures_conflict: float,
    synergistic_mass: float = 1.0,
) -> float:
    """Parameter-free sublinear (Robbins-Monro) co-adaptation trust step for verified synergistic modes:

        beta_syn(l, t) = 1 / (sqrt(N_syn) * (1 + d_Bures(l)))
    """
    d_bures = max(0.0, min(1.0, float(bures_conflict)))
    n_syn = max(1.0, float(synergistic_mass))
    return max(0.0, min(1.0, 1.0 / (math.sqrt(n_syn) * (1.0 + d_bures))))


@dataclass
class CRISPLoRAConfig:
    """Default CRISP-LoRA hyperparameters (transferred identically across all benchmarks)."""

    lr: float = 2e-4
    epochs: int = 2
    batch_size: int = 8
    max_steps_per_task: Optional[int] = 60
    drift_lambda: float = 1.5
    probe_examples: int = 12
    overlap_threshold: float = 0.5
    synergy_cos_threshold: float = 0.05
    rel_causal_gain_threshold: float = 0.02
    layer_cos_gate_threshold: float = 0.02
    basis_dims_per_task: int = 32
    sketch_max_cols: int = 256
    q_hist_max_frac: float = 0.78
    seed: int = 42


@dataclass
class StepOutcome:
    """Per-task diagnostic output after packing task t into the single fixed-rank LoRA."""

    task_id: str
    task_index: int
    train_stats: TrainStats
    single_task_erank: float
    packed_erank: float
    cumulative_erank_ratio: float
    packed_srank: float
    sketch_memory_mb: float
    probe_summary: Dict[str, float | int | str] = field(default_factory=dict)


class CRISPLoRAPacker:
    """Continual single-LoRA packer implementing CRISP-LoRA on any BaseSingleLoRAEngine."""

    def __init__(self, engine: BaseSingleLoRAEngine, cfg: Optional[CRISPLoRAConfig] = None) -> None:
        self.engine = engine
        self.cfg = cfg or CRISPLoRAConfig()
        self.packed_state: AdapterState = engine.zero_adapter_state()
        self.cumulative_single_erank: float = 0.0

        # Strict O(1) constant-memory Equal-Task-Weight Input Sketch (BF16 for LLM hidden dims)
        first_d_in = next(iter(self.packed_state.values()))[1].shape[1]
        self._sketch_dtype = torch.bfloat16 if first_d_in >= 512 else torch.float32
        self._q_hist: Dict[str, torch.Tensor] = {
            k: torch.empty((a.shape[1], 0), dtype=self._sketch_dtype)
            for k, (_, a) in self.packed_state.items()
        }
        self._q_hist_svals: Dict[str, torch.Tensor] = {
            k: torch.empty((0,), dtype=torch.float32) for k in self.packed_state
        }
        self._q_tasks_recorded: int = 0
        # Continuous dual task masses (protected vs synergistic)
        self._n_prot_mass: float = 1.0
        self._n_syn_mass: float = 1.0

    def sketch_memory_mb(self) -> float:
        """Exact training-time memory footprint (MB) of the O(1) input-subspace sketch."""
        total_bytes = sum(q.numel() * q.element_size() for q in self._q_hist.values())
        return round(total_bytes / (1024.0 * 1024.0), 2)

    def save_adapter(self, path: str | pathlib.Path) -> None:
        """Save the single fixed-rank LoRA state dict (B, A) to disk."""
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.packed_state, p)

    def load_adapter(self, path: str | pathlib.Path) -> None:
        """Load a previously saved single fixed-rank LoRA state dict into the engine."""
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.packed_state = state
        self.engine.set_adapter_state(self.packed_state)

    def _build_relative_drift_reg(
        self,
        anchor_state: AdapterState,
        svds: Dict[str, CanonicalSVD],
        profiles: Dict[str, LayerCircuitProfile],
    ):
        drift_lam = float(self.cfg.drift_lambda)
        if drift_lam <= 0.0:
            return None

        dev = getattr(self.engine, "device", torch.device("cpu"))
        prot_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for name, prof in profiles.items():
            if not bool(prof.protected_mask.any().item()):
                continue
            svd = svds[name]
            v_prot = svd.V[:, prof.protected_mask].float()
            b0, a0 = anchor_state[name]
            anchor_proj = (b0.float() @ (a0.float() @ v_prot)) * float(self.engine.scaling)
            prot_cache[name] = (v_prot.to(dev), anchor_proj.to(dev))

        if not prot_cache:
            return None

        def regularizer(live_factors: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]]) -> torch.Tensor:
            first_b = next(iter(live_factors.values()))[0]
            drift_terms = []
            for name, (v_prot, anchor_proj) in prot_cache.items():
                if name not in live_factors:
                    continue
                b_cur, a_cur, sc = live_factors[name]
                cur_proj = (b_cur.float() @ (a_cur.float() @ v_prot)) * float(sc)
                denom = anchor_proj.square().sum().clamp(min=1e-6)
                drift_terms.append((cur_proj - anchor_proj).square().sum() / denom)
            if not drift_terms:
                return torch.zeros((), device=first_b.device, dtype=torch.float32)
            return drift_lam * torch.stack(drift_terms).mean()

        return regularizer

    def _effective_basis_dims(self) -> int:
        first_a = next(iter(self.packed_state.values()))[1]
        d_in = int(first_a.shape[1])
        return max(4, min(int(self.cfg.basis_dims_per_task), max(4, d_in // 12)))

    def _append_input_basis(self, new_bases: Dict[str, torch.Tensor]) -> None:
        """Equal-task-weight O(1) constant-memory input subspace sketch (zero recency eviction)."""
        self._q_tasks_recorded += 1
        t_seen = float(self._q_tasks_recorded)
        w_old = math.sqrt((t_seen - 1.0) / t_seen)
        w_new = math.sqrt(1.0 / t_seen)
        dev_eng = getattr(self.engine, "device", torch.device("cpu"))

        for name, q_new in new_bases.items():
            if name not in self._q_hist or q_new.numel() == 0:
                continue
            q_old = self._q_hist[name]
            d_in = q_old.shape[0]
            max_cols = max(1, min(int(self.cfg.sketch_max_cols), int(round(d_in * float(self.cfg.q_hist_max_frac)))))
            cand = q_new.to(device=dev_eng, dtype=torch.float32)
            cand_norm = cand.norm().clamp(min=1e-6)
            cand_weighted = cand * (w_new / cand_norm)

            if q_old.shape[1] == 0:
                u_sk, s_sk, _ = torch.linalg.svd(cand_weighted, full_matrices=False)
                k_keep = min(max_cols, u_sk.shape[1])
                s_kept = s_sk[:k_keep]
                s_kept = s_kept / s_kept.norm().clamp(min=1e-12)
                self._q_hist[name] = u_sk[:, :k_keep].to(device="cpu", dtype=self._sketch_dtype)
                self._q_hist_svals[name] = s_kept.cpu()
                continue

            q_old_f = q_old.to(device=dev_eng, dtype=torch.float32)
            s_old = self._q_hist_svals[name].to(device=dev_eng, dtype=torch.float32)
            if s_old.numel() != q_old_f.shape[1]:
                s_old = torch.ones(q_old_f.shape[1], device=dev_eng, dtype=torch.float32) / math.sqrt(q_old_f.shape[1])

            old_block = q_old_f * (w_old * s_old.unsqueeze(0))
            joined = torch.cat([old_block, cand_weighted], dim=1)
            q_j, r_j = torch.linalg.qr(joined, mode="reduced")
            u_r, s_r, _ = torch.linalg.svd(r_j, full_matrices=False)
            keep = s_r > (1e-3 * s_r[0].clamp(min=1e-12))
            k_keep = min(max_cols, max(1, int(keep.sum().item())))
            u_new = q_j @ u_r[:, :k_keep]
            s_kept = s_r[:k_keep]
            s_kept = s_kept / s_kept.norm().clamp(min=1e-12)
            self._q_hist[name] = u_new.to(device="cpu", dtype=self._sketch_dtype)
            self._q_hist_svals[name] = s_kept.cpu()

    @staticmethod
    def _summarize_profiles(profiles: Dict[str, LayerCircuitProfile]) -> Dict[str, float | int]:
        if not profiles:
            return {}
        n_syn = sum(int(p.synergistic_mask.sum().item()) for p in profiles.values())
        n_prot = sum(int(p.protected_mask.sum().item()) for p in profiles.values())
        n_spare = sum(int(p.spare_mask.sum().item()) for p in profiles.values())
        mean_conf = sum(p.bures_conflict for p in profiles.values()) / len(profiles)
        mean_cos = sum(float(p.cos_alignment.mean().item()) for p in profiles.values()) / len(profiles)
        return {
            "total_synergistic_modes": n_syn,
            "total_protected_modes": n_prot,
            "total_spare_modes": n_spare,
            "mean_bures_conflict": round(mean_conf, 4),
            "mean_cos_alignment": round(mean_cos, 4),
        }

    def learn_task(self, task: TaskSpec, task_index: int) -> StepOutcome:
        """Learn task `task_index` (1-based) and pack it into the single fixed-rank LoRA."""
        seed = self.cfg.seed + task_index * 997
        rank = self.engine.rank
        scaling = self.engine.scaling

        # ---- Task 1: standard LoRA initialization + canonical QR-SVD balancing ----
        if task_index == 1:
            self.engine.set_adapter_state(self.engine.fresh_init_adapter_state(seed))
            stats = self.engine.train_on_examples(
                task.train,
                lr=self.cfg.lr,
                epochs=self.cfg.epochs,
                batch_size=self.cfg.batch_size,
                seed=seed,
                max_steps=self.cfg.max_steps_per_task,
            )
            raw_state = self.engine.get_adapter_state()
            single_diag = compute_adapter_rank_diagnostics(raw_state, scaling=scaling)
            self.cumulative_single_erank += single_diag["mean_erank"]
            new_packed: AdapterState = {}
            for name, (b, a) in raw_state.items():
                svd = canonical_svd_from_factors(b, a, scaling=scaling)
                new_packed[name] = svd.to_balanced_factors(rank=rank, dtype=b.dtype)
            self.packed_state = new_packed
            self.engine.set_adapter_state(self.packed_state)

            # Record Task 1's input covariance factor into the O(1) equal-task-weight sketch
            t1_bases = self.engine.extract_input_basis(
                task,
                max_examples=self.cfg.probe_examples,
                max_dims_per_task=self._effective_basis_dims(),
            )
            self._append_input_basis(t1_bases)

            p_diag = compute_adapter_rank_diagnostics(self.packed_state, scaling=scaling)
            return StepOutcome(
                task_id=task.task_id,
                task_index=task_index,
                train_stats=stats,
                single_task_erank=single_diag["mean_erank"],
                packed_erank=p_diag["mean_erank"],
                cumulative_erank_ratio=self.cumulative_single_erank / float(rank),
                packed_srank=p_diag["mean_srank"],
                sketch_memory_mb=self.sketch_memory_mb(),
            )

        # ---- Task t >= 2: Fused W_0 Causal Circuit Probe + Scale-Invariant Per-Layer Gate ----
        svds = self.engine.get_canonical_svds(self.packed_state)
        t0_probe = time.perf_counter()
        self.engine.set_adapter_state(self.packed_state)
        loss_hist = self.engine.compute_probe_task_loss(task, max_examples=self.cfg.probe_examples)
        self.engine.set_adapter_state(self.engine.zero_adapter_state())
        hist_sketches = {k: (self._q_hist[k], self._q_hist_svals[k]) for k in self._q_hist}
        profiles, loss_base, _ = self.engine.probe_circuits(
            task,
            svds,
            max_examples=self.cfg.probe_examples,
            overlap_threshold=self.cfg.overlap_threshold,
            synergy_cos_threshold=self.cfg.synergy_cos_threshold,
            hist_input_sketches=hist_sketches,
        )
        rel_causal_gain = (float(loss_base) - float(loss_hist)) / (abs(float(loss_base)) + 1e-6)
        global_mean_cos = sum(float(p.cos_alignment.mean().item()) for p in profiles.values()) / max(len(profiles), 1)
        global_gate_open = (
            rel_causal_gain > self.cfg.rel_causal_gain_threshold
            and global_mean_cos > self.cfg.layer_cos_gate_threshold
        )
        rel_syn_causal_gain = rel_causal_gain
        synergy_gate_mode = "global" if global_gate_open else "closed"

        # Candidate layers/modes for reuse:
        # - under global synergy: layers whose mean alignment exceeds layer_cos_gate_threshold;
        # - under mixed streams where first-order alignment signals positive synergy
        #   (global_mean_cos > layer_cos_gate_threshold) but unrelated packed tasks dilute
        #   global loss gain: run a zero-hyperparameter counterfactual causal probe activating
        #   ONLY candidate synergistic modes at W_0 to verify true finite-step loss reduction.
        global_cand_layers = {
            lname
            for lname, prof in profiles.items()
            if float(prof.cos_alignment.mean().item()) > self.cfg.layer_cos_gate_threshold
            and bool(prof.synergistic_mask.any().item())
        }
        mode_cand_masks: Dict[str, torch.Tensor] = {
            lname: prof.synergistic_mask.clone()
            for lname, prof in profiles.items()
            if lname in global_cand_layers
        }

        active_syn_layers: set[str] = set()
        if global_gate_open:
            active_syn_layers = global_cand_layers
        elif (
            self._q_tasks_recorded >= 2
            and global_mean_cos > self.cfg.layer_cos_gate_threshold
            and mode_cand_masks
        ):
            # Multi-task counterfactual sub-circuit verification (>=2 packed tasks):
            # Evaluate ONLY candidate synergistic modes on a disjoint stratified holdout from task.train
            # (eliminating in-sample cherry-picking bias when unrelated tasks mask global rel_causal_gain).
            sel_examples = select_probe_examples(task.train, self.cfg.probe_examples)
            sel_ids = {id(ex) for ex in sel_examples}
            remaining = [ex for ex in task.train if id(ex) not in sel_ids]
            if remaining:
                verify_task = TaskSpec(
                    task_id=task.task_id,
                    regime=task.regime,
                    train=select_probe_examples(remaining, self.cfg.probe_examples),
                    val=[],
                    test=[],
                    metric_type=task.metric_type,
                )
                # Engine is still at frozen W_0 right after probe_circuits()
                loss_base_verify = self.engine.compute_probe_task_loss(
                    verify_task, max_examples=self.cfg.probe_examples
                )
            else:
                verify_task = task
                loss_base_verify = float(loss_base)

            cand_state: AdapterState = {}
            for lname, (pb, pa) in self.packed_state.items():
                keep = mode_cand_masks.get(lname)
                if keep is None or not bool(keep.any().item()):
                    cand_state[lname] = (torch.zeros_like(pb), torch.zeros_like(pa))
                else:
                    svd_l = svds[lname]
                    s_masked = svd_l.s.clone()
                    s_masked[~keep.to(device=s_masked.device)] = 0.0
                    cand_svd = CanonicalSVD(U=svd_l.U, s=s_masked, V=svd_l.V, scaling=svd_l.scaling)
                    cand_state[lname] = cand_svd.to_balanced_factors(rank=rank, dtype=pb.dtype)
            self.engine.set_adapter_state(cand_state)
            loss_syn_only = self.engine.compute_probe_task_loss(
                verify_task, max_examples=self.cfg.probe_examples
            )
            rel_syn_causal_gain = (float(loss_base_verify) - float(loss_syn_only)) / (
                abs(float(loss_base_verify)) + 1e-6
            )
            if rel_syn_causal_gain > self.cfg.rel_causal_gain_threshold:
                synergy_gate_mode = "subcircuit"
                active_syn_layers = set(mode_cand_masks.keys())

        for lname, prof in list(profiles.items()):
            if lname not in active_syn_layers:
                active = ~prof.spare_mask
                profiles[lname] = LayerCircuitProfile(
                    layer_name=prof.layer_name,
                    singular_values=prof.singular_values,
                    input_overlap=prof.input_overlap,
                    grad_alignment=prof.grad_alignment,
                    cos_alignment=prof.cos_alignment,
                    bures_conflict=prof.bures_conflict,
                    synergistic_mask=torch.zeros_like(prof.synergistic_mask),
                    protected_mask=active.clone(),
                    spare_mask=prof.spare_mask,
                )
        probe_sec = time.perf_counter() - t0_probe

        # ---- Restore historical anchor + continuous dual task masses ----
        self.engine.set_adapter_state(self.packed_state)
        anchor_state = {k: (b.clone(), a.clone()) for k, (b, a) in self.packed_state.items()}
        tot_prot = sum(int(p.protected_mask.sum().item()) for p in profiles.values())
        tot_act = sum(int((~p.spare_mask).sum().item()) for p in profiles.values())
        rho_prot = float(tot_prot) / float(max(tot_act, 1))
        self._n_prot_mass += rho_prot
        self._n_syn_mass += (1.0 - rho_prot)
        n_prot = max(1.0, self._n_prot_mass)
        n_syn = max(1.0, self._n_syn_mass)

        regularizer = self._build_relative_drift_reg(anchor_state, svds, profiles)

        # ---- Build FP32 GPU rank-revealing right-null projector Q_full + row-isolated V_syn carve-out ----
        dev_eng = getattr(self.engine, "device", torch.device("cpu"))
        proj_cache: Dict[
            str, Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]
        ] = {}
        for name, prof in profiles.items():
            svd_h = svds[name]
            has_syn = bool(prof.synergistic_mask.any().item())
            has_prot = bool(prof.protected_mask.any().item())
            has_hist = name in self._q_hist and self._q_hist[name].shape[1] > 0
            if not (has_syn or has_prot or has_hist):
                continue

            d_in = svd_h.V.shape[0]
            max_c = max(
                1,
                min(int(self.cfg.sketch_max_cols) + rank, int(round(d_in * float(self.cfg.q_hist_max_frac)))),
            )

            # Place orthonormal V_syn then V_prot first so span(V_syn) <= span(Q_full) holds exactly,
            # then append the rank-revealing residual of Q_hist orthogonal to V_active (zero QR noise cols).
            v_blocks = []
            if has_syn:
                v_blocks.append(svd_h.V[:, prof.synergistic_mask].to(device=dev_eng, dtype=torch.float32))
            if has_prot:
                v_blocks.append(svd_h.V[:, prof.protected_mask].to(device=dev_eng, dtype=torch.float32))
            v_act = torch.cat(v_blocks, dim=1) if v_blocks else None

            q_blocks = [v_act] if v_act is not None else []
            if has_hist:
                q_rem = self._q_hist[name].to(device=dev_eng, dtype=torch.float32)
                if v_act is not None:
                    q_rem = q_rem - v_act @ (v_act.transpose(0, 1) @ q_rem)
                valid = q_rem.norm(dim=0) > 1e-3
                if bool(valid.any().item()):
                    q_r, r_r = torch.linalg.qr(q_rem[:, valid], mode="reduced")
                    u_r, s_r, _ = torch.linalg.svd(r_r, full_matrices=False)
                    keep = s_r > (1e-4 * s_r[0].clamp(min=1e-12))
                    if bool(keep.any().item()):
                        q_blocks.append(q_r @ u_r[:, keep])
            if not q_blocks:
                continue

            q_full = torch.cat(q_blocks, dim=1)[:, :max_c].contiguous()
            v_syn_t: Optional[torch.Tensor] = None
            sm_idx_t: Optional[torch.Tensor] = None
            if has_syn:
                v_syn_t = svd_h.V[:, prof.synergistic_mask].to(device=dev_eng, dtype=torch.float32).contiguous()
                sm_idx_t = prof.synergistic_mask.to(device=dev_eng)

            _, pa0 = anchor_state[name]
            proj_cache[name] = (
                q_full,
                pa0.to(device=dev_eng, dtype=torch.float32).contiguous(),
                v_syn_t,
                sm_idx_t,
            )

        @torch.no_grad()
        def superposition_post_step(live_ba: Dict[str, Tuple[torch.Tensor, torch.Tensor]]) -> None:
            for name, (qf, a0, v_syn_t, sm_idx_t) in proj_cache.items():
                if name not in live_ba:
                    continue
                _, a_cur = live_ba[name]
                da = a_cur.detach().float() - a0
                # Non-synergistic rows stay strictly orthogonal to full historical subspace Q_full
                da_orth = da - (da @ qf) @ qf.transpose(0, 1)
                # Carve out V_syn strictly on verified synergistic rows ONLY:
                # since span(V_syn) <= span(Q_full), I - P_{Q_full \cap V_syn^perp} = I - P_{Q_full} + P_{V_syn}.
                if v_syn_t is not None and sm_idx_t is not None:
                    da_sm = da[sm_idx_t]
                    da_orth[sm_idx_t] = da_orth[sm_idx_t] + (da_sm @ v_syn_t) @ v_syn_t.transpose(0, 1)
                a_cur.copy_((a0 + da_orth).to(dtype=a_cur.dtype))

        lr_b_scale = (1.0 - rho_prot) + rho_prot * (1.0 / math.sqrt(n_prot))

        try:
            stats = self.engine.train_on_examples(
                task.train,
                lr=self.cfg.lr,
                epochs=self.cfg.epochs,
                batch_size=self.cfg.batch_size,
                seed=seed,
                regularizer=regularizer,
                post_step_hook=superposition_post_step if proj_cache else None,
                max_steps=self.cfg.max_steps_per_task,
                lr_b_scale=lr_b_scale,
            )
        finally:
            proj_cache.clear()
        stats.extra_probe_seconds = probe_sec
        trained_state = self.engine.get_adapter_state()

        # ---- Parameter-free harmonic-sublinear consolidation & lossless canonical QR-SVD re-balancing ----
        delta_eranks = []
        new_packed = {}
        for name, (tb, ta) in trained_state.items():
            pb, pa = anchor_state[name]
            prof = profiles[name]
            tb_eff, ta_eff = tb.clone(), ta.clone()

            if bool(prof.synergistic_mask.any().item()):
                sm = prof.synergistic_mask
                beta_syn = compute_synergistic_trust_step(prof.bures_conflict, synergistic_mass=n_syn)
                v_syn = svds[name].V[:, sm].to(dtype=torch.float32, device=ta.device)
                # Apply V_syn trust damping strictly to synergistic rows sm (protected rows are orthogonal to Q_full)
                da_sm = ta[sm, :].float() - pa[sm, :].float()
                da_syn_proj = (da_sm @ v_syn) @ v_syn.transpose(0, 1)
                da_priv = da_sm - da_syn_proj
                ta_f = ta_eff.float()
                ta_f[sm, :] = pa[sm, :].float() + da_priv + beta_syn * da_syn_proj
                ta_eff = ta_f.to(dtype=ta.dtype)
                tb_f = tb_eff.float()
                pb_f = pb.float()
                tb_f[:, sm] = (1.0 - beta_syn) * pb_f[:, sm] + beta_syn * tb_f[:, sm]
                tb_eff = tb_f.to(dtype=tb.dtype)

            beta_prot = compute_protected_trust_step(
                loss_base, loss_hist, prof.bures_conflict, protected_mass=n_prot
            )
            if bool(prof.protected_mask.any().item()):
                pm = prof.protected_mask
                tb_f = tb_eff.float()
                pb_f = pb.float()
                tb_f[:, pm] = (1.0 - beta_prot) * pb_f[:, pm] + beta_prot * tb_f[:, pm]
                tb_eff = tb_f.to(dtype=tb.dtype)

            # Norm-preserving spare-slot leakage cap: keep 100% plasticity on the new-task right-null
            # component (da_sp orthogonal to Q_full), while capping ||tb[:, j]|| * ||gamma_j * pa[j, :]||
            # <= ||pb[:, j]|| * ||pa[j, :]|| = s_j / scaling so growing spare columns tb[:, j] cannot
            # amplify residual non-zero tail rows pa[j, :] on historical inputs.
            if bool(prof.spare_mask.any().item()):
                sp = prof.spare_mask
                pb_sp = pb[:, sp].float()
                tb_sp = tb_eff[:, sp].float()
                pa_sp = pa[sp, :].float()
                da_sp = ta_eff[sp, :].float() - pa_sp
                pb_norm = pb_sp.norm(dim=0)
                tb_norm = tb_sp.norm(dim=0)
                gamma = (pb_norm / tb_norm.clamp(min=1e-12)).clamp(max=1.0)
                ta_f = ta_eff.float()
                ta_f[sp, :] = gamma.unsqueeze(1) * pa_sp + da_sp
                ta_eff = ta_f.to(dtype=ta.dtype)

            db, da = factorize_low_rank_sum([(scaling * tb_eff, ta_eff), (-scaling * pb, pa)], rank=rank, scaling=1.0)
            delta_eranks.append(compute_adapter_rank_diagnostics({name: (db, da)}, scaling=1.0)["mean_erank"])
            svd_new = canonical_svd_from_factors(tb_eff, ta_eff, scaling=scaling)
            new_packed[name] = svd_new.to_balanced_factors(rank=rank, dtype=tb.dtype)

        single_erank = float(sum(delta_eranks) / max(len(delta_eranks), 1))
        self.cumulative_single_erank += single_erank
        self.packed_state = new_packed
        self.engine.set_adapter_state(self.packed_state)

        # ---- Update O(1) constant-memory input sketch ----
        t_bases = self.engine.extract_input_basis(
            task,
            max_examples=self.cfg.probe_examples,
            max_dims_per_task=self._effective_basis_dims(),
        )
        self._append_input_basis(t_bases)

        p_diag = compute_adapter_rank_diagnostics(self.packed_state, scaling=scaling)
        q_ratios = [q.shape[1] / float(max(q.shape[0], 1)) for q in self._q_hist.values()]
        ps = self._summarize_profiles(profiles)
        ps["mean_q_hist_fill"] = round(sum(q_ratios) / max(len(q_ratios), 1), 4)
        ps["rel_causal_gain"] = round(float(rel_causal_gain), 4)
        ps["rel_syn_causal_gain"] = round(float(rel_syn_causal_gain), 4)
        ps["synergy_gate_mode"] = synergy_gate_mode
        ps["rho_prot"] = round(float(rho_prot), 4)
        ps["n_prot_mass"] = round(float(n_prot), 3)
        ps["n_syn_mass"] = round(float(n_syn), 3)
        return StepOutcome(
            task_id=task.task_id,
            task_index=task_index,
            train_stats=stats,
            single_task_erank=single_erank,
            packed_erank=p_diag["mean_erank"],
            cumulative_erank_ratio=self.cumulative_single_erank / float(rank),
            packed_srank=p_diag["mean_srank"],
            sketch_memory_mb=self.sketch_memory_mb(),
            probe_summary=ps,
        )
