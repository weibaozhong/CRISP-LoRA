"""Abstract single-LoRA engine interface for CRISP-LoRA (CPU & HuggingFace/PEFT backends)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from .circuit_probe import LayerCircuitProfile
from .spectral_math import CanonicalSVD, canonical_svd_from_factors, effective_rank_erank, stable_rank

# Lightweight CPU factor snapshot: layer_name -> (B [d_out, r], A [r, d_in])
AdapterState = Dict[str, Tuple[torch.Tensor, torch.Tensor]]
RegularizerFn = Callable[[Dict[str, Tuple[torch.Tensor, torch.Tensor, float]]], torch.Tensor]


@dataclass
class TaskExample:
    """Single supervised prompt -> target example."""

    prompt: str
    target: str
    task_id: str
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskSpec:
    """One task inside a continual learning stream with disjoint train/val/test splits."""

    task_id: str
    regime: str
    train: List[TaskExample]
    val: List[TaskExample]
    test: List[TaskExample]
    metric_type: str = "exact_match"


@dataclass
class TrainStats:
    """Training and probe compute accounting returned by every backend training call."""

    steps: int
    tokens_seen: int
    wall_seconds: float
    final_loss: float
    extra_probe_seconds: float = 0.0


@dataclass
class EvalStats:
    """Evaluation summary for one task."""

    task_id: str
    accuracy: float
    loss: float
    n_examples: int


def select_probe_examples(
    examples: Sequence[TaskExample],
    max_examples: int,
) -> List[TaskExample]:
    """Deterministically select up to `max_examples` with class-stratified coverage.

    Avoids bias when `task.train` is class-sorted by round-robin sampling evenly spaced
    representatives from each label bucket, and evenly striding across open-ended streams.
    """
    n = len(examples)
    limit = int(max_examples)
    if limit <= 0 or n == 0:
        return []
    if n <= limit:
        return list(examples)

    buckets: "OrderedDict[str, List[int]]" = OrderedDict()
    for idx, ex in enumerate(examples):
        raw_lbl = ex.meta["label"] if "label" in ex.meta else ex.target
        key = str(raw_lbl).strip().lower()
        buckets.setdefault(key, []).append(idx)

    # Open-ended or single-class stream: evenly stride across the full dataset
    if len(buckets) <= 1 or len(buckets) == n:
        return [examples[int(i * n / limit)] for i in range(limit)]

    # Multi-class stream: order each bucket evenly across its span, then round-robin
    cursors: List[List[int]] = []
    for key in sorted(buckets.keys()):
        idxs = buckets[key]
        m = len(idxs)
        if m <= 2:
            ordered = list(idxs)
        else:
            # Spread picks across start/middle/end of the bucket before adjacent neighbors
            stride_order = sorted(range(m), key=lambda k: (k % max(1, (m + limit - 1) // limit), k))
            ordered = [idxs[k] for k in stride_order]
        cursors.append(ordered)

    chosen_indices: List[int] = []
    pos = 0
    while len(chosen_indices) < limit:
        added = False
        for bucket_idxs in cursors:
            if pos < len(bucket_idxs):
                chosen_indices.append(bucket_idxs[pos])
                added = True
                if len(chosen_indices) >= limit:
                    break
        if not added:
            break
        pos += 1
    return [examples[i] for i in chosen_indices]


def compute_adapter_rank_diagnostics(
    state: AdapterState,
    scaling: float,
) -> Dict[str, float]:
    """Compute gauge-invariant mean/max Roy-Vetterli erank, stable rank, and Frobenius norm."""
    eranks: list[float] = []
    sranks: list[float] = []
    fnorms: list[float] = []
    for _, (b, a) in state.items():
        svd = canonical_svd_from_factors(b, a, scaling=scaling)
        eranks.append(effective_rank_erank(svd.s))
        sranks.append(stable_rank(svd.s))
        fnorms.append(float(svd.s.square().sum().sqrt().item()))
    if not eranks:
        return {"mean_erank": 0.0, "max_erank": 0.0, "mean_srank": 0.0, "mean_fro_norm": 0.0}
    return {
        "mean_erank": float(sum(eranks) / len(eranks)),
        "max_erank": float(max(eranks)),
        "mean_srank": float(sum(sranks) / len(sranks)),
        "mean_fro_norm": float(sum(fnorms) / len(fnorms)),
    }


class BaseSingleLoRAEngine(ABC):
    """Unified interface shared by the CPU test backend and BF16 HF/PEFT LLM backend.

    Zero-deepcopy invariant: implementations keep ONE frozen base model in memory and swap
    lightweight CPU AdapterState dicts (B, A) in-place across tasks.
    """

    rank: int
    scaling: float

    @abstractmethod
    def zero_adapter_state(self) -> AdapterState:
        """Return an all-zero (B, A) adapter snapshot matching layer shapes."""

    @abstractmethod
    def fresh_init_adapter_state(self, seed: int) -> AdapterState:
        """Return standard LoRA init (Kaiming A, zero B) for Task 1."""

    @abstractmethod
    def get_adapter_state(self) -> AdapterState:
        """Export current active single-LoRA (B, A) factors to CPU tensors."""

    @abstractmethod
    def set_adapter_state(self, state: AdapterState) -> None:
        """Load a single-LoRA (B, A) snapshot in-place into the active adapter."""

    @abstractmethod
    def get_canonical_svds(self, state: Optional[AdapterState] = None) -> Dict[str, CanonicalSVD]:
        """Return gauge-invariant CanonicalSVD for every adapted layer."""

    @abstractmethod
    def probe_circuits(
        self,
        task: TaskSpec,
        svds: Dict[str, CanonicalSVD],
        *,
        max_examples: int = 12,
        overlap_threshold: float = 0.5,
        synergy_cos_threshold: float = 0.05,
        hist_input_sketches: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> Tuple[Dict[str, LayerCircuitProfile], float, float]:
        """Run lightweight first-order probe at current adapter; return (profiles, mean_loss, wall_sec)."""

    @abstractmethod
    def train_on_examples(
        self,
        examples: List[TaskExample],
        *,
        lr: float,
        epochs: int,
        batch_size: int,
        seed: int,
        regularizer: Optional[RegularizerFn] = None,
        post_step_hook: Optional[Callable[[Dict[str, Tuple[torch.Tensor, torch.Tensor]]], None]] = None,
        max_steps: Optional[int] = None,
        lr_b_scale: float = 1.0,
    ) -> TrainStats:
        """Fine-tune ONLY the active single rank-r LoRA parameters in-place."""

    @abstractmethod
    def evaluate_task(self, task: TaskSpec, split: str = "test") -> EvalStats:
        """Evaluate active single-LoRA adapter on a task split with zero routing overhead."""

    @abstractmethod
    def extract_input_basis(
        self,
        task: TaskSpec,
        *,
        max_examples: int = 12,
        energy_threshold: float = 0.90,
        max_dims_per_task: int = 32,
    ) -> Dict[str, torch.Tensor]:
        """Extract top-k unit-Frobenius energy-weighted input covariance factor (d_in, k) per LoRA layer."""

    @abstractmethod
    def compute_probe_task_loss(self, task: TaskSpec, *, max_examples: int = 12) -> float:
        """Compute format-decoupled conditional task loss on probe subset under active adapter."""
