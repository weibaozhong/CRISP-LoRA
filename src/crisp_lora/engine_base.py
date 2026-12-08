"""Abstract single-LoRA engine interface for CRISP-LoRA (CPU & HuggingFace/PEFT backends)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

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
