"""CRISP-LoRA: Circuit-Reuse and Isolated Superposition Packing for Single-LoRA Continual Learning."""

from .circuit_probe import LayerCircuitProfile, OnlineCircuitAccumulator, classify_modes
from .engine_base import (
    AdapterState,
    BaseSingleLoRAEngine,
    EvalStats,
    TaskExample,
    TaskSpec,
    TrainStats,
    select_probe_examples,
)
from .engine_cpu import CpuSingleLoRAEngine
from .engine_hf import HfSingleLoRAEngine
from .metrics import compute_cl_metrics, load_json_task_stream, run_crisp_lora_stream
from .packer import (
    CRISPLoRAConfig,
    CRISPLoRAPacker,
    StepOutcome,
    compute_protected_trust_step,
    compute_synergistic_trust_step,
)
from .spectral_math import CanonicalSVD, bures_conflict_score, canonical_svd_from_factors, effective_rank_erank

__all__ = [
    "AdapterState",
    "BaseSingleLoRAEngine",
    "CanonicalSVD",
    "CpuSingleLoRAEngine",
    "CRISPLoRAConfig",
    "CRISPLoRAPacker",
    "EvalStats",
    "HfSingleLoRAEngine",
    "LayerCircuitProfile",
    "OnlineCircuitAccumulator",
    "StepOutcome",
    "TaskExample",
    "TaskSpec",
    "TrainStats",
    "bures_conflict_score",
    "canonical_svd_from_factors",
    "classify_modes",
    "compute_cl_metrics",
    "compute_protected_trust_step",
    "compute_synergistic_trust_step",
    "effective_rank_erank",
    "load_json_task_stream",
    "run_crisp_lora_stream",
    "select_probe_examples",
]
__version__ = "0.1.0"
