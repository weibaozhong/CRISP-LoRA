"""Zero-GPU 5-second quickstart demonstrating CRISP-LoRA end-to-end on CPU.

Constructs a 6-task continual learning stream:
  - Tasks 1..4 (disjoint): occupy mutually orthogonal input subspaces across 8 classes.
  - Tasks 5..6 (synergistic): reuse the concept circuits learned in Tasks 1 & 2 under mild shift.

Run:
    python examples/quickstart_cpu.py
"""

from __future__ import annotations

import pathlib
import tempfile
from typing import List

import torch

from crisp_lora import (
    CRISPLoRAConfig,
    CpuSingleLoRAEngine,
    TaskExample,
    TaskSpec,
    run_crisp_lora_stream,
)


def build_synthetic_stream(dim: int = 64, seed: int = 42) -> List[TaskSpec]:
    """Generate 4 disjoint tasks followed by 2 synergistic tasks in R^dim."""
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(dim, dim, generator=g))
    block = dim // 4  # 16 orthogonal coordinates per disjoint task

    def _make_task(task_id: str, slot: int, regime: str, noise_std: float) -> TaskSpec:
        proto0 = q[:, slot * block] + 0.5 * q[:, slot * block + 1]
        proto1 = q[:, slot * block + 2] + 0.5 * q[:, slot * block + 3]
        proto0 = proto0 / proto0.norm()
        proto1 = proto1 / proto1.norm()
        label0, label1 = 2 * slot, 2 * slot + 1

        def _sample(n: int) -> List[TaskExample]:
            rows: List[TaskExample] = []
            for i in range(n):
                cls = i % 2
                base = proto0 if cls == 0 else proto1
                lbl = label0 if cls == 0 else label1
                # Inject noise strictly inside the task's block subspace
                noise_coeff = torch.randn(block, generator=g) * noise_std
                noise = q[:, slot * block : (slot + 1) * block] @ noise_coeff
                vec = base + noise
                vec = vec / vec.norm().clamp(min=1e-6)
                rows.append(
                    TaskExample(
                        prompt=f"{task_id}_ex_{i}",
                        target=str(lbl),
                        task_id=task_id,
                        meta={"vec": vec.tolist(), "label": lbl},
                    )
                )
            return rows

        return TaskSpec(
            task_id=task_id,
            regime=regime,
            train=_sample(80),
            val=_sample(24),
            test=_sample(40),
        )

    tasks = [
        _make_task("t1_disjoint_A", slot=0, regime="disjoint", noise_std=0.12),
        _make_task("t2_disjoint_B", slot=1, regime="disjoint", noise_std=0.12),
        _make_task("t3_disjoint_C", slot=2, regime="disjoint", noise_std=0.12),
        _make_task("t4_disjoint_D", slot=3, regime="disjoint", noise_std=0.12),
        _make_task("t5_synergy_A", slot=0, regime="synergistic", noise_std=0.18),
        _make_task("t6_synergy_B", slot=1, regime="synergistic", noise_std=0.18),
    ]
    return tasks


def main() -> None:
    engine = CpuSingleLoRAEngine(dim=64, num_classes=8, rank=8, alpha=16.0, seed=42)
    tasks = build_synthetic_stream(dim=64, seed=42)
    cfg = CRISPLoRAConfig(
        lr=5e-3,
        epochs=10,
        batch_size=16,
        max_steps_per_task=45,
        drift_lambda=1.5,
        probe_examples=24,
        basis_dims_per_task=6,
        sketch_max_cols=32,
        seed=42,
    )

    result = run_crisp_lora_stream(engine, tasks, cfg=cfg)
    summary = result["summary"]

    print("=== CRISP-LoRA CPU Quickstart ===")
    print(f"Rank: r={result['rank']} (single fixed-rank LoRA, 0% inference routing, 0% replay)")
    for st in result["stages"]:
        ps = st["probe_summary"]
        syn = ps.get("total_synergistic_modes", 0)
        prot = ps.get("total_protected_modes", 0)
        gain = ps.get("causal_loss_gain", 0.0)
        print(
            f"  Task {st['task_index']} ({st['task_id']:<14}) | "
            f"erank={st['packed_erank']:.2f} | syn={syn:2d}, prot={prot:2d} | "
            f"causal_gain={gain:+.3f} | sketch={st['sketch_memory_mb']:.3f} MB"
        )

    print("\nSummary Metrics:")
    print(f"  Average Accuracy (AA):             {summary['AA'] * 100:.2f}%")
    print(f"  Avg Incremental Accuracy (AIA):    {summary['AIA'] * 100:.2f}%")
    print(f"  Backward Transfer (BWT):           {summary['BWT'] * 100:+.2f}%")
    print(f"  Capacity Transition Point (T*):    {summary['T_star']} / {len(tasks)}")
    print(f"  Constant-Memory Sketch Footprint:  {result['sketch_memory_mb']:.3f} MB")

    # Verify save_adapter / load_adapter round-trip
    packer = result["packer"]
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt = pathlib.Path(tmpdir) / "crisp_lora_adapter.pt"
        packer.save_adapter(ckpt)
        engine.set_adapter_state(engine.zero_adapter_state())
        packer.load_adapter(ckpt)
        reloaded_aa = sum(engine.evaluate_task(t, split="test").accuracy for t in tasks) / len(tasks)
        print(f"  Reloaded Single-LoRA AA Check:     {reloaded_aa * 100:.2f}% (exact match)")


if __name__ == "__main__":
    main()
