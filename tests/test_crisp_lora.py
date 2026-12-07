"""Unit and end-to-end verification tests for CRISP-LoRA (CPU-only, zero GPU required)."""

from __future__ import annotations

import json
import pathlib

import torch

from crisp_lora import (
    CRISPLoRAConfig,
    CRISPLoRAPacker,
    CpuSingleLoRAEngine,
    TaskExample,
    TaskSpec,
    bures_conflict_score,
    canonical_svd_from_factors,
    compute_cl_metrics,
    compute_protected_trust_step,
    compute_synergistic_trust_step,
    effective_rank_erank,
    load_json_task_stream,
    run_crisp_lora_stream,
)
from crisp_lora.spectral_math import factorize_low_rank_sum, stable_rank


def test_canonical_svd_exact_and_gauge_invariant() -> None:
    torch.manual_seed(0)
    d_out, d_in, rank = 32, 48, 6
    scaling = 2.5
    b = torch.randn(d_out, rank, dtype=torch.float64)
    a = torch.randn(rank, d_in, dtype=torch.float64)

    dense = scaling * (b @ a)
    _, s_ref, _ = torch.linalg.svd(dense, full_matrices=False)

    svd1 = canonical_svd_from_factors(b, a, scaling=scaling)
    assert torch.allclose(svd1.s, s_ref[:rank], atol=1e-6, rtol=1e-5)

    # Random invertible gauge transform (B Q, Q^-1 A) must leave singular spectrum and reconstruction invariant
    q = torch.randn(rank, rank, dtype=torch.float64) + 3.0 * torch.eye(rank, dtype=torch.float64)
    svd2 = canonical_svd_from_factors(b @ q, torch.linalg.solve(q, a), scaling=scaling)
    assert torch.allclose(svd1.s, svd2.s, atol=1e-6, rtol=1e-5)

    b_bal, a_bal = svd1.to_balanced_factors(rank=rank, dtype=torch.float64)
    assert torch.allclose(scaling * (b_bal @ a_bal), dense, atol=1e-6, rtol=1e-5)


def test_effective_rank_and_stable_rank() -> None:
    s_uniform = torch.ones(8)
    assert abs(effective_rank_erank(s_uniform) - 8.0) < 1e-4
    assert abs(stable_rank(s_uniform) - 8.0) < 1e-4

    s_rank1 = torch.tensor([5.0, 0.0, 0.0, 0.0])
    assert abs(effective_rank_erank(s_rank1) - 1.0) < 1e-4
    assert abs(stable_rank(s_rank1) - 1.0) < 1e-4


def test_bures_conflict_score_properties() -> None:
    eye = torch.eye(4) * 0.25
    assert bures_conflict_score(eye, eye) < 1e-4

    p1 = torch.diag(torch.tensor([0.5, 0.5, 0.0, 0.0]))
    p2 = torch.diag(torch.tensor([0.0, 0.0, 0.5, 0.5]))
    d_orth = bures_conflict_score(p1, p2)
    assert 0.99 <= d_orth <= 1.0

    a = torch.diag(torch.tensor([0.6, 0.3, 0.1, 0.0]))
    b = torch.diag(torch.tensor([0.2, 0.4, 0.3, 0.1]))
    d_ab = bures_conflict_score(a, b)
    d_ba = bures_conflict_score(b, a)
    assert 0.0 <= d_ab <= 1.0
    assert abs(d_ab - d_ba) < 1e-5


def test_protected_trust_step_anti_recency() -> None:
    b1 = compute_protected_trust_step(loss_base=1.0, loss_hist=1.0, bures_conflict=0.0, protected_mass=1.0)
    b4 = compute_protected_trust_step(loss_base=1.0, loss_hist=1.0, bures_conflict=0.0, protected_mass=4.0)
    b_conf = compute_protected_trust_step(loss_base=1.0, loss_hist=1.0, bures_conflict=0.8, protected_mass=1.0)
    b_bad = compute_protected_trust_step(loss_base=1.0, loss_hist=2.0, bures_conflict=0.0, protected_mass=1.0)

    assert abs(b1 - 1.0) < 1e-6
    assert abs(b4 - 0.25) < 1e-6
    assert 0.0 < b_conf < b1
    assert 0.0 < b_bad < b1

    # Verify exact telescoping harmonic lower bound >= 1/T
    retained = 1.0
    for t in range(2, 9):
        bt = compute_protected_trust_step(loss_base=1.0, loss_hist=1.2, bures_conflict=0.2, protected_mass=float(t))
        retained *= (1.0 - bt)
    assert retained >= (1.0 / 8.0)

    s1 = compute_synergistic_trust_step(bures_conflict=0.0, synergistic_mass=1.0)
    s4 = compute_synergistic_trust_step(bures_conflict=0.0, synergistic_mass=4.0)
    assert abs(s1 - 1.0) < 1e-6
    assert abs(s4 - 0.5) < 1e-6


def test_factorize_low_rank_sum_matches_dense_svd() -> None:
    torch.manual_seed(7)
    b1, a1 = torch.randn(20, 4, dtype=torch.float64), torch.randn(4, 24, dtype=torch.float64)
    b2, a2 = torch.randn(20, 4, dtype=torch.float64), torch.randn(4, 24, dtype=torch.float64)
    dense_sum = b1 @ a1 + b2 @ a2
    u, s, vh = torch.linalg.svd(dense_sum, full_matrices=False)
    ref_r4 = (u[:, :4] * s[:4].unsqueeze(0)) @ vh[:4, :]

    bf, af = factorize_low_rank_sum([(b1, a1), (b2, a2)], rank=4, scaling=1.0)
    assert bf.shape == (20, 4) and af.shape == (4, 24)
    assert torch.allclose(bf @ af, ref_r4, atol=1e-6, rtol=1e-5)


def _make_orthogonal_cpu_tasks(dim: int = 48, n_tasks: int = 4, seed: int = 123) -> list[TaskSpec]:
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(dim, dim, generator=g))
    block = dim // n_tasks
    tasks: list[TaskSpec] = []
    for slot in range(n_tasks):
        p0 = q[:, slot * block]
        p1 = q[:, slot * block + 1]
        l0, l1 = 2 * slot, 2 * slot + 1

        def _gen(n: int) -> list[TaskExample]:
            out: list[TaskExample] = []
            for i in range(n):
                cls = i % 2
                base = p0 if cls == 0 else p1
                lbl = l0 if cls == 0 else l1
                noise = q[:, slot * block : (slot + 1) * block] @ (torch.randn(block, generator=g) * 0.1)
                vec = (base + noise)
                vec = vec / vec.norm().clamp(min=1e-6)
                out.append(
                    TaskExample(
                        prompt=f"t{slot}_{i}",
                        target=str(lbl),
                        task_id=f"task_{slot + 1}",
                        meta={"vec": vec.tolist(), "label": lbl},
                    )
                )
            return out

        tasks.append(
            TaskSpec(
                task_id=f"task_{slot + 1}",
                regime="disjoint",
                train=_gen(60),
                val=_gen(16),
                test=_gen(32),
            )
        )
    return tasks


def test_crisp_lora_end_to_end_fixed_rank_o1_sketch_and_persistence(tmp_path: pathlib.Path) -> None:
    rank = 8
    sketch_cap = 24
    engine = CpuSingleLoRAEngine(dim=64, num_classes=8, rank=rank, alpha=16.0, seed=42)
    tasks = _make_orthogonal_cpu_tasks(dim=64, n_tasks=4, seed=42)
    cfg = CRISPLoRAConfig(
        lr=5e-3,
        epochs=10,
        batch_size=16,
        max_steps_per_task=45,
        drift_lambda=1.5,
        probe_examples=20,
        basis_dims_per_task=8,
        sketch_max_cols=sketch_cap,
        seed=42,
    )

    res = run_crisp_lora_stream(engine, tasks, cfg=cfg)
    packer: CRISPLoRAPacker = res["packer"]

    # 1. Strict fixed rank-r invariant across every layer
    for name, (b, a) in packer.packed_state.items():
        assert b.shape[1] == rank, f"Layer {name} B rank drifted: {b.shape}"
        assert a.shape[0] == rank, f"Layer {name} A rank drifted: {a.shape}"

    # 2. Strict O(1) constant-memory sketch column bound
    for name, q_hist in packer._q_hist.items():
        assert q_hist.shape[1] <= sketch_cap, f"Layer {name} sketch exceeded cap {sketch_cap}: {q_hist.shape}"

    # 3. High continual retention on orthogonal stream
    assert res["summary"]["AA"] >= 0.80
    assert res["summary"]["BWT"] >= -0.15

    # 4. Exact save/load adapter round-trip
    ckpt = tmp_path / "adapter.pt"
    packer.save_adapter(ckpt)
    engine.set_adapter_state(engine.zero_adapter_state())
    packer.load_adapter(ckpt)
    reloaded = [round(engine.evaluate_task(t, split="test").accuracy, 4) for t in tasks]
    assert reloaded == res["acc_matrix"][-1]


def test_compute_cl_metrics_and_json_loader(tmp_path: pathlib.Path) -> None:
    acc_mat = [
        [0.90, 0.25, 0.25],
        [0.88, 0.86, 0.30],
        [0.86, 0.84, 0.92],
    ]
    zs = [0.25, 0.25, 0.25]
    m = compute_cl_metrics(acc_mat, zero_shot_accs=zs, general_acc=0.50)
    assert abs(m["AA"] - (0.86 + 0.84 + 0.92) / 3.0) < 1e-3
    assert abs(m["BWT"] - (((0.86 - 0.90) + (0.84 - 0.86)) / 2.0)) < 1e-3
    assert m["T_star"] == 3
    assert m["HM"] is not None and 0.60 < m["HM"] < 0.70

    payload = {
        "task_id": "demo_cls",
        "choices": ["Yes", "No"],
        "train": [{"prompt": "Q1", "target": "Yes"}],
        "val": [{"prompt": "Q2", "target": "No"}],
        "test": [{"prompt": "Q3", "target": "Yes"}],
    }
    (tmp_path / "01_demo.json").write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_json_task_stream(tmp_path)
    assert len(loaded) == 1
    assert loaded[0].task_id == "demo_cls"
    assert loaded[0].train[0].meta["choices"] == ["Yes", "No"]
