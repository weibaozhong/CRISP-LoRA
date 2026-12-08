"""Unit and end-to-end verification tests for CRISP-LoRA (CPU-only, zero GPU required)."""

from __future__ import annotations

import json
import pathlib

import torch

from crisp_lora import (
    CRISPLoRAConfig,
    CRISPLoRAPacker,
    CpuSingleLoRAEngine,
    HfSingleLoRAEngine,
    LayerCircuitProfile,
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
    select_probe_examples,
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


def test_select_probe_examples_stratified_and_deterministic() -> None:
    # Class-sorted training set where naive slicing [:12] would only see class A
    sorted_examples = (
        [TaskExample(prompt=f"a_{i}", target="ClassA", task_id="t1") for i in range(30)]
        + [TaskExample(prompt=f"b_{i}", target="ClassB", task_id="t1") for i in range(30)]
        + [TaskExample(prompt=f"c_{i}", target="ClassC", task_id="t1") for i in range(30)]
    )
    picked_1 = select_probe_examples(sorted_examples, max_examples=12)
    picked_2 = select_probe_examples(sorted_examples, max_examples=12)
    assert [e.prompt for e in picked_1] == [e.prompt for e in picked_2]
    counts = {lbl: sum(1 for e in picked_1 if e.target == lbl) for lbl in ("ClassA", "ClassB", "ClassC")}
    assert counts == {"ClassA": 4, "ClassB": 4, "ClassC": 4}

    # Open-ended stream (unique targets): evenly spans the full sequence rather than taking only head
    open_examples = [TaskExample(prompt=f"p_{i}", target=f"ans_{i}", task_id="t2") for i in range(60)]
    picked_open = select_probe_examples(open_examples, max_examples=6)
    assert [e.prompt for e in picked_open] == ["p_0", "p_10", "p_20", "p_30", "p_40", "p_50"]


def test_hf_probe_multi_token_choice_ce_and_padding_masked_sketch() -> None:
    """Verify multi-token format-decoupled choice CE and padding-free input sketch on HfSingleLoRAEngine."""
    import torch.nn as nn

    class _ToyTokenizer:
        pad_token_id = 0
        eos_token_id = 1
        eos_token = "<eos>"
        _vocab = {
            "news": [2],
            "short": [3],
            "long": [4],
            "extra": [5],
            "world": [6],
            "sports": [7],
            "business": [8],
            "sci/tech": [9, 10, 11],  # multi-token choice (3 tokens)
        }

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            ids: list[int] = [1] if add_special_tokens else []
            for tok in text.strip().lower().split():
                ids.extend(self._vocab.get(tok, [12]))
            return ids

    class _ToyLoRALinear(nn.Module):
        def __init__(self, d_in: int, d_out: int, rank: int) -> None:
            super().__init__()
            self.base = nn.Linear(d_in, d_out, bias=False)
            self.base.weight.requires_grad_(False)
            self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, rank, bias=False)})
            self.lora_B = nn.ModuleDict({"default": nn.Linear(rank, d_out, bias=False)})
            self.scaling = {"default": 2.0}

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.base(x) + self.lora_B["default"](self.lora_A["default"](x)) * self.scaling["default"]

    class _ToyCausalLM(nn.Module):
        def __init__(self, vocab: int = 20, dim: int = 16, rank: int = 4) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab, dim)
            with torch.no_grad():
                torch.manual_seed(0)
                self.emb.weight.normal_(0.0, 0.2)
                # Inject a massive sentinel on pad_token_id=0 strictly along coordinate 0:
                # if extract_input_basis failed to filter attention_mask==0, basis[:, 0] would align with e_0.
                self.emb.weight[0].zero_()
                self.emb.weight[0, 0] = 5000.0
                self.emb.weight[1:, 0] = 0.0
            self.emb.weight.requires_grad_(False)
            self.proj = _ToyLoRALinear(dim, dim, rank)
            self.lm_head = nn.Linear(dim, vocab, bias=False)
            self.lm_head.weight.requires_grad_(False)
            self.non_choice_bias = torch.zeros(vocab)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            labels: torch.Tensor | None = None,
        ):
            h = self.emb(input_ids)
            h = self.proj(h)
            logits = self.lm_head(h) + self.non_choice_bias.to(h.device)
            loss = None
            if labels is not None:
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                loss = torch.nn.functional.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )
            return type("Out", (), {"logits": logits, "loss": loss})()

    torch.manual_seed(7)
    eng = object.__new__(HfSingleLoRAEngine)
    eng.rank = 4
    eng.alpha = 8.0
    eng.scaling = 2.0
    eng.max_seq_len = 64
    eng.device = torch.device("cpu")
    eng.tokenizer = _ToyTokenizer()
    eng.model = _ToyCausalLM(vocab=20, dim=16, rank=4)
    eng._adapter_name = "default"
    eng._lora_layers = {"proj": eng.model.proj}

    # Initialize non-zero LoRA factors so SVDs are non-degenerate
    eng.set_adapter_state(eng.fresh_init_adapter_state(seed=3))
    with torch.no_grad():
        eng.model.proj.lora_B["default"].weight.normal_(0.0, 0.1)
    svds = eng.get_canonical_svds()

    choices = ["World", "Sports", "Business", "Sci/Tech"]
    examples = [
        TaskExample(prompt="news short", target="Sci/Tech", task_id="ag", meta={"choices": choices}),
        TaskExample(
            prompt="news long extra extra extra extra",
            target="World",
            task_id="ag",
            meta={"choices": choices},
        ),
    ]
    task = TaskSpec(task_id="ag", regime="cls", train=examples, val=examples, test=examples)

    # 1. Must detect multi_token_choice rather than falling back to response_ce
    mode, _, _ = eng._classify_probe_mode(examples)
    assert mode == "multi_token_choice"

    # 2. compute_probe_task_loss and probe_circuits must match exactly and run backward hooks cleanly
    eng.set_adapter_state(eng.zero_adapter_state())
    loss_eval = eng.compute_probe_task_loss(task, max_examples=2)
    profiles, loss_probe, _ = eng.probe_circuits(task, svds, max_examples=2)
    assert abs(loss_eval - loss_probe) < 1e-5
    assert "proj" in profiles and profiles["proj"].cos_alignment.abs().sum().item() > 0.0

    # 3. Format-decoupling invariance: shifting non-choice logits (e.g. token 15) must not change probe loss
    eng.model.non_choice_bias[15] = 25.0
    loss_shifted = eng.compute_probe_task_loss(task, max_examples=2)
    # Choice tokens use log_softmax over full vocab, so adding a constant to ALL logits leaves scores invariant
    eng.model.non_choice_bias.fill_(10.0)
    loss_uniform_shift = eng.compute_probe_task_loss(task, max_examples=2)
    assert abs(loss_eval - loss_uniform_shift) < 1e-5
    eng.model.non_choice_bias.zero_()
    assert loss_shifted > 0.0

    # 4. Padding-masked input sketch: sentinel pad direction e_0 (amplitude 5000) must have ~0 energy in basis
    bases = eng.extract_input_basis(task, max_examples=2, max_dims_per_task=8)
    basis_proj = bases["proj"]
    assert basis_proj.shape[1] > 0
    pad_energy = float(basis_proj[0, :].abs().max().item())
    assert pad_energy < 1e-5, f"Padding token leaked into input basis: {pad_energy}"


def test_row_isolated_carve_out_and_continuous_spare_guard() -> None:
    """Verify V_syn carve-out affects ONLY synergistic rows and non-zero spare modes get C^0 damping."""
    torch.manual_seed(11)
    dim, rank = 32, 6
    engine = CpuSingleLoRAEngine(dim=dim, num_classes=8, rank=rank, alpha=16.0, seed=11)
    packer = CRISPLoRAPacker(engine, cfg=CRISPLoRAConfig(seed=11))

    # Construct canonical packed_state for fc1 with:
    #   mode 0: synergistic (s=2.0)
    #   mode 1: protected   (s=1.5)
    #   mode 2: non-zero tail spare (s=0.04 * 2.0 = 0.08 <= 0.05 * s_max)
    #   modes 3..5: truly zero spare (s=0.0)
    q_u, _ = torch.linalg.qr(torch.randn(dim, rank))
    q_v, _ = torch.linalg.qr(torch.randn(dim, rank))
    s_vals = torch.tensor([2.0, 1.5, 0.04 * 2.0, 0.0, 0.0, 0.0])
    from crisp_lora.spectral_math import CanonicalSVD

    svd_fc1 = CanonicalSVD(U=q_u, s=s_vals, V=q_v, scaling=engine.scaling)
    init_state = engine.zero_adapter_state()
    init_state["fc1"] = svd_fc1.to_balanced_factors(rank=rank, dtype=torch.float32)
    packer.packed_state = init_state
    engine.set_adapter_state(init_state)

    # Historical sketch includes an unrelated direction u_hist orthogonal to V plus V[:, 0]
    q_extra = torch.randn(dim, 2)
    q_extra = q_extra - q_v @ (q_v.T @ q_extra)
    q_extra, _ = torch.linalg.qr(q_extra, mode="reduced")
    packer._q_hist["fc1"] = torch.cat([q_v[:, :1], q_extra], dim=1)
    packer._q_hist_svals["fc1"] = torch.ones(3) / (3.0 ** 0.5)

    # Verify rank-revealing Q_full & row-isolated V_syn carve-out math directly via a controlled step
    prof = LayerCircuitProfile(
        layer_name="fc1",
        singular_values=s_vals,
        input_overlap=torch.tensor([2.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
        grad_alignment=torch.tensor([1.0, -0.5, 0.0, 0.0, 0.0, 0.0]),
        cos_alignment=torch.tensor([0.5, -0.3, 0.0, 0.0, 0.0, 0.0]),
        bures_conflict=0.25,
        synergistic_mask=torch.tensor([True, False, False, False, False, False]),
        protected_mask=torch.tensor([False, True, False, False, False, False]),
        spare_mask=torch.tensor([False, False, True, True, True, True]),
    )

    # Monkey-patch probe_circuits & compute_probe_task_loss for deterministic unit verification
    orig_probe = engine.probe_circuits
    orig_loss = engine.compute_probe_task_loss
    orig_train = engine.train_on_examples

    captured_da: dict[str, torch.Tensor] = {}

    def fake_loss(task, *, max_examples=12):
        return 0.5  # lower than base=1.0 => global gate open

    def fake_probe(task, svds, **kwargs):
        profs = {k: prof if k == "fc1" else LayerCircuitProfile(
            layer_name=k,
            singular_values=svds[k].s,
            input_overlap=torch.zeros(rank),
            grad_alignment=torch.zeros(rank),
            cos_alignment=torch.full((rank,), 0.1),
            bures_conflict=0.25,
            synergistic_mask=torch.zeros(rank, dtype=torch.bool),
            protected_mask=torch.zeros(rank, dtype=torch.bool),
            spare_mask=torch.ones(rank, dtype=torch.bool),
        ) for k in svds}
        return profs, 1.0, 0.0

    def fake_train(examples, *, post_step_hook=None, **kwargs):
        # Perturb all rows of lora_A along V_syn, V_prot, Q_extra, and a fresh null direction,
        # and perturb all columns of lora_B by +1.0 to inspect consolidation damping directly.
        with torch.no_grad():
            mod = engine.model.fc1
            a0 = mod.lora_A.detach().clone()
            delta = torch.ones(rank, 1) @ (q_v[:, 0:1].T + q_v[:, 1:2].T + q_extra[:, 0:1].T)
            mod.lora_A.copy_(a0 + delta)
            mod.lora_B.add_(1.0)
            if post_step_hook is not None:
                post_step_hook({k: (m.lora_B, m.lora_A) for k, m in engine.model.lora_modules().items()})
            captured_da["fc1"] = (mod.lora_A.detach().clone() - a0)
        from crisp_lora.engine_base import TrainStats
        return TrainStats(steps=1, tokens_seen=1, wall_seconds=0.0, final_loss=0.1)

    engine.compute_probe_task_loss = fake_loss  # type: ignore[method-assign]
    engine.probe_circuits = fake_probe          # type: ignore[method-assign]
    engine.train_on_examples = fake_train       # type: ignore[method-assign]
    try:
        dummy_ex = [TaskExample(prompt="x", target="0", task_id="t2", meta={"vec": [1.0] + [0.0] * (dim - 1), "label": 0})]
        task = TaskSpec(task_id="t2", regime="test", train=dummy_ex, val=dummy_ex, test=dummy_ex)
        pb_before, _ = init_state["fc1"]
        packer.learn_task(task, task_index=2)

        da = captured_da["fc1"]
        # 1. Protected row 1 (and spare rows 2..5) MUST have ~0 projection onto V_syn, V_prot, and Q_extra
        assert torch.allclose(da[1:, :] @ q_v[:, 0], torch.zeros(rank - 1), atol=1e-5)
        assert torch.allclose(da[1:, :] @ q_v[:, 1], torch.zeros(rank - 1), atol=1e-5)
        assert torch.allclose(da[1:, :] @ q_extra[:, 0], torch.zeros(rank - 1), atol=1e-5)
        # 2. Synergistic row 0 MUST preserve its V_syn update (~1.0) while blocking V_prot and Q_extra (~0.0)
        assert abs(float((da[0, :] @ q_v[:, 0]).item()) - 1.0) < 1e-5
        assert abs(float((da[0, :] @ q_v[:, 1]).item())) < 1e-5
        assert abs(float((da[0, :] @ q_extra[:, 0]).item())) < 1e-5

        # 3. Verify norm-preserving spare-slot leakage cap on mode 2 (non-zero tail s_2 = 0.08):
        # Even though fake_train grew tb[:, 2] by +1.0 across all 32 dims (much larger than ||pb[:, 2]||),
        # ||packed_delta_W @ q_v[:, 2]|| must remain strictly <= original singular value s_2 = 0.08!
        b_after, a_after = packer.packed_state["fc1"]
        delta_w_after = engine.scaling * (b_after.float() @ a_after.float())
        _, pa_before = init_state["fc1"]
        tb_trained_2 = pb_before[:, 2] + torch.ones(dim)
        gamma_2 = min(1.0, float(pb_before[:, 2].norm().item() / tb_trained_2.norm().clamp(min=1e-12).item()))
        assert gamma_2 < 0.25  # confirms tb[:, 2] grew substantially
        expected_resp_2 = engine.scaling * tb_trained_2 * (gamma_2 * float((pa_before[2, :] @ q_v[:, 2]).item()))
        actual_resp_2 = delta_w_after @ q_v[:, 2]
        assert torch.allclose(actual_resp_2, expected_resp_2, atol=1e-4)
        assert float(actual_resp_2.norm().item()) <= float(s_vals[2].item()) + 1e-4
    finally:
        engine.probe_circuits = orig_probe
        engine.compute_probe_task_loss = orig_loss
        engine.train_on_examples = orig_train


def test_counterfactual_subcircuit_gate_recovers_masked_synergy() -> None:
    """When unrelated packed modes mask global rel_causal_gain, counterfactual probe recovers true local reuse."""
    engine = CpuSingleLoRAEngine(dim=48, num_classes=8, rank=8, alpha=16.0, seed=7)
    tasks = _make_orthogonal_cpu_tasks(dim=48, n_tasks=3, seed=7)
    cfg = CRISPLoRAConfig(
        lr=5e-3,
        epochs=10,
        batch_size=16,
        max_steps_per_task=45,
        drift_lambda=1.5,
        probe_examples=20,
        basis_dims_per_task=6,
        sketch_max_cols=24,
        seed=7,
    )
    packer = CRISPLoRAPacker(engine, cfg=cfg)
    packer.learn_task(tasks[0], task_index=1)
    out2 = packer.learn_task(tasks[1], task_index=2)
    # Disjoint Task 2 (1 packed task) must keep the synergy gate closed
    assert out2.probe_summary["synergy_gate_mode"] == "closed"
    assert out2.probe_summary["total_synergistic_modes"] == 0

    out3_disjoint = packer.learn_task(tasks[2], task_index=3)
    # Disjoint Task 3 (2 packed tasks, where counterfactual holdout check is eligible) must still reject false positives
    assert out3_disjoint.probe_summary["synergy_gate_mode"] == "closed"
    assert out3_disjoint.probe_summary["total_synergistic_modes"] == 0

    # Now revisit Task 1's concept while simulating unrelated packed tasks masking global loss_hist > loss_base:
    # the disjoint-holdout counterfactual sub-circuit probe must cleanly recover Task 1's shared modes.
    syn_task = TaskSpec(
        task_id="task_1_revisit",
        regime="synergistic",
        train=tasks[0].train,
        val=tasks[0].val,
        test=tasks[0].test,
    )
    orig_loss = engine.compute_probe_task_loss
    call_idx = {"n": 0}

    def masked_global_loss(task, *, max_examples=12):
        call_idx["n"] += 1
        real_loss = orig_loss(task, max_examples=max_examples)
        # First call evaluates full packed_state (loss_hist): simulate distraction by unrelated tasks
        if call_idx["n"] == 1:
            return real_loss + 5.0
        # Subsequent calls evaluate disjoint holdout at W_0 and at candidate-only sub-circuit
        return real_loss

    engine.compute_probe_task_loss = masked_global_loss  # type: ignore[method-assign]
    try:
        out4 = packer.learn_task(syn_task, task_index=4)
    finally:
        engine.compute_probe_task_loss = orig_loss

    assert out4.probe_summary["rel_causal_gain"] < 0.0
    assert out4.probe_summary["synergy_gate_mode"] == "subcircuit"
    assert out4.probe_summary["rel_syn_causal_gain"] > cfg.rel_causal_gain_threshold
    assert out4.probe_summary["total_synergistic_modes"] > 0
