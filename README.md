# CRISP-LoRA

**Circuit-Reuse and Isolated Superposition Packing for Single-LoRA Continual Learning in LLMs**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.1+](https://img.shields.io/badge/pytorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

`CRISP-LoRA` is a lightweight, standalone continual learning algorithm for Large Language Models under the strictest production deployment contract:

- **One frozen base LLM** ($W_0$)
- **One fixed-rank-$r$ LoRA adapter** ($\Delta W = s \cdot B A$, strictly constant parameter count across all tasks $1 \dots T$)
- **0% inference routing overhead** (exports directly as a standard PEFT LoRA adapter — no task ID, no router, no adapter switching)
- **0% historical data replay** (strictly rehearsal-free)
- **$O(1)$ constant-memory training sketch** ($\le 256\text{ MB}$ BF16 across 128 adapted layers on 8B LLMs, regardless of stream length $T$)

---

## Method Overview

```mermaid
flowchart LR
    A["Packed Single LoRA (B, A)"] --> B["Canonical QR-SVD Coordinates (U, s, V)"]
    B --> C["W0 Format-Decoupled Causal Circuit Probe"]
    C --> D{"Dual Synergy Gate (Causal Loss Gain & Directional Cos Alignment)"}
    D -->|"Synergistic Mode (V_syn)"| E["Carve Out V_syn & Controlled Concept-Circuit Reuse"]
    D -->|"Protected Mode (V_prot)"| F["Right-Null Superposition (Q_prot) + Harmonic Trust Region"]
    E --> G["Bures-Modulated Decoupled Consolidation & Lossless QR-SVD Re-Balancing"]
    F --> G
    G --> H["O(1) Equal-Task-Weight BF16 Input Covariance Sketch Update"]
    H --> I["Single Fixed-Rank-r PEFT Adapter (0% Routing Overhead)"]
```

### Core Mechanisms

1. **Gauge-Invariant Canonical QR-SVD Coordinates** (`src/crisp_lora/spectral_math.py`)
   - Represents the low-rank adapter $s \cdot B A$ in canonical bi-orthogonal SVD coordinates $(U, \Sigma, V)$ via exact reduced QR-SVD without ever materializing dense $d_{\text{out}} \times d_{\text{in}}$ matrices, eliminating $(BQ, Q^{-1}A)$ rotational gauge ambiguity. Because $B_{\text{eff}} A_{\text{eff}}$ has rank $\le r$, post-consolidation QR-SVD re-balancing is exact with zero truncation error.
2. **Base-Model ($W_0$) Causal Circuit Probe & Dual Synergy Gate** (`src/crisp_lora/circuit_probe.py`, `src/crisp_lora/engine_hf.py`)
   - Probes incoming task $t$ on a deterministic class-stratified subset at the frozen base model $W_0$ (using format-decoupled conditional choice cross-entropy for both single-token and multi-token candidate choices, with response-CE fallback for open-ended tasks) to measure per-mode activation overlap, gauge- and sign-invariant directional gradient alignment, and layer-level $r \times r$ Bures spectral distribution mismatch $d_{\text{Bures}}(\ell) \in [0, 1]$ between the projected historical input covariance $\tilde{C}_{\text{hist}}^{(V)} \propto V^\top Q_{\text{hist}} \operatorname{diag}(s_{\text{hist}}^2) Q_{\text{hist}}^\top V$ and incoming input covariance $\tilde{C}_{\text{cur}}^{(V)} \propto V^\top \hat{\Sigma}_{x,t} V$.
   - The Dual Synergy Gate activates concept-circuit reuse **only** when finite-step causal loss gain and directional alignment are both verified—falling back to a counterfactual sub-circuit forward check ($W_0 + \Delta W_{\text{syn-cand}}$) when unrelated packed tasks mask global zero-shot gain—otherwise all active modes remain protected, while $d_{\text{Bures}}(\ell)$ continuously modulates the layer-wise consolidation trust region without brittle hard cutoffs.
3. **Row-Isolated Right-Null Superposition with $O(1)$ Covariance Sketch** (`src/crisp_lora/packer.py`)
   - Projects non-synergistic rows of post-step $\Delta A$ strictly onto the orthogonal complement of the rank-revealing full historical subspace $Q_{\text{full}}$ (while carving out $V_{\text{syn}}$ **only** on verified synergistic rows, eliminating cross-row interference onto protected output columns), enabling multi-task superposition inside a single fixed rank-$r$ LoRA.
   - Records every task $1 \dots T$ (masking out padding tokens before SVD) into an equal-task-weight $O(1)$ constant-memory BF16 input sketch $(Q_{\text{hist}}, s_{\text{hist}})$ capped at $K$ columns per layer ($\le 256\text{ MB}$ total on 8B LLMs), preserving unit-trace energy weighting for both Eckart–Young sketch truncation and zero-extra-memory Bures covariance comparison.
4. **Harmonic–Sublinear Trust-Region Consolidation** (`src/crisp_lora/packer.py`)
   - Accumulates continuous dual task masses $N_{\text{prot}} \leftarrow N_{\text{prot}} + \rho_{\text{prot},t}$ and $N_{\text{syn}} \leftarrow N_{\text{syn}} + (1 - \rho_{\text{prot},t})$, scales `lora_B` learning rate smoothly by $(1 - \rho_{\text{prot}}) + \rho_{\text{prot}} / \sqrt{N_{\text{prot}}}$, caps spare-slot historical-row amplification without attenuating right-null plasticity, and consolidates active modes via trust-region schedules with zero heuristic blending constants:
     $$\beta_{\ell,t}^{\text{prot}} = \frac{1}{N_{\text{prot}}\,\bigl(1 + \kappa_t + d_{\text{Bures}}(\ell)\bigr)}, \qquad \beta_{\ell,t}^{\text{syn}} = \frac{1}{\sqrt{N_{\text{syn}}}\,\bigl(1 + d_{\text{Bures}}(\ell)\bigr)}$$
     where $\beta_{\ell,t}^{\text{prot}} \le 1/N_{\text{prot}}$ is a conservative harmonic precision-weighted bound on conjugate Gaussian precision accumulation and $\beta_{\ell,t}^{\text{syn}}$ follows a sublinear Robbins–Monro co-adaptation rate. Under exact right-null isolation, lossless rank-$r$ re-balancing preserves a non-exponential $\prod_{t=2}^{T}(1-\beta_t) \ge 1/T$ retention factor on the initial response $\Delta W_1 x_1$, up to output-basis drift and the $O(1)$ sketch truncation residual $e_t = (I - P_{Q_{\text{full}}^{(t)}})x_1$ once cumulative task dims exceed $K$.

---

## Verified Benchmark Summary

Evaluated on **DeepSeek-R1-Distill-Llama-8B** (BF16, `r=16`, 128 `q/k/v/o_proj` LoRA layers, single shared hyperparameter config across all benchmarks, zero replay, zero routing) alongside 12 unseen MMLU subjects (921 questions, base zero-shot `50.27%`) for general capability retention:

| Benchmark | Tasks | `AA` (%) ↑ | `AIA` (%) ↑ | `HM` (%) ↑ | `BWT` (%) ↑ | `Gen-Δ` (pp) ↑ | `T*` ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NLP-8** | 8 | 79.22 | 84.20 | 61.06 | -1.61 | -0.59 | 8 / 8 |
| **BBH-8** | 8 | 65.38 | 72.40 | 58.10 | -3.03 | +2.01 | 8 / 8 |
| **SuperNI-12** | 12 | 77.60 | 80.45 | 61.69 | -0.71 | +0.92 | 12 / 12 |
| **3-Benchmark Average** | **28** | **74.07** | **79.02** | **60.28** | **-1.78** | **+0.78** | **100.0%** |

> `AA`: Final Average Accuracy across all seen tasks; `AIA`: Average Incremental Accuracy over stages $1 \dots T$; `HM`: Harmonic Mean of final `AA` and unseen general capability (`MMLU`); `BWT`: Backward Transfer; `T*`: Capacity Phase Transition horizon (stages retaining $\ge 85\%$ of oracle).

---

## Installation

Core package (CPU-compatible, requires only PyTorch):

```bash
git clone https://github.com/weibaozhong/CRISP-LoRA.git
cd CRISP-LoRA
pip install -e .
```

With HuggingFace + PEFT support for LLM continual learning:

```bash
pip install -e ".[hf]"
```

With test dependencies:

```bash
pip install -e ".[dev]"
```

---

## Quick Start

### 1. Zero-GPU 5-Second CPU Demo

Verify the full `CRISP-LoRA` mathematical pipeline (canonical QR-SVD, causal circuit probe, right-null superposition, $O(1)$ sketch, and adapter save/load) on CPU in seconds:

```bash
python examples/quickstart_cpu.py
```

### 2. Minimal Python API

```python
from crisp_lora import CRISPLoRAConfig, HfSingleLoRAEngine, load_json_task_stream, run_crisp_lora_stream

engine = HfSingleLoRAEngine(
    model_name_or_path="meta-llama/Llama-3.1-8B-Instruct",
    rank=16,
    alpha=32.0,
)
tasks = load_json_task_stream("path/to/task_stream_dir")
result = run_crisp_lora_stream(engine, tasks, cfg=CRISPLoRAConfig())

print(result["summary"])
engine.save_peft_adapter("outputs/final_single_lora")  # Standard PEFT adapter, 0% routing overhead
```

### 3. Production HuggingFace CLI

```bash
python examples/run_hf_stream.py \
    --model-name-or-path meta-llama/Llama-3.1-8B-Instruct \
    --data-dir path/to/task_stream_dir \
    --general-eval-dir path/to/unseen_mmlu_dir \
    --rank 16 \
    --output-dir outputs/crisp_lora_run \
    --save-peft-dir outputs/crisp_lora_run/peft_adapter
```

#### Expected Task JSON Schema

Each file inside `--data-dir` (loaded in sorted filename order) follows:

```json
{
  "task_id": "t01_ag_news",
  "choices": ["World", "Sports", "Business", "Sci/Tech"],
  "train": [{"prompt": "Classify the news topic...\nAnswer:", "target": "Sports"}],
  "val":   [{"prompt": "...", "target": "World"}],
  "test":  [{"prompt": "...", "target": "Business"}]
}
```

For generative (open-ended) tasks without fixed choices, simply omit `"choices"`.

---

## Repository Structure

```text
CRISP-LoRA/
├── LICENSE                         # MIT License
├── README.md                       # Documentation & quickstart
├── pyproject.toml                  # Package metadata & optional extras
├── requirements.txt                # Minimal dependencies
├── src/crisp_lora/
│   ├── __init__.py                 # Public package exports
│   ├── spectral_math.py            # Gauge-invariant QR-SVD, erank, low-rank retraction, Bures distance
│   ├── circuit_probe.py            # Streaming O(r*d) circuit accumulator & mode classification
│   ├── engine_base.py              # Abstract single-LoRA engine interface & data specs
│   ├── engine_cpu.py               # Fast CPU residual LoRA engine for instant testing
│   ├── engine_hf.py                # Production BF16 HuggingFace + PEFT CausalLM engine
│   ├── packer.py                   # CRISPLoRAPacker, CRISPLoRAConfig & analytic trust region
│   └── metrics.py                  # AA / AIA / BWT / FWT / T* / HM metrics & stream runner
├── examples/
│   ├── quickstart_cpu.py           # 5-second zero-GPU demonstration
│   └── run_hf_stream.py            # End-to-end HuggingFace LLM CLI
└── tests/
    └── test_crisp_lora.py          # Unit & end-to-end pytest suite
```

---

## Running Tests

```bash
pytest -v
```

---

## License

Released under the [MIT License](LICENSE).

## Citation

If you find `CRISP-LoRA` useful in your research, please cite:

```bibtex
@misc{crisp_lora_2026,
  title  = {CRISP-LoRA: Circuit-Reuse and Isolated Superposition Packing for Single-LoRA Continual Learning in Large Language Models},
  author = {Anonymous Authors},
  year   = {2026},
  url    = {https://github.com/weibaozhong/CRISP-LoRA}
}
```
