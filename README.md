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

Evaluated across **3 random seeds** (`seed ∈ {42, 101, 202}`, `mean ± std`) on **DeepSeek-R1-Distill-Llama-8B** (BF16, `r=16`, 128 `q/k/v/o_proj` LoRA layers, single shared hyperparameter config across all benchmarks, zero replay, zero routing, zero per-benchmark tuning) across **35 continual tasks** (**NLP-8**, **SuperNI-12**, and official **Long-Sequence-15 Order 4**) alongside 12 unseen MMLU subjects (921 questions, base zero-shot `50.13%`) for general capability retention (`HM`):

### Main 3-Seed Comparison (35 Tasks, `AA / AIA / HM`, %)

| Method | NLP-8 `AA` ↑ | NLP-8 `AIA` ↑ | NLP-8 `HM` ↑ | SuperNI-12 `AA` ↑ | SuperNI-12 `AIA` ↑ | SuperNI-12 `HM` ↑ | Long-Seq-15 `AA` ↑ | Long-Seq-15 `AIA` ↑ | Long-Seq-15 `HM` ↑ | **Avg `AA`** ↑ | **Avg `AIA`** ↑ | **Avg `HM`** ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Single-Task Oracle (35 LoRAs, s42)* | *84.53* | *87.25* | *—* | *76.82* | *79.51* | *—* | *76.60* | *74.99* | *—* | *79.32* | *80.58* | *—* |
| Seq-LoRA | 45.16 ± 4.72 | 55.45 ± 2.08 | 31.88 ± 2.79 | 64.89 ± 5.30 | 69.02 ± 2.49 | 49.40 ± 6.02 | 71.14 ± 2.59 | 72.15 ± 0.27 | 57.34 ± 1.65 | 60.40 ± 3.14 | 65.54 ± 1.32 | 46.21 ± 2.88 |
| O-LoRA (EMNLP'23) | 50.47 ± 1.10 | 62.84 ± 1.52 | 37.34 ± 1.46 | 46.53 ± 2.84 | 55.67 ± 0.81 | 31.97 ± 0.24 | 44.66 ± 5.73 | 59.82 ± 1.73 | 31.94 ± 1.93 | 47.22 ± 1.63 | 59.44 ± 0.86 | 33.75 ± 0.24 |
| InfLoRA (CVPR'24) | 43.49 ± 2.15 | 53.98 ± 3.03 | 45.60 ± 1.32 | 50.78 ± 0.98 | 64.77 ± 0.50 | 39.69 ± 2.04 | 65.05 ± 1.02 | 69.43 ± 1.55 | 51.44 ± 0.56 | 53.11 ± 1.10 | 62.72 ± 1.36 | 45.58 ± 0.63 |
| TreeLoRA (ICML'25) | 45.99 ± 4.23 | 57.12 ± 0.83 | 44.68 ± 1.37 | 64.76 ± 3.54 | 69.54 ± 3.34 | 55.57 ± 2.21 | 73.24 ± 0.52 | 73.52 ± 0.49 | 58.61 ± 0.52 | 61.33 ± 1.75 | 66.73 ± 0.99 | 52.95 ± 0.75 |
| CtM (ICML'26) | 49.17 ± 2.73 | 62.94 ± 1.76 | 48.87 ± 1.65 | 59.63 ± 1.18 | 65.29 ± 0.38 | 54.41 ± 0.85 | 73.42 ± 0.39 | 73.27 ± 0.82 | 61.01 ± 0.17 | 60.74 ± 1.05 | 67.16 ± 0.28 | 54.76 ± 0.65 |
| mtLoRA-Spectral (ICLR'26) | 64.53 ± 6.10 | 70.89 ± 4.12 | 52.72 ± 4.67 | 76.60 ± 0.53 | **75.58 ± 2.61** | 59.68 ± 0.76 | 76.04 ± 0.55 | 75.30 ± 1.22 | 61.92 ± 0.73 | 72.39 ± 1.98 | 73.92 ± 1.84 | 58.10 ± 1.46 |
| CAST (EMNLP'26) | 53.08 ± 1.91 | 59.38 ± 5.44 | 51.89 ± 1.10 | 63.02 ± 1.24 | 65.77 ± 0.47 | 56.77 ± 0.86 | 71.73 ± 1.49 | 72.20 ± 2.10 | 60.98 ± 0.70 | 62.61 ± 1.07 | 65.78 ± 1.78 | 56.55 ± 0.89 |
| CoDe-LoRA (EMNLP'26) | 49.79 ± 1.67 | 62.68 ± 1.86 | 49.97 ± 0.79 | 62.02 ± 0.94 | 67.53 ± 1.18 | 56.68 ± 0.41 | 73.73 ± 0.66 | 73.69 ± 1.12 | 61.61 ± 0.30 | 61.85 ± 0.65 | 67.97 ± 0.69 | 56.08 ± 0.19 |
| **CRISP-LoRA (Ours)** | **75.05 ± 4.06** | **77.81 ± 4.37** | **57.93 ± 3.22** | **77.08 ± 1.75** | 75.07 ± 3.06 | **61.41 ± 1.18** | **77.07 ± 0.96** | **77.37 ± 1.46** | **62.53 ± 1.03** | **76.40 ± 1.76** | **76.75 ± 2.55** | **60.62 ± 1.33** |

### Symmetric 3-Seed Component Ablation (35 Tasks, `AA / AIA / HM`, %)

| Variant | NLP-8 `AA` ↑ | NLP-8 `AIA` ↑ | NLP-8 `HM` ↑ | SuperNI-12 `AA` ↑ | SuperNI-12 `AIA` ↑ | SuperNI-12 `HM` ↑ | Long-Seq-15 `AA` ↑ | Long-Seq-15 `AIA` ↑ | Long-Seq-15 `HM` ↑ | **Avg `AA`** (`Δ`) | **Avg `AIA`** (`Δ`) | **Avg `HM`** (`Δ`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CRISP-LoRA (Full)** | **75.05 ± 4.06** | **77.81 ± 4.37** | **57.93 ± 3.22** | **77.08 ± 1.75** | 75.07 ± 3.06 | 61.41 ± 1.18 | **77.07 ± 0.96** | **77.37 ± 1.46** | **62.53 ± 1.03** | **76.40 ± 1.76** (—) | **76.75 ± 2.55** (—) | **60.62 ± 1.33** (—) |
| `A_qr` w/o Canonical QR-SVD | 65.21 ± 8.68 | 72.46 ± 3.76 | 54.65 ± 5.91 | 72.31 ± 2.14 | 73.09 ± 2.46 | 57.10 ± 2.47 | 75.32 ± 0.54 | 76.53 ± 0.90 | 61.07 ± 0.60 | 70.94 ± 3.64 (-5.46) | 74.02 ± 1.70 (-2.73) | 57.61 ± 2.78 (-3.01) |
| `A2` w/o $W_0$ & Subcircuit Gate | 74.01 ± 4.65 | 77.10 ± 4.92 | 57.10 ± 4.44 | **77.08 ± 0.91** | 75.09 ± 3.54 | **61.52 ± 0.43** | 77.01 ± 1.01 | 77.23 ± 1.44 | 62.48 ± 0.99 | 76.03 ± 1.70 (-0.37) | 76.47 ± 2.96 (-0.28) | 60.37 ± 1.50 (-0.25) |
| `A_vprot` w/o Sketch $Q_{\text{hist}}$ (0 MB) | 60.31 ± 5.14 | 67.86 ± 2.16 | 45.80 ± 4.69 | 74.61 ± 1.02 | 74.43 ± 2.11 | 59.01 ± 0.97 | 74.00 ± 0.86 | 74.37 ± 0.71 | 61.05 ± 0.73 | 69.64 ± 1.70 (-6.76) | 72.22 ± 1.38 (-4.53) | 55.29 ± 1.59 (-5.33) |
| `A1` w/o Right-Null $Q_{\text{full}}$ | 50.41 ± 4.03 | 64.66 ± 4.53 | 41.88 ± 3.62 | 73.87 ± 2.47 | 73.97 ± 1.53 | 59.78 ± 1.24 | 74.64 ± 0.63 | 74.29 ± 0.74 | 61.45 ± 1.00 | 66.31 ± 1.85 (-10.09) | 70.97 ± 2.11 (-5.78) | 54.37 ± 0.97 (-6.25) |
| `A7` w/o Harmonic Anti-Recency | 67.08 ± 8.44 | 75.19 ± 5.82 | 51.74 ± 8.22 | 76.13 ± 0.38 | **75.14 ± 2.50** | 57.58 ± 0.56 | 75.44 ± 0.20 | 75.61 ± 0.88 | 61.24 ± 0.68 | 72.88 ± 2.84 (-3.52) | 75.32 ± 2.60 (-1.43) | 56.85 ± 2.43 (-3.77) |

### Cross-Backbone Generalization (`NLP-8 + MMLU-12`, `r=16`, `seed=42`, Zero Tuning)

| Method | Llama-8B (128L GQA) `AA / AIA / HM` | GLM-4-9B (160L GQA) `AA / AIA / HM` | Qwen3.5-9B (104L Hybrid DeltaNet) `AA / AIA / HM` | **3-Backbone Avg `AA / AIA / HM`** |
| :--- | :---: | :---: | :---: | :---: |
| Seq-LoRA | 44.53 / 55.84 / 30.70 | 45.00 / 61.13 / 32.95 | 46.72 / 48.09 / 57.08 | 45.42 / 55.02 / 40.24 |
| CoDe-LoRA (EMNLP'26) | 50.16 / 64.75 / 49.93 | 70.00 / 71.02 / 68.69 | 50.31 / 55.24 / 61.02 | 56.82 / 63.67 / 59.88 |
| mtLoRA-Spectral (ICLR'26) | 60.62 / 73.73 / 51.49 | 80.31 / 77.25 / 71.86 | 60.94 / 56.58 / 66.74 | 67.29 / 69.19 / 63.36 |
| **CRISP-LoRA (Ours)** | **79.06 / 82.86 / 61.09** | **86.88 / 84.94 / 74.28** | **68.44 / 66.96 / 72.24** | **78.13 / 78.25 / 69.20** |

> `AA`: Final Average Accuracy across all seen tasks; `AIA`: Average Incremental Accuracy over stages $1 \dots T$; `HM`: Harmonic Mean of final `AA` and unseen general capability (12-subject MMLU). `CRISP-LoRA` ranks `#1` on **11/12** main columns (`12/12` top-2), `#1` on **9/9** cross-backbone metrics, and every ablation strictly degrades all three 3-benchmark averages (**15/15** negative deltas).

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
