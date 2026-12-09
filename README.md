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

Evaluated across **3 random seeds** (`seed ∈ {42, 101, 202}`, `mean ± std`) on **DeepSeek-R1-Distill-Llama-8B** (BF16, `r=16`, 128 `q/k/v/o_proj` LoRA layers, single shared hyperparameter config across all benchmarks, zero replay, zero routing) alongside 12 unseen MMLU subjects (921 questions, base zero-shot `50.13%`) for general capability retention (`HM`):

### Main 3-Seed Comparison (`AA / AIA / HM`, %)

| Method | NLP-8 `AA` ↑ | NLP-8 `AIA` ↑ | NLP-8 `HM` ↑ | BBH-8 `AA` ↑ | BBH-8 `AIA` ↑ | BBH-8 `HM` ↑ | SuperNI-12 `AA` ↑ | SuperNI-12 `AIA` ↑ | SuperNI-12 `HM` ↑ | **Avg `AA`** ↑ | **Avg `AIA`** ↑ | **Avg `HM`** ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Single-Task Oracle (28 LoRAs, s42)* | *84.53* | *87.25* | *—* | *65.81* | *72.46* | *—* | *76.82* | *79.51* | *—* | *75.72* | *79.74* | *—* |
| *Joint Rank-r (Offline, s42)* | *80.16* | *86.06* | *51.93* | *62.22* | *67.90* | *53.91* | *79.82* | *78.54* | *62.44* | *74.07* | *77.50* | *56.09* |
| Seq-LoRA | 45.16 ± 4.72 | 55.45 ± 2.08 | 31.88 ± 2.79 | 61.58 ± 0.61 | 69.38 ± 0.74 | 53.24 ± 1.86 | 64.89 ± 5.30 | 69.02 ± 2.49 | 49.40 ± 6.02 | 57.21 ± 2.55 | 64.62 ± 1.34 | 44.84 ± 2.98 |
| O-LoRA (EMNLP'23) | 50.47 ± 1.10 | 62.84 ± 1.52 | 37.34 ± 1.46 | 50.78 ± 10.23 | 62.47 ± 7.94 | 47.17 ± 5.07 | 46.53 ± 2.84 | 55.67 ± 0.81 | 31.97 ± 0.24 | 49.26 ± 2.95 | 60.32 ± 3.35 | 38.83 ± 1.33 |
| InfLoRA (CVPR'24) | 43.49 ± 2.15 | 53.98 ± 3.03 | 45.60 ± 1.32 | 57.67 ± 1.71 | 69.66 ± 3.14 | 52.83 ± 0.58 | 50.78 ± 0.98 | 64.77 ± 0.50 | 39.69 ± 2.04 | 50.65 ± 0.21 | 62.80 ± 0.23 | 46.04 ± 0.68 |
| TreeLoRA (ICML'25) | 45.99 ± 4.23 | 57.12 ± 0.83 | 44.68 ± 1.37 | 61.12 ± 1.33 | 69.16 ± 0.62 | 56.08 ± 0.95 | 64.76 ± 3.54 | 69.54 ± 3.34 | 55.57 ± 2.21 | 57.29 ± 1.87 | 65.27 ± 1.06 | 52.11 ± 0.89 |
| CtM (ICML'26) | 49.17 ± 2.73 | 62.94 ± 1.76 | 48.87 ± 1.65 | 60.42 ± 1.15 | 69.17 ± 2.05 | 56.48 ± 0.47 | 59.63 ± 1.18 | 65.29 ± 0.38 | 54.41 ± 0.85 | 56.41 ± 0.78 | 65.80 ± 1.00 | 53.25 ± 0.46 |
| mtLoRA-Spectral (ICLR'26) | 64.53 ± 6.10 | 70.89 ± 4.12 | 52.72 ± 4.67 | **63.98 ± 0.77** | **70.25 ± 1.25** | 57.41 ± 0.32 | 76.60 ± 0.53 | **75.58 ± 2.61** | 59.68 ± 0.76 | 68.37 ± 2.31 | 72.24 ± 2.33 | 56.60 ± 1.80 |
| CAST (EMNLP'26) | 53.08 ± 1.91 | 59.38 ± 5.44 | 51.89 ± 1.10 | 55.67 ± 1.39 | 69.00 ± 1.72 | 53.74 ± 1.07 | 63.02 ± 1.24 | 65.77 ± 0.47 | 56.77 ± 0.86 | 57.26 ± 1.00 | 64.72 ± 1.71 | 54.13 ± 0.98 |
| CoDe-LoRA (EMNLP'26) | 49.79 ± 1.67 | 62.68 ± 1.86 | 49.97 ± 0.79 | 59.95 ± 1.81 | 68.60 ± 1.71 | 55.80 ± 1.11 | 62.02 ± 0.94 | 67.53 ± 1.18 | 56.68 ± 0.41 | 57.26 ± 0.78 | 66.27 ± 1.56 | 54.15 ± 0.41 |
| **CRISP-LoRA (Ours)** | **75.05 ± 4.06** | **77.81 ± 4.37** | **57.93 ± 3.22** | 63.78 ± 1.53 | 69.17 ± 2.42 | **57.46 ± 0.61** | **77.08 ± 1.75** | 75.07 ± 3.06 | **61.41 ± 1.18** | **71.97 ± 2.32** | **74.02 ± 3.29** | **58.94 ± 1.52** |

### Symmetric 3-Seed Component Ablation (`AA / AIA / HM`, %)

| Variant | NLP-8 `AA` ↑ | NLP-8 `AIA` ↑ | NLP-8 `HM` ↑ | BBH-8 `AA` ↑ | BBH-8 `AIA` ↑ | BBH-8 `HM` ↑ | SuperNI-12 `AA` ↑ | SuperNI-12 `AIA` ↑ | SuperNI-12 `HM` ↑ | **Avg `AA`** (`Δ`) | **Avg `AIA`** (`Δ`) | **Avg `HM`** (`Δ`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CRISP-LoRA (Full)** | **75.05 ± 4.06** | **77.81 ± 4.37** | **57.93 ± 3.22** | 63.78 ± 1.53 | 69.17 ± 2.42 | 57.46 ± 0.61 | **77.08 ± 1.75** | 75.07 ± 3.06 | 61.41 ± 1.18 | **71.97 ± 2.32** (—) | **74.02 ± 3.29** (—) | **58.94 ± 1.52** (—) |
| `A_qr` w/o Canonical QR-SVD | 65.21 ± 8.68 | 72.46 ± 3.76 | 54.65 ± 5.91 | 61.32 ± 1.67 | 67.06 ± 2.68 | 56.11 ± 1.23 | 72.31 ± 2.14 | 73.09 ± 2.46 | 57.10 ± 2.47 | 66.28 ± 4.05 (-5.69) | 70.87 ± 2.81 (-3.15) | 55.95 ± 2.98 (-2.99) |
| `A2` w/o $W_0$ & Subcircuit Gate | 74.01 ± 4.65 | 77.10 ± 4.92 | 57.10 ± 4.44 | **64.24 ± 0.71** | **69.30 ± 2.17** | **57.47 ± 0.45** | **77.08 ± 0.91** | 75.09 ± 3.54 | **61.52 ± 0.43** | 71.78 ± 2.05 (-0.19) | 73.83 ± 3.54 (-0.19) | 58.70 ± 1.69 (-0.24) |
| `A_vprot` w/o Sketch $Q_{\text{hist}}$ (0 MB) | 60.31 ± 5.14 | 67.86 ± 2.16 | 45.80 ± 4.69 | 62.61 ± 0.98 | 68.16 ± 2.02 | 55.41 ± 0.35 | 74.61 ± 1.02 | 74.43 ± 2.11 | 59.01 ± 0.97 | 65.85 ± 1.62 (-6.12) | 70.15 ± 1.71 (-3.87) | 53.41 ± 1.60 (-5.53) |
| `A1` w/o Right-Null $Q_{\text{full}}$ | 50.41 ± 4.03 | 64.66 ± 4.53 | 41.88 ± 3.62 | 60.53 ± 1.46 | 67.52 ± 1.66 | 55.52 ± 0.43 | 73.87 ± 2.47 | 73.97 ± 1.53 | 59.78 ± 1.24 | 61.61 ± 1.57 (-10.36) | 68.71 ± 2.56 (-5.31) | 52.39 ± 1.21 (-6.55) |
| `A7` w/o Harmonic Anti-Recency | 67.08 ± 8.44 | 75.19 ± 5.82 | 51.74 ± 8.22 | 63.52 ± 0.54 | 69.13 ± 2.16 | 56.95 ± 0.76 | 76.13 ± 0.38 | **75.14 ± 2.50** | 57.58 ± 0.56 | 68.91 ± 2.81 (-3.06) | 73.15 ± 3.48 (-0.87) | 55.42 ± 2.80 (-3.52) |

> `AA`: Final Average Accuracy across all seen tasks; `AIA`: Average Incremental Accuracy over stages $1 \dots T$; `HM`: Harmonic Mean of final `AA` and unseen general capability (12-subject MMLU). Every ablation strictly degrades all three 3-benchmark averages (`15 / 15` negative deltas).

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
