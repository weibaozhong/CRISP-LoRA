"""Production HuggingFace + PEFT continual learning CLI for CRISP-LoRA.

Example:
    python examples/run_hf_stream.py \
        --model-name-or-path meta-llama/Llama-3.1-8B-Instruct \
        --data-dir data/my_task_stream \
        --general-eval-dir data/mmlu_eval \
        --rank 16 \
        --output-dir outputs/crisp_lora_run \
        --save-peft-dir outputs/crisp_lora_run/peft_adapter
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib

from crisp_lora import (
    CRISPLoRAConfig,
    HfSingleLoRAEngine,
    load_json_task_stream,
    run_crisp_lora_stream,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run CRISP-LoRA continual learning on a HuggingFace CausalLM.")
    p.add_argument(
        "--model-name-or-path",
        type=str,
        default=os.environ.get("MODEL_PATH", ""),
        help="HuggingFace model ID or local model directory (or set MODEL_PATH env var).",
    )
    p.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="Directory containing sorted per-task JSON files ({task_id, choices, train, val, test}).",
    )
    p.add_argument(
        "--general-eval-dir",
        type=str,
        default=None,
        help="Optional directory of unseen general-capability JSON benchmarks (e.g., MMLU) for HM / Gen-Delta.",
    )
    p.add_argument("--max-tasks", type=int, default=None, help="Optional cap on number of tasks to load.")
    p.add_argument("--rank", type=int, default=16, help="Fixed LoRA rank r (default: 16).")
    p.add_argument("--alpha", type=float, default=32.0, help="LoRA scaling alpha (default: 32.0).")
    p.add_argument(
        "--target-modules",
        type=str,
        default="q_proj,k_proj,v_proj,o_proj",
        help="Comma-separated linear layer suffixes to adapt.",
    )
    p.add_argument("--max-seq-len", type=int, default=384, help="Maximum tokenized sequence length.")
    p.add_argument("--lr", type=float, default=2e-4, help="Base AdamW learning rate.")
    p.add_argument("--epochs", type=int, default=2, help="Training epochs per task.")
    p.add_argument("--batch-size", type=int, default=8, help="Per-step batch size.")
    p.add_argument("--max-steps-per-task", type=int, default=60, help="Hard step cap per task.")
    p.add_argument("--drift-lambda", type=float, default=1.5, help="Relative Frobenius drift regularization weight.")
    p.add_argument("--probe-examples", type=int, default=12, help="Number of examples for W_0 causal circuit probe.")
    p.add_argument("--basis-dims-per-task", type=int, default=32, help="Input subspace basis vectors extracted per task.")
    p.add_argument("--sketch-max-cols", type=int, default=256, help="O(1) constant-memory sketch column cap K.")
    p.add_argument("--seed", type=int, default=42, help="Random seed.")
    p.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16"])
    p.add_argument("--gradient-checkpointing", action="store_true", help="Enable gradient checkpointing.")
    p.add_argument("--output-dir", type=str, default="outputs/crisp_lora", help="Directory for JSON logs.")
    p.add_argument(
        "--save-peft-dir",
        type=str,
        default=None,
        help="Optional directory to export the final standard rank-r PEFT adapter.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.model_name_or_path:
        raise ValueError("Specify --model-name-or-path or set the MODEL_PATH environment variable.")

    tasks = load_json_task_stream(args.data_dir, max_tasks=args.max_tasks)
    if not tasks:
        raise ValueError(f"No task JSON files found in {args.data_dir}")

    general_tasks = load_json_task_stream(args.general_eval_dir) if args.general_eval_dir else None
    targets = tuple(t.strip() for t in args.target_modules.split(",") if t.strip())

    engine = HfSingleLoRAEngine(
        model_name_or_path=args.model_name_or_path,
        rank=args.rank,
        alpha=args.alpha,
        target_modules=targets,
        max_seq_len=args.max_seq_len,
        gradient_checkpointing=args.gradient_checkpointing,
        dtype=args.dtype,
    )
    cfg = CRISPLoRAConfig(
        lr=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_steps_per_task=args.max_steps_per_task,
        drift_lambda=args.drift_lambda,
        probe_examples=args.probe_examples,
        basis_dims_per_task=args.basis_dims_per_task,
        sketch_max_cols=args.sketch_max_cols,
        seed=args.seed,
    )

    result = run_crisp_lora_stream(engine, tasks, cfg=cfg, general_eval_tasks=general_tasks)
    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    serializable = {k: v for k, v in result.items() if k != "packer"}
    out_json = out_dir / "crisp_lora_results.json"
    out_json.write_text(json.dumps(serializable, indent=2), encoding="utf-8")

    if args.save_peft_dir:
        peft_dir = pathlib.Path(args.save_peft_dir)
        peft_dir.mkdir(parents=True, exist_ok=True)
        engine.save_peft_adapter(str(peft_dir))
        print(f"Exported single fixed-rank-{args.rank} PEFT adapter to {peft_dir}")

    summary = result["summary"]
    print(f"Saved metrics to {out_json}")
    print(
        f"CRISP-LoRA | AA={summary['AA'] * 100:.2f}% | AIA={summary['AIA'] * 100:.2f}% | "
        f"BWT={summary['BWT'] * 100:+.2f}% | T*={summary['T_star']}/{len(tasks)} | "
        f"Sketch={result['sketch_memory_mb']:.2f} MB"
    )
    if summary["HM"] is not None:
        gen_delta = (result["general_final_acc"] - result["general_base_acc"]) * 100.0
        print(
            f"General Capability | Base={result['general_base_acc'] * 100:.2f}% -> "
            f"Final={result['general_final_acc'] * 100:.2f}% ({gen_delta:+.2f} pp) | "
            f"HM={summary['HM'] * 100:.2f}%"
        )


if __name__ == "__main__":
    main()
