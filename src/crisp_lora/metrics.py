"""Standard continual learning evaluation metrics and JSON task-stream loader for CRISP-LoRA."""

from __future__ import annotations

import json
import pathlib
from typing import Any, Dict, List, Optional

from .engine_base import BaseSingleLoRAEngine, TaskExample, TaskSpec
from .packer import CRISPLoRAConfig, CRISPLoRAPacker


def compute_cl_metrics(
    acc_matrix: List[List[float]],
    zero_shot_accs: Optional[List[float]] = None,
    ceiling_accs: Optional[List[float]] = None,
    general_acc: Optional[float] = None,
    threshold_ratio: float = 0.85,
) -> Dict[str, Any]:
    """Compute AA, AIA, BWT, FWT, T*, and Downstream-General Harmonic Mean (HM)."""
    n = len(acc_matrix)
    if n == 0:
        return {"AA": 0.0, "AIA": 0.0, "BWT": 0.0, "FWT": 0.0, "T_star": 0, "HM": None}

    stage_avg = [sum(row[: t + 1]) / float(t + 1) for t, row in enumerate(acc_matrix)]
    aa = stage_avg[-1]
    aia = sum(stage_avg) / float(n)
    bwt = (
        sum(acc_matrix[-1][j] - acc_matrix[j][j] for j in range(n - 1)) / float(n - 1)
        if n > 1
        else 0.0
    )
    fwt = (
        sum(acc_matrix[t - 1][t] - zero_shot_accs[t] for t in range(1, n)) / float(n - 1)
        if (n > 1 and zero_shot_accs is not None and len(zero_shot_accs) >= n)
        else 0.0
    )

    t_star = 0
    if ceiling_accs is not None and len(ceiling_accs) >= n:
        for t in range(n):
            ceil_avg = sum(ceiling_accs[: t + 1]) / float(t + 1)
            if ceil_avg <= 1e-8 or stage_avg[t] >= threshold_ratio * ceil_avg:
                t_star = t + 1
            else:
                break
    else:
        for t in range(n):
            if stage_avg[t] >= threshold_ratio * max(stage_avg[0], 1e-8):
                t_star = t + 1
            else:
                break

    hm = (
        (2.0 * aa * general_acc / (aa + general_acc))
        if (general_acc is not None and (aa + general_acc) > 0.0)
        else None
    )
    return {
        "AA": round(aa, 4),
        "AIA": round(aia, 4),
        "BWT": round(bwt, 4),
        "FWT": round(fwt, 4),
        "T_star": int(t_star),
        "HM": round(hm, 4) if hm is not None else None,
        "stage_avg_acc": [round(v, 4) for v in stage_avg],
    }


def load_json_task_stream(
    data_dir: str | pathlib.Path,
    regime: str = "stream",
    *,
    max_tasks: Optional[int] = None,
) -> List[TaskSpec]:
    """Load sorted per-task JSON files (`{task_id, choices, train, val, test}`) into TaskSpecs."""
    root = pathlib.Path(data_dir)
    files = sorted(p for p in root.glob("*.json") if p.name != "manifest.json")
    if max_tasks is not None:
        files = files[:max_tasks]

    tasks: List[TaskSpec] = []
    for fp in files:
        obj = json.loads(fp.read_text(encoding="utf-8"))
        tid = str(obj.get("task_id", fp.stem))
        choices = obj.get("choices") or obj.get("label_space")

        def _convert(rows: List[Dict[str, Any]]) -> List[TaskExample]:
            out = []
            for r in rows:
                meta = dict(r.get("meta", {}))
                if choices and "choices" not in meta:
                    meta["choices"] = list(choices)
                out.append(TaskExample(prompt=str(r["prompt"]), target=str(r["target"]), task_id=tid, meta=meta))
            return out

        tasks.append(
            TaskSpec(
                task_id=tid,
                regime=regime,
                train=_convert(obj.get("train", [])),
                val=_convert(obj.get("val", [])),
                test=_convert(obj.get("test", [])),
                metric_type=str(obj.get("metric_type", "exact_match")),
            )
        )
    return tasks


def run_crisp_lora_stream(
    engine: BaseSingleLoRAEngine,
    tasks: List[TaskSpec],
    cfg: Optional[CRISPLoRAConfig] = None,
    *,
    general_eval_tasks: Optional[List[TaskSpec]] = None,
) -> Dict[str, Any]:
    """End-to-end continual training & evaluation loop for CRISP-LoRA."""
    engine.set_adapter_state(engine.zero_adapter_state())
    zs_accs = [round(engine.evaluate_task(t, split="test").accuracy, 4) for t in tasks]
    base_gen = (
        round(sum(engine.evaluate_task(t, split="test").accuracy for t in general_eval_tasks) / len(general_eval_tasks), 4)
        if general_eval_tasks
        else None
    )

    packer = CRISPLoRAPacker(engine, cfg=cfg)
    acc_matrix: List[List[float]] = []
    stages: List[Dict[str, Any]] = []
    total_train_sec = 0.0
    total_probe_sec = 0.0

    for t_idx, task in enumerate(tasks, start=1):
        outcome = packer.learn_task(task, task_index=t_idx)
        total_train_sec += outcome.train_stats.wall_seconds
        total_probe_sec += outcome.train_stats.extra_probe_seconds
        row = [round(engine.evaluate_task(eval_t, split="test").accuracy, 4) for eval_t in tasks]
        acc_matrix.append(row)
        stages.append(
            {
                "task_index": t_idx,
                "task_id": task.task_id,
                "packed_erank": round(outcome.packed_erank, 4),
                "train_seconds": round(outcome.train_stats.wall_seconds, 2),
                "probe_seconds": round(outcome.train_stats.extra_probe_seconds, 2),
                "sketch_memory_mb": outcome.sketch_memory_mb,
                "probe_summary": outcome.probe_summary,
            }
        )

    final_gen = (
        round(sum(engine.evaluate_task(t, split="test").accuracy for t in general_eval_tasks) / len(general_eval_tasks), 4)
        if general_eval_tasks
        else None
    )
    summary = compute_cl_metrics(acc_matrix, zero_shot_accs=zs_accs, general_acc=final_gen)
    return {
        "method": "CRISP-LoRA",
        "rank": engine.rank,
        "zero_shot_accs": zs_accs,
        "acc_matrix": acc_matrix,
        "summary": summary,
        "general_base_acc": base_gen,
        "general_final_acc": final_gen,
        "sketch_memory_mb": packer.sketch_memory_mb(),
        "total_train_seconds": round(total_train_sec, 2),
        "probe_overhead_ratio": round(total_probe_sec / max(total_train_sec, 1e-6), 4),
        "stages": stages,
        "packer": packer,
    }
