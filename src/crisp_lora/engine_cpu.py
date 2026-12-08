"""Fast CPU PyTorch backend for verifying and testing CRISP-LoRA without a GPU."""

from __future__ import annotations

import hashlib
import math
import random
import time
import warnings
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .circuit_probe import LayerCircuitProfile, OnlineCircuitAccumulator
from .engine_base import (
    AdapterState,
    BaseSingleLoRAEngine,
    EvalStats,
    RegularizerFn,
    TaskExample,
    TaskSpec,
    TrainStats,
    select_probe_examples,
)
from .spectral_math import CanonicalSVD, canonical_svd_from_factors


class LoRALinearCPU(nn.Module):
    """Frozen linear base W0 + trainable rank-r LoRA (scaling * B @ A)."""

    def __init__(self, in_features: int, out_features: int, rank: int, alpha: float) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.scaling = float(alpha) / float(rank)

        self.base_weight = nn.Parameter(torch.empty(out_features, in_features), requires_grad=False)
        nn.init.orthogonal_(self.base_weight)
        self.lora_A = nn.Parameter(torch.zeros(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(x, self.base_weight)
        lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out


class CpuResidualNet(nn.Module):
    """Lightweight residual MLP with 4 LoRA-adapted linear projections."""

    def __init__(self, dim: int, num_classes: int, rank: int, alpha: float) -> None:
        super().__init__()
        self.fc1 = LoRALinearCPU(dim, dim, rank, alpha)
        self.fc2 = LoRALinearCPU(dim, dim, rank, alpha)
        self.fc3 = LoRALinearCPU(dim, dim, rank, alpha)
        self.head = LoRALinearCPU(dim, num_classes, rank, alpha)

    def lora_modules(self) -> Dict[str, LoRALinearCPU]:
        return {"fc1": self.fc1, "fc2": self.fc2, "fc3": self.fc3, "head": self.head}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + 0.5 * F.gelu(self.fc1(x))
        h = h + 0.5 * F.gelu(self.fc2(h))
        h = h + 0.5 * F.gelu(self.fc3(h))
        return self.head(h)


class CpuSingleLoRAEngine(BaseSingleLoRAEngine):
    """Zero-GPU CPU engine running the exact CRISP-LoRA math pipeline in seconds."""

    def __init__(
        self,
        *,
        dim: int = 64,
        num_classes: int = 8,
        rank: int = 8,
        alpha: float = 16.0,
        seed: int = 0,
    ) -> None:
        self.dim = dim
        self.num_classes = num_classes
        self.rank = rank
        self.alpha = alpha
        self.scaling = float(alpha) / float(rank)
        self.device = torch.device("cpu")

        g = torch.Generator().manual_seed(seed)
        torch.manual_seed(seed)
        self.model = CpuResidualNet(dim=dim, num_classes=num_classes, rank=rank, alpha=alpha)
        q, _ = torch.linalg.qr(torch.randn(dim, dim, generator=g))
        self._basis = q

    def _encode_example(self, ex: TaskExample) -> Tuple[torch.Tensor, int]:
        if "vec" in ex.meta and "label" in ex.meta:
            return torch.tensor(ex.meta["vec"], dtype=torch.float32), int(ex.meta["label"])
        vec = torch.zeros(self.dim, dtype=torch.float32)
        for tok in ex.prompt.lower().split():
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
            idx = h % self.dim
            sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
            vec += sign * self._basis[:, idx]
        norm = vec.norm().clamp(min=1e-6)
        label = int(ex.meta.get("label", int(hashlib.md5(ex.target.encode("utf-8")).hexdigest()[:4], 16) % self.num_classes))
        return vec / norm, label % self.num_classes

    def _batch_tensors(self, examples: List[TaskExample]) -> Tuple[torch.Tensor, torch.Tensor]:
        xs, ys = zip(*(self._encode_example(ex) for ex in examples))
        return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.long)

    def zero_adapter_state(self) -> AdapterState:
        return {
            name: (torch.zeros_like(mod.lora_B.detach().cpu()), torch.zeros_like(mod.lora_A.detach().cpu()))
            for name, mod in self.model.lora_modules().items()
        }

    def fresh_init_adapter_state(self, seed: int) -> AdapterState:
        g = torch.Generator().manual_seed(seed)
        st: AdapterState = {}
        for name, mod in self.model.lora_modules().items():
            a = torch.empty_like(mod.lora_A.detach().cpu())
            bound = 1.0 / math.sqrt(mod.in_features)
            a.uniform_(-bound, bound, generator=g)
            b = torch.zeros_like(mod.lora_B.detach().cpu())
            st[name] = (b, a)
        return st

    def get_adapter_state(self) -> AdapterState:
        return {
            name: (mod.lora_B.detach().cpu().clone(), mod.lora_A.detach().cpu().clone())
            for name, mod in self.model.lora_modules().items()
        }

    @torch.no_grad()
    def set_adapter_state(self, state: AdapterState) -> None:
        for name, mod in self.model.lora_modules().items():
            b, a = state[name]
            mod.lora_B.copy_(b.to(device=mod.lora_B.device, dtype=mod.lora_B.dtype))
            mod.lora_A.copy_(a.to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))

    def get_canonical_svds(self, state: Optional[AdapterState] = None) -> Dict[str, CanonicalSVD]:
        st = state if state is not None else self.get_adapter_state()
        return {name: canonical_svd_from_factors(b, a, scaling=self.scaling) for name, (b, a) in st.items()}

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
        t0 = time.perf_counter()
        acc = OnlineCircuitAccumulator(svds, hist_input_sketches=hist_input_sketches)
        subset = select_probe_examples(task.train, max_examples)
        xs, ys = self._batch_tensors(subset)

        cached_in: Dict[str, torch.Tensor] = {}
        hooks = []
        mean_loss = 0.0
        try:
            for name, mod in self.model.lora_modules().items():
                def make_fwd(lname: str):
                    def fwd_hook(_m, inp, _out):
                        cached_in[lname] = inp[0].detach()
                    return fwd_hook

                def make_bwd(lname: str):
                    def bwd_hook(_m, _grad_in, grad_out):
                        if lname in cached_in and grad_out[0] is not None:
                            acc.observe(lname, cached_in[lname], grad_out[0].detach())
                    return bwd_hook

                hooks.append(mod.register_forward_hook(make_fwd(name)))
                hooks.append(mod.register_full_backward_hook(make_bwd(name)))

            self.model.zero_grad(set_to_none=True)
            logits = self.model(xs)
            loss = F.cross_entropy(logits, ys)
            mean_loss = float(loss.detach().item())
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Full backward hook is firing.*")
                loss.backward()
            self.model.zero_grad(set_to_none=True)
        finally:
            for h in hooks:
                h.remove()

        profiles = acc.finalize(
            overlap_threshold=overlap_threshold,
            synergy_cos_threshold=synergy_cos_threshold,
        )
        return profiles, mean_loss, time.perf_counter() - t0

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
        t0 = time.perf_counter()
        rng = random.Random(seed)
        params_a = [p for n, p in self.model.named_parameters() if p.requires_grad and "lora_B" not in n]
        params_b = [p for n, p in self.model.named_parameters() if p.requires_grad and "lora_B" in n]
        opt = torch.optim.AdamW(
            [
                {"params": params_a, "lr": lr, "weight_decay": 0.0},
                {"params": params_b, "lr": lr * float(lr_b_scale), "weight_decay": 0.0},
            ]
        )
        mods = self.model.lora_modules()

        steps = 0
        tokens_seen = 0
        last_loss = 0.0
        indices = list(range(len(examples)))
        for _ in range(epochs):
            rng.shuffle(indices)
            for start in range(0, len(indices), batch_size):
                if max_steps is not None and steps >= max_steps:
                    break
                batch_ex = [examples[i] for i in indices[start : start + batch_size]]
                xs, ys = self._batch_tensors(batch_ex)
                opt.zero_grad(set_to_none=True)
                logits = self.model(xs)
                loss = F.cross_entropy(logits, ys)
                if regularizer is not None:
                    live = {k: (m.lora_B, m.lora_A, m.scaling) for k, m in mods.items()}
                    loss = loss + regularizer(live)
                loss.backward()
                opt.step()
                if post_step_hook is not None:
                    post_step_hook({k: (m.lora_B, m.lora_A) for k, m in mods.items()})
                last_loss = float(loss.detach().item())
                steps += 1
                tokens_seen += len(batch_ex) * self.dim
            if max_steps is not None and steps >= max_steps:
                break

        return TrainStats(
            steps=steps,
            tokens_seen=tokens_seen,
            wall_seconds=time.perf_counter() - t0,
            final_loss=last_loss,
        )

    @torch.no_grad()
    def evaluate_task(self, task: TaskSpec, split: str = "test") -> EvalStats:
        examples = getattr(task, split)
        xs, ys = self._batch_tensors(examples)
        logits = self.model(xs)
        loss = float(F.cross_entropy(logits, ys).item())
        preds = logits.argmax(dim=-1)
        acc = float((preds == ys).float().mean().item())
        return EvalStats(task_id=task.task_id, accuracy=acc, loss=loss, n_examples=len(examples))

    @torch.no_grad()
    def extract_input_basis(
        self,
        task: TaskSpec,
        *,
        max_examples: int = 12,
        energy_threshold: float = 0.90,
        max_dims_per_task: int = 8,
    ) -> Dict[str, torch.Tensor]:
        subset = select_probe_examples(task.train, max_examples)
        xs, _ = self._batch_tensors(subset)
        captured: Dict[str, torch.Tensor] = {}
        hooks = []
        try:
            for name, mod in self.model.lora_modules().items():
                def make_fwd(lname: str):
                    def fwd_hook(_m, inp, _out):
                        captured[lname] = inp[0].detach().float().cpu()
                    return fwd_hook
                hooks.append(mod.register_forward_hook(make_fwd(name)))
            _ = self.model(xs)
        finally:
            for h in hooks:
                h.remove()

        bases: Dict[str, torch.Tensor] = {}
        for name, xmat in captured.items():
            _, s, vh = torch.linalg.svd(xmat, full_matrices=False)
            if s.numel() == 0 or float(s[0].item()) <= 1e-10:
                bases[name] = torch.empty((xmat.shape[1], 0), dtype=torch.float32)
                continue
            energy = s.square()
            cum = torch.cumsum(energy, dim=0) / energy.sum().clamp(min=1e-12)
            k_e = int((cum < energy_threshold).sum().item()) + 1
            k = max(1, min(int(max_dims_per_task), k_e, vh.shape[0]))
            s_k = s[:k]
            s_unit = s_k / s_k.norm().clamp(min=1e-12)
            bases[name] = (vh[:k, :].transpose(0, 1) * s_unit.unsqueeze(0)).contiguous()
        return bases

    @torch.no_grad()
    def compute_probe_task_loss(self, task: TaskSpec, *, max_examples: int = 12) -> float:
        subset = select_probe_examples(task.train, max_examples)
        xs, ys = self._batch_tensors(subset)
        return float(F.cross_entropy(self.model(xs), ys).item())
