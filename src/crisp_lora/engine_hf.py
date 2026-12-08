"""Production BF16 HuggingFace + PEFT CausalLM engine for CRISP-LoRA.

Engineering invariants:
- Single frozen base LLM loaded ONCE in BF16 (zero copy.deepcopy VRAM duplication).
- Response-only Cross-Entropy loss masking (labels = -100 on prompt tokens).
- Format-decoupled conditional choice-restricted CE (both single-token and multi-token choices)
  inside causal circuit probes, with fallback to response CE on open-ended tasks.
- Streaming hooks inside probe_circuits / extract_input_basis always removed in try/finally,
  and padding tokens are masked out before input-subspace SVD extraction.
- Direct PEFT adapter export via save_peft_adapter() with 0% inference routing overhead.
"""

from __future__ import annotations

import math
import random
import time
import warnings
from typing import Callable, Dict, List, Optional, Sequence, Tuple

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


class HfSingleLoRAEngine(BaseSingleLoRAEngine):
    """BF16 HuggingFace + PEFT CausalLM backend for CRISP-LoRA."""

    def __init__(
        self,
        model_name_or_path: str,
        *,
        rank: int = 16,
        alpha: float = 32.0,
        target_modules: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj"),
        max_seq_len: int = 384,
        gradient_checkpointing: bool = False,
        dtype: str = "bfloat16",
        device: str = "cuda",
    ) -> None:
        from peft import LoraConfig, TaskType, get_peft_model
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name_or_path = model_name_or_path
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.max_seq_len = int(max_seq_len)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.torch_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float16

        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"

        tf_ver = tuple(int(p) for p in transformers.__version__.split(".")[:2] if p.isdigit())
        dtype_kwarg = {"dtype": self.torch_dtype} if tf_ver >= (4, 56) else {"torch_dtype": self.torch_dtype}
        base_model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            attn_implementation="sdpa",
            **dtype_kwarg,
        ).to(self.device)
        base_model.config.use_cache = False
        if gradient_checkpointing and hasattr(base_model, "gradient_checkpointing_enable"):
            base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        present_leaves = {name.split(".")[-1] for name, m in base_model.named_modules() if isinstance(m, nn.Linear)}
        active_targets = [t for t in target_modules if t in present_leaves]
        if not active_targets:
            active_targets = [t for t in ("q_proj", "v_proj", "k_proj", "o_proj", "query_key_value") if t in present_leaves]
        if not active_targets:
            raise ValueError(f"None of target_modules={target_modules} found in model linear leaves.")

        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.rank,
            lora_alpha=self.alpha,
            lora_dropout=0.0,
            bias="none",
            target_modules=active_targets,
        )
        self.model = get_peft_model(base_model, lora_cfg)
        self._adapter_name = "default"
        self._lora_layers: Dict[str, nn.Module] = {}
        for name, module in self.model.named_modules():
            if hasattr(module, "lora_A") and hasattr(module, "lora_B") and self._adapter_name in module.lora_A:
                self._lora_layers[name] = module

        if not self._lora_layers:
            raise RuntimeError("No PEFT LoRA layers discovered after get_peft_model().")

    def save_peft_adapter(self, save_directory: str) -> None:
        """Export the single packed rank-r PEFT adapter (0% inference routing overhead)."""
        self.model.save_pretrained(save_directory)

    def _get_scaling(self, mod: nn.Module) -> float:
        sc = getattr(mod, "scaling", self.scaling)
        if isinstance(sc, dict):
            return float(sc[self._adapter_name])
        return float(sc)

    def _encode_supervised_batch(self, examples: List[TaskExample]) -> Dict[str, torch.Tensor]:
        input_ids_list = []
        labels_list = []
        eos = self.tokenizer.eos_token or ""
        for ex in examples:
            prompt_ids = self.tokenizer.encode(ex.prompt, add_special_tokens=True)
            target_ids = self.tokenizer.encode(" " + ex.target.strip() + eos, add_special_tokens=False)
            if not target_ids:
                target_ids = [self.tokenizer.eos_token_id]
            max_prompt = max(16, self.max_seq_len - len(target_ids))
            if len(prompt_ids) > max_prompt:
                prompt_ids = prompt_ids[-max_prompt:]
            seq = (prompt_ids + target_ids)[: self.max_seq_len]
            prompt_len = min(len(prompt_ids), len(seq))
            lbl = [-100] * prompt_len + seq[prompt_len:]
            input_ids_list.append(seq)
            labels_list.append(lbl)

        max_len = max(len(s) for s in input_ids_list)
        pad_id = self.tokenizer.pad_token_id
        batch_ids = torch.full((len(examples), max_len), pad_id, dtype=torch.long)
        batch_mask = torch.zeros((len(examples), max_len), dtype=torch.long)
        batch_labels = torch.full((len(examples), max_len), -100, dtype=torch.long)
        for i, (s, l) in enumerate(zip(input_ids_list, labels_list)):
            batch_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            batch_mask[i, : len(s)] = 1
            batch_labels[i, : len(l)] = torch.tensor(l, dtype=torch.long)
        return {
            "input_ids": batch_ids.to(self.device),
            "attention_mask": batch_mask.to(self.device),
            "labels": batch_labels.to(self.device),
        }

    def zero_adapter_state(self) -> AdapterState:
        return {
            name: (
                torch.zeros_like(mod.lora_B[self._adapter_name].weight.detach().cpu()),
                torch.zeros_like(mod.lora_A[self._adapter_name].weight.detach().cpu()),
            )
            for name, mod in self._lora_layers.items()
        }

    def fresh_init_adapter_state(self, seed: int) -> AdapterState:
        g = torch.Generator().manual_seed(seed)
        st: AdapterState = {}
        for name, mod in self._lora_layers.items():
            a_w = mod.lora_A[self._adapter_name].weight.detach().cpu()
            b_w = mod.lora_B[self._adapter_name].weight.detach().cpu()
            a = torch.empty(a_w.shape, dtype=torch.float32)
            bound = 1.0 / math.sqrt(a.shape[1])
            a.uniform_(-bound, bound, generator=g)
            b = torch.zeros(b_w.shape, dtype=b_w.dtype)
            st[name] = (b, a.to(a_w.dtype))
        return st

    def get_adapter_state(self) -> AdapterState:
        return {
            name: (
                mod.lora_B[self._adapter_name].weight.detach().cpu().clone(),
                mod.lora_A[self._adapter_name].weight.detach().cpu().clone(),
            )
            for name, mod in self._lora_layers.items()
        }

    @torch.no_grad()
    def set_adapter_state(self, state: AdapterState) -> None:
        for name, mod in self._lora_layers.items():
            b, a = state[name]
            wb = mod.lora_B[self._adapter_name].weight
            wa = mod.lora_A[self._adapter_name].weight
            wb.copy_(b.to(device=wb.device, dtype=wb.dtype))
            wa.copy_(a.to(device=wa.device, dtype=wa.dtype))

    def get_canonical_svds(self, state: Optional[AdapterState] = None) -> Dict[str, CanonicalSVD]:
        st = state if state is not None else self.get_adapter_state()
        return {
            name: canonical_svd_from_factors(b, a, scaling=self._get_scaling(self._lora_layers[name]))
            for name, (b, a) in st.items()
        }

    def _classify_probe_mode(
        self,
        examples: List[TaskExample],
        *,
        max_multi_token_choices: int = 16,
    ) -> Tuple[str, Optional[List[List[List[int]]]], Optional[List[int]]]:
        """Classify probe examples into single-token choice, multi-token choice, or response CE."""
        if not examples:
            return "response_ce", None, None

        choice_toks_list: List[List[List[int]]] = []
        gold_indices: List[int] = []
        all_single_tok = True

        for ex in examples:
            choices = ex.meta.get("choices")
            if not choices or len(choices) < 2:
                return "response_ce", None, None
            ex_toks: List[List[int]] = []
            gold_idx = -1
            target_norm = ex.target.strip().lower()
            for idx, c in enumerate(choices):
                toks = self.tokenizer.encode(" " + str(c).strip(), add_special_tokens=False)
                if not toks:
                    return "response_ce", None, None
                if len(toks) != 1:
                    all_single_tok = False
                ex_toks.append(toks)
                if str(c).strip().lower() == target_norm:
                    gold_idx = idx
            if gold_idx < 0:
                return "response_ce", None, None
            choice_toks_list.append(ex_toks)
            gold_indices.append(gold_idx)

        if all_single_tok:
            return "single_token_choice", choice_toks_list, gold_indices

        if all(len(ct) <= max_multi_token_choices for ct in choice_toks_list):
            return "multi_token_choice", choice_toks_list, gold_indices

        return "response_ce", None, None

    def _forward_single_token_choice_loss(
        self,
        batch_ex: List[TaskExample],
        choice_toks_batch: List[List[List[int]]],
        gold_indices: List[int],
    ) -> torch.Tensor:
        pad_id = self.tokenizer.pad_token_id
        prompt_seqs = []
        prompt_lens = []
        for ex in batch_ex:
            pids = self.tokenizer.encode(ex.prompt, add_special_tokens=True)
            max_p = max(16, self.max_seq_len - 2)
            if len(pids) > max_p:
                pids = pids[-max_p:]
            prompt_seqs.append(pids)
            prompt_lens.append(len(pids))
        max_len = max(prompt_lens)
        inp = torch.full((len(batch_ex), max_len), pad_id, dtype=torch.long, device=self.device)
        mask = torch.zeros((len(batch_ex), max_len), dtype=torch.long, device=self.device)
        for i, seq in enumerate(prompt_seqs):
            inp[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=self.device)
            mask[i, : len(seq)] = 1
        logits = self.model(input_ids=inp, attention_mask=mask).logits
        losses = []
        for i, (ctoks, g_idx, plen) in enumerate(zip(choice_toks_batch, gold_indices, prompt_lens)):
            cids = [t[0] for t in ctoks]
            c_logits = logits[i, plen - 1, cids].float().unsqueeze(0)
            tgt = torch.tensor([g_idx], dtype=torch.long, device=self.device)
            losses.append(F.cross_entropy(c_logits, tgt))
        return torch.stack(losses).mean()

    def _forward_multi_token_choice_loss_single(
        self,
        ex: TaskExample,
        choice_toks: List[List[int]],
        gold_idx: int,
    ) -> torch.Tensor:
        """Format-decoupled conditional choice CE over length-normalized candidate log-likelihoods."""
        pad_id = self.tokenizer.pad_token_id
        prompt_ids = self.tokenizer.encode(ex.prompt, add_special_tokens=True)
        max_c_len = max(len(t) for t in choice_toks)
        max_p = max(16, self.max_seq_len - max_c_len)
        if len(prompt_ids) > max_p:
            prompt_ids = prompt_ids[-max_p:]

        seqs = [prompt_ids + c_toks for c_toks in choice_toks]
        max_len = max(len(s) for s in seqs)
        n_choices = len(seqs)
        inp = torch.full((n_choices, max_len), pad_id, dtype=torch.long, device=self.device)
        mask = torch.zeros((n_choices, max_len), dtype=torch.long, device=self.device)
        for m, seq in enumerate(seqs):
            inp[m, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=self.device)
            mask[m, : len(seq)] = 1

        logits = self.model(input_ids=inp, attention_mask=mask).logits
        start_pos = len(prompt_ids) - 1
        choice_scores = []
        for m, c_toks in enumerate(choice_toks):
            cand_logits = logits[m, start_pos : start_pos + len(c_toks)].float()
            log_probs = F.log_softmax(cand_logits, dim=-1)
            target_t = torch.tensor(c_toks, dtype=torch.long, device=self.device)
            token_lps = log_probs.gather(-1, target_t.unsqueeze(-1)).squeeze(-1)
            choice_scores.append(token_lps.mean())

        scores = torch.stack(choice_scores, dim=0).unsqueeze(0)
        tgt = torch.tensor([gold_idx], dtype=torch.long, device=self.device)
        return F.cross_entropy(scores, tgt)

    def _forward_probe_loss(self, batch_ex: List[TaskExample]) -> torch.Tensor:
        """Compute format-decoupled conditional choice CE (single- or multi-token), else response CE."""
        mode, choice_toks_list, gold_indices = self._classify_probe_mode(batch_ex)
        if mode == "single_token_choice" and choice_toks_list is not None and gold_indices is not None:
            return self._forward_single_token_choice_loss(batch_ex, choice_toks_list, gold_indices)
        if mode == "multi_token_choice" and choice_toks_list is not None and gold_indices is not None:
            losses = [
                self._forward_multi_token_choice_loss_single(ex, ctoks, g_idx)
                for ex, ctoks, g_idx in zip(batch_ex, choice_toks_list, gold_indices)
            ]
            return torch.stack(losses).mean()

        batch = self._encode_supervised_batch(batch_ex)
        return self.model(**batch).loss

    @torch.no_grad()
    def compute_probe_task_loss(self, task: TaskSpec, *, max_examples: int = 12) -> float:
        was_training = self.model.training
        self.model.eval()
        subset = select_probe_examples(task.train, max_examples)
        if not subset:
            return 0.0
        mode, choice_toks_list, gold_indices = self._classify_probe_mode(subset)
        bs = min(4, max(1, len(subset)))
        weighted_sum = 0.0
        total_n = 0
        try:
            if mode == "multi_token_choice" and choice_toks_list is not None and gold_indices is not None:
                for ex, ctoks, g_idx in zip(subset, choice_toks_list, gold_indices):
                    weighted_sum += float(self._forward_multi_token_choice_loss_single(ex, ctoks, g_idx).item())
                    total_n += 1
            elif mode == "single_token_choice" and choice_toks_list is not None and gold_indices is not None:
                for i in range(0, len(subset), bs):
                    chunk = subset[i : i + bs]
                    val = float(
                        self._forward_single_token_choice_loss(
                            chunk,
                            choice_toks_list[i : i + bs],
                            gold_indices[i : i + bs],
                        ).item()
                    )
                    weighted_sum += val * len(chunk)
                    total_n += len(chunk)
            else:
                for i in range(0, len(subset), bs):
                    chunk = subset[i : i + bs]
                    batch = self._encode_supervised_batch(chunk)
                    val = float(self.model(**batch).loss.item())
                    weighted_sum += val * len(chunk)
                    total_n += len(chunk)
        finally:
            if was_training:
                self.model.train()
        return float(weighted_sum / max(total_n, 1))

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
        mode, choice_toks_list, gold_indices = self._classify_probe_mode(subset)
        probe_bs = min(4, max(1, len(subset)))

        cached_in: Dict[str, torch.Tensor] = {}
        hooks = []
        was_training = self.model.training
        self.model.eval()
        weighted_loss_sum = 0.0
        total_n = 0
        try:
            for name, mod in self._lora_layers.items():
                def make_fwd(lname: str):
                    def fwd_hook(_m, inp, _out):
                        x = inp[0].detach()
                        cached_in[lname] = x.reshape(-1, x.shape[-1])
                    return fwd_hook

                def make_bwd(lname: str):
                    def bwd_hook(_m, _grad_in, grad_out):
                        if lname in cached_in and grad_out[0] is not None:
                            g = grad_out[0].detach().reshape(-1, grad_out[0].shape[-1])
                            acc.observe(lname, cached_in[lname], g)
                            cached_in.pop(lname, None)
                    return bwd_hook

                hooks.append(mod.register_forward_hook(make_fwd(name)))
                hooks.append(mod.register_full_backward_hook(make_bwd(name)))

            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Full backward hook is firing.*")
                if mode == "multi_token_choice" and choice_toks_list is not None and gold_indices is not None:
                    # Per-example backward keeps peak batch size bounded by n_choices (OOM-safe on 8B LLMs)
                    for ex, ctoks, g_idx in zip(subset, choice_toks_list, gold_indices):
                        self.model.zero_grad(set_to_none=True)
                        loss = self._forward_multi_token_choice_loss_single(ex, ctoks, g_idx)
                        weighted_loss_sum += float(loss.detach().item())
                        total_n += 1
                        loss.backward()
                        self.model.zero_grad(set_to_none=True)
                        cached_in.clear()
                elif mode == "single_token_choice" and choice_toks_list is not None and gold_indices is not None:
                    for i in range(0, len(subset), probe_bs):
                        chunk = subset[i : i + probe_bs]
                        self.model.zero_grad(set_to_none=True)
                        loss = self._forward_single_token_choice_loss(
                            chunk,
                            choice_toks_list[i : i + probe_bs],
                            gold_indices[i : i + probe_bs],
                        )
                        weighted_loss_sum += float(loss.detach().item()) * len(chunk)
                        total_n += len(chunk)
                        loss.backward()
                        self.model.zero_grad(set_to_none=True)
                        cached_in.clear()
                else:
                    for i in range(0, len(subset), probe_bs):
                        chunk = subset[i : i + probe_bs]
                        self.model.zero_grad(set_to_none=True)
                        batch = self._encode_supervised_batch(chunk)
                        loss = self.model(**batch).loss
                        weighted_loss_sum += float(loss.detach().item()) * len(chunk)
                        total_n += len(chunk)
                        loss.backward()
                        self.model.zero_grad(set_to_none=True)
                        cached_in.clear()
        finally:
            for h in hooks:
                h.remove()
            if was_training:
                self.model.train()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        mean_loss = float(weighted_loss_sum / max(total_n, 1))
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
        self.model.train()
        params_a = [p for n, p in self.model.named_parameters() if p.requires_grad and "lora_B" not in n]
        params_b = [p for n, p in self.model.named_parameters() if p.requires_grad and "lora_B" in n]
        params = params_a + params_b
        opt = torch.optim.AdamW(
            [
                {"params": params_a, "lr": lr, "weight_decay": 0.01},
                {"params": params_b, "lr": lr * float(lr_b_scale), "weight_decay": 0.01},
            ]
        )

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
                batch = self._encode_supervised_batch(batch_ex)
                opt.zero_grad(set_to_none=True)
                out = self.model(**batch)
                loss = out.loss
                if regularizer is not None:
                    live = {
                        k: (m.lora_B[self._adapter_name].weight, m.lora_A[self._adapter_name].weight, self._get_scaling(m))
                        for k, m in self._lora_layers.items()
                    }
                    loss = loss + regularizer(live)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                if post_step_hook is not None:
                    post_step_hook(
                        {
                            k: (m.lora_B[self._adapter_name].weight, m.lora_A[self._adapter_name].weight)
                            for k, m in self._lora_layers.items()
                        }
                    )
                last_loss = float(loss.detach().item())
                steps += 1
                tokens_seen += int(batch["attention_mask"].sum().item())
            if max_steps is not None and steps >= max_steps:
                break

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return TrainStats(
            steps=steps,
            tokens_seen=tokens_seen,
            wall_seconds=time.perf_counter() - t0,
            final_loss=last_loss,
        )

    @torch.no_grad()
    def _score_candidate_logprob(self, prompt: str, candidate: str) -> float:
        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=True)
        cand_ids = self.tokenizer.encode(" " + candidate.strip(), add_special_tokens=False)
        if not cand_ids:
            return -1e9
        max_p = max(16, self.max_seq_len - len(cand_ids))
        if len(prompt_ids) > max_p:
            prompt_ids = prompt_ids[-max_p:]
        seq = prompt_ids + cand_ids
        inp = torch.tensor([seq], dtype=torch.long, device=self.device)
        logits = self.model(input_ids=inp).logits[0]
        start_pos = len(prompt_ids) - 1
        cand_logits = logits[start_pos : start_pos + len(cand_ids)]
        log_probs = F.log_softmax(cand_logits.float(), dim=-1)
        target_t = torch.tensor(cand_ids, dtype=torch.long, device=self.device)
        token_lps = log_probs.gather(-1, target_t.unsqueeze(-1)).squeeze(-1)
        return float(token_lps.mean().item())

    @torch.no_grad()
    def evaluate_task(self, task: TaskSpec, split: str = "test") -> EvalStats:
        self.model.eval()
        examples: List[TaskExample] = getattr(task, split)
        correct = 0
        total_loss = 0.0
        n_batches = 0

        eval_bs = 4
        for i in range(0, len(examples), eval_bs):
            batch = self._encode_supervised_batch(examples[i : i + eval_bs])
            total_loss += float(self.model(**batch).loss.item())
            n_batches += 1

        all_single_tok_choices = True
        parsed_choice_ids: List[List[int]] = []
        for ex in examples:
            choices = ex.meta.get("choices")
            if not choices:
                all_single_tok_choices = False
                break
            cids: List[int] = []
            for c in choices:
                toks = self.tokenizer.encode(" " + str(c).strip(), add_special_tokens=False)
                if len(toks) != 1:
                    all_single_tok_choices = False
                    break
                cids.append(toks[0])
            if not all_single_tok_choices:
                break
            parsed_choice_ids.append(cids)

        if all_single_tok_choices and examples:
            score_bs = 8
            pad_id = self.tokenizer.pad_token_id
            for start in range(0, len(examples), score_bs):
                batch_ex = examples[start : start + score_bs]
                batch_cids = parsed_choice_ids[start : start + score_bs]
                prompt_seqs = []
                prompt_lens = []
                for ex in batch_ex:
                    pids = self.tokenizer.encode(ex.prompt, add_special_tokens=True)
                    max_p = max(16, self.max_seq_len - 2)
                    if len(pids) > max_p:
                        pids = pids[-max_p:]
                    prompt_seqs.append(pids)
                    prompt_lens.append(len(pids))
                max_len = max(prompt_lens)
                inp = torch.full((len(batch_ex), max_len), pad_id, dtype=torch.long, device=self.device)
                mask = torch.zeros((len(batch_ex), max_len), dtype=torch.long, device=self.device)
                for i, seq in enumerate(prompt_seqs):
                    inp[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=self.device)
                    mask[i, : len(seq)] = 1
                logits = self.model(input_ids=inp, attention_mask=mask).logits
                for i, (ex, cids, plen) in enumerate(zip(batch_ex, batch_cids, prompt_lens)):
                    last_lp = F.log_softmax(logits[i, plen - 1].float(), dim=-1)
                    scores = [float(last_lp[cid].item()) for cid in cids]
                    choices = ex.meta["choices"]
                    pred = str(choices[int(max(range(len(scores)), key=lambda idx: scores[idx]))]).strip().lower()
                    if pred == ex.target.strip().lower():
                        correct += 1
        else:
            for ex in examples:
                choices = ex.meta.get("choices")
                if choices:
                    scores = [self._score_candidate_logprob(ex.prompt, str(c)) for c in choices]
                    pred = str(choices[int(max(range(len(scores)), key=lambda idx: scores[idx]))]).strip().lower()
                    if pred == ex.target.strip().lower():
                        correct += 1
                else:
                    inp = self.tokenizer(
                        ex.prompt, return_tensors="pt", truncation=True, max_length=self.max_seq_len - 16
                    ).to(self.device)
                    gen = self.model.generate(
                        **inp,
                        max_new_tokens=16,
                        do_sample=False,
                        pad_token_id=self.tokenizer.pad_token_id,
                    )
                    new_toks = gen[0, inp["input_ids"].shape[1] :]
                    pred_text = self.tokenizer.decode(new_toks, skip_special_tokens=True).strip().lower()
                    gold = ex.target.strip().lower()
                    pred_first = pred_text.splitlines()[0].strip(" .,:;") if pred_text else ""
                    if pred_first == gold or pred_text.startswith(gold):
                        correct += 1

        return EvalStats(
            task_id=task.task_id,
            accuracy=float(correct) / max(len(examples), 1),
            loss=total_loss / max(n_batches, 1),
            n_examples=len(examples),
        )

    @torch.no_grad()
    def extract_input_basis(
        self,
        task: TaskSpec,
        *,
        max_examples: int = 12,
        energy_threshold: float = 0.90,
        max_dims_per_task: int = 32,
    ) -> Dict[str, torch.Tensor]:
        subset = select_probe_examples(task.train, max_examples)
        probe_bs = min(4, max(1, len(subset)))
        buckets: Dict[str, List[torch.Tensor]] = {name: [] for name in self._lora_layers}
        current_mask: List[Optional[torch.Tensor]] = [None]
        hooks = []
        was_training = self.model.training
        self.model.eval()
        try:
            for name, mod in self._lora_layers.items():
                def make_fwd(lname: str):
                    def fwd_hook(_m, inp, _out):
                        x = inp[0].detach().reshape(-1, inp[0].shape[-1])
                        am = current_mask[0]
                        if am is not None and am.numel() == x.shape[0]:
                            am_dev = am if am.device == x.device else am.to(device=x.device)
                            x = x[am_dev]
                        if x.shape[0] == 0:
                            return
                        if x.shape[0] > 32:
                            step = max(1, x.shape[0] // 32)
                            x = x[::step][:32]
                        buckets[lname].append(x.float().cpu())
                    return fwd_hook
                hooks.append(mod.register_forward_hook(make_fwd(name)))

            for i in range(0, len(subset), probe_bs):
                batch = self._encode_supervised_batch(subset[i : i + probe_bs])
                current_mask[0] = batch["attention_mask"].reshape(-1).bool()
                _ = self.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
                current_mask[0] = None
        finally:
            current_mask[0] = None
            for h in hooks:
                h.remove()
            if was_training:
                self.model.train()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        bases: Dict[str, torch.Tensor] = {}
        for name, chunks in buckets.items():
            if not chunks:
                d_in = self._lora_layers[name].lora_A[self._adapter_name].weight.shape[1]
                bases[name] = torch.empty((d_in, 0), dtype=torch.float32)
                continue
            xmat = torch.cat(chunks, dim=0)
            if xmat.shape[0] > 192:
                step = max(1, xmat.shape[0] // 192)
                xmat = xmat[::step][:192]
            x_dev = xmat.to(device=self.device, dtype=torch.float32)
            _, s, vh = torch.linalg.svd(x_dev, full_matrices=False)
            if s.numel() == 0 or float(s[0].item()) <= 1e-10:
                bases[name] = torch.empty((xmat.shape[1], 0), dtype=torch.float32)
                continue
            energy = s.square()
            cum = torch.cumsum(energy, dim=0) / energy.sum().clamp(min=1e-12)
            k_e = int((cum < energy_threshold).sum().item()) + 1
            k = max(1, min(int(max_dims_per_task), k_e, vh.shape[0]))
            s_k = s[:k]
            s_unit = s_k / s_k.norm().clamp(min=1e-12)
            bases[name] = (vh[:k, :].transpose(0, 1) * s_unit.unsqueeze(0)).contiguous().cpu()
        return bases
