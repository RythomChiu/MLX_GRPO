"""Dr. GRPO on a real MLX language model, with LoRA on the frozen backbone.

The reference policy is the same backbone with the LoRA scale set to zero, so
the weights are not copied. Each rollout is scored on its own, and the
gradients are added up, so the peak is one sequence rather than the whole
group. The loss is `token_objective_mlx`: mean-centered advantage, constant
denominator, asymmetric clip, non-negative k3, prompt masked out.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence

import numpy as np

from mlx_rlvr.advantage import compute_dr_grpo_advantages
from mlx_rlvr.objective import token_objective_mlx


RewardFn = Callable[[str], float]


@dataclass
class LMTrainConfig:
    group_size: int = 4
    l_norm: int = 16
    eps_low: float = 0.20
    eps_high: float = 0.28
    kl_beta: float = 0.01
    learning_rate: float = 1e-4
    max_grad_norm: float = 1.0
    max_new_tokens: int = 16
    temperature: float = 0.8
    lora_rank: int = 8
    lora_layers: int = 4
    lora_scale: float = 8.0
    memory_gb: float = 12.0


class LoRAPolicy:
    def __init__(self, model_path: str, config: LMTrainConfig | None = None):
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        from mlx_lm import load
        from mlx_lm.tuner.utils import linear_to_lora_layers

        self.mx = mx
        self.nn = nn
        self.config = config or LMTrainConfig()
        cfg = self.config
        mx.set_memory_limit(int(cfg.memory_gb * (1024**3)))
        if hasattr(mx, "set_cache_limit"):
            mx.set_cache_limit(int(2 * (1024**3)))

        self.model, self.tokenizer = load(model_path)
        linear_to_lora_layers(
            self.model.language_model,
            cfg.lora_layers,
            {"rank": cfg.lora_rank, "scale": cfg.lora_scale, "dropout": 0.0},
        )
        self.model.freeze()
        for _, module in self.model.named_modules():
            if hasattr(module, "lora_a"):
                module.unfreeze(keys=["lora_a", "lora_b"], recurse=False)
        # Qwen3.5's gated-delta kernel has no backward. Training mode selects the
        # ops implementation, which does.
        self.model.train()
        mx.eval(self.model.parameters())
        self.optimizer = optim.AdamW(learning_rate=cfg.learning_rate)
        self.steps_done = 0
        self.skipped = 0
        self._last = {"kl": None, "mask": None, "ratio": None}
        self.eos_ids = _eos_ids(self.tokenizer)

    def trainable_parameters(self) -> int:
        from mlx.utils import tree_flatten

        return sum(v.size for _, v in tree_flatten(self.model.trainable_parameters()))

    def step(self, prompt: str, reward_fn: RewardFn) -> Dict[str, float]:
        mx = self.mx
        cfg = self.config
        prompt_ids = _encode(self.tokenizer, prompt)
        rollouts = [
            self._sample(prompt_ids) for _ in range(cfg.group_size)
        ]
        texts = [_decode(self.tokenizer, row["completion"]) for row in rollouts]
        rewards = [float(reward_fn(text)) for text in texts]
        advantages, has_var = compute_dr_grpo_advantages(rewards)
        report = {
            "reward": float(np.mean(rewards)),
            "skipped": 0.0,
            "loss": 0.0,
            "kl": 0.0,
            "grad_norm": 0.0,
            "ratio": 1.0,
            "finite": 1.0,
            "texts": texts,
        }
        if not has_var:
            self.skipped += 1
            report["skipped"] = 1.0
            return report

        denom = float(cfg.group_size) * float(cfg.l_norm)
        total_loss = 0.0
        total_kl = 0.0
        total_mask = 0.0
        total_ratio = 0.0
        accum = None
        for row, advantage in zip(rollouts, advantages):
            ids = mx.array([row["tokens"]])
            mask = _completion_mask(mx, row["tokens"], len(prompt_ids))
            ref = self._reference_logprobs(ids)
            loss_and_grad = self.nn.value_and_grad(self.model, self._loss)
            loss, grads = loss_and_grad(ids, ref, mask, float(advantage), denom)
            mx.eval(loss, grads, self._last["kl"], self._last["mask"], self._last["ratio"])
            if not np.isfinite(float(loss.item())):
                report["finite"] = 0.0
                self.skipped += 1
                report["skipped"] = 1.0
                return report
            accum = grads if accum is None else _add(accum, grads, mx)
            total_loss += float(loss.item())
            total_kl += float(self._last["kl"].item())
            total_mask += float(self._last["mask"].item())
            total_ratio += float(self._last["ratio"].item())
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()

        accum, grad_norm = _clip(accum, cfg.max_grad_norm, mx)
        if not np.isfinite(grad_norm):
            report["finite"] = 0.0
            self.skipped += 1
            report["skipped"] = 1.0
            return report
        self.optimizer.update(self.model, accum)
        mx.eval(self.model.parameters(), self.optimizer.state)
        report["loss"] = total_loss
        report["kl"] = total_kl / max(total_mask, 1.0)
        report["ratio"] = total_ratio / max(total_mask, 1.0)
        report["grad_norm"] = grad_norm
        self.steps_done += 1
        return report

    def _sample(self, prompt_ids: List[int]) -> Dict[str, List[int]]:
        mx = self.mx
        cfg = self.config
        self.model.eval()
        cache = self.model.language_model.make_cache()
        tokens = list(prompt_ids)
        logits = self.model(mx.array([tokens]), cache=cache)
        mx.eval(logits)
        for _ in range(cfg.max_new_tokens):
            row = logits[0, -1].astype(mx.float32)
            if cfg.temperature <= 0:
                tok = int(mx.argmax(row).item())
            else:
                tok = int(mx.random.categorical(row / cfg.temperature).item())
            tokens.append(tok)
            if tok in self.eos_ids:
                break
            logits = self.model(mx.array([[tok]]), cache=cache)
            mx.eval(logits)
        return {"tokens": tokens, "completion": tokens[len(prompt_ids) :]}

    def _reference_logprobs(self, ids):
        self.model.train()
        saved = _set_lora_scale(self.model, 0.0)
        try:
            logp = _token_logprobs(self.model, ids, self.mx)
            frozen = self.mx.stop_gradient(logp)
            self.mx.eval(frozen)
            return frozen
        finally:
            _restore_lora_scale(saved)

    def _loss(self, ids, ref, mask, advantage, denom):
        self.model.train()
        logp = _token_logprobs(self.model, ids, self.mx)
        old = self.mx.stop_gradient(logp)
        cfg = self.config
        loss, kl_sum, mask_sum = token_objective_mlx(
            logp,
            old,
            ref,
            mask,
            float(advantage),
            float(denom),
            cfg.kl_beta,
            cfg.eps_low,
            cfg.eps_high,
        )
        ratio = self.mx.exp(self.mx.clip(logp - old, -10.0, 10.0))
        self._last = {
            "kl": self.mx.stop_gradient(kl_sum),
            "mask": self.mx.stop_gradient(mask_sum),
            "ratio": self.mx.stop_gradient(self.mx.sum(ratio * mask)),
        }
        return loss


def _token_logprobs(model, ids, mx):
    logits = model(ids[:, :-1]).astype(mx.float32)
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    targets = ids[:, 1:]
    return mx.take_along_axis(logp, targets[..., None], axis=-1).squeeze(-1)


def _completion_mask(mx, tokens: Sequence[int], prompt_len: int):
    width = len(tokens) - 1
    mask = np.zeros((1, width), dtype=np.float32)
    start = max(prompt_len - 1, 0)
    if width > start:
        mask[0, start:width] = 1.0
    return mx.array(mask)


def _encode(tokenizer, prompt: str) -> List[int]:
    messages = [{"role": "user", "content": prompt}]
    try:
        encoded = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
    except TypeError:
        encoded = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_dict=False,
        )
    if hasattr(encoded, "input_ids"):
        encoded = encoded.input_ids
    if isinstance(encoded, list) and encoded and isinstance(encoded[0], list):
        encoded = encoded[0]
    return [int(t) for t in encoded]


def _decode(tokenizer, tokens: Sequence[int]) -> str:
    if not tokens:
        return ""
    return tokenizer.decode(list(tokens), skip_special_tokens=True)


def _eos_ids(tokenizer) -> set[int]:
    ids = set()
    for value in (getattr(tokenizer, "eos_token_id", None),):
        if value is None:
            continue
        if isinstance(value, int):
            ids.add(value)
        else:
            ids.update(int(v) for v in value)
    extra = getattr(tokenizer, "eos_token_ids", None)
    if extra:
        ids.update(int(v) for v in extra)
    return ids or {0}


def _set_lora_scale(model, scale: float):
    saved = []
    for _, module in model.named_modules():
        if hasattr(module, "lora_a") and hasattr(module, "scale"):
            saved.append((module, module.scale))
            module.scale = scale
    return saved


def _restore_lora_scale(saved) -> None:
    for module, scale in saved:
        module.scale = scale


def _add(left, right, mx):
    from mlx.utils import tree_map

    return tree_map(lambda a, b: a + b, left, right)


def _clip(grads, max_norm: float, mx):
    from mlx.utils import tree_flatten, tree_map

    leaves = [g for _, g in tree_flatten(grads) if g is not None]
    total = mx.sqrt(sum(mx.sum(g.astype(mx.float32) ** 2) for g in leaves))
    mx.eval(total)
    norm = float(total.item())
    scale = min(1.0, float(max_norm) / (norm + 1e-6))

    def _scale(g):
        if g is None:
            return None
        return g * scale

    return tree_map(_scale, grads), norm
