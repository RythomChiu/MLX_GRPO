"""On-policy Dr. GRPO for one prompt and a group of completions.

The update uses the same five terms as `token_objective_np`:

- advantage is `R - mean(R)`, and a zero-variance group is skipped
- the denominator is `group_size * l_norm`, not the number of generated tokens
- the probability ratio is clipped to `[1 - eps_low, 1 + eps_high]`
- the KL penalty is the non-negative k3 estimator against a frozen reference
- prompt tokens are masked out of the loss

A non-finite loss or a non-finite gradient is discarded. Weights move only
after those checks.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence

import numpy as np

from mlx_rlvr.advantage import compute_dr_grpo_advantages
from mlx_rlvr.tiny import TinyLM, generate


RewardFn = Callable[[Sequence[int], Sequence[int]], float]


@dataclass
class TrainConfig:
    group_size: int = 8
    l_norm: int = 4
    eps_low: float = 0.20
    eps_high: float = 0.28
    kl_beta: float = 0.01
    learning_rate: float = 3e-3
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    max_new_tokens: int = 4
    temperature: float = 1.0
    eos_id: int = 1
    pad_id: int = 0
    seed: int = 0
    compile: bool = False


class GRPOTrainer:
    def __init__(self, model: TinyLM, reference: TinyLM, config: TrainConfig | None = None):
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim

        self.mx = mx
        self.nn = nn
        self.model = model
        self.reference = reference
        self.config = config or TrainConfig()
        mx.random.seed(self.config.seed)
        self.optimizer = optim.AdamW(
            learning_rate=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        self.steps_done = 0
        self.skipped = 0

    def _sequence_logprobs(self, module, ids):
        mx = self.mx
        logits, _ = module(ids[:, :-1], None)
        logits = logits.astype(mx.float32)
        logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        targets = ids[:, 1:]
        gathered = mx.take_along_axis(logp, targets[..., None], axis=-1).squeeze(-1)
        return gathered

    def _pad(self, sequences: List[List[int]], prompt_len: int):
        cfg = self.config
        width = max(len(seq) for seq in sequences)
        width = max(width, prompt_len + 1)
        ids = np.full((len(sequences), width), cfg.pad_id, dtype=np.int32)
        mask = np.zeros((len(sequences), width - 1), dtype=np.float32)
        for row, seq in enumerate(sequences):
            ids[row, : len(seq)] = seq
            # Target index t predicts token t+1. Completion targets start at prompt_len - 1.
            start = max(prompt_len - 1, 0)
            end = len(seq) - 1
            if end > start:
                mask[row, start:end] = 1.0
        return ids, mask

    def _frozen_logprobs(self, module, ids_mx):
        mx = self.mx
        logp = self._sequence_logprobs(module, ids_mx)
        frozen = mx.stop_gradient(logp)
        mx.eval(frozen)
        return frozen

    def step(self, prompt: Sequence[int], reward_fn: RewardFn) -> Dict[str, float]:
        mx = self.mx
        cfg = self.config
        prompt = [int(t) for t in prompt]
        rollouts = generate(
            self.model,
            prompt,
            max_new=cfg.max_new_tokens,
            temperature=cfg.temperature,
            eos=cfg.eos_id,
            group=cfg.group_size,
        )
        rewards = []
        sequences = []
        for row in rollouts:
            completion = row["tokens"][len(prompt) :]
            rewards.append(float(reward_fn(prompt, completion)))
            sequences.append(row["tokens"])
        advantages, has_var = compute_dr_grpo_advantages(rewards)
        report = {
            "reward": float(np.mean(rewards)),
            "skipped": 0.0,
            "loss": 0.0,
            "kl": 0.0,
            "grad_norm": 0.0,
            "ratio": 1.0,
            "finite": 1.0,
        }
        if not has_var:
            self.skipped += 1
            report["skipped"] = 1.0
            return report

        ids_np, mask_np = self._pad(sequences, len(prompt))
        ids = mx.array(ids_np)
        mask = mx.array(mask_np)
        old = self._frozen_logprobs(self.model.model, ids)
        ref = self._frozen_logprobs(self.reference.model, ids)
        adv = mx.array(advantages.astype(np.float32))

        # Differentiate the learner only. Sampled and reference log-probs are frozen.
        loss_and_grad = self.nn.value_and_grad(self.model.model, self._loss_on_model)
        loss, grads = loss_and_grad(ids, old, ref, mask, adv)
        ratio, k3 = self._diagnostics(self.model.model, ids, old, ref, mask, adv)
        mx.eval(loss, ratio, k3)
        if not np.isfinite(float(loss.item())):
            report["finite"] = 0.0
            self.skipped += 1
            report["skipped"] = 1.0
            return report

        grads, grad_norm = _clip_by_global_norm(grads, cfg.max_grad_norm, mx)
        if not np.isfinite(grad_norm):
            report["finite"] = 0.0
            self.skipped += 1
            report["skipped"] = 1.0
            return report
        self.optimizer.update(self.model.model, grads)
        mx.eval(self.model.parameters(), self.optimizer.state)

        masked = mask
        denom = mx.maximum(mx.sum(masked), mx.array(1.0))
        report["loss"] = float(loss.item())
        report["kl"] = float((mx.sum(k3 * masked) / denom).item())
        report["grad_norm"] = grad_norm
        report["ratio"] = float((mx.sum(ratio * masked) / denom).item())
        self.steps_done += 1
        return report

    def _loss_on_model(self, ids, old, ref, mask, advantages):
        """Loss after `value_and_grad` has written the trainable weights onto the learner."""
        model = self.model.model
        mx = self.mx
        cfg = self.config
        logits, _ = model(ids[:, :-1], None)
        logits = logits.astype(mx.float32)
        logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        targets = ids[:, 1:]
        logp = mx.take_along_axis(logp, targets[..., None], axis=-1).squeeze(-1)
        ratio = mx.exp(mx.clip(logp - old, -10.0, 10.0))
        clipped = mx.clip(ratio, 1.0 - cfg.eps_low, 1.0 + cfg.eps_high)
        surrogate = mx.minimum(ratio * advantages[:, None], clipped * advantages[:, None])
        delta = mx.clip(ref - logp, -6.0, 6.0)
        k3 = mx.exp(delta) - delta - 1.0
        per = -(surrogate - cfg.kl_beta * k3) * mask
        denom = float(ids.shape[0]) * float(cfg.l_norm)
        return mx.sum(per) / denom

    def _diagnostics(self, model, ids, old, ref, mask, advantages):
        """Ratio and k3 after the forward, for the log line. Not differentiated."""
        mx = self.mx
        cfg = self.config
        logits, _ = model(ids[:, :-1], None)
        logits = mx.stop_gradient(logits.astype(mx.float32))
        logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        logp = mx.take_along_axis(logp, ids[:, 1:][..., None], axis=-1).squeeze(-1)
        ratio = mx.exp(mx.clip(logp - old, -10.0, 10.0))
        delta = mx.clip(ref - logp, -6.0, 6.0)
        k3 = mx.exp(delta) - delta - 1.0
        del advantages, cfg
        return ratio, k3

    def train(self, prompts: Sequence[Sequence[int]], reward_fn: RewardFn, steps: int) -> List[Dict[str, float]]:
        history = []
        for step in range(steps):
            prompt = prompts[step % len(prompts)]
            history.append(self.step(prompt, reward_fn))
        return history


def _clip_by_global_norm(grads, max_norm: float, mx):
    from mlx.utils import tree_flatten, tree_map

    leaves = [g for _, g in tree_flatten(grads) if g is not None]
    if not leaves:
        return grads, 0.0
    total = mx.sqrt(sum(mx.sum(g.astype(mx.float32) ** 2) for g in leaves))
    mx.eval(total)
    norm = float(total.item())
    scale = min(1.0, float(max_norm) / (norm + 1e-6))

    def _scale(g):
        if g is None:
            return None
        return g * scale

    return tree_map(_scale, grads), norm


def frozen_copy(model: TinyLM) -> TinyLM:
    """A reference policy with the learner's current weights and no shared storage."""
    ref = TinyLM(
        vocab=model.vocab,
        dim=model.dim,
        n_layers=model.n_layers,
        n_heads=model.n_heads,
        max_len=model.max_len,
    )
    ref.copy_weights_from(model)
    ref.model.freeze()
    return ref
