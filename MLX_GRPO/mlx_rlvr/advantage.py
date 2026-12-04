"""Advantages, the k3 KL estimator, and rollout collation.

Pure NumPy and stdlib. This module is the part of the objective that decides
*how much* a rollout moves the policy; it never touches a framework.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class DrGRPOConfig:
    """Defaults are the ones this repository tests against."""

    group_size: int = 8
    l_norm: int = 1024
    eps_low: float = 0.20
    eps_high: float = 0.28
    kl_beta: float = 0.005
    format_bonus: float = 0.05
    learning_rate: float = 5e-5
    max_grad_norm: float = 1.0


@dataclass(frozen=True)
class RolloutSample:
    """Single tokenized trajectory with old/ref log-probs and a generated-token mask."""

    token_ids: List[int]
    loss_mask: List[float]
    old_logprobs: List[float]
    ref_logprobs: List[float]
    outcome_reward: float
    valid_schema: bool = True
    subspace_mode: str = "full"  # "full" | "dual_rel" | "dual_short"

    def total_reward(self, format_bonus: float = 0.05) -> float:
        return float(self.outcome_reward) + (float(format_bonus) if self.valid_schema else 0.0)


def compute_dr_grpo_advantages(rewards: Sequence[float]) -> Tuple[np.ndarray, bool]:
    """Mean-centered advantages `R_i - mean(R)` and a `has_variance` flag.

    There is deliberately no division by the group standard deviation: that
    division scales every gradient from a prompt by `1 / sqrt(p(1-p))`, which
    weights prompts by how solved they already are. A group with zero variance
    carries no signal and returns zeros instead of dividing by `1e-8`.
    """
    r = np.asarray(rewards, dtype=np.float32)
    if r.size == 0:
        return r, False
    variance = float(np.var(r))
    if variance < 1e-10:
        return np.zeros_like(r), False
    return r - float(np.mean(r)), True


def k3_kl_estimator_np(logp_theta: np.ndarray, logp_ref: np.ndarray) -> np.ndarray:
    """Schulman's non-negative `k3` estimator of `KL(pi_theta || pi_ref)`.

    `exp(d) - d - 1` with `d = log p_ref - log p_theta`. It is >= 0 for every
    real `d` and is exactly 0 when the two distributions agree at that token.
    """
    log_ratio = np.clip(np.asarray(logp_ref) - np.asarray(logp_theta), -20.0, 20.0)
    return np.exp(log_ratio) - log_ratio - 1.0


def collate_rollout_group(
    samples: Sequence[RolloutSample],
    pad_token_id: int = 0,
) -> Dict[str, np.ndarray]:
    """Pad a group of `RolloutSample`s into dense batch arrays."""
    bsz = len(samples)
    max_len = max(len(s.token_ids) for s in samples)
    tgt_len = max_len - 1

    input_ids = np.full((bsz, tgt_len), pad_token_id, dtype=np.int32)
    target_ids = np.full((bsz, tgt_len), pad_token_id, dtype=np.int32)
    loss_mask = np.zeros((bsz, tgt_len), dtype=np.float32)
    old_lp = np.zeros((bsz, tgt_len), dtype=np.float32)
    ref_lp = np.zeros((bsz, tgt_len), dtype=np.float32)

    for i, s in enumerate(samples):
        n_tgt = len(s.token_ids) - 1
        input_ids[i, :n_tgt] = s.token_ids[:-1]
        target_ids[i, :n_tgt] = s.token_ids[1:]
        loss_mask[i, :n_tgt] = s.loss_mask[:n_tgt]
        old_lp[i, :n_tgt] = s.old_logprobs[:n_tgt]
        ref_lp[i, :n_tgt] = s.ref_logprobs[:n_tgt]

    return {
        "input_ids": input_ids,
        "target_ids": target_ids,
        "loss_mask": loss_mask,
        "old_logprobs": old_lp,
        "ref_logprobs": ref_lp,
    }
