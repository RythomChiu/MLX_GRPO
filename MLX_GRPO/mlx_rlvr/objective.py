"""The token-level objective: clip, k3 KL, mask, constant denominator.

Two implementations of the same formula:

- `token_objective_np` — pure NumPy, used by the tests and by anyone who wants
  to check the math without installing a framework.
- `token_objective_mlx` — the training path. `mlx` is imported inside the
  function, so this module imports with only NumPy installed.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

MAX_LOG_RATIO = 10.0
MAX_KL_LOG_RATIO = 6.0


def constant_denominator(n_samples: int, l_norm: int) -> float:
    """Term 2: the normalizer is `N * L_NORM`, never the produced token count."""
    return float(n_samples) * float(l_norm)


def token_objective_np(
    logprobs: np.ndarray,
    old_logprobs: np.ndarray,
    ref_logprobs: np.ndarray,
    mask: np.ndarray,
    advantage: float,
    denom: float,
    kl_beta: float,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
) -> Tuple[float, float, float]:
    """Return `(loss, kl_sum, mask_sum)` for one rollout.

    `loss` already includes the constant denominator, so summing it over a group
    and dividing by `N * L_NORM` is what the trainer accumulates.
    """
    logprobs = np.asarray(logprobs, dtype=np.float64)
    old_logprobs = np.asarray(old_logprobs, dtype=np.float64)
    ref_logprobs = np.asarray(ref_logprobs, dtype=np.float64)
    mask = np.asarray(mask, dtype=np.float64)

    ratio = np.exp(np.clip(logprobs - old_logprobs, -MAX_LOG_RATIO, MAX_LOG_RATIO))
    clipped = np.clip(ratio, 1.0 - eps_low, 1.0 + eps_high)
    surrogate = np.minimum(ratio * advantage, clipped * advantage)

    log_ratio_ref = np.clip(ref_logprobs - logprobs, -MAX_KL_LOG_RATIO, MAX_KL_LOG_RATIO)
    k3 = np.exp(log_ratio_ref) - log_ratio_ref - 1.0

    per_token = -(surrogate - kl_beta * k3) * mask
    return float(per_token.sum() / denom), float((k3 * mask).sum()), float(mask.sum())


def token_objective_mlx(
    logprobs,
    old_logprobs,
    ref_logprobs,
    mask,
    advantage: float,
    denom: float,
    kl_beta: float,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
):
    """MLX twin of `token_objective_np`; same formula, same return contract."""
    import mlx.core as mx

    ratio = mx.exp(mx.clip(logprobs - old_logprobs, -MAX_LOG_RATIO, MAX_LOG_RATIO))
    clipped = mx.clip(ratio, 1.0 - eps_low, 1.0 + eps_high)
    surrogate = mx.minimum(ratio * advantage, clipped * advantage)
    log_ratio_ref = mx.clip(ref_logprobs - logprobs, -MAX_KL_LOG_RATIO, MAX_KL_LOG_RATIO)
    k3 = mx.exp(log_ratio_ref) - log_ratio_ref - 1.0
    per_token = -(surrogate - kl_beta * k3) * mask
    return mx.sum(per_token) / denom, mx.sum(k3 * mask), mx.sum(mask)
