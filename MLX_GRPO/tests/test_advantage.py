"""Term 1: the advantage is mean-centered and never divided by the group std."""
from __future__ import annotations

import numpy as np

from mlx_rlvr.advantage import compute_dr_grpo_advantages


def test_advantage_is_mean_centered():
    rewards = [1.0, 1.0, 1.0, 0.0]
    adv, has_var = compute_dr_grpo_advantages(rewards)
    assert has_var
    assert np.allclose(adv, [0.25, 0.25, 0.25, -0.75])
    assert abs(float(adv.mean())) < 1e-7


def test_advantage_is_not_std_scaled():
    """The /std variant is a different vector; this implementation must not produce it."""
    rewards = [1.0, 1.0, 1.0, 0.0]
    adv, _ = compute_dr_grpo_advantages(rewards)
    r = np.asarray(rewards, dtype=np.float64)
    std_scaled = (r - r.mean()) / (r.std() + 1e-8)
    assert not np.allclose(adv, std_scaled)


def test_zero_variance_group_is_skipped_not_divided():
    adv, has_var = compute_dr_grpo_advantages([1.0, 1.0, 1.0])
    assert has_var is False
    assert np.all(adv == 0.0)


def test_empty_group():
    adv, has_var = compute_dr_grpo_advantages([])
    assert has_var is False
    assert adv.size == 0
