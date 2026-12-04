"""Two adapters on one frozen map. Skips when MLX is not installed."""
from __future__ import annotations

import numpy as np


def _ready() -> bool:
    try:
        import mlx.core  # noqa: F401
    except ImportError:
        return False
    return True


def _setup():
    import mlx.core as mx

    from mlx_rlvr.arms import ArmLinear

    arm = ArmLinear(6, 4, ("red", "blue"), rank=2, scale=1.0, seed=1)
    x = mx.random.uniform(shape=(4, 6))
    index = mx.array([0, 1, 0, 1])
    mx.eval(x)
    return arm, x, index


def test_mixed_batch_matches_each_arm_alone():
    if not _ready():
        return
    import mlx.core as mx

    arm, x, index = _setup()
    mixed = arm(x, index)
    red = arm(x, mx.zeros((4,), dtype=mx.int32))
    blue = arm(x, mx.ones((4,), dtype=mx.int32))
    mx.eval(mixed, red, blue)
    mixed_np, red_np, blue_np = np.array(mixed), np.array(red), np.array(blue)
    assert np.allclose(mixed_np[0], red_np[0])
    assert np.allclose(mixed_np[2], red_np[2])
    assert np.allclose(mixed_np[1], blue_np[1])
    assert np.allclose(mixed_np[3], blue_np[3])


def test_loss_on_one_arm_has_zero_gradient_on_the_other():
    if not _ready():
        return
    from mlx_rlvr.arms import grad_is_zero, loss_and_grads

    arm, x, index = _setup()
    _, grads = loss_and_grads(arm, x, index, rows=[0, 2])
    assert grad_is_zero(grads, "a_blue")
    assert grad_is_zero(grads, "b_blue")
    assert not grad_is_zero(grads, "a_red")


def test_optimizer_step_does_not_change_the_other_arm():
    if not _ready():
        return
    from mlx_rlvr.arms import ArmAdam, loss_and_grads, snapshot

    arm, x, index = _setup()
    blue_before = snapshot(arm, "blue")
    red_before = snapshot(arm, "red")
    _, grads = loss_and_grads(arm, x, index, rows=[0, 2])
    ArmAdam(learning_rate=0.2, weight_decay=0.5).step(arm, "red", grads)
    blue_after = snapshot(arm, "blue")
    red_after = snapshot(arm, "red")
    for key in blue_before:
        assert np.array_equal(blue_before[key], blue_after[key])
    assert any(not np.array_equal(red_before[key], red_after[key]) for key in red_before)
