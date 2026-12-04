"""GRPO trainer checks. Skips cleanly when MLX is not installed."""
from __future__ import annotations

import numpy as np


def _mlx_ready() -> bool:
    try:
        import mlx.core  # noqa: F401
    except ImportError:
        return False
    return True


def _pair(seed: int = 0):
    from mlx_rlvr.tiny import TinyLM
    from mlx_rlvr.trainer import GRPOTrainer, TrainConfig, frozen_copy

    model = TinyLM(vocab=8, dim=32, n_layers=1, n_heads=4)
    cfg = TrainConfig(
        group_size=4,
        l_norm=2,
        max_new_tokens=2,
        temperature=0.8,
        eos_id=1,
        seed=seed,
        learning_rate=1e-3,
    )
    return GRPOTrainer(model, frozen_copy(model), cfg)


def test_on_policy_ratio_starts_at_one():
    if not _mlx_ready():
        return
    trainer = _pair(1)

    def reward(prompt, completion):
        return 1.0 if completion and completion[0] == prompt[0] else 0.0

    # Resample until the group has variance, but never more than a few draws.
    stats = None
    for _ in range(12):
        stats = trainer.step([3], reward)
        if stats["skipped"] == 0.0:
            break
    assert stats is not None
    assert stats["skipped"] == 0.0
    assert abs(stats["ratio"] - 1.0) < 1e-3
    assert stats["kl"] >= -1e-5
    assert stats["grad_norm"] > 0.0
    assert np.isfinite(stats["loss"])


def test_zero_variance_does_not_move_weights():
    if not _mlx_ready():
        return
    import mlx.core as mx
    from mlx.utils import tree_flatten

    trainer = _pair(2)
    before = [(k, np.array(v)) for k, v in tree_flatten(trainer.model.parameters())]
    stats = trainer.step([4], lambda prompt, completion: 1.0)
    assert stats["skipped"] == 1.0
    mx.eval(trainer.model.parameters())
    after = [(k, np.array(v)) for k, v in tree_flatten(trainer.model.parameters())]
    for (k0, a), (k1, b) in zip(before, after):
        assert k0 == k1
        assert np.array_equal(a, b)


def test_forked_cache_matches_full_forward():
    """One decode step from a forked prefill matches a fresh forward of the same tokens."""
    if not _mlx_ready():
        return
    import mlx.core as mx

    from mlx_rlvr.tiny import TinyLM, fork_cache, prefill

    model = TinyLM(vocab=8, dim=32, n_layers=2, n_heads=4)
    logits, cache = prefill(model, [3])
    token = int(mx.argmax(logits[0, -1]).item())
    stepped, _ = model.logits(mx.array([[token]], dtype=mx.int32), fork_cache(cache))
    full, _ = model.logits(mx.array([[3, token]], dtype=mx.int32), None)
    mx.eval(stepped, full)
    assert np.allclose(np.array(stepped[0, 0]), np.array(full[0, 1]), atol=1e-4)


def test_reference_weights_stay_put_when_the_learner_moves():
    if not _mlx_ready():
        return
    from mlx.utils import tree_flatten, tree_unflatten

    trainer = _pair(3)
    flat = tree_flatten(trainer.model.parameters())
    key, value = flat[0]
    moved = tree_unflatten([(key, value + 1.0)] + flat[1:])
    trainer.model.model.update(moved)
    ref = np.array(tree_flatten(trainer.reference.parameters())[0][1])
    live = np.array(tree_flatten(trainer.model.parameters())[0][1])
    assert not np.allclose(ref, live)
    assert np.allclose(live, np.array(value) + 1.0)
