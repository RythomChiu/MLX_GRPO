"""Terms 2-5: constant denominator, asymmetric clip, non-negative k3, token mask."""
from __future__ import annotations

import numpy as np

from mlx_rlvr.objective import constant_denominator, token_objective_np

EPS_LOW, EPS_HIGH, BETA = 0.20, 0.28, 0.0


def _inputs(n=3, ratio=1.0, ref_delta=0.0):
    logp = np.zeros(n)
    old = logp - np.log(ratio)
    ref = logp + ref_delta
    return logp, old, ref, np.ones(n)


def test_clip_upper_bound_is_asymmetric():
    """ratio=1.5, A=+1 must be clipped at 1+eps_high (1.28), not at 1+eps_low (1.20)."""
    logp, old, ref, mask = _inputs(1, ratio=1.5)
    loss, _, _ = token_objective_np(logp, old, ref, mask, 1.0, denom=1.0, kl_beta=BETA)
    assert np.isclose(-loss, 1.0 + EPS_HIGH), -loss


def test_no_clip_inside_the_trust_region():
    logp, old, ref, mask = _inputs(1, ratio=1.1)
    loss, _, _ = token_objective_np(logp, old, ref, mask, 1.0, denom=1.0, kl_beta=BETA)
    assert np.isclose(-loss, 1.1)


def test_k3_is_nonnegative_everywhere():
    rng = np.random.default_rng(0)
    for _ in range(200):
        d = rng.uniform(-20, 20, size=16)
        logp = np.zeros_like(d)
        ref = logp + d
        _, kl_sum, _ = token_objective_np(logp, logp, ref, np.ones_like(d), 0.0, 1.0, BETA)
        assert kl_sum >= -1e-9


def test_k3_is_zero_when_policies_agree():
    logp, old, ref, mask = _inputs(ratio=1.0, ref_delta=0.0)
    _, kl_sum, _ = token_objective_np(logp, old, ref, mask, 0.0, 1.0, BETA)
    assert abs(kl_sum) < 1e-12


def test_mask_removes_prompt_tokens():
    """Changing a masked-out position must not change the loss."""
    logp = np.zeros(4)
    old = np.zeros(4)
    ref = np.zeros(4)
    mask = np.array([0.0, 1.0, 1.0, 1.0])
    base, _, _ = token_objective_np(logp, old, ref, mask, 1.0, 1.0, BETA)
    logp2 = logp.copy()
    logp2[0] = -50.0
    changed, _, _ = token_objective_np(logp2, old, ref, mask, 1.0, 1.0, BETA)
    assert np.isclose(base, changed)


def test_denominator_does_not_grow_with_tokens():
    """Doubling the tokens doubles the numerator, not the normalizer."""
    one = np.ones(4)
    loss4, _, _ = token_objective_np(one, one, one, one, 1.0, constant_denominator(1, 1024), BETA)
    doubled = np.ones(8)
    loss8, _, _ = token_objective_np(doubled, doubled, doubled, doubled, 1.0, constant_denominator(1, 1024), BETA)
    assert np.isclose(loss8, 2.0 * loss4)


def test_constant_denominator_ignores_length():
    assert constant_denominator(8, 1024) == 8192.0
    assert constant_denominator(8, 1024) == constant_denominator(8, 1024)


def test_mlx_path_matches_numpy_when_mlx_is_installed():
    try:
        import mlx.core as mx  # noqa: F401
    except Exception:
        return  # numpy-only environment: nothing to compare
    from mlx_rlvr.objective import token_objective_mlx

    rng = np.random.default_rng(3)
    logp = rng.normal(size=5)
    old = logp + rng.normal(scale=0.1, size=5)
    ref = logp + rng.normal(scale=0.2, size=5)
    mask = np.array([0.0, 1.0, 1.0, 1.0, 1.0])
    a = token_objective_np(logp, old, ref, mask, 0.7, 8.0, 0.04)
    b = token_objective_mlx(
        mx.array(logp), mx.array(old), mx.array(ref), mx.array(mask), 0.7, 8.0, 0.04
    )
    assert np.isclose(a[0], float(b[0]), atol=1e-6)
    assert np.isclose(a[1], float(b[1]), atol=1e-6)
