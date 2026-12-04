"""Spectra: the exact thin SVD of a low-rank adapter, without the dense matrix."""
from __future__ import annotations

import math

import numpy as np

from mlx_rlvr.spectra import (
    fast_qr_svd,
    grassmann_subspace_overlap,
    project_adapter_rank1,
    roy_vetterli_erank,
    subspace_sin_theta_norm,
)


def test_fast_qr_svd_matches_dense_svd():
    rng = np.random.default_rng(2027)
    d_out, d_in, r = 256, 192, 8
    b = rng.standard_normal((d_out, r)).astype(np.float32)
    a = rng.standard_normal((r, d_in)).astype(np.float32)
    scale = 16.0 / math.sqrt(r)

    sig_fast, u_fast, v_fast = fast_qr_svd(b, a, scale=scale, compute_vectors=True)
    dense = scale * (b.astype(np.float64) @ a.astype(np.float64))
    u_ref, sig_ref, _ = np.linalg.svd(dense, full_matrices=False)

    assert np.allclose(sig_fast, sig_ref[:r], atol=1e-5)
    assert u_fast is not None and v_fast is not None
    assert subspace_sin_theta_norm(u_ref[:, :r], u_fast, top_k=r) < 1e-6
    assert grassmann_subspace_overlap(u_ref[:, :r], u_fast, top_k=r) > 0.999999


def test_rank1_truncation_leaves_one_direction():
    rng = np.random.default_rng(11)
    b = rng.standard_normal((64, 4)).astype(np.float32)
    a = rng.standard_normal((4, 48)).astype(np.float32)
    b1, a1 = project_adapter_rank1(b, a, keep_top1=True)
    sig1, _, _ = fast_qr_svd(b1, a1, scale=1.0, compute_vectors=False)
    assert abs(roy_vetterli_erank(sig1) - 1.0) < 1e-5


def test_dense_matrix_is_never_materialized():
    """fast_qr_svd must accept shapes where forming d_out x d_in would be absurd."""
    b = np.zeros((200_000, 2), dtype=np.float32)
    a = np.zeros((2, 200_000), dtype=np.float32)
    sig, u, v = fast_qr_svd(b, a, scale=1.0, compute_vectors=True)
    assert sig.shape == (2,)
    assert u.shape == (200_000, 2)
    assert v.shape == (200_000, 2)
