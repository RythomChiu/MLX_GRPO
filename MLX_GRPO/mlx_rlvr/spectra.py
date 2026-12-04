"""Exact O((d_out + d_in) r^2 + r^3) QR-SVD spectral tracker for low-rank adapters.

Everything here works on the factorized adapter `(B, A)` and never forms the
dense `d_out x d_in` product:

- Computes exact singular values `(sigma_1, ..., sigma_r)` and singular subspaces
  `(U_r, V_r)` of `Delta_W = (alpha / sqrt(r)) B @ A`.
- Tracks Roy-Vetterli spectral effective rank `erank`, rank-1 energy share `rho_1`,
  cross-regime Grassmann overlap `Omega_k(R1, R2)`, the Davis-Kahan
  `||sin Theta||_2` angle, and partitions layers into local sliding-window
  layers versus global routing layers (every 6th layer in the Gemma-4 family).
- Provides rank-1 singular truncation `project_adapter_rank1`.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


def is_gemma4_global_layer(layer_idx: int, total_layers: int = 48) -> bool:
    """In Gemma-4 12B (48L) and 31B (60L), every 6th layer (indices 5, 11, 17, ...) is Global 256K."""
    return ((layer_idx + 1) % 6) == 0


_LAYER_IDX_RE = re.compile(r"(?:layers|blocks)\.(\d+)\.")


def parse_layer_index(module_name: str) -> Optional[int]:
    m = _LAYER_IDX_RE.search(module_name)
    return int(m.group(1)) if m else None


def fast_qr_svd(
    lora_b: np.ndarray,
    lora_a: np.ndarray,
    scale: float = 1.0,
    compute_vectors: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Exact SVD of `scale * (lora_b @ lora_a)` in `O((d_out + d_in) * r^2 + r^3)` time.

    Args:
        lora_b: Shape `(d_out, r)`
        lora_a: Shape `(r, d_in)`
        scale: `rsLoRA` factor `alpha / sqrt(r)`
        compute_vectors: Whether to reconstruct thin `U` `(d_out, r)` and `V` `(d_in, r)`.
    """
    b64 = np.asarray(lora_b, dtype=np.float64)
    a64 = np.asarray(lora_a, dtype=np.float64)
    if b64.ndim != 2 or a64.ndim != 2 or b64.shape[1] != a64.shape[0]:
        raise ValueError(f"Incompatible LoRA shapes: B={b64.shape}, A={a64.shape}")

    q_b, r_b = np.linalg.qr(b64, mode="reduced")  # (d_out, r), (r, r)
    q_a, r_a = np.linalg.qr(a64.T, mode="reduced")  # (d_in, r), (r, r)
    core = scale * (r_b @ r_a.T)  # tiny (r, r) matrix!

    if not compute_vectors:
        sigmas = np.linalg.svd(core, compute_uv=False)
        return sigmas, None, None

    u_tilde, sigmas, vt_tilde = np.linalg.svd(core, full_matrices=False)
    u_full = q_b @ u_tilde  # (d_out, r)
    v_full = q_a @ vt_tilde.T  # (d_in, r)
    return sigmas, u_full, v_full


def roy_vetterli_erank(sigmas: np.ndarray) -> float:
    """Roy & Vetterli (2007) spectral effective rank: `exp(-sum p_i ln p_i)`."""
    pos = sigmas[sigmas > 1e-12]
    if pos.size == 0:
        return 0.0
    total = float(np.sum(pos))
    p = pos / total
    entropy = -float(np.sum(p * np.log(p)))
    return float(math.exp(entropy))


def rank1_energy_ratio(sigmas: np.ndarray) -> float:
    """Leading singular energy share `rho_1 = sigma_1^2 / sum_j sigma_j^2`."""
    sq = sigmas ** 2
    denom = float(np.sum(sq))
    if denom <= 1e-20:
        return 0.0
    return float(sq[0] / denom)


def grassmann_subspace_overlap(u_first: np.ndarray, u_second: np.ndarray, top_k: Optional[int] = None) -> float:
    """Normalized projection overlap `(1/k) || U_{1, 1:k}^T U_{2, 1:k} ||_F^2 in [0, 1]`."""
    k = min(u_first.shape[1], u_second.shape[1]) if top_k is None else min(top_k, u_first.shape[1], u_second.shape[1])
    if k <= 0:
        return 0.0
    prod = u_first[:, :k].T @ u_second[:, :k]
    return float(np.sum(prod ** 2) / float(k))


def subspace_sin_theta_norm(u_ref: np.ndarray, u_hat: np.ndarray, top_k: Optional[int] = None) -> float:
    """Spectral `||sin Theta(U_ref, U_hat)||_2` (Davis-Kahan stability check)."""
    k = min(u_ref.shape[1], u_hat.shape[1]) if top_k is None else min(top_k, u_ref.shape[1], u_hat.shape[1])
    if k <= 0:
        return 0.0
    cos_vals = np.linalg.svd(u_ref[:, :k].T @ u_hat[:, :k], compute_uv=False)
    min_cos = float(np.clip(np.min(cos_vals), 0.0, 1.0))
    return float(math.sqrt(max(0.0, 1.0 - min_cos ** 2)))


def project_adapter_rank1(
    lora_b: np.ndarray,
    lora_a: np.ndarray,
    keep_top1: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project adapter `(B, A)` onto its rank-1 component `Delta_W^{(1)}` or tail `Delta_W_{>=2}`."""
    sigmas, u_mat, v_mat = fast_qr_svd(lora_b, lora_a, scale=1.0, compute_vectors=True)
    assert u_mat is not None and v_mat is not None
    r = lora_b.shape[1]
    b_new = np.zeros_like(lora_b, dtype=lora_b.dtype)
    a_new = np.zeros_like(lora_a, dtype=lora_a.dtype)

    indices = [0] if keep_top1 else list(range(1, len(sigmas)))
    for idx in indices:
        if idx < r and sigmas[idx] > 1e-12:
            rt_s = math.sqrt(float(sigmas[idx]))
            b_new[:, idx] = (u_mat[:, idx] * rt_s).astype(lora_b.dtype)
            a_new[idx, :] = (v_mat[:, idx] * rt_s).astype(lora_a.dtype)
    return b_new, a_new


@dataclass(frozen=True)
class AdapterSVDStats:
    module_name: str
    layer_idx: int
    is_global_attention: bool
    rank: int
    erank: float
    normalized_erank: float
    rank1_ratio: float
    frobenius_norm: float
    sigmas: Tuple[float, ...]


@dataclass(frozen=True)
class LayerGroupSpectralSummary:
    mean_erank_all: float
    mean_erank_global: float
    mean_erank_local: float
    global_to_local_ratio: float
    mean_rank1_ratio: float
    per_module: Tuple[AdapterSVDStats, ...]


def analyze_adapter_checkpoint(
    adapters: Mapping[str, Tuple[np.ndarray, np.ndarray]],
    alpha: float = 16.0,
    total_layers: int = 48,
) -> LayerGroupSpectralSummary:
    """Compute layerwise spectral geometry partitioned into Local Sliding vs. Global Routing layers."""
    stats_list: List[AdapterSVDStats] = []
    global_eranks: List[float] = []
    local_eranks: List[float] = []
    r1_ratios: List[float] = []

    for mod_name, (b_mat, a_mat) in sorted(adapters.items()):
        r = int(b_mat.shape[1])
        scale = float(alpha) / math.sqrt(max(r, 1))
        sigmas, _, _ = fast_qr_svd(b_mat, a_mat, scale=scale, compute_vectors=False)
        er = roy_vetterli_erank(sigmas)
        r1 = rank1_energy_ratio(sigmas)
        frob = float(np.linalg.norm(sigmas))
        l_idx = parse_layer_index(mod_name)
        if l_idx is None:
            l_idx = 0
        is_glob = is_gemma4_global_layer(l_idx, total_layers=total_layers)

        if is_glob:
            global_eranks.append(er)
        else:
            local_eranks.append(er)
        r1_ratios.append(r1)

        stats_list.append(
            AdapterSVDStats(
                module_name=mod_name,
                layer_idx=l_idx,
                is_global_attention=is_glob,
                rank=r,
                erank=er,
                normalized_erank=er / float(max(r, 1)),
                rank1_ratio=r1,
                frobenius_norm=frob,
                sigmas=tuple(float(x) for x in sigmas),
            )
        )

    m_glob = float(np.mean(global_eranks)) if global_eranks else 0.0
    m_loc = float(np.mean(local_eranks)) if local_eranks else 0.0
    m_all = float(np.mean([s.erank for s in stats_list])) if stats_list else 0.0
    ratio = m_glob / m_loc if m_loc > 1e-9 else 1.0

    return LayerGroupSpectralSummary(
        mean_erank_all=m_all,
        mean_erank_global=m_glob,
        mean_erank_local=m_loc,
        global_to_local_ratio=ratio,
        mean_rank1_ratio=float(np.mean(r1_ratios)) if r1_ratios else 0.0,
        per_module=tuple(stats_list),
    )
