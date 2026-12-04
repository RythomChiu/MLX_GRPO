"""A faithful PPO-clipped RLVR objective for Apple MLX.

Importing this package needs only NumPy. The MLX training path lives in
`mlx_rlvr.objective.token_objective_mlx` and imports MLX lazily.
"""
from mlx_rlvr.advantage import (
    DrGRPOConfig,
    RolloutSample,
    collate_rollout_group,
    compute_dr_grpo_advantages,
    k3_kl_estimator_np,
)
from mlx_rlvr.objective import (
    constant_denominator,
    token_objective_mlx,
    token_objective_np,
)
from mlx_rlvr.spectra import (
    fast_qr_svd,
    grassmann_subspace_overlap,
    project_adapter_rank1,
    rank1_energy_ratio,
    roy_vetterli_erank,
    subspace_sin_theta_norm,
)

__version__ = "0.0.2"

__all__ = [
    "DrGRPOConfig",
    "RolloutSample",
    "collate_rollout_group",
    "compute_dr_grpo_advantages",
    "k3_kl_estimator_np",
    "constant_denominator",
    "token_objective_np",
    "token_objective_mlx",
    "fast_qr_svd",
    "roy_vetterli_erank",
    "rank1_energy_ratio",
    "grassmann_subspace_overlap",
    "subspace_sin_theta_norm",
    "project_adapter_rank1",
]
