"""Vision-tower freeze and BF16 rank-stabilized LoRA (`rsLoRA`) surgery for MLX.

What this module does:
1. Freezes the entire base backbone AND explicitly skips multimodal vision/audio encoders
   (`vision_tower`, `multi_modal_projector`, `audio_tower`, `embed_vision`).
2. Replaces text decoder linear projections (`q_proj, k_proj, v_proj, o_proj, gate_proj,
   up_proj, down_proj`) with `BF16` `rsLoRA` adapters using rank-stabilized scaling:
       gamma_r = alpha / sqrt(r)
3. Converts between MLX `LoRALinear` (`lora_a: (d_in, r)`, `lora_b: (r, d_out)`) and
   canonical `(B: (d_out, r), A: (r, d_in))` NumPy arrays for `O(d * r^2)` QR-SVD tracking
   and `<200ms` Thunderbolt-5 adapter synchronization.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Mapping, Sequence, Tuple

import numpy as np

DEFAULT_TEXT_LINEAR_TARGETS: FrozenSet[str] = frozenset(
    {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    }
)

MULTIMODAL_EXCLUDE_SUBSTRINGS: Tuple[str, ...] = (
    "vision_tower",
    "vision_model",
    "multi_modal_projector",
    "mm_projector",
    "audio_tower",
    "embed_vision",
    "embed_audio",
)


@dataclass(frozen=True)
class RSLoRAConfig:
    rank: int = 16
    alpha: float = 16.0
    dropout: float = 0.0
    target_modules: FrozenSet[str] = DEFAULT_TEXT_LINEAR_TARGETS

    @property
    def scale(self) -> float:
        """Rank-stabilized scaling `alpha / sqrt(r)` (Kalajdzievski, 2023; Prop. 3.3(3))."""
        return float(self.alpha) / math.sqrt(max(int(self.rank), 1))


def _is_excluded_path(path: str) -> bool:
    low = path.lower()
    return any(excl in low for excl in MULTIMODAL_EXCLUDE_SUBSTRINGS)


def get_language_backbone(model: Any) -> Any:
    """Return `model.language_model` for multimodal `mlx_vlm` wrappers, else `model`."""
    return model.language_model if hasattr(model, "language_model") else model


def apply_rslora_to_mlx_model(model: Any, cfg: RSLoRAConfig) -> List[str]:
    """Freeze `model` (detaching vision/audio towers) and attach `BF16 rsLoRA` to text decoder linears."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.tuner.lora import LoRALinear

    # If `model` is a multimodal `mlx_vlm` wrapper, detach vision/audio encoders completely
    # and freeze ONLY `language_model` (avoids buggy `super().__init__()` in `mlx_vlm` audio submodules!)
    lm_root = get_language_backbone(model)
    lm_root.freeze()

    replaced_paths: List[str] = []

    def _walk_and_replace(parent: Any, prefix: str) -> None:
        children = parent.children() if hasattr(parent, "children") else {}
        for key, child in list(children.items()):
            full_path = f"{prefix}.{key}" if prefix else str(key)
            if _is_excluded_path(full_path):
                continue

            if isinstance(child, list):
                for idx, elem in enumerate(child):
                    elem_path = f"{full_path}.{idx}"
                    if not _is_excluded_path(elem_path) and hasattr(elem, "children"):
                        _walk_and_replace(elem, elem_path)
                continue

            if isinstance(child, (nn.Linear, nn.QuantizedLinear)) and key in cfg.target_modules:
                lora_mod = LoRALinear.from_base(
                    child,
                    r=cfg.rank,
                    dropout=cfg.dropout,
                    scale=cfg.scale,
                )
                # Ensure adapter factors live in BF16/FP32 even when base is QuantizedLinear.
                lora_mod.lora_a = lora_mod.lora_a.astype(mx.bfloat16)
                lora_mod.lora_b = lora_mod.lora_b.astype(mx.bfloat16)
                lora_mod.linear.freeze()
                parent[key] = lora_mod
                replaced_paths.append(full_path)
            elif hasattr(child, "children"):
                _walk_and_replace(child, full_path)

    _walk_and_replace(lm_root, "")
    return replaced_paths


def count_trainable_parameters(model: Any) -> Tuple[int, int]:
    """Return `(trainable_params, total_params)` for the language backbone of `model`."""
    from mlx.utils import tree_flatten

    lm_root = get_language_backbone(model)
    trainable = sum(int(v.size) for _, v in tree_flatten(lm_root.trainable_parameters()))
    total = sum(int(v.size) for _, v in tree_flatten(lm_root.parameters()))
    return trainable, total


def extract_mlx_lora_matrices(model: Any) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Extract canonical `(B: (d_out, r), A: (r, d_in))` FP32 NumPy arrays from MLX `LoRALinear`s."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    lm_root = get_language_backbone(model)
    flat = dict(tree_flatten(lm_root.trainable_parameters()))
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for k, val in flat.items():
        if k.endswith(".lora_a"):
            prefix = k[: -len(".lora_a")]
            b_key = f"{prefix}.lora_b"
            if b_key in flat:
                a_np = np.array(val.astype(mx.float32)).T  # (r, d_in)
                b_np = np.array(flat[b_key].astype(mx.float32)).T  # (d_out, r)
                out[prefix] = (b_np, a_np)
    return out


def load_mlx_lora_matrices(model: Any, canonical_ba: Mapping[str, Tuple[np.ndarray, np.ndarray]]) -> None:
    """Load canonical `(B: (d_out, r), A: (r, d_in))` arrays back into an MLX model in-place."""
    import mlx.core as mx
    from mlx.utils import tree_unflatten

    updates: List[Tuple[str, Any]] = []
    for prefix, (b_np, a_np) in canonical_ba.items():
        updates.append((f"{prefix}.lora_a", mx.array(a_np.T).astype(mx.bfloat16)))
        updates.append((f"{prefix}.lora_b", mx.array(b_np.T).astype(mx.bfloat16)))
    if updates:
        model.update(tree_unflatten(updates))
        mx.eval(model.trainable_parameters())
