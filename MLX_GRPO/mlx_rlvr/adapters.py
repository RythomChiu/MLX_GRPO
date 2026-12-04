"""Leak-Proof Dual-Experiment Shared-Backbone `rsLoRA` (`MultiAdapterLoRALinear`).

Executes two strictly isolated continual RLVR experiments simultaneously on one frozen
BF16 backbone (`W_0`, 15 GB):
- Experiment 0 (`single`): Single-Trail RLVR (`8` parallel threads, own curriculum,
  own stratified replay pool, own `AdamW` optimizer, FP32 `(lora_a_single, lora_b_single)`
  weights of full rank `r`).
- Experiment 1 (`dual`): Split-Subspace Dual-Trail RLVR (`8` parallel threads = `4` Untagged
  Reliable Anchor + `4` Shortcut Hunter, own curriculum, own stratified replay pool, own
  `AdamW` optimizer, explicitly separated FP32 `(lora_a_dual_rel, lora_b_dual_rel)` of rank `r/2`
  and `(lora_a_dual_short, lora_b_dual_short)` of rank `r/2`).

Explicitly separating `dual_rel` and `dual_short` as distinct module parameters guarantees:
1. Zero `AdamW` momentum bleed (`0.9^k * m == 0`) and zero weight-decay drift on `dual_short`
   during steps where no dominant shortcut fired (`include_dual_short=False`).
2. Full 24-bit FP32 mantissa updates at `lr = 3e-6` (`||dA|| > 0`, eliminating BF16 ULP underflow)
   while keeping all matmuls in fast `bfloat16` (`x.dtype`).
3. Exact canonical `(B: (d_out, r), A: (r, d_in))` `.npz` export for zero-overhead linear fold-in
   at untagged test time (`W_0 x + d_rel(x) + d_short(x)`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from mlx_rlvr.lora import (
    RSLoRAConfig,
    _is_excluded_path,
    get_language_backbone,
)


@dataclass
class MultiAdapterRouteState:
    mode: str = "ref"  # "ref" | "single" | "dual" | "split_decode"
    dual_subspace: str = "full"  # "full" | "dual_rel" | "dual_short" | "dual_rel_freeze_short"
    generator: Any = None
    uid_to_arm: Dict[int, int] = field(default_factory=dict)
    uid_to_dual_rel_only: Dict[int, bool] = field(default_factory=dict)
    in_flight_split_uids: List[int] = field(default_factory=list)
    current_arm_mask: Any = None
    current_rel_mask: Any = None


ROUTE_STATE = MultiAdapterRouteState()


def attach_split_generator_hooks(gen: Any) -> None:
    """Hook `PromptProcessingBatch.split` so `GenerationBatch.__init__` sees exact split UIDs."""
    ROUTE_STATE.generator = gen
    ROUTE_STATE.in_flight_split_uids = []
    pb = getattr(gen, "_prompt_batch", None)
    if pb is not None and hasattr(pb, "split") and not getattr(pb, "_apex_split_hooked", False):
        orig_split = pb.split

        def _hooked_split(indices: Any) -> Any:
            sub_pb = orig_split(indices)
            ROUTE_STATE.in_flight_split_uids = list(getattr(sub_pb, "uids", []))
            return sub_pb

        pb.split = _hooked_split
        pb._apex_split_hooked = True


def detach_split_generator_hooks(gen: Any) -> None:
    """Break bound-method closure cycles and release KV-cache batch refs immediately on close."""
    pb = getattr(gen, "_prompt_batch", None)
    if pb is not None and hasattr(pb, "__dict__"):
        pb.__dict__.pop("split", None)
        pb.__dict__.pop("_apex_split_hooked", None)
    for attr in ("_prompt_batch", "_generation_batch"):
        if hasattr(gen, attr):
            try:
                setattr(gen, attr, None)
            except Exception:
                pass


def refresh_split_route_mask(batch_size: int) -> Any:
    """Resolve exact per-row arm ownership (`0` = Single, `1` = Dual) from live `BatchGenerator` UIDs."""
    import mlx.core as mx

    gen = ROUTE_STATE.generator
    uid_map = ROUTE_STATE.uid_to_arm
    rel_map = ROUTE_STATE.uid_to_dual_rel_only
    active_uids: Optional[List[int]] = None

    if gen is not None:
        gb = getattr(gen, "_generation_batch", None)
        pb = getattr(gen, "_prompt_batch", None)
        gb_uids = list(getattr(gb, "uids", [])) if gb is not None else []
        pb_uids = list(getattr(pb, "uids", [])) if pb is not None else []
        split_uids = list(ROUTE_STATE.in_flight_split_uids)
        if len(gb_uids) == batch_size and batch_size > 0:
            active_uids = gb_uids
            ROUTE_STATE.in_flight_split_uids = []
        elif len(split_uids) == batch_size and batch_size > 0:
            active_uids = split_uids
        elif len(pb_uids) == batch_size and batch_size > 0:
            active_uids = pb_uids

    if active_uids is None:
        raise RuntimeError(
            f"MultiAdapter split_decode batch_size={batch_size} did not match live generator UIDs"
        )

    arms = [int(uid_map[int(u)]) for u in active_uids]
    if rel_map:
        rels = [bool(rel_map.get(int(u), False)) for u in active_uids]
        ROUTE_STATE.current_rel_mask = (
            mx.array(rels, dtype=mx.bool_)[:, None, None] if any(rels) else None
        )
    else:
        ROUTE_STATE.current_rel_mask = None

    if all(a == 0 for a in arms):
        ROUTE_STATE.current_arm_mask = "all_single"
    elif all(a == 1 for a in arms):
        ROUTE_STATE.current_arm_mask = "all_dual"
    else:
        ROUTE_STATE.current_arm_mask = mx.array([a == 1 for a in arms], dtype=mx.bool_)[:, None, None]
    return ROUTE_STATE.current_arm_mask


def apply_dual_experiment_rslora(model: Any, cfg: RSLoRAConfig, init_seed: int = 20270123) -> List[str]:
    """Attach strictly isolated `(single, dual_rel + dual_short)` FP32-master `rsLoRA` adapters."""
    import mlx.core as mx
    import mlx.nn as nn

    if int(cfg.rank) < 2 or int(cfg.rank) % 2 != 0:
        raise ValueError(f"Dual split-subspace rank must be an even integer >= 2, got {cfg.rank}")

    class MultiAdapterLoRALinear(nn.Module):
        def __init__(
            self,
            base_linear: Any,
            rank: int,
            scale: float,
            a_init_np: np.ndarray,
            is_entry_module: bool = False,
        ) -> None:
            super().__init__()
            self.linear = base_linear
            self.rank = int(rank)
            self.half_rank = int(rank) // 2
            self.scale = float(scale)
            self.is_entry_module = bool(is_entry_module)
            out_w = base_linear.weight
            d_out = int(out_w.shape[0])
            h = self.half_rank

            # Identical Step-0 FP32 master initialization across both arms (`r` vs `r/2 + r/2 = r`)
            a_mx = mx.array(a_init_np, dtype=mx.float32)
            self.lora_a_single = mx.array(a_mx)
            self.lora_b_single = mx.zeros((rank, d_out), dtype=mx.float32)

            self.lora_a_dual_rel = mx.array(a_mx[:, :h])
            self.lora_b_dual_rel = mx.zeros((h, d_out), dtype=mx.float32)
            self.lora_a_dual_short = mx.array(a_mx[:, h:])
            self.lora_b_dual_short = mx.zeros((h, d_out), dtype=mx.float32)
            self.linear.freeze()

        def _dual_delta(self, x: Any, sub_mode: str, rel_mask: Any = None) -> Any:
            import mlx.core as mx

            dt = x.dtype
            d_rel = (
                self.scale
                * ((x @ self.lora_a_dual_rel.astype(dt)) @ self.lora_b_dual_rel.astype(dt))
            ).astype(dt)
            if sub_mode == "dual_rel":
                return d_rel
            d_short = (
                self.scale
                * ((x @ self.lora_a_dual_short.astype(dt)) @ self.lora_b_dual_short.astype(dt))
            ).astype(dt)
            if sub_mode == "dual_short":
                return mx.stop_gradient(d_rel) + d_short
            if sub_mode == "dual_rel_freeze_short":
                return d_rel + mx.stop_gradient(d_short)
            if rel_mask is not None:
                return mx.where(rel_mask, d_rel, d_rel + d_short)
            return d_rel + d_short

        def __call__(self, x: Any) -> Any:
            import mlx.core as mx

            y = self.linear(x)
            dt = x.dtype
            mode = ROUTE_STATE.mode
            if mode == "ref":
                return y
            if mode == "single":
                z = (x @ self.lora_a_single.astype(dt)) @ self.lora_b_single.astype(dt)
                return y + (self.scale * z).astype(dt)
            if mode == "dual":
                return y + self._dual_delta(x, ROUTE_STATE.dual_subspace)
            if mode == "split_decode":
                mask = ROUTE_STATE.current_arm_mask
                if (
                    self.is_entry_module
                    or mask is None
                    or (not isinstance(mask, str) and int(mask.shape[0]) != int(x.shape[0]))
                    or (
                        ROUTE_STATE.current_rel_mask is not None
                        and int(ROUTE_STATE.current_rel_mask.shape[0]) != int(x.shape[0])
                    )
                ):
                    mask = refresh_split_route_mask(int(x.shape[0]))
                if mask == "all_single":
                    z0 = (x @ self.lora_a_single.astype(dt)) @ self.lora_b_single.astype(dt)
                    return y + (self.scale * z0).astype(dt)
                if mask == "all_dual":
                    return y + self._dual_delta(x, "full", rel_mask=ROUTE_STATE.current_rel_mask)
                d0 = (self.scale * ((x @ self.lora_a_single.astype(dt)) @ self.lora_b_single.astype(dt))).astype(dt)
                d1 = self._dual_delta(x, "full", rel_mask=ROUTE_STATE.current_rel_mask)
                return y + mx.where(mask, d1, d0)
            raise ValueError(f"Unknown MultiAdapterRouteState.mode: {mode}")

    lm_root = get_language_backbone(model)
    lm_root.freeze()
    rng = np.random.default_rng(init_seed)
    replaced: List[str] = []

    def _walk(parent: Any, prefix: str) -> None:
        children = parent.children() if hasattr(parent, "children") else {}
        for key, child in list(children.items()):
            full_path = f"{prefix}.{key}" if prefix else str(key)
            if _is_excluded_path(full_path):
                continue
            if isinstance(child, list):
                for idx, elem in enumerate(child):
                    ep = f"{full_path}.{idx}"
                    if not _is_excluded_path(ep) and hasattr(elem, "children"):
                        _walk(elem, ep)
                continue
            if isinstance(child, (nn.Linear, nn.QuantizedLinear)) and key in cfg.target_modules:
                d_in = int(child.weight.shape[1])
                bound = 1.0 / math.sqrt(max(d_in, 1))
                a_init = rng.uniform(-bound, bound, size=(d_in, cfg.rank)).astype(np.float32)
                mod = MultiAdapterLoRALinear(
                    child,
                    rank=cfg.rank,
                    scale=cfg.scale,
                    a_init_np=a_init,
                    is_entry_module=(len(replaced) == 0),
                )
                parent[key] = mod
                replaced.append(full_path)
            elif hasattr(child, "children"):
                _walk(child, full_path)

    _walk(lm_root, "")
    mx.eval(lm_root.parameters())
    return replaced


def set_active_trainable_arm(model: Any, arm: str, include_dual_short: bool = True) -> None:
    """Freeze inactive parameters so `value_and_grad` & `AdamW` touch strictly the active subset.

    When `arm == 'dual'` and `include_dual_short == False`, `lora_*_dual_short` remain frozen,
    preventing `AdamW` momentum bleed (`0.9^k * m`) and weight decay on the shortcut subspace!
    """
    lm_root = get_language_backbone(model)

    def _visit(mod: Any) -> None:
        if hasattr(mod, "lora_a_single") and hasattr(mod, "lora_a_dual_rel"):
            mod.freeze()
            if arm == "single":
                mod.unfreeze(keys=["lora_a_single", "lora_b_single"], strict=False)
            elif arm == "dual":
                if include_dual_short:
                    mod.unfreeze(
                        keys=["lora_a_dual_rel", "lora_b_dual_rel", "lora_a_dual_short", "lora_b_dual_short"],
                        strict=False,
                    )
                else:
                    mod.unfreeze(keys=["lora_a_dual_rel", "lora_b_dual_rel"], strict=False)
            return
        children = mod.children() if hasattr(mod, "children") else {}
        for child in children.values():
            if isinstance(child, list):
                for elem in child:
                    _visit(elem)
            elif hasattr(child, "children"):
                _visit(child)

    _visit(lm_root)
    ROUTE_STATE.mode = arm


def extract_arm_lora_matrices(model: Any, arm: str) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Extract canonical `(B: (d_out, r), A: (r, d_in))` FP32 NumPy matrices for `arm` (`'single'` or `'dual'`)."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    lm_root = get_language_backbone(model)
    flat = dict(tree_flatten(lm_root.parameters()))
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    if arm == "single":
        a_suf = ".lora_a_single"
        for k, val in flat.items():
            if k.endswith(a_suf):
                prefix = k[: -len(a_suf)]
                b_key = f"{prefix}.lora_b_single"
                if b_key in flat:
                    a_np = np.array(val.astype(mx.float32)).T  # (r, d_in)
                    b_np = np.array(flat[b_key].astype(mx.float32)).T  # (d_out, r)
                    out[prefix] = (b_np, a_np)
    elif arm == "dual":
        a_suf = ".lora_a_dual_rel"
        for k, val in flat.items():
            if k.endswith(a_suf):
                prefix = k[: -len(a_suf)]
                a_sh_k = f"{prefix}.lora_a_dual_short"
                b_rel_k = f"{prefix}.lora_b_dual_rel"
                b_sh_k = f"{prefix}.lora_b_dual_short"
                if a_sh_k in flat and b_rel_k in flat and b_sh_k in flat:
                    a_rel = np.array(val.astype(mx.float32)).T  # (r/2, d_in)
                    a_sh = np.array(flat[a_sh_k].astype(mx.float32)).T  # (r/2, d_in)
                    b_rel = np.array(flat[b_rel_k].astype(mx.float32)).T  # (d_out, r/2)
                    b_sh = np.array(flat[b_sh_k].astype(mx.float32)).T  # (d_out, r/2)
                    a_np = np.concatenate([a_rel, a_sh], axis=0)  # (r, d_in)
                    b_np = np.concatenate([b_rel, b_sh], axis=1)  # (d_out, r)
                    out[prefix] = (b_np, a_np)
    else:
        raise ValueError(f"Unknown arm: {arm}")
    return out


def save_arm_adapter_npz(model: Any, arm: str, path: Any) -> None:
    mats = extract_arm_lora_matrices(model, arm)
    payload = {f"{name}.B": pair[0] for name, pair in mats.items()}
    payload.update({f"{name}.A": pair[1] for name, pair in mats.items()})
    np.savez(path, **payload)


def load_arm_adapter_npz(model: Any, arm: str, path: Any) -> None:
    import mlx.core as mx
    from mlx.utils import tree_unflatten

    npz = np.load(path)
    lm_root = get_language_backbone(model)
    updates = []
    for k in npz.files:
        if not k.endswith(".B"):
            continue
        prefix = k[:-2]
        b_np = npz[k]  # (d_out, r)
        a_np = npz[f"{prefix}.A"]  # (r, d_in)
        if arm == "single":
            updates.append((f"{prefix}.lora_a_single", mx.array(a_np.T, dtype=mx.float32)))
            updates.append((f"{prefix}.lora_b_single", mx.array(b_np.T, dtype=mx.float32)))
        elif arm == "dual":
            h = int(a_np.shape[0]) // 2
            updates.append((f"{prefix}.lora_a_dual_rel", mx.array(a_np[:h].T, dtype=mx.float32)))
            updates.append((f"{prefix}.lora_a_dual_short", mx.array(a_np[h:].T, dtype=mx.float32)))
            updates.append((f"{prefix}.lora_b_dual_rel", mx.array(b_np[:, :h].T, dtype=mx.float32)))
            updates.append((f"{prefix}.lora_b_dual_short", mx.array(b_np[:, h:].T, dtype=mx.float32)))
    if updates:
        lm_root.update(tree_unflatten(updates))
        mx.eval(lm_root.parameters())


def softly_orthogonalize_arm_halves(
    model: Any,
    arm: str = "dual",
    strength: float = 0.12,
    max_shortcut_to_rel_norm: float = 0.85,
) -> float:
    """Orthogonalize `lora_b_dual_short` against `lora_b_dual_rel` and bound its Frobenius norm."""
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten

    if arm != "dual":
        return 0.0
    rel_suf = ".lora_b_dual_rel"
    lm_root = get_language_backbone(model)
    flat = dict(tree_flatten(lm_root.parameters()))
    updates = []
    overlaps: List[float] = []
    for key, val in flat.items():
        if not key.endswith(rel_suf):
            continue
        prefix = key[: -len(rel_suf)]
        sh_key = f"{prefix}.lora_b_dual_short"
        if sh_key not in flat:
            continue
        b_norm = np.array(val.astype(mx.float32))  # (r/2, d_out)
        b_abn = np.array(flat[sh_key].astype(mx.float32))  # (r/2, d_out)
        norm_sq = float(np.sum(b_norm * b_norm))
        abn_sq = float(np.sum(b_abn * b_abn))
        if norm_sq <= 1e-12 or abn_sq <= 1e-12:
            continue
        q_mat, _ = np.linalg.qr(b_norm.T, mode="reduced")
        proj = (b_abn @ q_mat) @ q_mat.T
        overlaps.append(float(np.sum(proj * proj) / max(abn_sq, 1e-12)))
        b_abn_orth = b_abn - float(strength) * proj
        orth_norm = float(np.sqrt(np.sum(b_abn_orth * b_abn_orth)))
        rel_norm = float(np.sqrt(norm_sq))
        cap = float(max_shortcut_to_rel_norm) * rel_norm
        if orth_norm > cap and orth_norm > 1e-12:
            b_abn_orth = b_abn_orth * (cap / orth_norm)
        updates.append((sh_key, mx.array(b_abn_orth, dtype=mx.float32)))
    if updates:
        lm_root.update(tree_unflatten(updates))
        mx.eval(lm_root.parameters())
    return round(float(np.mean(overlaps)) if overlaps else 0.0, 4)
