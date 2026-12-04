"""Several adapters on one frozen linear map, with no cross-talk.

A row of a batch names the adapter it uses. The output of a mixed batch matches
the output of running each adapter on its own rows. A loss computed from one
adapter's rows has a zero gradient for every other adapter, and an optimizer
step for one adapter does not change the others, including under weight decay.
"""
from __future__ import annotations

from typing import Dict, Iterable, Sequence

import numpy as np


def _mlx():
    import mlx.core as mx
    import mlx.nn as nn

    return mx, nn


class ArmLinear:
    """Frozen base plus one LoRA for each name in `arms`."""

    def __init__(self, in_dims: int, out_dims: int, arms: Sequence[str], rank: int = 4, scale: float = 1.0, seed: int = 0):
        mx, nn = _mlx()
        if rank <= 0:
            raise ValueError("rank must be positive")
        if len(arms) < 2:
            raise ValueError("at least two arms")
        self.names = tuple(arms)
        self.scale = float(scale)
        self.rank = int(rank)
        mx.random.seed(seed)

        class Layer(nn.Module):
            def __init__(self):
                super().__init__()
                self.base = nn.Linear(in_dims, out_dims, bias=False)
                self.base.freeze()
                for name in arms:
                    setattr(
                        self,
                        f"a_{name}",
                        mx.random.uniform(low=-0.05, high=0.05, shape=(in_dims, rank)),
                    )
                    setattr(
                        self,
                        f"b_{name}",
                        mx.random.uniform(low=-0.05, high=0.05, shape=(rank, out_dims)),
                    )

            def __call__(self, x, arm_index):
                y = self.base(x)
                deltas = []
                for name in arms:
                    a = getattr(self, f"a_{name}")
                    b = getattr(self, f"b_{name}")
                    deltas.append((x @ a) @ b)
                stacked = mx.stack(deltas, axis=0)
                index = arm_index.astype(mx.int32).reshape(1, -1, 1)
                picked = mx.take_along_axis(stacked, index, axis=0)[0]
                return y + scale * picked

        self.layer = Layer()
        mx.eval(self.layer.parameters())

    def __call__(self, x, arm_index):
        return self.layer(x, arm_index)

    def keys(self, name: str) -> tuple[str, str]:
        if name not in self.names:
            raise KeyError(name)
        return f"a_{name}", f"b_{name}"


class ArmAdam:
    """AdamW whose state is stored per arm, so a step cannot decay another arm."""

    def __init__(self, learning_rate: float = 1e-2, weight_decay: float = 0.0):
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self._m: Dict[str, Dict[str, object]] = {}
        self._v: Dict[str, Dict[str, object]] = {}
        self._t: Dict[str, int] = {}

    def step(self, arm: ArmLinear, name: str, grads) -> None:
        mx, _ = _mlx()
        from mlx.utils import tree_flatten, tree_unflatten

        flat = dict(tree_flatten(grads))
        moment = self._m.setdefault(name, {})
        second = self._v.setdefault(name, {})
        self._t[name] = self._t.get(name, 0) + 1
        t = self._t[name]
        updates = []
        params = dict(tree_flatten(arm.layer.parameters()))
        for key in arm.keys(name):
            grad = flat[key]
            param = params[key]
            m = moment.get(key)
            v = second.get(key)
            m = grad if m is None else 0.9 * m + 0.1 * grad
            v = grad * grad if v is None else 0.999 * v + 0.001 * grad * grad
            moment[key] = m
            second[key] = v
            mhat = m / (1 - 0.9**t)
            vhat = v / (1 - 0.999**t)
            new = param * (1 - self.learning_rate * self.weight_decay) - self.learning_rate * mhat / (mx.sqrt(vhat) + 1e-8)
            updates.append((key, new))
        arm.layer.update(tree_unflatten(updates))
        mx.eval(arm.layer.parameters())


def loss_and_grads(arm: ArmLinear, x, arm_index, rows: Iterable[int]):
    """Sum of outputs on `rows`. Other rows do not contribute."""
    mx, nn = _mlx()
    rows = list(rows)

    def loss(layer, x, arm_index):
        y = layer(x, arm_index)
        return mx.sum(y[rows])

    grad_fn = nn.value_and_grad(arm.layer, loss)
    value, grads = grad_fn(arm.layer, x, arm_index)
    mx.eval(value, grads)
    return value, grads


def grad_is_zero(grads, key: str) -> bool:
    from mlx.utils import tree_flatten

    flat = dict(tree_flatten(grads))
    return bool(np.all(np.array(flat[key]) == 0))


def snapshot(arm: ArmLinear, name: str) -> Dict[str, np.ndarray]:
    from mlx.utils import tree_flatten

    flat = dict(tree_flatten(arm.layer.parameters()))
    return {key: np.array(flat[key]) for key in arm.keys(name)}
