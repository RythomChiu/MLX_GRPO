"""A small causal transformer used to verify GRPO without downloading weights.

The cache stores keys and values per layer. A group of rollouts prefills the
prompt once and forks that cache, so the prompt is not forwarded N times.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np


def _require_mlx():
    try:
        import mlx.core as mx
        import mlx.nn as nn
    except ImportError as exc:
        raise ImportError(
            "MLX is not installed. On this laptop: python3 -m venv .venv && "
            ".venv/bin/pip install mlx"
        ) from exc
    return mx, nn


class TinyLM:
    """Created in `__init__` after MLX imports, so the package still imports without it."""

    def __init__(self, vocab: int = 16, dim: int = 64, n_layers: int = 2, n_heads: int = 4, max_len: int = 64):
        mx, nn = _require_mlx()
        if dim % n_heads != 0:
            raise ValueError("dim must be divisible by n_heads")
        self.vocab = int(vocab)
        self.dim = int(dim)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.max_len = int(max_len)
        self._nn = nn
        self._mx = mx

        class Attention(nn.Module):
            def __init__(self):
                super().__init__()
                self.qkv = nn.Linear(dim, 3 * dim, bias=False)
                self.proj = nn.Linear(dim, dim, bias=False)
                self.heads = n_heads
                self.head_dim = dim // n_heads

            def __call__(self, x, cache):
                b, t, _ = x.shape
                q, k, v = mx.split(self.qkv(x), 3, axis=-1)
                h, hd = self.heads, self.head_dim
                q = q.reshape(b, t, h, hd).transpose(0, 2, 1, 3)
                k = k.reshape(b, t, h, hd).transpose(0, 2, 1, 3)
                v = v.reshape(b, t, h, hd).transpose(0, 2, 1, 3)
                offset = 0
                if cache is not None:
                    offset = int(cache[0].shape[2])
                    k = mx.concatenate([cache[0], k], axis=2)
                    v = mx.concatenate([cache[1], v], axis=2)
                scores = (q @ k.transpose(0, 1, 3, 2)) * (1.0 / math.sqrt(hd))
                q_pos = mx.arange(offset, offset + t)
                k_pos = mx.arange(k.shape[2])
                causal = q_pos[:, None] < k_pos[None, :]
                scores = mx.where(causal, mx.array(-1e9, scores.dtype), scores)
                weight = mx.softmax(scores, axis=-1)
                y = (weight @ v).transpose(0, 2, 1, 3).reshape(b, t, dim)
                return self.proj(y), (k, v)

        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.attn = Attention()
                self.n1 = nn.RMSNorm(dim)
                self.n2 = nn.RMSNorm(dim)
                self.fc1 = nn.Linear(dim, 4 * dim, bias=False)
                self.fc2 = nn.Linear(4 * dim, dim, bias=False)

            def __call__(self, x, cache):
                h, cache = self.attn(self.n1(x), cache)
                x = x + h
                x = x + self.fc2(nn.gelu(self.fc1(self.n2(x))))
                return x, cache

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = nn.Embedding(vocab, dim)
                self.blocks = [Block() for _ in range(n_layers)]
                self.norm = nn.RMSNorm(dim)
                self.head = nn.Linear(dim, vocab, bias=False)

            def __call__(self, ids, cache=None):
                x = self.embed(ids)
                nxt: List = []
                for i, block in enumerate(self.blocks):
                    layer_cache = None if cache is None else cache[i]
                    x, layer_cache = block(x, layer_cache)
                    nxt.append(layer_cache)
                return self.head(self.norm(x)), nxt

        self.model = Model()

    def logits(self, ids, cache=None):
        return self.model(ids, cache)

    def parameters(self):
        return self.model.parameters()

    def copy_weights_from(self, other: "TinyLM") -> None:
        """Hard copy. The frozen reference policy is not an alias of the learner."""
        mx = self._mx
        from mlx.utils import tree_flatten, tree_unflatten

        flat = []
        for key, value in tree_flatten(other.parameters()):
            flat.append((key, mx.array(np.array(value))))
        self.model.update(tree_unflatten(flat))
        mx.eval(self.parameters())


Cache = List[Tuple[object, object]]


def fork_cache(cache: Optional[Cache]) -> Optional[Cache]:
    """A real copy. Later rollouts must not write into the shared prefill."""
    if cache is None:
        return None
    mx, _ = _require_mlx()
    forked = []
    for key, value in cache:
        forked.append((mx.array(np.array(key)), mx.array(np.array(value))))
    return forked


def prefill(model: TinyLM, prompt: Sequence[int]):
    mx = model._mx
    ids = mx.array([list(prompt)], dtype=mx.int32)
    logits, cache = model.logits(ids, None)
    mx.eval(logits, cache)
    return logits, cache


def sample_token(logits_row, temperature: float):
    mx, _ = _require_mlx()
    row = logits_row.astype(mx.float32)
    if temperature <= 0:
        tok = mx.argmax(row, axis=-1)
    else:
        tok = mx.random.categorical(row / float(temperature))
    mx.eval(tok)
    return tok


def token_logprob(logits_row, token: int) -> float:
    mx, _ = _require_mlx()
    row = logits_row.astype(mx.float32)
    logp = row - mx.logsumexp(row, axis=-1)
    value = logp[int(token)]
    mx.eval(value)
    return float(value.item())


def generate(
    model: TinyLM,
    prompt: Sequence[int],
    *,
    max_new: int,
    temperature: float,
    eos: int,
    cache=None,
    group: int = 1,
) -> List[dict]:
    """Sample `group` completions. The prompt is prefilled once, then forked."""
    mx = model._mx
    if cache is None:
        logits, cache = prefill(model, prompt)
    else:
        logits, cache = model.logits(mx.array([list(prompt)], dtype=mx.int32), cache)
        mx.eval(logits)
    first = logits[:, -1, :]
    rollouts = []
    for _ in range(group):
        local = fork_cache(cache)
        row = first
        tokens = list(prompt)
        chosen_logps: List[float] = []
        for _step in range(max_new):
            tok = int(sample_token(row[0], temperature).item())
            chosen_logps.append(token_logprob(row[0], tok))
            tokens.append(tok)
            if tok == eos:
                break
            step_logits, local = model.logits(mx.array([[tok]], dtype=mx.int32), local)
            mx.eval(step_logits)
            row = step_logits[:, -1, :]
        rollouts.append({"tokens": tokens, "sample_logps": chosen_logps})
    return rollouts
