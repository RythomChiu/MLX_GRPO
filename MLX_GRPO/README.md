# mlx-rlvr

Dr. GRPO on Apple MLX, with the update written out in full.

The advantage is the reward minus the group mean. A group whose rewards are all equal is skipped, and its gradient stays zero. The denominator is a constant, not the length of the completion. The probability ratio is clipped to `[0.80, 1.28]`. The KL term is the non-negative k3 estimator against a frozen copy of the same backbone. Prompt tokens are masked out of the loss. A non-finite loss does not change the weights.

One command trains a LoRA from a JSONL file. The same update also runs on a tiny model with no download.

Several adapters can share one frozen matrix. Each row of a batch uses one adapter. A loss on that row does not change the other adapters, and an optimizer step for one adapter does not decay the others.

```python
advantage = reward - reward.mean()          # group mean only; a tied group is skipped
loss = -(surrogate - beta * k3_kl) * mask   # asymmetric clip, non-negative KL, prompt masked
loss = loss.sum() / (n_samples * L_NORM)    # denominator does not depend on response length
```

A non-finite loss or gradient is discarded. The weights move only after that check.

---

## What you can run

| You have | Command | What you get |
|---|---|---|
| Nothing but this repo | `python -m mlx_rlvr tiny --steps 60` | A tiny causal model trained on a copy task. No download. |
| An MLX model directory and a JSONL file | `python -m mlx_rlvr train ...` | LoRA training. Writes `adapters.safetensors`, `adapter_config.json`, and `train.jsonl`. |
| One prompt, for a short look | `python -m mlx_rlvr lm --model DIR --steps 3` | The same LoRA update on a single built-in prompt. |

JSONL rows are `{"prompt": "...", "answer": "..."}`.

- `exact`: 1 when the completion matches the answer, 0.4 when the answer only occurs inside a longer completion, 0 otherwise.
- `contains`: 1 when the answer occurs, 0 otherwise.

```console
$ python3 -m venv .venv && .venv/bin/pip install -e ".[mlx]"
$ .venv/bin/python -m mlx_lm convert \
    --hf-path /path/to/hf-model \
    --mlx-path ~/models/my-model-mlx --dtype bfloat16
$ .venv/bin/python -m mlx_rlvr train \
    --model ~/models/my-model-mlx \
    --data examples/secret.jsonl \
    --reward exact \
    --steps 20 --group 4 --temperature 1.0 \
    --output runs/secret
```

The trainer keeps the base weights frozen and learns a LoRA on the last few layers (default rank 8, 4 layers, scale 8). The reference policy is that same backbone with the LoRA scale set to 0, so the base is not stored twice. Qwen3.5's gated-delta path has no backward in inference mode; the trainer switches the model to training mode, which uses the differentiable implementation.

Groups whose rewards are all equal are skipped. That includes a group that is entirely correct.

---

## The update

| Term | What the code does |
|---|---|
| Advantage | `A_i = R_i − mean(R)`. There is no division by the group standard deviation. For a Bernoulli reward, that division would scale a prompt's step by `0.5 / sqrt(p(1-p))`, which is 5.03 at `p = 0.99` and 1 at `p = 0.50`. |
| Tied group | Variance below `1e-10` returns zero advantage and the step is logged as skipped. |
| Denominator | `group_size × l_norm`. `l_norm` is a constant (the generation cap in the train command). |
| Clip | `ratio` is clipped to `[1 − 0.20, 1 + 0.28]`. |
| KL | `exp(Δ) − Δ − 1` with `Δ = log π_ref − log π_θ`, clipped to `[-6, 6]`. The value is at least 0. |
| Mask | Prompt tokens are 0 in the loss mask. Padding is 0. |
| Step limit | Global gradient norm is clipped to 1. |

`python tools/advantage_weight_check.py` prints the standard-deviation table above. It uses arithmetic only.

---

## Also in the package

These modules are imported by the tests. They are not what `train` runs.

| Module | Role |
|---|---|
| `advantage.py`, `objective.py` | The terms above. NumPy, plus an MLX twin of the token loss. |
| `spectra.py` | Singular values of a LoRA factor pair `B @ A` without forming the dense matrix. Effective rank, rank-1 energy, Grassmann overlap, Davis–Kahan angle. |
| `lora.py` | Attach rank-stabilized LoRA and skip vision and audio modules. |
| `adapters.py` | Research routing for more than one adapter on one backbone. |
| `arms.py` | The checked version of that idea: one frozen linear map, one LoRA per arm, a row index selects the arm. |
| `tiny.py`, `trainer.py` | The no-download trainer. Prompt prefill is forked across the group. |

---

## A 30-minute check

On 4 December 2026, on a MacBook Pro (M2 Pro, 16 GB), `Qwen3.5-0.8B` in MLX bfloat16 ran for 30.0 minutes. Each step asked for a new 4-character code. Group size 4, at most 8 new tokens, temperature 1.1, `exact` reward.

| | |
|---|---|
| Steps | 2,876 |
| Updates applied | 104 |
| Groups skipped | 2,772 |
| LoRA tensors whose first value changed | 62 |
| Mean reward, first tenth of steps | 0.30 |
| Mean reward, last tenth of steps | 0.53 |

Every step satisfied the checks in `tools/soak_grpo.py`: reward stayed in `[0, 1]`, a skipped group had zero loss and zero gradient, an applied update had an on-policy ratio of 1 and a non-negative KL, and the run changed LoRA weights. The log is `runs/soak30/summary.json`. This is a check of those rules on this machine, not a quality score for the model.

`tests/run_all.py` currently reports `25 passed, 0 failed`. Seven of the tests need MLX. The rest need NumPy.

---

## Limits

- The train command is GRPO with one LoRA. Several arms on one frozen matrix are in `arms.py`, with tests, and are not wired into that command.
- Generation length, group size, and temperature are yours to set. A tied group, including one that is entirely right, does not produce an update.
- No throughput number is stated here.

## License

Apache-2.0.
