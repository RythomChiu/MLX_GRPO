# The objective, line by line

Notation: a group of `G` rollouts for one prompt, reward `R_i ∈ {0,1}`,
log-probabilities under the current policy `π_θ`, the behaviour policy `π_old`
and a frozen reference `π_ref`. `m_{i,t}` is the loss mask.

## 1. Advantage

```text
A_i = R_i − (1/G) Σ_j R_j
```

No division by the group standard deviation. If `R_i` is Bernoulli with success
probability `p`, then `std(R) = sqrt(p(1-p))` and dividing by it multiplies every
gradient from that prompt by `1/std(R)`. Relative to a prompt at `p = 0.5`, the
effective step size becomes

```text
0.5 / sqrt(p(1-p))
```

which is `5.03×` at `p = 0.99` and `2.29×` at `p = 0.95`. The objective never
asked for that weighting, so the implementation does not apply it.

If `Var(R) = 0`, the group carries no signal: return zeros and report the skip.
Dividing by `1e-8` instead turns a zero-variance group into an arbitrarily large
step.

## 2. Constant length normalizer

```text
L = Σ_{i,t} [ −(surrogate_{i,t} − β · k3_{i,t}) · m_{i,t} ] / (N · L_NORM)
```

`L_NORM` is a fixed constant, not the number of tokens produced. Normalizing by
the produced length couples the update weight to response length; a constant
normalizer leaves length as something the reward alone decides.

## 3. Asymmetric clip

```text
ratio_{i,t} = exp(clip(log π_θ − log π_old, −10, +10))
surrogate   = min(ratio · A, clip(ratio, 1 − ε_low, 1 + ε_high) · A)
```

Default `ε_low = 0.20`, `ε_high = 0.28`. The trust region is deliberately
asymmetric: the upper bound is looser so that a rare, correct deviation is not
clipped away at the same rate as a wrong one.

## 4. Non-negative k3 KL

```text
Δ       = clip(log π_ref − log π_θ, −6, +6)
k3      = exp(Δ) − Δ − 1
```

`k3 ≥ 0` for every input and equals zero only when the two policies agree at that
token. The naive estimator `−log(π_θ / π_ref)` is unbounded below and can be made
arbitrarily negative by a collapsed policy, which is the opposite of a penalty.

## 5. Token mask

`m_{i,t} = 0` for the prompt, for environment state tokens, and for a forced
first token. Only tokens the policy actually chose and that carry reward
information contribute. The prompt is context, not a target.

## What is deliberately absent

- No benchmark result is included anywhere in this repository.
- No claim is made that this objective trains faster, further or better than
  another implementation. The claim is narrower: each term above is implemented
  as written, and a test fails if it drifts.
- No citation is required to read this: the formulations are the standard public
  ones they are named after.
