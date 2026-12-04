"""Train a tiny model on a checkable copy task. No download, no Studio.

The prompt is one token `t`. The completion scores 1 only when it is `[t, eos]`.
Partial credit is the matching prefix, so a group is rarely zero-variance.

    .venv/bin/python -m mlx_rlvr.demo --steps 60
"""
from __future__ import annotations

import argparse

from mlx_rlvr.tiny import TinyLM
from mlx_rlvr.trainer import GRPOTrainer, TrainConfig, frozen_copy

EOS = 1
TASKS = (2, 3, 4, 5, 6)


def reward(prompt, completion) -> float:
    target = [int(prompt[0]), EOS]
    matched = 0
    for got, want in zip(completion, target):
        if int(got) != want:
            break
        matched += 1
    return matched / len(target)


def main() -> None:
    parser = argparse.ArgumentParser(description="Dr. GRPO on a tiny MLX model")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    model = TinyLM(vocab=8, dim=64, n_layers=2, n_heads=4)
    trainer = GRPOTrainer(
        model,
        frozen_copy(model),
        TrainConfig(
            group_size=16,
            l_norm=2,
            max_new_tokens=2,
            temperature=0.9,
            eos_id=EOS,
            seed=args.seed,
            learning_rate=3e-3,
        ),
    )
    prompts = [[task] for task in TASKS]
    print(f"{'step':>4} {'reward':>8} {'loss':>10} {'kl':>8} {'ratio':>7} {'grad':>8} skip")
    rewards = []
    for step in range(args.steps):
        stats = trainer.step(prompts[step % len(prompts)], reward)
        rewards.append(stats["reward"])
        if step % 5 == 0 or step + 1 == args.steps:
            print(
                f"{step:4d} {stats['reward']:8.3f} {stats['loss']:10.6f} "
                f"{stats['kl']:8.4f} {stats['ratio']:7.3f} {stats['grad_norm']:8.3f} "
                f"{int(stats['skipped'])}"
            )
    head = sum(rewards[:10]) / max(1, min(10, len(rewards)))
    tail = sum(rewards[-10:]) / max(1, min(10, len(rewards)))
    print(f"reward first10={head:.3f} last10={tail:.3f} updates={trainer.steps_done} skipped={trainer.skipped}")


if __name__ == "__main__":
    main()
