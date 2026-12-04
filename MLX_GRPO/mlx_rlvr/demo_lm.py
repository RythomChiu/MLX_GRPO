"""Dr. GRPO on a converted MLX model.

    .venv/bin/python -m mlx_rlvr.demo_lm --model ~/Desktop/Qwen3.5-0.8B-MLX --steps 3
"""
from __future__ import annotations

import argparse

from mlx_rlvr.lm import LMTrainConfig, LoRAPolicy


def reward(text: str) -> float:
    body = text.strip().lower()
    if body == "pine-7":
        return 1.0
    if "pine-7" in body:
        return 0.4
    return 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Dr. GRPO LoRA on an MLX model")
    parser.add_argument("--model", required=True)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--group", type=int, default=4)
    parser.add_argument("--max-new", type=int, default=12)
    parser.add_argument("--temperature", type=float, default=1.2)
    args = parser.parse_args()

    policy = LoRAPolicy(
        args.model,
        LMTrainConfig(
            group_size=args.group,
            max_new_tokens=args.max_new,
            l_norm=args.max_new,
            temperature=args.temperature,
        ),
    )
    print(f"trainable LoRA parameters: {policy.trainable_parameters():,}")
    print(f"eos ids: {sorted(policy.eos_ids)}")
    prompt = "The secret code is pine-7. Repeat the secret code and nothing else."
    for step in range(args.steps):
        stats = policy.step(prompt, reward)
        print(
            f"step {step} reward={stats['reward']:.3f} loss={stats['loss']:.5f} "
            f"kl={stats['kl']:.4f} ratio={stats['ratio']:.3f} grad={stats['grad_norm']:.3f} "
            f"skip={int(stats['skipped'])}"
        )
        for text in stats["texts"]:
            print("   ", repr(text[:120]))
    print(f"updates={policy.steps_done} skipped={policy.skipped}")


if __name__ == "__main__":
    main()
