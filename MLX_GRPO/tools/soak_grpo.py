"""Run Dr. GRPO until a wall-clock budget is spent, and check the update rules.

Writes train.jsonl plus summary.json. A failed check prints the step and exits
non-zero. This does not score the model against any other trainer.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from mlx_rlvr.train import load_rows, make_reward, save_adapter


def _check(step: int, stats: dict) -> None:
    reward = float(stats["reward"])
    if not 0.0 <= reward <= 1.0:
        raise SystemExit(f"step {step}: reward {reward} outside [0, 1]")
    skipped = int(stats["skipped"])
    if skipped not in (0, 1):
        raise SystemExit(f"step {step}: bad skip flag {skipped}")
    if int(stats["finite"]) != 1:
        raise SystemExit(f"step {step}: non-finite update was not discarded cleanly")
    if skipped:
        if stats["grad_norm"] != 0.0 or stats["loss"] != 0.0:
            raise SystemExit(f"step {step}: a skipped group still carried a gradient")
        return
    if abs(float(stats["ratio"]) - 1.0) > 1e-2:
        raise SystemExit(f"step {step}: on-policy ratio {stats['ratio']} is not 1")
    if float(stats["kl"]) < -1e-4:
        raise SystemExit(f"step {step}: KL {stats['kl']} is negative")
    if not (float(stats["grad_norm"]) > 0.0):
        raise SystemExit(f"step {step}: an applied update had a zero gradient")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--minutes", type=float, default=30.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--group", type=int, default=4)
    parser.add_argument("--max-new", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.1)
    parser.add_argument(
        "--fresh-code",
        action="store_true",
        help="Ignore the file's answer and score a new 4-character code every step.",
    )
    args = parser.parse_args()

    from mlx.utils import tree_flatten

    from mlx_rlvr.lm import LMTrainConfig, LoRAPolicy

    rows = load_rows(args.data)
    rng = __import__("random").Random(0)
    policy = LoRAPolicy(
        args.model,
        LMTrainConfig(
            group_size=args.group,
            l_norm=args.max_new,
            max_new_tokens=args.max_new,
            temperature=args.temperature,
        ),
    )
    before = {
        key: float(value.reshape(-1)[:1].item())
        for key, value in tree_flatten(policy.model.trainable_parameters())
        if value is not None
    }
    args.output.mkdir(parents=True, exist_ok=True)
    log_path = args.output / "train.jsonl"
    deadline = time.perf_counter() + args.minutes * 60.0
    started = time.perf_counter()
    rewards = []
    step = 0
    with log_path.open("w", encoding="utf-8") as log:
        while time.perf_counter() < deadline:
            if args.fresh_code:
                alphabet = "abcdefghjkmnpqrstuvwxyz23456789"
                code = "".join(rng.choice(alphabet) for _ in range(4))
                prompt = f"Reply with exactly {code} and no other characters."
                answer = code
            else:
                prompt, answer = rows[step % len(rows)]
            stats = policy.step(prompt, make_reward("exact", answer))
            _check(step, stats)
            rewards.append(float(stats["reward"]))
            record = {k: v for k, v in stats.items() if k != "texts"}
            record["step"] = step
            record["prompt"] = prompt
            record["answer"] = answer
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
            log.flush()
            if step % 10 == 0:
                elapsed = time.perf_counter() - started
                print(
                    f"t={elapsed/60:.1f}m step {step} reward={stats['reward']:.3f} "
                    f"skip={int(stats['skipped'])} updates={policy.steps_done}",
                    flush=True,
                )
            step += 1
    after = {
        key: float(value.reshape(-1)[:1].item())
        for key, value in tree_flatten(policy.model.trainable_parameters())
        if value is not None
    }
    moved = sum(1 for key, value in before.items() if value != after[key])
    if policy.steps_done > 0 and moved == 0:
        raise SystemExit("updates were counted but no LoRA weight changed")
    elapsed = time.perf_counter() - started
    head = rewards[: max(1, len(rewards) // 10)]
    tail = rewards[-max(1, len(rewards) // 10) :]
    summary = {
        "minutes_requested": args.minutes,
        "minutes_ran": round(elapsed / 60.0, 2),
        "steps": step,
        "updates": policy.steps_done,
        "skipped": policy.skipped,
        "reward_first_tenth": round(sum(head) / len(head), 4),
        "reward_last_tenth": round(sum(tail) / len(tail), 4),
        "lora_tensors_changed": moved,
        "checks": [
            "reward in [0, 1]",
            "skipped groups have zero loss and zero gradient",
            "applied updates have on-policy ratio 1 and non-negative KL",
            "an applied update changes at least one LoRA weight",
        ],
    }
    save_adapter(policy, args.output, str(args.data))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
