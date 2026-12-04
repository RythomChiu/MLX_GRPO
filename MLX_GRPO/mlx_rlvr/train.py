"""Train a converted MLX model with Dr. GRPO from a JSONL file.

Each line is ``{"prompt": "...", "answer": "..."}``. ``exact`` scores 1 when the
completion matches the answer, and 0.4 when the answer only appears inside it,
so a group is not thrown away for being all wrong. ``contains`` is 1 or 0.

    .venv/bin/python -m mlx_rlvr train \
        --model ~/Desktop/Qwen3.5-0.8B-MLX \
        --data examples/secret.jsonl \
        --reward exact \
        --steps 3 --group 4 --temperature 1.3 \
        --output runs/secret
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, List, Tuple


def load_rows(path: Path) -> List[Tuple[str, str]]:
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if "prompt" not in row or "answer" not in row:
            raise ValueError(f"{path}:{line_no} needs prompt and answer")
        rows.append((str(row["prompt"]), str(row["answer"])))
    if not rows:
        raise ValueError(f"{path} has no rows")
    return rows


def make_reward(mode: str, answer: str) -> Callable[[str], float]:
    target = answer.strip()
    folded = target.casefold()

    def exact(text: str) -> float:
        body = text.strip()
        if body.casefold() == folded:
            return 1.0
        if folded in body.casefold():
            return 0.4
        return 0.0

    def contains(text: str) -> float:
        return 1.0 if folded in text.casefold() else 0.0

    if mode == "exact":
        return exact
    if mode == "contains":
        return contains
    raise ValueError(f"unknown reward {mode!r}")


def save_adapter(policy, dest: Path, data_path: str) -> None:
    import mlx.core as mx
    from mlx.utils import tree_flatten

    dest.mkdir(parents=True, exist_ok=True)
    weights = {
        key: value
        for key, value in tree_flatten(policy.model.trainable_parameters())
        if value is not None
    }
    mx.save_safetensors(str(dest / "adapters.safetensors"), weights)
    cfg = policy.config
    (dest / "adapter_config.json").write_text(
        json.dumps(
            {
                "fine_tune_type": "lora",
                "num_layers": cfg.lora_layers,
                "lora_parameters": {
                    "rank": cfg.lora_rank,
                    "scale": cfg.lora_scale,
                    "dropout": 0.0,
                },
                "data": data_path,
                "steps_done": policy.steps_done,
                "steps_skipped": policy.skipped,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Dr. GRPO LoRA from a JSONL file")
    parser.add_argument("--model", required=True, help="MLX model directory")
    parser.add_argument("--data", required=True, type=Path, help="JSONL with prompt and answer")
    parser.add_argument("--reward", choices=("exact", "contains"), default="exact")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--group", type=int, default=4)
    parser.add_argument("--max-new", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-layers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from mlx_rlvr.lm import LMTrainConfig, LoRAPolicy

    rows = load_rows(args.data)
    policy = LoRAPolicy(
        args.model,
        LMTrainConfig(
            group_size=args.group,
            l_norm=args.max_new,
            learning_rate=args.lr,
            max_new_tokens=args.max_new,
            temperature=args.temperature,
            lora_rank=args.lora_rank,
            lora_layers=args.lora_layers,
        ),
    )
    print(f"rows={len(rows)} trainable={policy.trainable_parameters():,}")
    log_path = args.output / "train.jsonl"
    args.output.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        for step in range(args.steps):
            prompt, answer = rows[step % len(rows)]
            stats = policy.step(prompt, make_reward(args.reward, answer))
            record = {k: v for k, v in stats.items() if k != "texts"}
            record["step"] = step
            record["prompt"] = prompt
            record["samples"] = stats["texts"]
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
            log.flush()
            print(
                f"step {step} reward={stats['reward']:.3f} loss={stats['loss']:.5f} "
                f"kl={stats['kl']:.4f} ratio={stats['ratio']:.3f} "
                f"grad={stats['grad_norm']:.3f} skip={int(stats['skipped'])}"
            )
            for text in stats["texts"]:
                print("   ", repr(text[:160]))
    save_adapter(policy, args.output, str(args.data))
    print(f"updates={policy.steps_done} skipped={policy.skipped}")
    print(f"wrote {args.output / 'adapters.safetensors'}")


if __name__ == "__main__":
    main()
