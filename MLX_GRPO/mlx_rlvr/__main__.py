"""Command line.

    python -m mlx_rlvr train --model DIR --data examples/secret.jsonl --output runs/secret
    python -m mlx_rlvr tiny --steps 40
    python -m mlx_rlvr lm --model DIR --steps 3
"""
from __future__ import annotations

import sys


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    sys.argv = [sys.argv[0], *sys.argv[2:]]
    if command == "train":
        from mlx_rlvr.train import main as run
    elif command == "tiny":
        from mlx_rlvr.demo import main as run
    elif command == "lm":
        from mlx_rlvr.demo_lm import main as run
    else:
        print(
            "usage: python -m mlx_rlvr {train,tiny,lm} ...\n"
            "  train  JSONL -> LoRA on a converted MLX model\n"
            "  tiny   Dr. GRPO on the built-in small model\n"
            "  lm     one-prompt demo on a converted model",
            file=sys.stderr,
        )
        raise SystemExit(2)
    run()


if __name__ == "__main__":
    main()
