"""JSONL loading and the built-in rewards. No model required."""
from __future__ import annotations

import json
from pathlib import Path

from mlx_rlvr.train import load_rows, make_reward


def test_load_rows_requires_prompt_and_answer(tmp_path=None):
    path = Path("/tmp/mlx_rlvr_rows.jsonl")
    path.write_text(
        '\n'.join(
            [
                json.dumps({"prompt": "say hi", "answer": "hi"}),
                "",
                json.dumps({"prompt": "say no", "answer": "no"}),
            ]
        ),
        encoding="utf-8",
    )
    assert load_rows(path) == [("say hi", "hi"), ("say no", "no")]


def test_exact_reward_gives_partial_credit_for_an_embedded_answer():
    score = make_reward("exact", "pine-7")
    assert score("pine-7") == 1.0
    assert score("  PINE-7 ") == 1.0
    assert score("pine-7pine-7") == 0.4
    assert score("nope") == 0.0


def test_contains_reward_is_binary():
    score = make_reward("contains", "4")
    assert score("the answer is 4") == 1.0
    assert score("none") == 0.0
