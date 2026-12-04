#!/usr/bin/env python3
"""Zero-dependency test runner: `python tests/run_all.py`.

Collects every `test_*` function in this directory and reports pass/fail.
Requires only NumPy.
"""
from __future__ import annotations

import importlib.util
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(path: Path):
    spec = importlib.util.spec_from_file_location(f"t_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    failures, passed = [], 0
    for path in sorted(HERE.glob("test_*.py")):
        module = load(path)
        for name in sorted(n for n in dir(module) if n.startswith("test_")):
            fn = getattr(module, name)
            if not callable(fn):
                continue
            try:
                fn()
                passed += 1
                print(f"  [PASS] {path.stem}::{name}")
            except Exception:
                failures.append((path.stem, name, traceback.format_exc()))
                print(f"  [FAIL] {path.stem}::{name}")
    for stem, name, tb in failures:
        print(f"\n--- {stem}::{name}\n{tb}")
    print(f"\n{passed} passed, {len(failures)} failed")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
