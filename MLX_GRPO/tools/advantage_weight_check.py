#!/usr/bin/env python3
"""Reproduce the README's weight table. Pure arithmetic, numpy only, no model.

For a binary verifiable reward with success probability p over a group of G
rollouts, the group standard deviation is sqrt(p(1-p)). Dividing the advantage
by it scales every gradient from that prompt by 1/std, i.e. the effective step
size is 0.5/sqrt(p(1-p)) relative to a p=0.5 prompt.
"""
from __future__ import annotations

import math


def table(ps: tuple[float, ...] = (0.99, 0.95, 0.90, 0.50, 0.10, 0.01)) -> list[tuple[float, float, float]]:
    rows = []
    for p in ps:
        std = math.sqrt(p * (1.0 - p))
        rows.append((p, std, 0.5 / std))
    return rows


def advantage(rewards: list[float], divide_by_std: bool) -> list[float]:
    r = sum(rewards) / len(rewards)
    centered = [x - r for x in rewards]
    if not divide_by_std:
        return centered
    var = sum((x - r) ** 2 for x in rewards) / len(rewards)
    std = math.sqrt(var)
    if std < 1e-8:
        return [0.0] * len(rewards)
    return [x / std for x in centered]


if __name__ == "__main__":
    print(f"{'p':>6} {'std(R)':>10} {'effective step vs p=0.50':>26}")
    for p, std, weight in table():
        print(f"{p:>6.2f} {std:>10.4f} {weight:>24.2f}x")

    print("\nSame rollouts, two advantage rules (divide_by_std=False is this repo):")
    rewards = [1.0, 1.0, 1.0, 0.0]
    print("  ours     :", [round(x, 4) for x in advantage(rewards, False)])
    print("  /std     :", [round(x, 4) for x in advantage(rewards, True)])
