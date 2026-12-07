#!/usr/bin/env python3
"""Station 10 Example: Scratch vs Frozen Feature Extraction vs Discriminative Progressive Fine-Tuning."""

from __future__ import annotations

import math
import random


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def make_target_data(n: int = 36, seed: int = 42) -> list[tuple[list[float], int]]:
    """Small target dataset where feature 0 & 1 are meaningful and features 2..7 are nuisance noise."""
    rng = random.Random(seed)
    data = []
    for _ in range(n):
        x0, x1 = rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5)
        y = 1 if (1.2 * x0 - 0.9 * x1) > 0.0 else 0
        feats = [x0, x1] + [rng.gauss(0.0, 0.8) for _ in range(6)]
        data.append((feats, y))
    return data


def simulate_transfer(strategy: str, epochs: int = 25) -> dict[str, float]:
    all_data = make_target_data(60, seed=42)
    train_d, val_d = all_data[:20], all_data[20:]  # Small target regime (20 training examples!)

    if strategy == "scratch":
        rng = random.Random(10)
        backbone = [[rng.gauss(0.0, 0.5) for _ in range(8)] for _ in range(4)]
        head = [rng.gauss(0.0, 0.2) for _ in range(4)]
        lr_backbone, lr_head = 0.08, 0.08
    elif strategy == "frozen_probe":
        # Pretrained backbone already suppresses noise features 2..7 and extracts signal from 0..1
        backbone = [
            [1.1, -0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-0.7, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.8, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.4, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ]
        head = [0.0] * 4
        lr_backbone, lr_head = 0.0, 0.20
    else:  # progressive_discriminative
        backbone = [
            [1.1, -0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-0.7, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.8, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.4, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ]
        head = [0.0] * 4
        lr_backbone, lr_head = 0.015, 0.20  # 13x smaller LR on backbone!

    def forward_feat(x: list[float]) -> list[float]:
        return [math.tanh(sum(backbone[i][j] * x[j] for j in range(8))) for i in range(4)]

    trainable_params = len(head) + (len(backbone) * 8 if lr_backbone > 0 else 0)

    for ep in range(epochs):
        # Progressive unfreeze: only unfreeze backbone after warmup epochs
        active_bb_lr = 0.0 if (strategy == "progressive" and ep < 8) else lr_backbone
        for x, y in train_d:
            h = forward_feat(x)
            p = sigmoid(sum(head[i] * h[i] for i in range(4)))
            err = p - y
            for i in range(4):
                dh = err * head[i] * (1.0 - h[i] ** 2)
                head[i] -= lr_head * err * h[i]
                if active_bb_lr > 0.0:
                    for j in range(8):
                        backbone[i][j] -= active_bb_lr * dh * x[j]

    correct = 0
    for x, y in val_d:
        h = forward_feat(x)
        pred = 1 if sigmoid(sum(head[i] * h[i] for i in range(4))) >= 0.5 else 0
        correct += int(pred == y)
    return {"val_acc": correct / len(val_d), "trainable_params": float(trainable_params)}


def main() -> int:
    res = {}
    for strat in ["scratch", "frozen_probe", "progressive"]:
        stats = simulate_transfer(strat)
        res[strat] = stats
        print(f"Strategy={strat:<14} | trainable_params={int(stats['trainable_params']):>2} | val_acc={stats['val_acc']:.2%}")

    assert res["frozen_probe"]["val_acc"] >= res["scratch"]["val_acc"]
    assert res["progressive"]["val_acc"] >= 0.90
    print("All Station 10 transfer learning checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
