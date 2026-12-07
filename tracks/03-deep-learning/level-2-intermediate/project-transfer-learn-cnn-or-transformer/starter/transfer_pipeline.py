#!/usr/bin/env python3
"""Starter Kit for Level 2 Capstone: Transfer Learning Pipeline for CNN / Sequence Encoder."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


def conv1d_pool(signal: list[float], kernel: list[float]) -> float:
    """1D convolution + global max pooling simulating a pretrained local motif detector."""
    k = len(kernel)
    responses = [max(0.0, sum(signal[i + j] * kernel[j] for j in range(k))) for i in range(len(signal) - k + 1)]
    return math.tanh(max(responses) * 0.4)


def make_signal_dataset(n: int = 80, seed: int = 42) -> list[tuple[list[float], int]]:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        seq = [rng.gauss(0.0, 0.35) for _ in range(20)]
        cls = i % 2
        pos = rng.randint(2, 14)
        val = 2.4 if cls == 1 else -2.4
        seq[pos], seq[pos + 1], seq[pos + 2] = val, val, val
        rows.append((seq, cls))
    rng.shuffle(rows)
    return rows


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


@dataclass
class TransferEncoder:
    filters: list[list[float]]
    head_w: list[float]
    head_b: float = 0.0

    @classmethod
    def pretrained(cls) -> "TransferEncoder":
        return cls(
            filters=[
                [1.2, 1.2, 1.2],    # Positive pulse motif detector
                [-1.2, -1.2, -1.2], # Negative trough motif detector
                [0.5, -0.5, 0.5],   # Generic alternating filter
            ],
            head_w=[0.0, 0.0, 0.0],
        )

    def extract(self, signal: list[float]) -> list[float]:
        return [conv1d_pool(signal, f) for f in self.filters]


def run_experiment(mode: str, epochs: int = 35) -> dict[str, float | str | int]:
    data = make_signal_dataset(80, seed=42)
    train_d, val_d = data[:12], data[12:]
    model = TransferEncoder.pretrained()

    if mode == "scratch":
        rng = random.Random(7)
        model.filters = [[rng.gauss(0.0, 0.1) for _ in range(3)] for _ in range(3)]
        lr_f, lr_h = 0.01, 0.10
    elif mode == "frozen_head":
        lr_f, lr_h = 0.0, 0.35
    else:  # progressive_finetune
        lr_f, lr_h = 0.01, 0.35

    for ep in range(epochs):
        eff_f = 0.0 if (mode == "progressive_finetune" and ep < 8) else lr_f
        for sig, y in train_d:
            feats = model.extract(sig)
            p = sigmoid(sum(w * f for w, f in zip(model.head_w, feats)) + model.head_b)
            err = p - y
            model.head_b -= lr_h * err
            for i in range(len(model.head_w)):
                old_w = model.head_w[i]
                model.head_w[i] -= lr_h * err * feats[i]
                if eff_f > 0.0:
                    grad_scale = err * old_w * (1.0 - feats[i] ** 2)
                    model.filters[i][1] -= eff_f * grad_scale * 0.5

    correct, loss = 0, 0.0
    for sig, y in val_d:
        feats = model.extract(sig)
        p = sigmoid(sum(w * f for w, f in zip(model.head_w, feats)) + model.head_b)
        loss += -(y * math.log(max(p, 1e-12)) + (1 - y) * math.log(max(1 - p, 1e-12)))
        correct += int((p >= 0.5) == y)

    tuned_params = 4 + (0 if lr_f == 0.0 else 9)
    return {
        "strategy": mode,
        "tuned_params": tuned_params,
        "val_loss": round(loss / len(val_d), 4),
        "val_acc": round(correct / len(val_d), 4),
    }


def main() -> int:
    print(f"{'Strategy':<22} | {'Tuned Params':>12} | {'Val Loss':>8} | {'Val Acc':>8}")
    print("-" * 58)
    results = {}
    for m in ["scratch", "frozen_head", "progressive_finetune"]:
        r = run_experiment(m)
        results[m] = r
        print(f"{r['strategy']:<22} | {r['tuned_params']:>12} | {r['val_loss']:>8.4f} | {r['val_acc']:>7.1%}")

    assert float(results["frozen_head"]["val_acc"]) >= 0.90
    assert float(results["progressive_finetune"]["val_acc"]) >= 0.90
    assert float(results["frozen_head"]["val_acc"]) > float(results["scratch"]["val_acc"])
    print("Starter Level 2 Transfer Learning pipeline checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
