#!/usr/bin/env python3
"""Starter Kit for Level 1 Capstone: Train and Compare Basic Neural Network Configurations."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


def make_nonlinear_dataset(n: int = 120, seed: int = 42) -> list[tuple[list[float], int]]:
    """3-class ring/radial synthetic dataset requiring non-linear hidden boundaries."""
    rng = random.Random(seed)
    rows: list[tuple[list[float], int]] = []
    for i in range(n):
        cls = i % 3
        radius = 0.4 + cls * 0.9 + rng.gauss(0.0, 0.15)
        angle = rng.uniform(0.0, 2.0 * math.pi)
        x0, x1 = radius * math.cos(angle), radius * math.sin(angle)
        rows.append(([x0, x1, x0 * x0 + x1 * x1], cls))
    rng.shuffle(rows)
    return rows


def softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


def activate(val: float, name: str) -> tuple[float, float]:
    if name == "relu":
        return (val, 1.0) if val > 0.0 else (0.0, 0.0)
    t = math.tanh(val)
    return t, 1.0 - t * t


@dataclass
class BasicMLP:
    hidden_dim: int
    activation: str
    W1: list[list[float]]
    b1: list[float]
    W2: list[list[float]]
    b2: list[float]

    @classmethod
    def build(cls, in_dim: int, hidden_dim: int, num_classes: int, activation: str, seed: int = 42) -> "BasicMLP":
        rng = random.Random(seed)
        std1 = math.sqrt(2.0 / in_dim)
        std2 = math.sqrt(1.0 / hidden_dim)
        return cls(
            hidden_dim=hidden_dim,
            activation=activation,
            W1=[[rng.gauss(0.0, std1) for _ in range(in_dim)] for _ in range(hidden_dim)],
            b1=[0.0] * hidden_dim,
            W2=[[rng.gauss(0.0, std2) for _ in range(hidden_dim)] for _ in range(num_classes)],
            b2=[0.0] * num_classes,
        )

    def param_count(self) -> int:
        return len(self.W1) * len(self.W1[0]) + len(self.b1) + len(self.W2) * len(self.W2[0]) + len(self.b2)

    def forward(self, x: list[float]) -> tuple[list[float], list[float], list[float]]:
        h, dh_dz = [], []
        for i in range(self.hidden_dim):
            z = sum(self.W1[i][j] * x[j] for j in range(len(x))) + self.b1[i]
            act, d = activate(z, self.activation)
            h.append(act)
            dh_dz.append(d)
        logits = [sum(self.W2[k][i] * h[i] for i in range(self.hidden_dim)) + self.b2[k] for k in range(len(self.W2))]
        return h, dh_dz, logits


def train_and_evaluate(
    name: str,
    hidden_dim: int,
    activation: str,
    lr: float,
    use_momentum: bool,
    epochs: int = 35,
) -> dict[str, float | str | int]:
    data = make_nonlinear_dataset(150, seed=42)
    train_d, val_d = data[:105], data[105:]
    net = BasicMLP.build(3, hidden_dim, 3, activation, seed=42)

    mW1 = [[0.0] * 3 for _ in range(hidden_dim)]
    mb1 = [0.0] * hidden_dim
    mW2 = [[0.0] * hidden_dim for _ in range(3)]
    mb2 = [0.0] * 3
    beta = 0.85 if use_momentum else 0.0

    for _ in range(epochs):
        for x, y in train_d:
            h, dh_dz, logits = net.forward(x)
            probs = softmax(logits)
            dl = [probs[k] - (1.0 if k == y else 0.0) for k in range(3)]
            dz_hidden = [sum(net.W2[k][i] * dl[k] for k in range(3)) * dh_dz[i] for i in range(hidden_dim)]
            for k in range(3):
                mb2[k] = beta * mb2[k] + dl[k]
                net.b2[k] -= lr * mb2[k]
                for i in range(hidden_dim):
                    mW2[k][i] = beta * mW2[k][i] + dl[k] * h[i]
                    net.W2[k][i] -= lr * mW2[k][i]
            for i in range(hidden_dim):
                dz = dz_hidden[i]
                mb1[i] = beta * mb1[i] + dz
                net.b1[i] -= lr * mb1[i]
                for j in range(3):
                    mW1[i][j] = beta * mW1[i][j] + dz * x[j]
                    net.W1[i][j] -= lr * mW1[i][j]

    loss_sum, correct = 0.0, 0
    for x, y in val_d:
        _, _, logits = net.forward(x)
        p = softmax(logits)
        loss_sum += -math.log(max(p[y], 1e-12))
        correct += int(p.index(max(p)) == y)

    return {
        "model": name,
        "params": net.param_count(),
        "val_loss": round(loss_sum / len(val_d), 4),
        "val_acc": round(correct / len(val_d), 4),
    }


def main() -> int:
    configs = [
        ("Tiny-ReLU-SGD", 4, "relu", 0.03, False),
        ("Wide-Tanh-SGD", 16, "tanh", 0.04, False),
        ("Wide-ReLU-Momentum", 16, "relu", 0.02, True),
    ]
    print(f"{'Config':<20} | {'Params':>6} | {'Val Loss':>8} | {'Val Acc':>8}")
    print("-" * 52)
    reports = []
    for cfg in configs:
        res = train_and_evaluate(*cfg)
        reports.append(res)
        print(f"{res['model']:<20} | {res['params']:>6} | {res['val_loss']:>8.4f} | {res['val_acc']:>7.1%}")

    assert max(float(r["val_acc"]) for r in reports) >= 0.85
    print("Starter Level 1 Neural Net comparison checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
