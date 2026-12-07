#!/usr/bin/env python3
"""Station 05 Example: PyTorch-style mini-batch training loop with Cosine LR, gradient clipping, and early stopping."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


def make_blobs(n_per_class: int = 30, seed: int = 42) -> list[tuple[list[float], int]]:
    rng = random.Random(seed)
    centers = [(-1.5, -1.5), (1.5, -1.2), (0.0, 1.8)]
    dataset: list[tuple[list[float], int]] = []
    for label, (cx, cy) in enumerate(centers):
        for _ in range(n_per_class):
            dataset.append(([cx + rng.gauss(0.0, 0.45), cy + rng.gauss(0.0, 0.45)], label))
    rng.shuffle(dataset)
    return dataset


def cosine_warmup_lr(step: int, warmup_steps: int, total_steps: int, base_lr: float, min_lr: float = 1e-4) -> float:
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, progress)))


def softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


@dataclass
class MiniClassifier:
    W1: list[list[float]]
    b1: list[float]
    W2: list[list[float]]
    b2: list[float]

    @classmethod
    def init(cls, seed: int = 42) -> "MiniClassifier":
        rng = random.Random(seed)
        return cls(
            W1=[[rng.gauss(0.0, 0.7) for _ in range(2)] for _ in range(12)],
            b1=[0.0] * 12,
            W2=[[rng.gauss(0.0, 0.3) for _ in range(12)] for _ in range(3)],
            b2=[0.0] * 3,
        )

    def forward(self, x: list[float]) -> tuple[list[float], list[float], list[float]]:
        z1 = [self.W1[i][0] * x[0] + self.W1[i][1] * x[1] + self.b1[i] for i in range(12)]
        h1 = [v if v > 0.0 else 0.0 for v in z1]
        logits = [sum(self.W2[k][i] * h1[i] for i in range(12)) + self.b2[k] for k in range(3)]
        return z1, h1, logits


def evaluate(model: MiniClassifier, data: list[tuple[list[float], int]]) -> tuple[float, float]:
    total_loss, correct = 0.0, 0
    for x, y in data:
        _, _, logits = model.forward(x)
        probs = softmax(logits)
        total_loss += -math.log(max(probs[y], 1e-12))
        if probs.index(max(probs)) == y:
            correct += 1
    return total_loss / len(data), correct / len(data)


def train_loop(epochs: int = 25, batch_size: int = 12, patience: int = 5) -> dict[str, float]:
    all_data = make_blobs(35, seed=42)
    train_data, val_data = all_data[:80], all_data[80:]
    model = MiniClassifier.init(seed=7)
    rng = random.Random(101)

    best_val_loss = float("inf")
    best_acc = 0.0
    wait = 0
    total_steps = epochs * math.ceil(len(train_data) / batch_size)
    step = 0

    for epoch in range(1, epochs + 1):
        rng.shuffle(train_data)
        for start in range(0, len(train_data), batch_size):
            batch = train_data[start : start + batch_size]
            lr = cosine_warmup_lr(step, warmup_steps=8, total_steps=total_steps, base_lr=0.12)
            step += 1

            gW1 = [[0.0, 0.0] for _ in range(12)]
            gb1 = [0.0] * 12
            gW2 = [[0.0] * 12 for _ in range(3)]
            gb2 = [0.0] * 3

            for x, y in batch:
                z1, h1, logits = model.forward(x)
                probs = softmax(logits)
                dl = [p - (1.0 if k == y else 0.0) for k, p in enumerate(probs)]
                for k in range(3):
                    gb2[k] += dl[k] / len(batch)
                    for i in range(12):
                        gW2[k][i] += dl[k] * h1[i] / len(batch)
                for i in range(12):
                    dh = sum(model.W2[k][i] * dl[k] for k in range(3))
                    dz = dh * (1.0 if z1[i] > 0.0 else 0.0)
                    gb1[i] += dz / len(batch)
                    gW1[i][0] += dz * x[0] / len(batch)
                    gW1[i][1] += dz * x[1] / len(batch)

            # Global L2 Gradient Clipping (max_norm = 2.0) across weights and biases
            sq_norm = (
                sum(v * v for row in gW1 for v in row)
                + sum(v * v for v in gb1)
                + sum(v * v for row in gW2 for v in row)
                + sum(v * v for v in gb2)
            )
            gnorm = math.sqrt(sq_norm)
            scale = min(1.0, 2.0 / (gnorm + 1e-8))

            for i in range(12):
                model.b1[i] -= lr * gb1[i] * scale
                model.W1[i][0] -= lr * gW1[i][0] * scale
                model.W1[i][1] -= lr * gW1[i][1] * scale
            for k in range(3):
                model.b2[k] -= lr * gb2[k] * scale
                for i in range(12):
                    model.W2[k][i] -= lr * gW2[k][i] * scale

        tr_loss, tr_acc = evaluate(model, train_data)
        va_loss, va_acc = evaluate(model, val_data)
        if va_loss < best_val_loss - 1e-4:
            best_val_loss, best_acc, wait = va_loss, va_acc, 0
        else:
            wait += 1
        if epoch in {1, 5, 10, epochs} or wait >= patience:
            print(f"Epoch {epoch:02d} | lr={lr:.4f} | train_loss={tr_loss:.4f} acc={tr_acc:.2%} | val_loss={va_loss:.4f} acc={va_acc:.2%}")
        if wait >= patience:
            print(f"Early stopping triggered at epoch {epoch}.")
            break

    return {"best_val_loss": best_val_loss, "best_val_acc": best_acc}


def main() -> int:
    stats = train_loop(epochs=25)
    assert stats["best_val_acc"] >= 0.90
    assert stats["best_val_loss"] < 0.35
    print("All Station 05 training loop checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
