#!/usr/bin/env python3
"""Starter Kit for Level 3 Capstone: Fine-Tune & Benchmark Advanced Model (Full FT vs LoRA + Diagnostics)."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass
class LoRABenchmarkLayer:
    dim: int
    rank: int
    W0: list[list[float]]
    A: list[list[float]]
    B: list[list[float]]

    @classmethod
    def create(cls, dim: int, rank: int, seed: int = 42) -> "LoRABenchmarkLayer":
        rng = random.Random(seed)
        W0 = [[rng.gauss(0.0, 0.15) for _ in range(dim)] for _ in range(dim)]
        A = [[rng.gauss(0.0, 0.05) for _ in range(dim)] for _ in range(rank)]
        B = [[0.0] * rank for _ in range(dim)]
        return cls(dim, rank, W0, A, B)

    def forward(self, x: list[float]) -> tuple[list[float], list[float]]:
        scale = 8.0 / self.rank
        base = [sum(self.W0[i][j] * x[j] for j in range(self.dim)) for i in range(self.dim)]
        lr_vec = [sum(self.A[r][j] * x[j] for j in range(self.dim)) for r in range(self.rank)]
        delta = [sum(self.B[i][r] * lr_vec[r] for r in range(self.rank)) * scale for i in range(self.dim)]
        return [b + d for b, d in zip(base, delta)], lr_vec

    def train_step(self, x: list[float], target: list[float], lr: float = 0.08) -> tuple[float, float]:
        scale = 8.0 / self.rank
        pred, lr_vec = self.forward(x)
        loss = sum((p - t) ** 2 for p, t in zip(pred, target)) / self.dim
        dy = [2.0 * (p - t) / self.dim for p, t in zip(pred, target)]
        d_lr = [sum(dy[i] * scale * self.B[i][r] for i in range(self.dim)) for r in range(self.rank)]

        grad_sq = 0.0
        for i in range(self.dim):
            for r in range(self.rank):
                g_b = dy[i] * scale * lr_vec[r]
                grad_sq += g_b * g_b
                self.B[i][r] -= lr * g_b
        for r in range(self.rank):
            for j in range(self.dim):
                g_a = d_lr[r] * x[j]
                grad_sq += g_a * g_a
                self.A[r][j] -= lr * g_a
        return loss, math.sqrt(grad_sq)


def benchmark_ranks(dim: int = 8, ranks: list[int] = [1, 2, 4]) -> list[dict[str, float | int]]:
    rng = random.Random(99)
    samples = [([rng.gauss(0.0, 1.0) for _ in range(dim)], [0.4 if k % 2 == 0 else -0.3 for k in range(dim)]) for _ in range(12)]
    report = []
    for r in ranks:
        model = LoRABenchmarkLayer.create(dim=dim, rank=r, seed=42)
        last_loss, last_gnorm = 0.0, 0.0
        for _ in range(30):
            for x, y in samples:
                last_loss, last_gnorm = model.train_step(x, y, lr=0.05)
        trainable = r * (2 * dim)
        full = dim * dim
        report.append({
            "rank": r,
            "trainable_params": trainable,
            "param_pct": round((trainable / full) * 100.0, 1),
            "final_mse": round(last_loss, 5),
            "grad_norm": round(last_gnorm, 4),
        })
    return report


def main() -> int:
    rows = benchmark_ranks()
    print(f"{'LoRA Rank':>9} | {'Trainable':>9} | {'% of Full':>9} | {'Final MSE':>9} | {'Grad Norm':>9}")
    print("-" * 57)
    for r in rows:
        print(f"r={r['rank']:<7} | {r['trainable_params']:>9} | {r['param_pct']:>8.1f}% | {r['final_mse']:>9.5f} | {r['grad_norm']:>9.4f}")

    assert all(math.isfinite(float(r["final_mse"])) and float(r["final_mse"]) < 0.05 for r in rows)
    assert float(rows[-1]["final_mse"]) <= float(rows[0]["final_mse"]) + 1e-4
    print("Starter Level 3 Fine-Tune & Benchmark checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
