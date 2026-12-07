#!/usr/bin/env python3
"""Station 14 Example: LoRA low-rank adapter forward/backward step, rank comparison & QLoRA memory math."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass
class LoRALinear:
    """Linear layer with frozen pretrained W0 and trainable low-rank adapters A (r x in) and B (out x r)."""

    in_dim: int
    out_dim: int
    rank: int
    alpha: float
    W0: list[list[float]]
    A: list[list[float]]
    B: list[list[float]]

    @classmethod
    def from_pretrained(cls, W0: list[list[float]], rank: int = 2, alpha: float = 4.0, seed: int = 42) -> "LoRALinear":
        out_dim, in_dim = len(W0), len(W0[0])
        rng = random.Random(seed)
        A = [[rng.gauss(0.0, 0.05) for _ in range(in_dim)] for _ in range(rank)]
        # LoRA paper rule: initialize B to zeros so initial delta_W = 0 at step 0!
        B = [[0.0] * rank for _ in range(out_dim)]
        return cls(in_dim, out_dim, rank, alpha, W0, A, B)

    @property
    def scaling(self) -> float:
        return self.alpha / self.rank

    def forward(self, x: list[float]) -> tuple[list[float], list[float]]:
        base = [sum(self.W0[i][j] * x[j] for j in range(self.in_dim)) for i in range(self.out_dim)]
        low_rank = [sum(self.A[r_idx][j] * x[j] for j in range(self.in_dim)) for r_idx in range(self.rank)]
        delta = [sum(self.B[i][r_idx] * low_rank[r_idx] for r_idx in range(self.rank)) * self.scaling for i in range(self.out_dim)]
        return [b + d for b, d in zip(base, delta)], low_rank

    def backward_and_step(self, x: list[float], low_rank: list[float], dy: list[float], lr: float = 0.05) -> None:
        """Update ONLY A and B while keeping W0 strictly frozen."""
        s = self.scaling
        # dL/dB[i][r] = dy[i] * s * low_rank[r]
        # dL/d(low_rank)[r] = sum_i dy[i] * s * B[i][r]
        d_lr = [sum(dy[i] * s * self.B[i][r_idx] for i in range(self.out_dim)) for r_idx in range(self.rank)]
        for i in range(self.out_dim):
            for r_idx in range(self.rank):
                self.B[i][r_idx] -= lr * dy[i] * s * low_rank[r_idx]
        for r_idx in range(self.rank):
            for j in range(self.in_dim):
                self.A[r_idx][j] -= lr * d_lr[r_idx] * x[j]

    def param_stats(self) -> tuple[int, int, float]:
        frozen = self.in_dim * self.out_dim
        trainable = self.rank * (self.in_dim + self.out_dim)
        return frozen, trainable, (trainable / frozen) * 100.0


def main() -> int:
    # Simulate adapting a 64x64 projection layer vs small 6x6 layer
    rng = random.Random(42)
    W0 = [[rng.gauss(0.0, 0.2) for _ in range(6)] for _ in range(6)]
    lora = LoRALinear.from_pretrained(W0, rank=2, alpha=4.0)

    x = [1.0, -0.5, 0.8, -0.3, 0.4, 0.2]
    target = [0.5, -0.2, 0.9, 0.1, -0.4, 0.6]

    # At step 0, B == 0 => LoRA output must equal frozen base output exactly
    y0, _ = lora.forward(x)
    base_only = [sum(W0[i][j] * x[j] for j in range(6)) for i in range(6)]
    assert all(abs(a - b) < 1e-12 for a, b in zip(y0, base_only))

    W0_snapshot = [list(row) for row in lora.W0]
    losses = []
    for _ in range(40):
        pred, low_rank = lora.forward(x)
        loss = sum((p - t) ** 2 for p, t in zip(pred, target)) / 6.0
        losses.append(loss)
        dy = [2.0 * (p - t) / 6.0 for p, t in zip(pred, target)]
        lora.backward_and_step(x, low_rank, dy, lr=0.15)

    assert lora.W0 == W0_snapshot  # Base weights remain untouched
    print(f"LoRA Training Loss (6x6, r=2): step0={losses[0]:.4f} -> step39={losses[-1]:.4f}")

    # Scale parameter efficiency table for realistic Transformer layer (4096 x 4096)
    print("\n4096x4096 Transformer Projection Parameter Efficiency:")
    for r in [4, 8, 16, 64]:
        trainable = r * (4096 + 4096)
        full = 4096 * 4096
        print(f"  rank={r:2d} -> trainable={trainable:>7,} / {full:,} ({trainable/full:.3%})")

    assert losses[-1] < losses[0] * 0.05
    print("All Station 14 fine-tuning & LoRA checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
