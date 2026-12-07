#!/usr/bin/env python3
"""Station 11 Example: PEFT LoRA Low-Rank Adapter Math, Training & Weight Merging."""

from __future__ import annotations

import random
from dataclasses import dataclass, field


def matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    rows, inner, cols = len(a), len(a[0]), len(b[0])
    assert inner == len(b)
    return [[sum(a[i][k] * b[k][j] for k in range(inner)) for j in range(cols)] for i in range(rows)]


def matvec(w: list[list[float]], x: list[float]) -> list[float]:
    return [sum(row[j] * x[j] for j in range(len(x))) for row in w]


@dataclass
class LoRALinearLayer:
    """Low-Rank Adaptation layer: W_eff = W_0 + (alpha / r) * (B @ A), with W_0 frozen."""

    in_dim: int
    out_dim: int
    rank: int
    alpha: float = 8.0
    seed: int = 42
    w0: list[list[float]] = field(init=False)
    a: list[list[float]] = field(init=False)
    b: list[list[float]] = field(init=False)

    def __post_init__(self) -> None:
        rng = random.Random(self.seed)
        self.w0 = [[rng.gauss(0.0, 0.25) for _ in range(self.in_dim)] for _ in range(self.out_dim)]
        # Standard LoRA init: A ~ N(0, sigma), B = 0 so delta_W starts at zero
        self.a = [[rng.gauss(0.0, 0.1) for _ in range(self.in_dim)] for _ in range(self.rank)]
        self.b = [[0.0 for _ in range(self.rank)] for _ in range(self.out_dim)]

    @property
    def scale(self) -> float:
        return self.alpha / self.rank

    def parameter_stats(self) -> dict[str, object]:
        frozen = self.out_dim * self.in_dim
        trainable = self.rank * (self.in_dim + self.out_dim)
        reduction = round((1.0 - trainable / frozen) * 100.0, 2)
        return {
            "full_params": frozen,
            "lora_trainable": trainable,
            "reduction_pct": reduction,
        }

    def effective_weights(self) -> list[list[float]]:
        ba = matmul(self.b, self.a)
        s = self.scale
        return [
            [self.w0[i][j] + s * ba[i][j] for j in range(self.in_dim)]
            for i in range(self.out_dim)
        ]

    def forward(self, x: list[float]) -> list[float]:
        base = matvec(self.w0, x)
        ax = matvec(self.a, x)
        bax = matvec(self.b, ax)
        s = self.scale
        return [base[i] + s * bax[i] for i in range(self.out_dim)]

    def train_step(self, x: list[float], target: list[float], lr: float = 0.05) -> float:
        pred = self.forward(x)
        err = [pred[i] - target[i] for i in range(self.out_dim)]
        loss = sum(e * e for e in err) / self.out_dim

        s = self.scale
        ax = matvec(self.a, x)
        # Gradients wrt B and A while W_0 stays completely frozen
        grad_b = [[(2.0 / self.out_dim) * s * err[i] * ax[r] for r in range(self.rank)] for i in range(self.out_dim)]
        grad_ax = [sum((2.0 / self.out_dim) * s * err[i] * self.b[i][r] for i in range(self.out_dim)) for r in range(self.rank)]
        grad_a = [[grad_ax[r] * x[j] for j in range(self.in_dim)] for r in range(self.rank)]

        for i in range(self.out_dim):
            for r in range(self.rank):
                self.b[i][r] -= lr * grad_b[i][r]
        for r in range(self.rank):
            for j in range(self.in_dim):
                self.a[r][j] -= lr * grad_a[r][j]
        return loss


def main() -> int:
    # Compare parameter footprint for a realistic projection block vs our live demo layer
    d_model = 4096
    rank_real = 16
    full_block = d_model * d_model
    lora_block = rank_real * (d_model + d_model)
    print(f"4096x4096 Projection: Full={full_block:,} vs LoRA(r={rank_real})={lora_block:,} "
          f"({round(100 * lora_block / full_block, 3)}% trainable)")

    layer = LoRALinearLayer(in_dim=16, out_dim=16, rank=2, alpha=4.0, seed=42)
    stats = layer.parameter_stats()
    print("Demo Layer Stats:", stats)

    rng = random.Random(42)
    dataset = []
    for _ in range(16):
        x = [rng.uniform(-1.0, 1.0) for _ in range(16)]
        base_y = matvec(layer.w0, x)
        # Rank-2 domain shift on top of frozen pretrained W_0
        shift_a = 0.6 * x[0] - 0.4 * x[1]
        shift_b = -0.3 * x[2] + 0.5 * x[3]
        y = [base_y[i] + (shift_a if i % 2 == 0 else shift_b) for i in range(16)]
        dataset.append((x, y))

    initial_loss = sum(layer.train_step(x, y, lr=0.0) for x, y in dataset) / len(dataset)
    for epoch in range(45):
        epoch_loss = sum(layer.train_step(x, y, lr=0.06) for x, y in dataset) / len(dataset)
    final_loss = epoch_loss

    # Verify merged W_eff reproduces forward(x) with zero inference overhead
    w_eff = layer.effective_weights()
    sample_x = dataset[0][0]
    merged_out = matvec(w_eff, sample_x)
    adapter_out = layer.forward(sample_x)
    max_diff = max(abs(a - b) for a, b in zip(merged_out, adapter_out))
    print(f"Loss: {initial_loss:.4f} -> {final_loss:.4f} | Merge Equivalence Diff: {max_diff:.2e}")
    # Self-Check Assertions
    assert stats["lora_trainable"] < stats["full_params"]
    assert stats["reduction_pct"] == 75.0
    assert final_loss < initial_loss * 0.4
    assert max_diff < 1e-10
    # Ensure B starts at zero so step-0 LoRA equals base W_0
    fresh = LoRALinearLayer(in_dim=8, out_dim=8, rank=2, seed=42)
    assert fresh.effective_weights() == fresh.w0
    print("Station 11 checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
