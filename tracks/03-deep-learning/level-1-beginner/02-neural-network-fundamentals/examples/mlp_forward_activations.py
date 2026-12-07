#!/usr/bin/env python3
"""Station 02 Example: Linear layers, Xavier/He init, activations, and 2-layer MLP forward pass."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


def relu(x: float) -> float:
    return x if x > 0.0 else 0.0


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def gelu(x: float) -> float:
    """Gaussian Error Linear Unit using standard erf formulation."""
    return 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0)))


def softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    total = sum(exps)
    return [e / total for e in exps]


@dataclass
class LinearLayer:
    in_features: int
    out_features: int
    weights: list[list[float]]
    bias: list[float]

    @classmethod
    def create(cls, in_features: int, out_features: int, init: str = "he", seed: int = 42) -> "LinearLayer":
        rng = random.Random(seed)
        if init == "he":
            std = math.sqrt(2.0 / in_features)
        elif init == "xavier":
            std = math.sqrt(1.0 / in_features)
        else:
            std = 0.01
        w = [[rng.gauss(0.0, std) for _ in range(in_features)] for _ in range(out_features)]
        b = [0.0 for _ in range(out_features)]
        return cls(in_features, out_features, w, b)

    def forward(self, x: list[float]) -> list[float]:
        if len(x) != self.in_features:
            raise ValueError(f"Expected {self.in_features} features, got {len(x)}")
        return [
            sum(w_row[j] * x[j] for j in range(self.in_features)) + self.bias[i]
            for i, w_row in enumerate(self.weights)
        ]

    def num_params(self) -> int:
        return self.in_features * self.out_features + self.out_features


class TwoLayerMLP:
    """2-layer MLP demonstrating non-linear feature transformation and Softmax classification."""

    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int, activation: str = "relu") -> None:
        self.fc1 = LinearLayer.create(in_dim, hidden_dim, init="he" if activation in {"relu", "gelu"} else "xavier", seed=42)
        self.fc2 = LinearLayer.create(hidden_dim, num_classes, init="xavier", seed=99)
        self.activation = activation

    def _act(self, v: float) -> float:
        if self.activation == "relu":
            return relu(v)
        if self.activation == "gelu":
            return gelu(v)
        return sigmoid(v)

    def forward_logits(self, x: list[float]) -> tuple[list[float], list[float]]:
        h = [self._act(v) for v in self.fc1.forward(x)]
        logits = self.fc2.forward(h)
        return h, logits

    def predict_proba(self, x: list[float]) -> list[float]:
        _, logits = self.forward_logits(x)
        return softmax(logits)

    def total_params(self) -> int:
        return self.fc1.num_params() + self.fc2.num_params()


def solve_xor_handcrafted() -> list[tuple[tuple[int, int], float]]:
    """Exact 2-hidden-unit ReLU network solving non-linear XOR problem."""
    # h1 = ReLU(x1 + x2), h2 = ReLU(x1 + x2 - 1.0), y = h1 - 2*h2
    results = []
    for x1, x2 in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        h1 = relu(x1 + x2)
        h2 = relu(x1 + x2 - 1.0)
        y = h1 - 2.0 * h2
        results.append(((x1, x2), y))
    return results


def main() -> int:
    print("Activation Function Comparison:")
    print(f"{'x':>6} | {'ReLU':>8} | {'Sigmoid':>8} | {'GELU':>8}")
    print("-" * 38)
    for x in [-2.0, -0.5, 0.0, 0.5, 2.0]:
        print(f"{x:>6.1f} | {relu(x):>8.4f} | {sigmoid(x):>8.4f} | {gelu(x):>8.4f}")

    mlp = TwoLayerMLP(in_dim=4, hidden_dim=16, num_classes=3, activation="gelu")
    probs = mlp.predict_proba([0.5, -1.2, 0.8, 0.3])
    print(f"\nMLP Params: {mlp.total_params()} | Class Probs: {[round(p, 4) for p in probs]}")
    assert abs(sum(probs) - 1.0) < 1e-9
    assert mlp.total_params() == (4 * 16 + 16) + (16 * 3 + 3)

    xor_out = solve_xor_handcrafted()
    print("XOR Non-Linear Separation:", xor_out)
    assert xor_out[0][1] == 0.0 and xor_out[1][1] == 1.0 and xor_out[2][1] == 1.0 and xor_out[3][1] == 0.0
    print("All Station 02 neural network fundamentals checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
