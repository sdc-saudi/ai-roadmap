#!/usr/bin/env python3
"""Station 03 Example: Numerically stable Cross-Entropy/MSE losses & SGD vs Momentum vs AdamW."""

from __future__ import annotations

import math
from dataclasses import dataclass, field


def mse_loss(preds: list[float], targets: list[float]) -> float:
    return sum((p - t) ** 2 for p, t in zip(preds, targets)) / len(preds)


def log_sum_exp(logits: list[float]) -> float:
    m = max(logits)
    return m + math.log(sum(math.exp(v - m) for v in logits))


def cross_entropy_loss(logits: list[float], target_idx: int) -> float:
    """Numerically stable Cross-Entropy using LogSumExp trick."""
    return log_sum_exp(logits) - logits[target_idx]


def rosenbrock(x: float, y: float) -> tuple[float, tuple[float, float]]:
    """Non-convex valley test function f(x,y) = (1-x)^2 + 100*(y-x^2)^2, min at (1, 1)."""
    val = (1.0 - x) ** 2 + 100.0 * (y - x * x) ** 2
    dx = -2.0 * (1.0 - x) - 400.0 * x * (y - x * x)
    dy = 200.0 * (y - x * x)
    return val, (dx, dy)


@dataclass
class OptimizerRunner:
    name: str
    lr: float
    momentum: float = 0.9
    weight_decay: float = 0.0
    m: list[float] = field(default_factory=lambda: [0.0, 0.0])
    v: list[float] = field(default_factory=lambda: [0.0, 0.0])
    t: int = 0

    def step(self, params: list[float], grads: list[float]) -> list[float]:
        self.t += 1
        updated = list(params)
        if self.name == "sgd":
            for i in range(len(params)):
                updated[i] -= self.lr * grads[i]
        elif self.name == "momentum":
            for i in range(len(params)):
                self.m[i] = self.momentum * self.m[i] + grads[i]
                updated[i] -= self.lr * self.m[i]
        elif self.name == "adamw":
            b1, b2, eps = 0.9, 0.999, 1e-8
            for i in range(len(params)):
                updated[i] *= (1.0 - self.lr * self.weight_decay)  # Decoupled weight decay
                self.m[i] = b1 * self.m[i] + (1.0 - b1) * grads[i]
                self.v[i] = b2 * self.v[i] + (1.0 - b2) * (grads[i] ** 2)
                m_hat = self.m[i] / (1.0 - b1 ** self.t)
                v_hat = self.v[i] / (1.0 - b2 ** self.t)
                updated[i] -= self.lr * m_hat / (math.sqrt(v_hat) + eps)
        return updated


def run_benchmark(opt_name: str, lr: float, steps: int = 400) -> tuple[float, list[float]]:
    params = [-1.2, 1.0]
    opt = OptimizerRunner(opt_name, lr=lr, weight_decay=0.0 if opt_name != "adamw" else 1e-4)
    loss = float("inf")
    for _ in range(steps):
        loss, grads = rosenbrock(params[0], params[1])
        params = opt.step(params, list(grads))
    final_loss, _ = rosenbrock(params[0], params[1])
    return final_loss, params


def main() -> int:
    # 1. Numerical stability test with extreme logits (would overflow naive exp)
    huge_logits = [1000.0, 1002.0, 999.0]
    ce = cross_entropy_loss(huge_logits, target_idx=1)
    print(f"Stable Cross-Entropy on huge logits {huge_logits}: {ce:.5f}")
    assert math.isfinite(ce) and ce < 0.5

    # 2. Optimizer comparison on Rosenbrock valley
    results = {}
    for name, lr in [("sgd", 0.001), ("momentum", 0.001), ("adamw", 0.05)]:
        loss, pt = run_benchmark(name, lr, steps=500)
        results[name] = loss
        print(f"Optimizer={name:<9} | lr={lr:<5} | final_loss={loss:.6f} | params={[round(v, 4) for v in pt]}")

    assert results["adamw"] < results["sgd"]
    assert results["momentum"] < results["sgd"]
    print("All Station 03 losses & optimizers checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
