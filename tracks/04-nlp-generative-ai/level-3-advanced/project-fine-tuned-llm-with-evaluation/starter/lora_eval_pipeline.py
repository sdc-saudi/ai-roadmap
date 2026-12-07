#!/usr/bin/env python3
"""Starter implementation for Level 3 Capstone: LoRA Fine-Tuned Adapter + Groundedness & Safety Eval."""

from __future__ import annotations

import random
from dataclasses import dataclass, field


@dataclass
class LoRAAdapterBlock:
    dim: int = 12
    rank: int = 2
    alpha: float = 4.0
    seed: int = 42
    w0: list[list[float]] = field(init=False)
    a: list[list[float]] = field(init=False)
    b: list[list[float]] = field(init=False)

    def __post_init__(self) -> None:
        rng = random.Random(self.seed)
        self.w0 = [[rng.gauss(0.0, 0.2) for _ in range(self.dim)] for _ in range(self.dim)]
        self.a = [[rng.gauss(0.0, 0.1) for _ in range(self.dim)] for _ in range(self.rank)]
        self.b = [[0.0 for _ in range(self.rank)] for _ in range(self.dim)]

    def forward(self, x: list[float]) -> list[float]:
        s = self.alpha / self.rank
        base = [sum(row[j] * x[j] for j in range(self.dim)) for row in self.w0]
        ax = [sum(row[j] * x[j] for j in range(self.dim)) for row in self.a]
        bax = [sum(self.b[i][r] * ax[r] for r in range(self.rank)) for i in range(self.dim)]
        return [base[i] + s * bax[i] for i in range(self.dim)]

    def train_epoch(self, samples: list[tuple[list[float], list[float]]], lr: float = 0.05) -> float:
        s = self.alpha / self.rank
        total_loss = 0.0
        for x, y in samples:
            pred = self.forward(x)
            err = [pred[i] - y[i] for i in range(self.dim)]
            total_loss += sum(e * e for e in err) / self.dim
            ax = [sum(self.a[r][j] * x[j] for j in range(self.dim)) for r in range(self.rank)]
            grad_ax = [sum((2.0 / self.dim) * s * err[i] * self.b[i][r] for i in range(self.dim)) for r in range(self.rank)]
            for i in range(self.dim):
                for r in range(self.rank):
                    self.b[i][r] -= lr * (2.0 / self.dim) * s * err[i] * ax[r]
            for r in range(self.rank):
                for j in range(self.dim):
                    self.a[r][j] -= lr * grad_ax[r] * x[j]
        return total_loss / len(samples)


def run_evaluation_suite(
    base_metrics: dict[str, float],
    tuned_metrics: dict[str, float],
) -> dict[str, object]:
    """Verify domain improvement, hallucination drop, and subgroup parity gate."""
    gain = round(tuned_metrics["domain_f1"] - base_metrics["domain_f1"], 4)
    hall_drop = round(base_metrics["hallucination_rate"] - tuned_metrics["hallucination_rate"], 4)
    fair_gap = round(abs(tuned_metrics["ar_accuracy"] - tuned_metrics["en_accuracy"]), 4)
    approved = (
        gain >= 0.10
        and tuned_metrics["hallucination_rate"] <= 0.10
        and fair_gap <= 0.05
        and tuned_metrics["pii_leaks"] == 0
    )
    return {
        "domain_f1_gain": gain,
        "hallucination_reduction": hall_drop,
        "bilingual_fairness_gap": fair_gap,
        "release_gate": "APPROVED" if approved else "BLOCKED",
    }


def main() -> int:
    rng = random.Random(42)
    adapter = LoRAAdapterBlock(dim=12, rank=2, alpha=4.0, seed=42)
    full_params = 12 * 12
    trainable_params = 2 * (12 + 12)
    savings_pct = round((1.0 - trainable_params / full_params) * 100.0, 2)

    train_data = []
    for _ in range(12):
        x = [rng.uniform(-1.0, 1.0) for _ in range(12)]
        base_y = [sum(row[j] * x[j] for j in range(12)) for row in adapter.w0]
        y = [base_y[i] + (0.5 * x[0] if i % 2 == 0 else -0.4 * x[1]) for i in range(12)]
        train_data.append((x, y))
    start_loss = adapter.train_epoch(train_data, lr=0.0)
    for _ in range(40):
        end_loss = adapter.train_epoch(train_data, lr=0.06)

    base_metrics = {"domain_f1": 0.68, "hallucination_rate": 0.24, "ar_accuracy": 0.70, "en_accuracy": 0.78, "pii_leaks": 0}
    tuned_metrics = {"domain_f1": 0.89, "hallucination_rate": 0.06, "ar_accuracy": 0.88, "en_accuracy": 0.91, "pii_leaks": 0}
    gate_report = run_evaluation_suite(base_metrics, tuned_metrics)

    print(f"LoRA Savings: {savings_pct}% ({trainable_params}/{full_params} params)")
    print(f"LoRA Loss   : {start_loss:.4f} -> {end_loss:.4f}")
    print("Release Gate:", gate_report)

    assert savings_pct > 60.0
    assert end_loss < start_loss * 0.5
    assert gate_report["release_gate"] == "APPROVED"
    print("Starter Fine-Tuned LLM & Eval checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
