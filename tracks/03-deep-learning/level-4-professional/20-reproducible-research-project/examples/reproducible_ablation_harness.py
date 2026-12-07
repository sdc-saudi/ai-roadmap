#!/usr/bin/env python3
"""Station 20 Example: Seed-locked reproducible ablation harness with config hashing & Mean/Std/95% CI."""

from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ExperimentConfig:
    arch: str
    lr: float
    use_residual: bool
    dropout: float

    def config_hash(self) -> str:
        raw = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def run_deterministic_trial(cfg: ExperimentConfig, seed: int) -> float:
    """Simulate a reproducible training run purely controlled by config + seed."""
    rng = random.Random(seed)
    base = 0.84 if cfg.use_residual else 0.77
    lr_bonus = 0.04 if 0.0005 <= cfg.lr <= 0.003 else -0.03
    reg_bonus = 0.03 if 0.05 <= cfg.dropout <= 0.25 else 0.0
    noise = rng.gauss(0.0, 0.012)
    return round(min(0.99, max(0.50, base + lr_bonus + reg_bonus + noise)), 5)


def run_ablation_suite(cfg: ExperimentConfig, seeds: list[int]) -> dict[str, object]:
    scores = [run_deterministic_trial(cfg, s) for s in seeds]
    mean = statistics.mean(scores)
    std = statistics.stdev(scores) if len(scores) > 1 else 0.0
    ci95 = 1.96 * (std / math.sqrt(len(scores)))
    return {
        "config_hash": cfg.config_hash(),
        "arch": cfg.arch,
        "residual": cfg.use_residual,
        "mean": round(mean, 4),
        "std": round(std, 4),
        "ci95": round(ci95, 4),
        "scores": scores,
    }


def main() -> int:
    seeds = [11, 22, 33, 44, 55]
    baseline = ExperimentConfig("ResNet-Mini", lr=0.001, use_residual=False, dropout=0.1)
    ablation = ExperimentConfig("ResNet-Mini", lr=0.001, use_residual=True, dropout=0.1)

    # Determinism verification: running twice with identical config + seed yields bitwise-identical scores
    rep_a = run_ablation_suite(ablation, seeds)
    rep_b = run_ablation_suite(ablation, seeds)
    assert rep_a == rep_b

    base_rep = run_ablation_suite(baseline, seeds)
    print(f"Baseline (No Residual) [{base_rep['config_hash']}]: {base_rep['mean']:.4f} ± {base_rep['std']:.4f} (95% CI ±{base_rep['ci95']:.4f})")
    print(f"Ablation (+Residual)   [{rep_a['config_hash']}]: {rep_a['mean']:.4f} ± {rep_a['std']:.4f} (95% CI ±{rep_a['ci95']:.4f})")

    lift = round(float(rep_a["mean"]) - float(base_rep["mean"]), 4)
    print(f"Measured Residual Ablation Lift: +{lift:.4f}")
    assert lift > 0.05
    print("All Station 20 reproducible research harness checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
