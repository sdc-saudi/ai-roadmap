#!/usr/bin/env python3
"""Station 05 Example: ML test pyramid (data schema, behavioral invariance/directional, SHA-256 reproducibility)."""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class DeployTelemetryRow:
    latency_norm: float
    error_rate: float
    cpu_util: float
    label: int
    region: str = "riyadh-1"


def validate_row(row: DeployTelemetryRow) -> None:
    for name, val in (
        ("latency_norm", row.latency_norm),
        ("error_rate", row.error_rate),
        ("cpu_util", row.cpu_util),
    ):
        if not math.isfinite(val):
            raise ValueError(f"{name} must be finite, got {val!r}")
    if not (0.0 <= row.error_rate <= 1.0):
        raise ValueError(f"error_rate must be in [0, 1], got {row.error_rate}")
    if not (0.0 <= row.cpu_util <= 1.0):
        raise ValueError(f"cpu_util must be in [0, 1], got {row.cpu_util}")
    if row.label not in (0, 1):
        raise ValueError(f"label must be 0 or 1, got {row.label}")


def build_dataset(seed: int = 42, n: int = 80) -> list[DeployTelemetryRow]:
    rng = random.Random(seed)
    rows: list[DeployTelemetryRow] = []
    for idx in range(n):
        lat = round(rng.uniform(0.05, 0.95), 4)
        err = round(rng.uniform(0.0, 0.45), 4)
        cpu = round(rng.uniform(0.10, 0.95), 4)
        signal = 1.6 * lat + 3.2 * err + 1.2 * cpu - 2.0
        lbl = 1 if signal >= 0.0 else 0
        region = "riyadh-1" if idx % 2 == 0 else "jeddah-1"
        rows.append(DeployTelemetryRow(lat, err, cpu, lbl, region))
    return rows


@dataclass(frozen=True)
class TrainedClassifier:
    weights: tuple[float, float, float]
    bias: float
    seed: int

    def predict_proba(self, row: DeployTelemetryRow) -> float:
        validate_row(row)
        z = (
            self.weights[0] * row.latency_norm
            + self.weights[1] * row.error_rate
            + self.weights[2] * row.cpu_util
            + self.bias
        )
        return round(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z)))), 8)

    def artifact_sha256(self) -> str:
        payload = json.dumps(
            {"weights": list(self.weights), "bias": self.bias, "seed": self.seed},
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def train_model(rows: list[DeployTelemetryRow], seed: int = 42, epochs: int = 35) -> TrainedClassifier:
    for r in rows:
        validate_row(r)
    rng = random.Random(seed)
    w = [round(rng.uniform(-0.2, 0.2), 6) for _ in range(3)]
    b = 0.0
    lr = 0.25
    indices = list(range(len(rows)))
    for _ in range(epochs):
        rng.shuffle(indices)
        for idx in indices:
            r = rows[idx]
            x = (r.latency_norm, r.error_rate, r.cpu_util)
            z = w[0] * x[0] + w[1] * x[1] + w[2] * x[2] + b
            pred = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
            grad = pred - r.label
            for j in range(3):
                w[j] -= lr * grad * x[j] / len(rows)
            b -= lr * grad / len(rows)
    return TrainedClassifier(
        weights=(round(w[0], 6), round(w[1], 6), round(w[2], 6)),
        bias=round(b, 6),
        seed=seed,
    )


def run_test_pyramid() -> dict[str, object]:
    data = build_dataset(seed=42)
    m1 = train_model(data, seed=42)
    m2 = train_model(data, seed=42)
    m_diff = train_model(data, seed=99)

    # 1. Data contract negative test
    try:
        validate_row(DeployTelemetryRow(0.2, 1.4, 0.5, 1))
        raise AssertionError("Out-of-range error_rate must fail")
    except ValueError:
        pass

    # 2. Behavioral invariance test (region metadata must not alter score)
    r_riyadh = DeployTelemetryRow(0.45, 0.12, 0.60, 0, region="riyadh-1")
    r_jeddah = DeployTelemetryRow(0.45, 0.12, 0.60, 0, region="jeddah-1")
    p_riyadh = m1.predict_proba(r_riyadh)
    p_jeddah = m1.predict_proba(r_jeddah)
    assert abs(p_riyadh - p_jeddah) < 1e-12

    # 3. Directional expectation test (higher error_rate -> higher risk score)
    low_err = DeployTelemetryRow(0.40, 0.02, 0.50, 0)
    high_err = DeployTelemetryRow(0.40, 0.38, 0.50, 1)
    p_low = m1.predict_proba(low_err)
    p_high = m1.predict_proba(high_err)
    assert p_high > p_low

    # 4. Deterministic reproducibility check
    sha1 = m1.artifact_sha256()
    sha2 = m2.artifact_sha256()
    sha_diff = m_diff.artifact_sha256()
    assert sha1 == sha2 and sha1 != sha_diff

    return {
        "invariance_delta": abs(p_riyadh - p_jeddah),
        "directional_pair": (p_low, p_high),
        "sha256_run1": sha1[:16],
        "sha256_run2": sha2[:16],
        "sha256_seed99": sha_diff[:16],
    }


def main() -> int:
    report = run_test_pyramid()
    print("ML Test Pyramid Report:", json.dumps(report, indent=2))
    print("\nAll ML test pyramid & reproducibility checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
