#!/usr/bin/env python3
"""Station 12 Example: Online Drift Monitoring (PSI, Two-Sample KS & Incident Alerts)."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


def compute_psi(reference: list[float], production: list[float], bins: int = 10) -> float:
    """Compute Population Stability Index using reference quantile bin edges."""
    if not reference or not production:
        raise ValueError("Reference and production samples must be non-empty")

    sorted_ref = sorted(reference)
    edges = [sorted_ref[0]]
    for i in range(1, bins):
        idx = min(len(sorted_ref) - 1, int(i * len(sorted_ref) / bins))
        edges.append(sorted_ref[idx])
    edges.append(sorted_ref[-1] + 1e-9)

    def _bin_props(values: list[float]) -> list[float]:
        counts = [0] * bins
        for val in values:
            placed = False
            for b in range(bins):
                low, high = edges[b], edges[b + 1]
                if (b == 0 and val <= high) or (low <= val < high):
                    counts[b] += 1
                    placed = True
                    break
            if not placed:
                counts[-1] += 1
        total = float(len(values))
        eps = 1e-6
        return [max(c / total, eps) for c in counts]

    ref_p = _bin_props(reference)
    prod_p = _bin_props(production)
    psi = sum((p - r) * math.log(p / r) for r, p in zip(ref_p, prod_p))
    return round(psi, 4)


def compute_ks_2samp(sample_a: list[float], sample_b: list[float]) -> tuple[float, float]:
    """Compute two-sample Kolmogorov-Smirnov D statistic and asymptotic p-value."""
    if not sample_a or not sample_b:
        raise ValueError("Samples must be non-empty")

    a = sorted(sample_a)
    b = sorted(sample_b)
    n, m = len(a), len(b)
    i, j = 0, 0
    max_diff = 0.0

    while i < n and j < m:
        val = a[i] if a[i] < b[j] else b[j]
        while i < n and a[i] == val:
            i += 1
        while j < m and b[j] == val:
            j += 1
        diff = abs(i / n - j / m)
        if diff > max_diff:
            max_diff = diff

    while i < n:
        val = a[i]
        while i < n and a[i] == val:
            i += 1
        max_diff = max(max_diff, abs(i / n - j / m))
    while j < m:
        val = b[j]
        while j < m and b[j] == val:
            j += 1
        max_diff = max(max_diff, abs(i / n - j / m))

    n_eff = (n * m) / (n + m)
    p_value = min(1.0, 2.0 * math.exp(-2.0 * n_eff * (max_diff ** 2)))
    return round(max_diff, 4), round(p_value, 6)


@dataclass
class DriftMonitor:
    """Evaluate feature & prediction drift and generate structured incident payloads."""

    psi_warn: float = 0.10
    psi_crit: float = 0.25
    ks_alpha: float = 0.01

    def evaluate(
        self,
        model_version: str,
        ref_features: dict[str, list[float]],
        prod_features: dict[str, list[float]],
        ref_preds: list[float],
        prod_preds: list[float],
    ) -> dict[str, object]:
        feature_reports: dict[str, dict[str, object]] = {}
        breached_features: list[str] = []
        max_psi = 0.0

        for fname, ref_vals in ref_features.items():
            prod_vals = prod_features[fname]
            psi = compute_psi(ref_vals, prod_vals)
            ks_stat, ks_p = compute_ks_2samp(ref_vals, prod_vals)
            max_psi = max(max_psi, psi)
            status = "CRITICAL" if psi >= self.psi_crit else ("WARNING" if psi >= self.psi_warn else "OK")
            if status != "OK" or ks_p < self.ks_alpha:
                breached_features.append(fname)
            feature_reports[fname] = {"psi": psi, "ks_stat": ks_stat, "ks_p": ks_p, "status": status}

        pred_psi = compute_psi(ref_preds, prod_preds)
        ref_pos_rate = sum(1 for p in ref_preds if p >= 0.5) / len(ref_preds)
        prod_pos_rate = sum(1 for p in prod_preds if p >= 0.5) / len(prod_preds)
        pos_rate_delta = round(prod_pos_rate - ref_pos_rate, 4)

        severity = "HEALTHY"
        action = "NONE"
        if max_psi >= self.psi_crit or pred_psi >= self.psi_crit:
            severity = "CRITICAL"
            action = "TRIGGER_RETRAINING_AND_PAGE_ONCALL"
        elif breached_features or pred_psi >= self.psi_warn:
            severity = "WARNING"
            action = "INCREASE_SAMPLING_AND_SCHEDULE_REVIEW"

        return {
            "alert_id": f"DRIFT-{model_version}",
            "severity": severity,
            "recommended_action": action,
            "breached_features": breached_features,
            "features": feature_reports,
            "prediction_drift": {
                "psi": pred_psi,
                "ref_positive_rate": round(ref_pos_rate, 4),
                "prod_positive_rate": round(prod_pos_rate, 4),
                "positive_rate_delta": pos_rate_delta,
            },
        }


def main() -> int:
    rng = random.Random(42)
    ref_features = {
        "order_amount": [rng.gauss(120.0, 20.0) for _ in range(600)],
        "session_minutes": [rng.gauss(8.0, 2.0) for _ in range(600)],
    }
    prod_stable = {
        "order_amount": [rng.gauss(120.5, 20.0) for _ in range(600)],
        "session_minutes": [rng.gauss(8.05, 2.0) for _ in range(600)],
    }
    prod_drifted = {
        "order_amount": [rng.gauss(175.0, 32.0) for _ in range(600)],
        "session_minutes": [rng.gauss(8.2, 2.1) for _ in range(600)],
    }
    ref_preds = [min(0.99, max(0.01, rng.gauss(0.35, 0.15))) for _ in range(600)]
    prod_preds_stable = [min(0.99, max(0.01, rng.gauss(0.355, 0.15))) for _ in range(600)]
    prod_preds_drifted = [min(0.99, max(0.01, rng.gauss(0.62, 0.18))) for _ in range(600)]

    monitor = DriftMonitor()
    healthy = monitor.evaluate("v2.1", ref_features, prod_stable, ref_preds, prod_preds_stable)
    incident = monitor.evaluate("v2.1", ref_features, prod_drifted, ref_preds, prod_preds_drifted)

    print("Stable Window:", healthy["severity"], "| order_amount PSI:", healthy["features"]["order_amount"]["psi"])  # type: ignore[index]
    print("Drifted Incident:", incident)

    assert compute_ks_2samp([1.0] * 100, [1.0] * 100) == (0.0, 1.0)
    assert compute_ks_2samp([0.0] * 50 + [1.0] * 50, [0.0] * 50 + [1.0] * 50) == (0.0, 1.0)
    assert healthy["severity"] == "HEALTHY"
    assert incident["severity"] == "CRITICAL"
    assert "order_amount" in incident["breached_features"]  # type: ignore[operator]
    assert incident["features"]["order_amount"]["psi"] >= 0.25  # type: ignore[index]
    print("Station 12 drift monitoring checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
