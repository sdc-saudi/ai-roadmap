#!/usr/bin/env python3
"""Station 09 Example: Imbalanced Data, Cost-Sensitive Thresholding & Platt Calibration."""

from __future__ import annotations

import math
import random
import statistics


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, z))))


def logit(p: float) -> float:
    p = min(1.0 - 1e-6, max(1e-6, p))
    return math.log(p / (1.0 - p))


def fit_weighted_logistic(
    X: list[list[float]], y: list[int], pos_weight: float = 1.0, lr: float = 0.15, epochs: int = 240
) -> tuple[list[float], float]:
    n, d = len(X), len(X[0])
    w = [0.0] * d
    b = 0.0
    for _ in range(epochs):
        gw = [0.0] * d
        gb = 0.0
        for row, yi in zip(X, y):
            p = sigmoid(sum(wi * xj for wi, xj in zip(w, row)) + b)
            weight = pos_weight if yi == 1 else 1.0
            diff = weight * (p - yi)
            gb += diff
            for j in range(d):
                gw[j] += diff * row[j]
        for j in range(d):
            w[j] -= lr * (gw[j] / n + 0.01 * w[j])
        b -= lr * (gb / n)
    return w, b


def predict_probs(X: list[list[float]], w: list[float], b: float) -> list[float]:
    return [sigmoid(sum(wi * xj for wi, xj in zip(w, row)) + b) for row in X]


def fit_platt_calibrator(raw_probs: list[float], y_cal: list[int]) -> tuple[float, float]:
    """Fit 1D logistic recalibration sigmoid(a * logit(p) + b) on untouched calibration fold."""
    a, b = 1.0, 0.0
    logits = [logit(p) for p in raw_probs]
    n = len(logits)
    for _ in range(300):
        ga = gb = 0.0
        for z, yi in zip(logits, y_cal):
            p = sigmoid(a * z + b)
            diff = p - yi
            ga += diff * z
            gb += diff
        a -= 0.12 * (ga / n)
        b -= 0.12 * (gb / n)
    return a, b


def apply_platt(raw_probs: list[float], a: float, b: float) -> list[float]:
    return [sigmoid(a * logit(p) + b) for p in raw_probs]


def brier_score(y_true: list[int], probs: list[float]) -> float:
    return round(sum((p - y) ** 2 for p, y in zip(probs, y_true)) / len(y_true), 5)


def expected_calibration_error(y_true: list[int], probs: list[float], n_bins: int = 5) -> float:
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idxs = [i for i, p in enumerate(probs) if (lo <= p < hi or (b == n_bins - 1 and p == 1.0))]
        if not idxs:
            continue
        avg_conf = statistics.mean(probs[i] for i in idxs)
        avg_acc = statistics.mean(y_true[i] for i in idxs)
        ece += (len(idxs) / n) * abs(avg_acc - avg_conf)
    return round(ece, 5)


def optimal_cost_threshold(
    y_true: list[int], probs: list[float], cost_fp: float = 1.0, cost_fn: float = 8.0
) -> tuple[float, float]:
    best_t, best_cost = 0.5, float("inf")
    for step in range(5, 95, 5):
        t = step / 100.0
        fp = sum(1 for yt, p in zip(y_true, probs) if yt == 0 and p >= t)
        fn = sum(1 for yt, p in zip(y_true, probs) if yt == 1 and p < t)
        total_cost = fp * cost_fp + fn * cost_fn
        if total_cost < best_cost:
            best_cost = total_cost
            best_t = t
    return best_t, best_cost


def main() -> int:
    rng = random.Random(42)
    X = [[rng.gauss(0, 1.0), rng.gauss(0, 1.0)] for _ in range(700)]
    y = [1 if (1.8 * r[0] - 1.5 * r[1] + rng.gauss(0, 0.45)) > 2.3 else 0 for r in X]

    # Split: train (400), calibration (150), test (150)
    X_tr, y_tr = X[:400], y[:400]
    X_cal, y_cal = X[400:550], y[400:550]
    X_te, y_te = X[550:], y[550:]

    # Heavy pos_weight inflates predicted probabilities and harms calibration!
    w, b = fit_weighted_logistic(X_tr, y_tr, pos_weight=8.0)
    raw_cal = predict_probs(X_cal, w, b)
    raw_te = predict_probs(X_te, w, b)

    platt_a, platt_b = fit_platt_calibrator(raw_cal, y_cal)
    cal_te = apply_platt(raw_te, platt_a, platt_b)

    brier_raw, ece_raw = brier_score(y_te, raw_te), expected_calibration_error(y_te, raw_te)
    brier_cal, ece_cal = brier_score(y_te, cal_te), expected_calibration_error(y_te, cal_te)

    best_t, min_cost = optimal_cost_threshold(y_cal, apply_platt(raw_cal, platt_a, platt_b), cost_fp=1.0, cost_fn=8.0)
    default_cost = sum(1 for yt, p in zip(y_cal, apply_platt(raw_cal, platt_a, platt_b)) if yt == 0 and p >= 0.5) * 1.0 + sum(
        1 for yt, p in zip(y_cal, apply_platt(raw_cal, platt_a, platt_b)) if yt == 1 and p < 0.5
    ) * 8.0

    print(f"Positive Rate (Imbalanced): {sum(y)/len(y):.2%}")
    print(f"Weighted Model Raw Probs  -> Brier={brier_raw:.5f}, ECE={ece_raw:.5f}")
    print(f"Platt-Calibrated Probs    -> Brier={brier_cal:.5f}, ECE={ece_cal:.5f}")
    print(f"Threshold Cost (t=0.50 -> {default_cost:.1f}) vs Cost-Optimal (t={best_t:.2f} -> {min_cost:.1f})")

    assert brier_cal < brier_raw and ece_cal < ece_raw
    assert min_cost <= default_cost
    print("All imbalanced handling and calibration checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
