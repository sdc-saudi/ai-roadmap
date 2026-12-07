#!/usr/bin/env python3
"""Station 10 Example: Permutation Feature Importance, Local Attribution & Slice Error Analysis."""

from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict


def predict_score(row: list[float], w: list[float], b: float) -> float:
    z = max(-30.0, min(30.0, sum(wi * xj for wi, xj in zip(w, row)) + b))
    return 1.0 / (1.0 + math.exp(-z))


def accuracy_metric(y_true: list[int], probs: list[float]) -> float:
    return sum(1 for yt, p in zip(y_true, probs) if (1 if p >= 0.5 else 0) == yt) / len(y_true)


def permutation_importance(
    X_val: list[list[float]],
    y_val: list[int],
    w: list[float],
    b: float,
    feature_names: list[str],
    n_repeats: int = 8,
    seed: int = 42,
) -> list[tuple[str, float, float]]:
    """Measure drop in validation accuracy when each feature column is randomly shuffled."""
    rng = random.Random(seed)
    base_probs = [predict_score(r, w, b) for r in X_val]
    base_acc = accuracy_metric(y_val, base_probs)

    results: list[tuple[str, float, float]] = []
    for col_idx, name in enumerate(feature_names):
        drops: list[float] = []
        col_vals = [row[col_idx] for row in X_val]
        for _ in range(n_repeats):
            shuffled = list(col_vals)
            rng.shuffle(shuffled)
            X_perm = [
                [shuffled[i] if j == col_idx else X_val[i][j] for j in range(len(feature_names))]
                for i in range(len(X_val))
            ]
            perm_acc = accuracy_metric(y_val, [predict_score(r, w, b) for r in X_perm])
            drops.append(base_acc - perm_acc)
        results.append((name, round(statistics.mean(drops), 4), round(statistics.pstdev(drops), 4)))
    results.sort(key=lambda item: item[1], reverse=True)
    return results


def local_leave_one_out(
    row: list[float], baseline: list[float], w: list[float], b: float, feature_names: list[str]
) -> dict[str, float]:
    base_prob = predict_score(row, w, b)
    contrib: dict[str, float] = {}
    for j, name in enumerate(feature_names):
        masked = [baseline[j] if k == j else row[k] for k in range(len(row))]
        contrib[name] = round(base_prob - predict_score(masked, w, b), 4)
    return contrib


def slice_error_report(
    y_true: list[int], probs: list[float], slices: list[str]
) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for yt, p, sl in zip(y_true, probs, slices):
        grouped[sl].append((yt, 1 if p >= 0.5 else 0))

    report: dict[str, dict[str, float]] = {}
    for sl, pairs in sorted(grouped.items()):
        n = len(pairs)
        acc = sum(1 for a, b in pairs if a == b) / n
        fn = sum(1 for a, b in pairs if a == 1 and b == 0)
        pos = sum(1 for a, _ in pairs if a == 1)
        fnr = fn / pos if pos else 0.0
        report[sl] = {"count": float(n), "accuracy": round(acc, 4), "fn_rate": round(fnr, 4)}
    return report


def main() -> int:
    rng = random.Random(42)
    feature_names = ["late_payments", "utilization", "tenure_months", "noise_feature"]
    X: list[list[float]] = []
    y: list[int] = []
    slices: list[str] = []

    for _ in range(300):
        seg = rng.choice(["enterprise", "midmarket", "new_startup"])
        late = rng.gauss(0, 1)
        util = rng.gauss(0, 1)
        tenure = rng.gauss(0, 1)
        noise = rng.gauss(0, 1)
        # "new_startup" slice has an unmodeled interaction risk causing higher false negatives
        extra = 1.6 if (seg == "new_startup" and util > 0.2) else 0.0
        logit_true = 2.0 * late + 1.2 * util - 0.8 * tenure + extra
        y.append(1 if rng.random() < 1.0 / (1.0 + math.exp(-logit_true)) else 0)
        X.append([late, util, tenure, noise])
        slices.append(seg)

    # Known model weights that miss the startup-specific risk
    w = [2.0, 1.2, -0.8, 0.02]
    b = 0.0

    imp = permutation_importance(X, y, w, b, feature_names, n_repeats=8, seed=42)
    baseline_row = [statistics.mean(r[j] for r in X) for j in range(len(feature_names))]
    local_exp = local_leave_one_out(X[0], baseline_row, w, b, feature_names)
    probs = [predict_score(r, w, b) for r in X]
    slices_rep = slice_error_report(y, probs, slices)

    print("Permutation Importance (Acc Drop):")
    for fname, mean_d, std_d in imp:
        print(f"  {fname:<16} -> {mean_d:+.4f} ± {std_d:.4f}")
    print("\nLocal Attribution for Row 0:", local_exp)
    print("\nSlice Error Analysis:")
    for sl, metrics in slices_rep.items():
        print(f"  {sl:<14} -> {metrics}")

    assert imp[0][0] == "late_payments"
    assert abs(imp[-1][1]) < 0.03  # noise_feature near zero importance
    assert slices_rep["new_startup"]["fn_rate"] > slices_rep["enterprise"]["fn_rate"]
    print("\nAll explainability and slice error analysis checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
