#!/usr/bin/env python3
"""Station 15 Example: Algorithmic Fairness (Demographic Parity, Equal Opportunity) & Robustness Testing."""

from __future__ import annotations

import math
import random
import statistics


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def group_metrics(y_true: list[int], preds: list[int], groups: list[str]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for g in sorted(set(groups)):
        idxs = [i for i, grp in enumerate(groups) if grp == g]
        n = len(idxs)
        pos_rate = sum(preds[i] for i in idxs) / n
        pos_true = [i for i in idxs if y_true[i] == 1]
        neg_true = [i for i in idxs if y_true[i] == 0]
        tpr = sum(preds[i] for i in pos_true) / len(pos_true) if pos_true else 0.0
        fpr = sum(preds[i] for i in neg_true) / len(neg_true) if neg_true else 0.0
        acc = sum(1 for i in idxs if preds[i] == y_true[i]) / n
        out[g] = {
            "pos_rate": round(pos_rate, 4),
            "tpr": round(tpr, 4),
            "fpr": round(fpr, 4),
            "acc": round(acc, 4),
        }
    return out


def fairness_gaps(metrics: dict[str, dict[str, float]]) -> dict[str, float]:
    vals = list(metrics.values())
    dp = max(m["pos_rate"] for m in vals) - min(m["pos_rate"] for m in vals)
    eo_tpr = max(m["tpr"] for m in vals) - min(m["tpr"] for m in vals)
    fpr_gap = max(m["fpr"] for m in vals) - min(m["fpr"] for m in vals)
    return {
        "demographic_parity_diff": round(dp, 4),
        "equal_opportunity_tpr_diff": round(eo_tpr, 4),
        "equalized_odds_max_diff": round(max(eo_tpr, fpr_gap), 4),
    }


def calibrate_equal_opportunity_thresholds(
    y_true: list[int], probs: list[float], groups: list[str], target_tpr: float = 0.80
) -> dict[str, float]:
    """Select group-specific thresholds to match target TPR across demographic groups."""
    thresholds: dict[str, float] = {}
    for g in sorted(set(groups)):
        pos_probs = [probs[i] for i in range(len(y_true)) if groups[i] == g and y_true[i] == 1]
        if not pos_probs:
            thresholds[g] = 0.5
            continue
        best_t, best_err = 0.5, float("inf")
        for step in range(15, 85, 2):
            t = step / 100.0
            tpr = sum(1 for p in pos_probs if p >= t) / len(pos_probs)
            err = abs(tpr - target_tpr)
            if err < best_err:
                best_err = err
                best_t = t
        thresholds[g] = best_t
    return thresholds


def perturbation_flip_rate(
    X: list[list[float]], scorer, noise_std: float = 0.12, seed: int = 42
) -> float:
    """Measure prediction stability under small Gaussian feature perturbations."""
    rng = random.Random(seed)
    flips = 0
    for row in X:
        base_pred = 1 if scorer(row) >= 0.5 else 0
        noisy = [v + rng.gauss(0.0, noise_std) for v in row]
        noisy_pred = 1 if scorer(noisy) >= 0.5 else 0
        if base_pred != noisy_pred:
            flips += 1
    return round(flips / len(X), 4)


def main() -> int:
    rng = random.Random(42)
    X: list[list[float]] = []
    y: list[int] = []
    groups: list[str] = []

    # Group_B has systematically shifted proxy feature x1 while true qualification depends on x0 + x1
    for _ in range(500):
        g = "Group_A" if rng.random() < 0.5 else "Group_B"
        skill = rng.gauss(0.0, 1.0)
        proxy = skill - (0.7 if g == "Group_B" else 0.0) + rng.gauss(0.0, 0.4)
        qualified = 1 if (1.6 * skill + rng.gauss(0, 0.35)) > 0.0 else 0
        X.append([skill, proxy])
        y.append(qualified)
        groups.append(g)

    # Unmitigated scorer relies heavily on biased proxy feature
    scorer = lambda r: sigmoid(0.8 * r[0] + 1.8 * r[1])
    probs = [scorer(r) for r in X]
    raw_preds = [1 if p >= 0.5 else 0 for p in probs]

    raw_gm = group_metrics(y, raw_preds, groups)
    raw_gaps = fairness_gaps(raw_gm)

    # Equal Opportunity post-processing threshold adjustment
    eq_thresholds = calibrate_equal_opportunity_thresholds(y, probs, groups, target_tpr=0.80)
    mitigated_preds = [1 if p >= eq_thresholds[g] else 0 for p, g in zip(probs, groups)]
    mit_gm = group_metrics(y, mitigated_preds, groups)
    mit_gaps = fairness_gaps(mit_gm)

    flip_rate = perturbation_flip_rate(X, scorer, noise_std=0.10, seed=42)

    print("Before Fairness Mitigation:", raw_gm, "-> Gaps:", raw_gaps)
    print("Group Thresholds Chosen   :", eq_thresholds)
    print("After Equal Opportunity   :", mit_gm, "-> Gaps:", mit_gaps)
    print(f"Robustness Noise Flip Rate (std=0.10): {flip_rate:.2%}")

    assert raw_gaps["equal_opportunity_tpr_diff"] > 0.15
    assert mit_gaps["equal_opportunity_tpr_diff"] < 0.06
    assert flip_rate < 0.10
    print("All robustness and fairness mitigation checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
