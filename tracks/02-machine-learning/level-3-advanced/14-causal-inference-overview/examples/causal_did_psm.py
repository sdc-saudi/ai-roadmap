#!/usr/bin/env python3
"""Station 14 Example: Causal Inference — Confounded Naive Diff vs Propensity IPW & Difference-in-Differences."""

from __future__ import annotations

import math
import random
import statistics


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def fit_propensity_scores(X: list[list[float]], t: list[int]) -> list[float]:
    n, d = len(X), len(X[0])
    w, b = [0.0] * d, 0.0
    for _ in range(360):
        diffs = [sigmoid(sum(wi * xj for wi, xj in zip(w, row)) + b) - ti for row, ti in zip(X, t)]
        for j in range(d):
            w[j] -= 0.30 * (sum(df * X[i][j] for i, df in enumerate(diffs)) / n + 0.001 * w[j])
        b -= 0.30 * sum(diffs) / n
    return [min(0.96, max(0.04, sigmoid(sum(wi * xj for wi, xj in zip(w, row)) + b))) for row in X]


def ipw_ate(y: list[float], t: list[int], prop: list[float]) -> float:
    """Horvitz-Thompson / Hajek stabilized Inverse Probability Weighting ATE."""
    w1_sum = sum(ti / e for ti, e in zip(t, prop))
    w0_sum = sum((1 - ti) / (1.0 - e) for ti, e in zip(t, prop))
    if w1_sum == 0 or w0_sum == 0:
        raise ValueError("Both treated and control samples are required for IPW.")
    ey1 = sum((ti * yi) / e for ti, yi, e in zip(t, y, prop)) / w1_sum
    ey0 = sum(((1 - ti) * yi) / (1.0 - e) for ti, yi, e in zip(t, y, prop)) / w0_sum
    return round(ey1 - ey0, 3)


def did_ate(
    pre_treated: list[float],
    post_treated: list[float],
    pre_control: list[float],
    post_control: list[float],
) -> float:
    """Difference-in-Differences estimator: (T_post - T_pre) - (C_post - C_pre)."""
    delta_t = statistics.mean(post_treated) - statistics.mean(pre_treated)
    delta_c = statistics.mean(post_control) - statistics.mean(pre_control)
    return round(delta_t - delta_c, 3)


def main() -> int:
    rng = random.Random(42)
    true_ate = 4.0  # True causal lift of feature adoption (+4.0 SAR/user)

    # Confounder: user engagement score drives BOTH opting into feature T=1 AND higher baseline spend Y!
    X: list[list[float]] = []
    t_obs: list[int] = []
    y_pre: list[float] = []
    y_post: list[float] = []

    for _ in range(1000):
        engagement = rng.gauss(0.0, 1.0)
        prob_treat = sigmoid(1.1 * engagement - 0.2)
        treated = 1 if rng.random() < prob_treat else 0
        baseline_pre = 20.0 + 7.5 * engagement + rng.gauss(0.0, 1.2)
        seasonal_macro = 1.5  # Common time trend affecting everyone equally
        outcome_post = baseline_pre + seasonal_macro + (true_ate * treated) + rng.gauss(0.0, 1.2)
        X.append([engagement])
        t_obs.append(treated)
        y_pre.append(baseline_pre)
        y_post.append(outcome_post)

    naive_diff = round(
        statistics.mean(y for y, t in zip(y_post, t_obs) if t == 1)
        - statistics.mean(y for y, t in zip(y_post, t_obs) if t == 0),
        3,
    )
    prop_scores = fit_propensity_scores(X, t_obs)
    est_ipw = ipw_ate(y_post, t_obs, prop_scores)
    est_did = did_ate(
        [y for y, t in zip(y_pre, t_obs) if t == 1],
        [y for y, t in zip(y_post, t_obs) if t == 1],
        [y for y, t in zip(y_pre, t_obs) if t == 0],
        [y for y, t in zip(y_post, t_obs) if t == 0],
    )

    print(f"True Ground-Truth ATE        : +{true_ate:.3f}")
    print(f"Naive Confounded Difference  : +{naive_diff:.3f}  (severely biased by selection!)")
    print(f"Propensity IPW Estimate (ATE): +{est_ipw:.3f}")
    print(f"Diff-in-Diff Estimate  (ATT) : +{est_did:.3f}")

    assert abs(naive_diff - true_ate) > 3.5  # Confounding bias > 3.5!
    assert abs(est_ipw - true_ate) < 0.8
    assert abs(est_did - true_ate) < 0.5
    print("All causal inference (IPW + DiD) checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
