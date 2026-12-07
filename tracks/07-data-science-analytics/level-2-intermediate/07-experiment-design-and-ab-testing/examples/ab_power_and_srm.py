#!/usr/bin/env python3
"""Station 07 Example: A/B Sample Size Power Calculator, Runtime Estimator & SRM Chi-Square Check."""

from __future__ import annotations

import math


def norm_ppf(p: float) -> float:
    """Pure-stdlib inverse standard normal CDF (Acklam's rational approximation)."""
    if not 0.0 < p < 1.0:
        raise ValueError("Probability p must be strictly between 0 and 1.")
    a = [
        -3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
        1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00,
    ]
    b = [
        -5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
        6.680131188771972e01, -1.328068155288572e01,
    ]
    c = [
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
        -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00,
    ]
    d = [
        7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00,
    ]
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
        ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
    )


def sample_size_two_proportions(
    p_baseline: float,
    mde_abs: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Compute required sample size per variant (50/50 split) for two-sided z-test."""
    p2 = p_baseline + mde_abs
    if not 0.0 < p2 < 1.0:
        raise ValueError("Target proportion p_baseline + mde_abs must be in (0, 1).")
    p_bar = 0.5 * (p_baseline + p2)
    z_alpha = norm_ppf(1.0 - alpha / 2.0)
    z_beta = norm_ppf(power)
    num = (
        z_alpha * math.sqrt(2.0 * p_bar * (1.0 - p_bar))
        + z_beta * math.sqrt(p_baseline * (1.0 - p_baseline) + p2 * (1.0 - p2))
    ) ** 2
    return math.ceil(num / (mde_abs ** 2))


def check_srm_chi2(n_control: int, n_treatment: int, expected_ratio_control: float = 0.5) -> dict[str, object]:
    """Detect Sample Ratio Mismatch (SRM) using df=1 Pearson Chi-Square test (erfc exact p-value)."""
    total = n_control + n_treatment
    exp_c = total * expected_ratio_control
    exp_t = total * (1.0 - expected_ratio_control)
    chi2 = ((n_control - exp_c) ** 2) / exp_c + ((n_treatment - exp_t) ** 2) / exp_t
    # For df=1, chi2 = Z^2, so P(Chi2 >= x) = erfc(sqrt(x / 2))
    p_value = math.erfc(math.sqrt(chi2 / 2.0))
    return {
        "n_control": n_control,
        "n_treatment": n_treatment,
        "observed_split_pct": round((n_treatment / total) * 100.0, 2),
        "chi2_stat": round(chi2, 4),
        "p_value": round(p_value, 8),
        "srm_detected": p_value < 0.001,
    }


def main() -> int:
    # Checkout conversion test: 10% baseline, +1.5pp MDE, 80% power, alpha=0.05
    n_per_arm = sample_size_two_proportions(p_baseline=0.10, mde_abs=0.015, alpha=0.05, power=0.80)
    daily_users = 2_400
    est_days = max(7, math.ceil((2 * n_per_arm) / daily_users))  # minimum 7 days for weekly cycle

    srm_healthy = check_srm_chi2(5_020, 4_980)
    srm_broken = check_srm_chi2(4_810, 5_190)

    print(f"Required sample size per variant : {n_per_arm:,}")
    print(f"Total sample (50/50 split)       : {2 * n_per_arm:,}")
    print(f"Estimated duration (@{daily_users}/day) : {est_days} days")
    print("\nHealthy 50/50 SRM check :", srm_healthy)
    print("Broken 50/50 SRM check  :", srm_broken)

    assert 6_500 <= n_per_arm <= 6_900
    assert srm_healthy["srm_detected"] is False
    assert srm_broken["srm_detected"] is True
    print("\nAll A/B experiment design & SRM checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
