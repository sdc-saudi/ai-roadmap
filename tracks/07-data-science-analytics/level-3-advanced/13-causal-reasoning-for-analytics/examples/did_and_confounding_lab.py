#!/usr/bin/env python3
"""Station 13 Example: Confounding Bias Correction (Backdoor Adjustment) & Difference-in-Differences (DiD)."""

from __future__ import annotations

import random
import statistics


def confounding_bias_demo(seed: int = 42, n: int = 1200) -> dict[str, float]:
    """Show how VIP tenure confounds naive email-campaign spend lift, and recover true effect via stratification."""
    rng = random.Random(seed)
    rows: list[dict[str, float | str]] = []
    true_effect = 12.0  # True causal uplift of email campaign is only +12 SAR

    for _ in range(n):
        is_vip = 1 if rng.random() < 0.35 else 0
        # VIPs are much more likely to open/receive campaign (75% vs 20%) AND naturally spend +180 SAR more
        treated = 1 if rng.random() < (0.75 if is_vip else 0.20) else 0
        spend = 120.0 + 180.0 * is_vip + true_effect * treated + rng.gauss(0.0, 22.0)
        rows.append({"vip": is_vip, "treated": treated, "spend": spend})

    naive_t = statistics.mean(float(r["spend"]) for r in rows if r["treated"] == 1)
    naive_c = statistics.mean(float(r["spend"]) for r in rows if r["treated"] == 0)
    naive_diff = round(naive_t - naive_c, 2)

    # Backdoor Stratification Formula: sum_z P(Z=z) * (E[Y|T=1, Z=z] - E[Y|T=0, Z=z])
    ate_stratified = 0.0
    for z in (0, 1):
        sub = [r for r in rows if r["vip"] == z]
        p_z = len(sub) / len(rows)
        m1 = statistics.mean(float(r["spend"]) for r in sub if r["treated"] == 1)
        m0 = statistics.mean(float(r["spend"]) for r in sub if r["treated"] == 0)
        ate_stratified += p_z * (m1 - m0)

    return {
        "true_causal_effect_sar": true_effect,
        "naive_biased_diff_sar": naive_diff,
        "backdoor_adjusted_ate_sar": round(ate_stratified, 2),
    }


def difference_in_differences_demo(seed: int = 42) -> dict[str, float]:
    """Estimate causal impact of Express Delivery launch in Jeddah (treated) vs Dammam (control)."""
    rng = random.Random(seed)
    # Months 1..3 = pre-period, Months 4..6 = post-period
    # Jeddah baseline is +20 SAR higher; common macro growth is +4 SAR/month; true launch lift = +32 SAR
    pre_c, pre_t, post_c, post_t = [], [], [], []
    placebo_c_m1, placebo_c_m2, placebo_t_m1, placebo_t_m2 = [], [], [], []

    for month in range(1, 7):
        macro = 4.0 * month
        for _ in range(120):
            y_ctrl = 200.0 + macro + rng.gauss(0.0, 12.0)
            lift = 32.0 if month >= 4 else 0.0
            y_trt = 220.0 + macro + lift + rng.gauss(0.0, 12.0)
            if month <= 3:
                pre_c.append(y_ctrl)
                pre_t.append(y_trt)
                if month == 1:
                    placebo_c_m1.append(y_ctrl); placebo_t_m1.append(y_trt)
                elif month == 3:
                    placebo_c_m2.append(y_ctrl); placebo_t_m2.append(y_trt)
            else:
                post_c.append(y_ctrl)
                post_t.append(y_trt)

    did = (statistics.mean(post_t) - statistics.mean(pre_t)) - (statistics.mean(post_c) - statistics.mean(pre_c))
    placebo_did = (statistics.mean(placebo_t_m2) - statistics.mean(placebo_t_m1)) - (
        statistics.mean(placebo_c_m2) - statistics.mean(placebo_c_m1)
    )
    return {
        "true_launch_lift_sar": 32.0,
        "did_estimate_sar": round(did, 2),
        "pre_trend_placebo_did_sar": round(placebo_did, 2),
    }


def main() -> int:
    conf = confounding_bias_demo()
    did = difference_in_differences_demo()

    print("=== Confounding Bias vs Backdoor Adjustment ===")
    print(" ", conf)
    print("\n=== Difference-in-Differences (Express Delivery Rollout) ===")
    print(" ", did)

    # Naive difference severely overstates (+90+ SAR vs true +12 SAR)
    assert conf["naive_biased_diff_sar"] > 75.0
    assert abs(conf["backdoor_adjusted_ate_sar"] - 12.0) < 4.0
    # DiD closely recovers true +32 SAR and placebo pre-trend is near 0
    assert abs(did["did_estimate_sar"] - 32.0) < 4.0
    assert abs(did["pre_trend_placebo_did_sar"]) < 5.0
    print("\nAll causal reasoning & DiD checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
