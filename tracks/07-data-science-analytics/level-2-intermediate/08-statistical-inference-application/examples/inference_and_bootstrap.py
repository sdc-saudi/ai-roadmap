#!/usr/bin/env python3
"""Station 08 Example: Two-Proportion Z-Test, Welch t-Test, Bootstrap 95% CI & Holm-Bonferroni."""

from __future__ import annotations

import math
import random
import statistics


def two_proportion_z_test(conv_c: int, n_c: int, conv_t: int, n_t: int) -> dict[str, float]:
    """Two-sided two-proportion z-test with unpooled 95% confidence interval for uplift."""
    p_c = conv_c / n_c
    p_t = conv_t / n_t
    diff = p_t - p_c
    p_pool = (conv_c + conv_t) / (n_c + n_t)
    se_pool = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n_c + 1.0 / n_t))
    z_stat = diff / se_pool
    p_val = math.erfc(abs(z_stat) / math.sqrt(2.0))

    se_unpooled = math.sqrt(p_c * (1.0 - p_c) / n_c + p_t * (1.0 - p_t) / n_t)
    ci_lo = diff - 1.96 * se_unpooled
    ci_hi = diff + 1.96 * se_unpooled
    return {
        "rate_control": round(p_c * 100, 3),
        "rate_treatment": round(p_t * 100, 3),
        "abs_uplift_pp": round(diff * 100, 3),
        "z_stat": round(z_stat, 4),
        "p_value": round(p_val, 6),
        "ci95_lo_pp": round(ci_lo * 100, 3),
        "ci95_hi_pp": round(ci_hi * 100, 3),
    }


def _student_t_two_sided_p(t_abs: float, df: float) -> float:
    """Numerical two-sided Student-t p-value via trig substitution (x = sqrt(df) * tan(u))."""
    if t_abs == 0.0:
        return 1.0
    theta = math.atan(t_abs / math.sqrt(df))
    coef = math.exp(math.lgamma((df + 1.0) / 2.0) - math.lgamma(df / 2.0)) / math.sqrt(math.pi)
    steps = 800
    h = theta / steps
    total = 0.0
    for i in range(steps + 1):
        u = i * h
        fx = coef * (math.cos(u) ** (df - 1.0))
        weight = 1.0 if i in (0, steps) else (4.0 if i % 2 == 1 else 2.0)
        total += weight * fx
    cdf_half = (h / 3.0) * total
    return max(0.0, min(1.0, 1.0 - 2.0 * cdf_half))


def welch_t_test(control_vals: list[float], treatment_vals: list[float]) -> dict[str, float]:
    """Welch's unequal-variance t-test comparing continuous metrics."""
    n1, n2 = len(control_vals), len(treatment_vals)
    m1, m2 = statistics.mean(control_vals), statistics.mean(treatment_vals)
    v1, v2 = statistics.variance(control_vals), statistics.variance(treatment_vals)
    se = math.sqrt(v1 / n1 + v2 / n2)
    if se == 0.0:
        return {
            "mean_control": round(m1, 2),
            "mean_treatment": round(m2, 2),
            "diff": round(m2 - m1, 2),
            "t_stat": 0.0 if m2 == m1 else float("inf"),
            "df": float(n1 + n2 - 2),
            "p_value": 1.0 if m2 == m1 else 0.0,
        }
    t_stat = (m2 - m1) / se
    df = ((v1 / n1 + v2 / n2) ** 2) / (((v1 / n1) ** 2) / (n1 - 1) + ((v2 / n2) ** 2) / (n2 - 1))
    p_val = _student_t_two_sided_p(abs(t_stat), df)
    return {
        "mean_control": round(m1, 2),
        "mean_treatment": round(m2, 2),
        "diff": round(m2 - m1, 2),
        "t_stat": round(t_stat, 4),
        "df": round(df, 1),
        "p_value": round(p_val, 6),
    }


def bootstrap_diff_ci(
    control_vals: list[float],
    treatment_vals: list[float],
    stat_fn=statistics.median,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Deterministic percentile bootstrap 95% CI for difference in any statistic (e.g. median)."""
    rng = random.Random(seed)
    n1, n2 = len(control_vals), len(treatment_vals)
    diffs: list[float] = []
    for _ in range(n_boot):
        s1 = rng.choices(control_vals, k=n1)
        s2 = rng.choices(treatment_vals, k=n2)
        diffs.append(stat_fn(s2) - stat_fn(s1))
    diffs.sort()
    obs = stat_fn(treatment_vals) - stat_fn(control_vals)
    lo = diffs[int(0.025 * n_boot)]
    hi = diffs[int(0.975 * n_boot)]
    return round(obs, 2), round(lo, 2), round(hi, 2)


def holm_bonferroni(p_values: list[tuple[str, float]], alpha: float = 0.05) -> list[dict[str, object]]:
    """Control family-wise error rate across multiple hypotheses."""
    m = len(p_values)
    ordered = sorted(p_values, key=lambda x: x[1])
    results: list[dict[str, object]] = []
    rejected_chain = True
    for rank, (name, p) in enumerate(ordered):
        threshold = alpha / (m - rank)
        is_sig = rejected_chain and (p <= threshold)
        if not is_sig:
            rejected_chain = False
        results.append(
            {"hypothesis": name, "p_value": p, "holm_threshold": round(threshold, 5), "significant": is_sig}
        )
    return results


def main() -> int:
    z_res = two_proportion_z_test(conv_c=640, n_c=6400, conv_t=748, n_t=6400)
    rng = random.Random(42)
    rev_c = [round(rng.expovariate(1 / 220.0), 2) for _ in range(300)]
    rev_t = [round(rng.expovariate(1 / 295.0), 2) for _ in range(300)]
    t_res = welch_t_test(rev_c, rev_t)
    boot_obs, boot_lo, boot_hi = bootstrap_diff_ci(rev_c, rev_t, stat_fn=statistics.median, n_boot=1000, seed=42)
    holm = holm_bonferroni(
        [("iOS", 0.009), ("Web", 0.014), ("Android", 0.039), ("Tablet", 0.42)]
    )

    print("=== Two-Proportion Z-Test ===")
    print(" ", z_res)
    print("\n=== Welch Two-Sample t-Test (Revenue) ===")
    print(" ", t_res)
    print(f"\n=== Bootstrap 95% CI (Median Revenue Diff) ===\n  obs={boot_obs}, 95% CI=[{boot_lo}, {boot_hi}]")
    print("\n=== Holm-Bonferroni Multiple Testing Correction ===")
    for row in holm:
        print(" ", row)

    assert z_res["p_value"] < 0.01
    assert z_res["ci95_lo_pp"] > 0.0
    assert t_res["diff"] > 0 and t_res["p_value"] < 0.05
    assert boot_lo < boot_obs < boot_hi
    assert [r["significant"] for r in holm] == [True, True, False, False]
    print("\nAll statistical inference & bootstrap checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
