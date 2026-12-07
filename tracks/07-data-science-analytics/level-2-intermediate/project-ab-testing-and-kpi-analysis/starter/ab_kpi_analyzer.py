#!/usr/bin/env python3
"""Level 2 Capstone Starter: End-to-End A/B Experiment Audit, Statistical Inference & SCQA Decision Brief."""

from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass


@dataclass(frozen=True)
class VariantStats:
    name: str
    visitors: int
    conversions: int
    revenues_sar: list[float]
    refunds: int


def simulate_experiment_data(seed: int = 42) -> tuple[VariantStats, VariantStats]:
    """Generate deterministic A/B test data (Control vs Guided Checkout Treatment)."""
    rng = random.Random(seed)
    n_c, n_t = 5_000, 5_030
    conv_c, conv_t = 510, 614  # 10.2% vs 12.2%
    rev_c = [round(rng.lognormvariate(5.3, 0.45), 2) for _ in range(conv_c)]
    rev_t = [round(rng.lognormvariate(5.33, 0.45), 2) for _ in range(conv_t)]
    return (
        VariantStats("control", n_c, conv_c, rev_c, refunds=14),
        VariantStats("treatment", n_t, conv_t, rev_t, refunds=17),
    )


def srm_check(n_c: int, n_t: int) -> tuple[float, bool]:
    total = n_c + n_t
    exp = total / 2.0
    chi2 = ((n_c - exp) ** 2 + (n_t - exp) ** 2) / exp
    p = math.erfc(math.sqrt(chi2 / 2.0))
    return round(p, 5), p < 0.001


def analyze_ab_experiment(ctrl: VariantStats, trt: VariantStats) -> dict[str, object]:
    """Run SRM gate, two-proportion Z-test, bootstrap CI on order revenue, and guardrail check."""
    srm_p, srm_failed = srm_check(ctrl.visitors, trt.visitors)
    if srm_failed:
        raise RuntimeError(f"SRM detected (p={srm_p}). Halt analysis and inspect assignment.")

    p_c = ctrl.conversions / ctrl.visitors
    p_t = trt.conversions / trt.visitors
    diff = p_t - p_c
    p_pool = (ctrl.conversions + trt.conversions) / (ctrl.visitors + trt.visitors)
    se_pool = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / ctrl.visitors + 1.0 / trt.visitors))
    z_stat = diff / se_pool
    p_val = math.erfc(abs(z_stat) / math.sqrt(2.0))

    se_unp = math.sqrt(p_c * (1 - p_c) / ctrl.visitors + p_t * (1 - p_t) / trt.visitors)
    ci_lo = diff - 1.96 * se_unp
    ci_hi = diff + 1.96 * se_unp

    # Guardrail: refund rate among conversions must stay <= 4.0%
    refund_c = ctrl.refunds / ctrl.conversions
    refund_t = trt.refunds / trt.conversions
    guardrail_ok = refund_t <= 0.04

    # Bootstrap median order value difference
    rng = random.Random(42)
    boot_diffs = sorted(
        statistics.median(rng.choices(trt.revenues_sar, k=len(trt.revenues_sar)))
        - statistics.median(rng.choices(ctrl.revenues_sar, k=len(ctrl.revenues_sar)))
        for _ in range(500)
    )
    med_ci = (round(boot_diffs[12], 2), round(boot_diffs[487], 2))

    ship_decision = "SHIP" if (p_val < 0.05 and ci_lo > 0.005 and guardrail_ok) else "HOLD"
    return {
        "srm_p_value": srm_p,
        "srm_passed": not srm_failed,
        "control_conv_pct": round(p_c * 100, 2),
        "treatment_conv_pct": round(p_t * 100, 2),
        "uplift_pp": round(diff * 100, 2),
        "ci95_pp": (round(ci_lo * 100, 2), round(ci_hi * 100, 2)),
        "p_value": round(p_val, 6),
        "refund_rate_pct": {"control": round(refund_c * 100, 2), "treatment": round(refund_t * 100, 2)},
        "guardrail_ok": guardrail_ok,
        "median_aov_diff_ci95": med_ci,
        "decision": ship_decision,
    }


def render_executive_summary(res: dict[str, object]) -> str:
    return "\n".join(
        [
            "=== LEVEL 2 CAPSTONE: A/B TEST & KPI SCQA REPORT ===",
            f"BLUF / DECISION : {res['decision']} — Guided Checkout lifted conversion by +{res['uplift_pp']}pp "
            f"(95% CI {res['ci95_pp']}pp, p={res['p_value']}) with refunds safely under 4%.",
            f"SRM Gate        : PASSED (p={res['srm_p_value']})",
            f"Conversion      : Control {res['control_conv_pct']}% -> Treatment {res['treatment_conv_pct']}%",
            f"Guardrail       : Treatment refund rate {res['refund_rate_pct']['treatment']}% (<= 4.0% OK={res['guardrail_ok']})",
            f"Median AOV CI95 : {res['median_aov_diff_ci95']} SAR",
        ]
    )


def main() -> int:
    ctrl, trt = simulate_experiment_data(seed=42)
    result = analyze_ab_experiment(ctrl, trt)
    print(render_executive_summary(result))

    assert result["srm_passed"] is True
    assert result["p_value"] < 0.01
    assert result["guardrail_ok"] is True
    assert result["decision"] == "SHIP"
    print("\nLevel 2 Capstone starter self-checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
