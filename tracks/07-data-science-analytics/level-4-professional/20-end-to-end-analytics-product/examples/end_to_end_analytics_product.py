#!/usr/bin/env python3
"""Station 20 Example: End-to-End Analytics Product (Ingest -> Warehouse -> KPIs/Cohorts -> Lineage -> SCQA)."""

from __future__ import annotations

import math
import random
import sqlite3
import statistics


def _betacf(a: float, b: float, x: float) -> float:
    """Evaluate continued fraction for regularized incomplete beta (Lentz's method)."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_t_two_sided_p(t_stat: float, df: float) -> float:
    """Exact two-sided Student-t p-value using regularized incomplete beta."""
    if df <= 0.0:
        return 1.0
    x = df / (df + t_stat * t_stat)
    return min(1.0, max(0.0, _betainc(df / 2.0, 0.5, x)))


def _student_t_crit_95(df: float) -> float:
    """Find two-sided 95% Student-t critical value via bisection."""
    lo, hi = 1.95, 13.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if _student_t_two_sided_p(mid, df) > 0.05:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def welch_ab_test(treatment: list[float], control: list[float], alpha: float = 0.05) -> dict[str, object]:
    """Run customer-level Welch's two-sample t-test with 95% CI and explicit rollout gate."""
    nt, nc = len(treatment), len(control)
    if nt < 2 or nc < 2:
        raise ValueError("Need at least 2 independent customers per variant.")
    mt, mc = statistics.mean(treatment), statistics.mean(control)
    vt, vc = statistics.variance(treatment), statistics.variance(control)
    se = math.sqrt(vt / nt + vc / nc)
    diff = mt - mc
    if se == 0.0:
        return {
            "n_control": nc,
            "n_treatment": nt,
            "mean_control": round(mc, 2),
            "mean_treatment": round(mt, 2),
            "lift_sar": round(diff, 2),
            "t_stat": 0.0,
            "df": float(nt + nc - 2),
            "p_value": 1.0,
            "ci_95_low": round(diff, 2),
            "ci_95_high": round(diff, 2),
            "statistically_significant": False,
            "decision": "HOLD",
        }
    t_stat = diff / se
    df = ((vt / nt + vc / nc) ** 2) / (((vt / nt) ** 2) / (nt - 1) + ((vc / nc) ** 2) / (nc - 1))
    p_val = _student_t_two_sided_p(t_stat, df)
    t_crit = _student_t_crit_95(df)
    ci_low = diff - t_crit * se
    ci_high = diff + t_crit * se
    significant = (p_val < alpha) and (ci_low > 0.0)
    return {
        "n_control": nc,
        "n_treatment": nt,
        "mean_control": round(mc, 2),
        "mean_treatment": round(mt, 2),
        "lift_sar": round(diff, 2),
        "t_stat": round(t_stat, 4),
        "df": round(df, 2),
        "p_value": round(p_val, 6),
        "ci_95_low": round(ci_low, 2),
        "ci_95_high": round(ci_high, 2),
        "statistically_significant": significant,
        "decision": "ROLLOUT" if significant else "HOLD",
    }


def _generate_clean_events(
    n_customers: int = 80, treatment_lift_sar: float = 165.0, seed: int = 42, inject_contamination: bool = False
) -> list[tuple[str, str, str, str, float, float, str]]:
    """Generate clean customer-partitioned A/B orders with 1 intentional duplicate order_id."""
    rng = random.Random(seed)
    months = ["2025-01", "2025-02", "2025-03"]
    rows: list[tuple[str, str, str, str, float, float, str]] = []
    oid = 1
    for cid_num in range(1, n_customers + 1):
        cid = f"C{cid_num:03d}"
        variant = "treatment" if cid_num % 2 == 0 else "control"
        cohort = months[0] if cid_num <= n_customers // 2 else months[1]
        order_months = [cohort, months[min(2, months.index(cohort) + 1)]] if cid_num % 4 != 0 else [cohort]
        for m in order_months:
            base = 960.0 + (treatment_lift_sar if variant == "treatment" else 0.0)
            gross = round(max(250.0, rng.gauss(base, 145.0)), 2)
            refund = 75.0 if rng.random() < 0.12 else 0.0
            row_variant = "treatment" if (inject_contamination and cid == "C001" and m != cohort) else variant
            rows.append((f"O{oid:04d}", cid, cohort, m, gross, refund, row_variant))
            oid += 1
    # Inject one exact duplicate raw event to exercise staging deduplication
    rows.append(rows[0])
    return rows


def build_end_to_end_product(
    n_customers: int = 80, treatment_lift_sar: float = 165.0, seed: int = 42, inject_contamination: bool = False
) -> dict[str, object]:
    """Execute full lifecycle analytics product in pure Python stdlib + SQLite."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row

    # Stage 1: Raw Ingestion -> Stage 2: Staged & Cleaned Star Schema
    conn.execute(
        """
        CREATE TABLE raw_events (
            order_id TEXT,
            customer_id TEXT,
            cohort_month TEXT,
            order_month TEXT,
            gross_sar REAL,
            refund_sar REAL,
            variant TEXT
        )
        """
    )
    conn.executemany(
        "INSERT INTO raw_events VALUES (?, ?, ?, ?, ?, ?, ?)",
        _generate_clean_events(
            n_customers=n_customers,
            treatment_lift_sar=treatment_lift_sar,
            seed=seed,
            inject_contamination=inject_contamination,
        ),
    )
    conn.executescript(
        """
        CREATE TABLE stg_clean_orders AS
        SELECT DISTINCT order_id, customer_id, cohort_month, order_month,
               ROUND(gross_sar - refund_sar, 2) AS net_sar, variant
        FROM raw_events
        WHERE gross_sar > 0;

        CREATE TABLE mart_exec_kpis AS
        SELECT
            order_month,
            COUNT(*) AS orders,
            COUNT(DISTINCT customer_id) AS active_customers,
            ROUND(SUM(net_sar), 2) AS net_mrr_sar
        FROM stg_clean_orders
        GROUP BY order_month
        ORDER BY order_month;
        """
    )

    # Stage 3: Contract Gate (Uniqueness + Zero A/B Customer Contamination)
    dup_check = conn.execute(
        "SELECT COUNT(*) FROM (SELECT order_id FROM stg_clean_orders GROUP BY order_id HAVING COUNT(*) > 1)"
    ).fetchone()[0]
    if dup_check != 0:
        raise RuntimeError("Data contract failed: duplicates in stg_clean_orders")

    contaminated_customers = conn.execute(
        "SELECT COUNT(*) FROM (SELECT customer_id FROM stg_clean_orders GROUP BY customer_id HAVING COUNT(DISTINCT variant) > 1)"
    ).fetchone()[0]
    if contaminated_customers != 0:
        raise RuntimeError(
            f"Experiment contract failed: {contaminated_customers} customer(s) assigned to multiple A/B variants"
        )

    kpis = [dict(r) for r in conn.execute("SELECT * FROM mart_exec_kpis")]
    # Customer-level average order value to prevent within-customer pseudoreplication
    trt_cust = [
        float(r[0])
        for r in conn.execute(
            "SELECT AVG(net_sar) FROM stg_clean_orders WHERE variant='treatment' GROUP BY customer_id"
        )
    ]
    ctrl_cust = [
        float(r[0])
        for r in conn.execute(
            "SELECT AVG(net_sar) FROM stg_clean_orders WHERE variant='control' GROUP BY customer_id"
        )
    ]
    ab_test = welch_ab_test(trt_cust, ctrl_cust, alpha=0.05)

    # Stage 4: Governed Metric & Lineage Metadata
    lineage_map = {
        "mart_exec_kpis.net_mrr_sar": [
            "stg_clean_orders.net_sar",
            "raw_events.(gross_sar, refund_sar)",
        ]
    }

    # Stage 5: Executive SCQA Product Digest (Gated by Statistical Significance)
    total_mrr = round(sum(float(k["net_mrr_sar"]) for k in kpis), 2)
    action_text = (
        "Roll out Treatment flow"
        if ab_test["decision"] == "ROLLOUT"
        else "Hold rollout — lift is not statistically significant"
    )
    scqa = (
        f"BLUF: {action_text} — customer-level average net order value reached "
        f"{ab_test['mean_treatment']:,.2f} SAR vs {ab_test['mean_control']:,.2f} SAR in Control "
        f"(lift={ab_test['lift_sar']:+.2f} SAR, 95% CI [{ab_test['ci_95_low']:+.2f}, {ab_test['ci_95_high']:+.2f}], "
        f"p={ab_test['p_value']:.4g}, n={ab_test['n_treatment']}+{ab_test['n_control']} uncontaminated customers; "
        f"Total Net MRR: {total_mrr:,.2f} SAR)."
    )
    return {
        "contract_passed": True,
        "contaminated_customers": contaminated_customers,
        "monthly_kpis": kpis,
        "variant_means_sar": {
            "control": ab_test["mean_control"],
            "treatment": ab_test["mean_treatment"],
        },
        "ab_test": ab_test,
        "lineage": lineage_map,
        "executive_brief": scqa,
    }


def main() -> int:
    product = build_end_to_end_product()
    print("=== STATION 20: END-TO-END ANALYTICS PRODUCT ===")
    print("Contract Status :", product["contract_passed"], "| Contaminated:", product["contaminated_customers"])
    print("Monthly KPI Mart:")
    for row in product["monthly_kpis"]:
        print(" ", row)
    print("A/B Test Result   :", product["ab_test"])
    print("Lineage Metadata  :", product["lineage"])
    print("Executive Brief   :", product["executive_brief"])

    assert product["contract_passed"] is True
    assert product["contaminated_customers"] == 0
    assert product["ab_test"]["statistically_significant"] is True
    assert product["ab_test"]["p_value"] < 0.05
    assert product["ab_test"]["ci_95_low"] > 0.0
    assert product["ab_test"]["decision"] == "ROLLOUT"

    # Adversarial check 1: Null-effect experiment must HOLD (never roll out noise)
    null_product = build_end_to_end_product(treatment_lift_sar=0.0, seed=99)
    assert null_product["ab_test"]["decision"] == "HOLD"

    # Adversarial check 2: Cross-variant customer contamination must fail the contract gate
    try:
        build_end_to_end_product(inject_contamination=True)
        raise AssertionError("Expected RuntimeError on contaminated A/B split")
    except RuntimeError as exc:
        assert "multiple A/B variants" in str(exc)

    print("\nAll end-to-end analytics product checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
