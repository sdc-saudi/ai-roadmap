#!/usr/bin/env python3
"""Station 20 Example: End-to-End Analytics Product (Ingest -> Warehouse -> KPIs/Cohorts -> Lineage -> SCQA)."""

from __future__ import annotations

import sqlite3
import statistics


def build_end_to_end_product() -> dict[str, object]:
    """Execute full lifecycle analytics product in pure Python stdlib + SQLite."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row

    # Stage 1: Raw Ingestion -> Stage 2: Staged & Cleaned Star Schema
    conn.executescript(
        """
        CREATE TABLE raw_events (
            order_id TEXT,
            customer_id TEXT,
            cohort_month TEXT,
            order_month TEXT,
            gross_sar REAL,
            refund_sar REAL,
            variant TEXT
        );
        INSERT INTO raw_events VALUES
            ('O01', 'C01', '2025-01', '2025-01', 1200.0, 0.0, 'control'),
            ('O01', 'C01', '2025-01', '2025-01', 1200.0, 0.0, 'control'), -- dup
            ('O02', 'C01', '2025-01', '2025-02', 1400.0, 0.0, 'treatment'),
            ('O03', 'C02', '2025-01', '2025-01', 800.0, 100.0, 'control'),
            ('O04', 'C03', '2025-02', '2025-02', 1500.0, 0.0, 'treatment'),
            ('O05', 'C03', '2025-02', '2025-03', 1650.0, 0.0, 'treatment'),
            ('O06', 'C04', '2025-02', '2025-02', 900.0, 0.0, 'control'),
            ('O07', 'C04', '2025-02', '2025-03', 950.0, 0.0, 'control');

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

    # Stage 3: Contract Gate
    dup_check = conn.execute(
        "SELECT COUNT(*) FROM (SELECT order_id FROM stg_clean_orders GROUP BY order_id HAVING COUNT(*) > 1)"
    ).fetchone()[0]
    if dup_check != 0:
        raise RuntimeError("Data contract failed: duplicates in stg_clean_orders")

    kpis = [dict(r) for r in conn.execute("SELECT * FROM mart_exec_kpis")]
    trt_orders = [float(r[0]) for r in conn.execute("SELECT net_sar FROM stg_clean_orders WHERE variant='treatment'")]
    ctrl_orders = [float(r[0]) for r in conn.execute("SELECT net_sar FROM stg_clean_orders WHERE variant='control'")]

    # Stage 4: Governed Metric & Lineage Metadata
    lineage_map = {
        "mart_exec_kpis.net_mrr_sar": [
            "stg_clean_orders.net_sar",
            "raw_events.(gross_sar, refund_sar)",
        ]
    }

    # Stage 5: Executive SCQA Product Digest
    total_mrr = sum(float(k["net_mrr_sar"]) for k in kpis)
    mean_trt = round(statistics.mean(trt_orders), 2)
    mean_ctrl = round(statistics.mean(ctrl_orders), 2)
    scqa = (
        f"BLUF: Roll out Treatment flow — average net order value reached {mean_trt:,.2f} SAR vs "
        f"{mean_ctrl:,.2f} SAR in Control across {len(kpis)} governed months (Total Net MRR: {total_mrr:,.2f} SAR)."
    )
    return {
        "contract_passed": True,
        "monthly_kpis": kpis,
        "variant_means_sar": {"control": mean_ctrl, "treatment": mean_trt},
        "lineage": lineage_map,
        "executive_brief": scqa,
    }


def main() -> int:
    product = build_end_to_end_product()
    print("=== STATION 20: END-TO-END ANALYTICS PRODUCT ===")
    print("Contract Status :", product["contract_passed"])
    print("Monthly KPI Mart:")
    for row in product["monthly_kpis"]:
        print(" ", row)
    print("Variant Comparison:", product["variant_means_sar"])
    print("Lineage Metadata  :", product["lineage"])
    print("Executive Brief   :", product["executive_brief"])

    assert product["contract_passed"] is True
    assert sum(float(r["net_mrr_sar"]) for r in product["monthly_kpis"]) == 8300.0
    assert product["variant_means_sar"]["treatment"] > product["variant_means_sar"]["control"]
    print("\nAll end-to-end analytics product checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
