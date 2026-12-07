#!/usr/bin/env python3
"""Level 3 Capstone Starter: Star Schema Cohort Retention, RFM Segmentation & Time-Series Forecast."""

from __future__ import annotations

import math
import random
import sqlite3
import statistics


def build_warehouse(seed: int = 42) -> sqlite3.Connection:
    """Create Star Schema SQLite database and populate 8 months of transactions."""
    rng = random.Random(seed)
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE dim_customers (
            customer_id TEXT PRIMARY KEY,
            signup_month TEXT NOT NULL,
            region TEXT NOT NULL
        );
        CREATE TABLE fact_transactions (
            tx_id INTEGER PRIMARY KEY,
            customer_id TEXT NOT NULL REFERENCES dim_customers(customer_id),
            tx_month TEXT NOT NULL,
            net_sar REAL NOT NULL
        );
        """
    )

    months = [f"2025-{m:02d}" for m in range(1, 9)]
    tx_id = 1
    for i in range(1, 241):
        cid = f"C-{i:03d}"
        c_idx = (i - 1) % 8  # Jan..Aug cohorts
        cohort = months[c_idx]
        region = ("Riyadh", "Jeddah", "Dammam")[i % 3]
        conn.execute("INSERT INTO dim_customers VALUES (?, ?, ?)", (cid, cohort, region))

        base_amt = 260.0 + 15.0 * c_idx
        conn.execute(
            "INSERT INTO fact_transactions VALUES (?, ?, ?, ?)",
            (tx_id, cid, cohort, round(rng.gauss(base_amt, 35.0), 2)),
        )
        tx_id += 1
        for off in range(1, 8 - c_idx):
            ret_prob = max(0.20, 0.55 - 0.07 * (off - 1) + 0.03 * c_idx)
            if rng.random() < ret_prob:
                conn.execute(
                    "INSERT INTO fact_transactions VALUES (?, ?, ?, ?)",
                    (tx_id, cid, months[c_idx + off], round(max(80.0, rng.gauss(base_amt, 40.0)), 2)),
                )
                tx_id += 1
    conn.commit()
    return conn


def verify_data_contracts(conn: sqlite3.Connection) -> None:
    """Enforce zero orphan customers and strictly positive revenue before analytics."""
    orphans = conn.execute(
        """
        SELECT COUNT(*) FROM fact_transactions f
        LEFT JOIN dim_customers c ON c.customer_id = f.customer_id
        WHERE c.customer_id IS NULL
        """
    ).fetchone()[0]
    negatives = conn.execute(
        "SELECT COUNT(*) FROM fact_transactions WHERE net_sar <= 0"
    ).fetchone()[0]
    if orphans > 0 or negatives > 0:
        raise ValueError(f"Contract breach: orphans={orphans}, negatives={negatives}")


def sql_cohort_retention(conn: sqlite3.Connection) -> list[dict[str, object]]:
    """Compute M0..M3 retention per signup cohort directly via SQL CTE + Window MAX."""
    sql = """
    WITH activity AS (
        SELECT
            c.signup_month,
            (CAST(substr(f.tx_month, 1, 4) AS INT) - CAST(substr(c.signup_month, 1, 4) AS INT)) * 12
            + (CAST(substr(f.tx_month, 6, 2) AS INT) - CAST(substr(c.signup_month, 6, 2) AS INT)) AS month_offset,
            COUNT(DISTINCT f.customer_id) AS active_users
        FROM fact_transactions f
        JOIN dim_customers c ON c.customer_id = f.customer_id
        GROUP BY c.signup_month, month_offset
    ),
    with_base AS (
        SELECT
            signup_month,
            month_offset,
            active_users,
            MAX(CASE WHEN month_offset = 0 THEN active_users END) OVER (PARTITION BY signup_month) AS cohort_size
        FROM activity
    )
    SELECT
        signup_month,
        month_offset,
        active_users,
        cohort_size,
        ROUND(active_users * 100.0 / cohort_size, 1) AS retention_pct
    FROM with_base
    WHERE month_offset <= 3
    ORDER BY signup_month, month_offset
    """
    return [dict(r) for r in conn.execute(sql)]


def forecast_monthly_revenue(conn: sqlite3.Connection) -> dict[str, object]:
    """Run rolling-origin backtest (Double Exp Smoothing) on monthly revenue and forecast M9."""
    rows = conn.execute(
        """
        SELECT tx_month, ROUND(SUM(net_sar), 2) AS rev_sar
        FROM fact_transactions
        GROUP BY tx_month
        ORDER BY tx_month
        """
    ).fetchall()
    series = [float(r["rev_sar"]) for r in rows]

    apes: list[float] = []
    for h in range(len(series) - 3, len(series)):
        tr = series[:h]
        lvl, slp = tr[0], tr[1] - tr[0]
        for obs in tr[1:]:
            pl = lvl
            lvl = 0.4 * obs + 0.6 * (lvl + slp)
            slp = 0.2 * (lvl - pl) + 0.8 * slp
        pred = lvl + slp
        apes.append(abs(series[h] - pred) / series[h] * 100.0)

    # Fit on full 8 months to forecast Month 9
    lvl, slp = series[0], series[1] - series[0]
    for obs in series[1:]:
        pl = lvl
        lvl = 0.4 * obs + 0.6 * (lvl + slp)
        slp = 0.2 * (lvl - pl) + 0.8 * slp
    return {
        "months": [r["tx_month"] for r in rows],
        "actual_revenue_sar": series,
        "backtest_mape_pct": round(statistics.mean(apes), 2),
        "next_month_forecast_sar": round(lvl + slp, 2),
    }


def main() -> int:
    conn = build_warehouse(seed=42)
    verify_data_contracts(conn)
    cohorts = sql_cohort_retention(conn)
    forecast = forecast_monthly_revenue(conn)

    print("=== LEVEL 3 CAPSTONE: SQL COHORT RETENTION & REVENUE FORECAST ===")
    print("Data Quality Contracts : PASSED (0 orphans, 0 non-positive revenue)")
    print("\nSample Cohort Rows (M0..M3):")
    for row in cohorts[:8]:
        print(" ", row)
    print("\nMonthly Revenue & Rolling-Origin Forecast:")
    print(" ", forecast)

    assert len(cohorts) > 0
    assert all(r["retention_pct"] == 100.0 for r in cohorts if r["month_offset"] == 0)
    assert len(forecast["actual_revenue_sar"]) == 8
    assert forecast["next_month_forecast_sar"] > 0
    print("\nLevel 3 Capstone starter self-checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
