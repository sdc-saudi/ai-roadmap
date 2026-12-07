#!/usr/bin/env python3
"""Station 14 Example: Star Schema Modeling in SQLite + CTEs & Window Functions (RANK, Running Sum, 7d MA, LAG)."""

from __future__ import annotations

import sqlite3


def build_star_schema_db() -> sqlite3.Connection:
    """Create a Kimball Star Schema (dim_customers, dim_products, dim_date, fact_order_lines)."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE dim_customers (
            customer_sk INTEGER PRIMARY KEY,
            customer_id TEXT NOT NULL,
            customer_name TEXT NOT NULL,
            segment TEXT NOT NULL,
            is_current INTEGER NOT NULL
        );
        CREATE TABLE dim_products (
            product_sk INTEGER PRIMARY KEY,
            product_name TEXT NOT NULL,
            category TEXT NOT NULL
        );
        CREATE TABLE dim_date (
            date_key TEXT PRIMARY KEY,
            year_month TEXT NOT NULL,
            day_of_week TEXT NOT NULL
        );
        CREATE TABLE fact_order_lines (
            line_id INTEGER PRIMARY KEY,
            order_id TEXT NOT NULL,
            customer_sk INTEGER NOT NULL REFERENCES dim_customers(customer_sk),
            product_sk INTEGER NOT NULL REFERENCES dim_products(product_sk),
            date_key TEXT NOT NULL REFERENCES dim_date(date_key),
            net_revenue_sar REAL NOT NULL
        );
        """
    )

    conn.executemany(
        "INSERT INTO dim_customers VALUES (?, ?, ?, ?, ?)",
        [
            (1, "C01", "شركة أفق", "Enterprise", 1),
            (2, "C02", "متجر رواد", "SMB", 1),
            (3, "C03", "مؤسسة بيان", "Enterprise", 1),
        ],
    )
    conn.executemany(
        "INSERT INTO dim_products VALUES (?, ?, ?)",
        [
            (1, "Analytics Pro", "Software"),
            (2, "Warehouse Sync", "Software"),
            (3, "SQL Bootcamp", "Training"),
            (4, "BI Executive Pack", "Training"),
        ],
    )
    dates = [
        ("2025-01-05", "2025-01", "Sun"),
        ("2025-01-12", "2025-01", "Sun"),
        ("2025-02-02", "2025-02", "Sun"),
        ("2025-02-10", "2025-02", "Mon"),
        ("2025-03-03", "2025-03", "Mon"),
        ("2025-03-05", "2025-03", "Wed"),
        ("2025-03-08", "2025-03", "Sat"),
    ]
    conn.executemany("INSERT INTO dim_date VALUES (?, ?, ?)", dates)
    facts = [
        (1, "O1", 1, 1, "2025-01-05", 1200.0),
        (2, "O2", 2, 3, "2025-01-12", 500.0),
        (3, "O3", 1, 2, "2025-02-02", 1600.0),
        (4, "O4", 3, 4, "2025-02-10", 900.0),
        (5, "O5", 2, 1, "2025-03-03", 1400.0),
        (6, "O6", 1, 4, "2025-03-05", 750.0),
        (7, "O7", 3, 2, "2025-03-08", 1800.0),
    ]
    conn.executemany("INSERT INTO fact_order_lines VALUES (?, ?, ?, ?, ?, ?)", facts)
    conn.commit()
    return conn


def run_advanced_window_queries(conn: sqlite3.Connection) -> dict[str, list[dict[str, object]]]:
    """Execute RANK() top products, customer cumulative LTV, and LAG() MoM growth."""
    top_per_cat_sql = """
    WITH prod_rev AS (
        SELECT
            p.category,
            p.product_name,
            ROUND(SUM(f.net_revenue_sar), 2) AS total_rev_sar
        FROM fact_order_lines f
        JOIN dim_products p ON p.product_sk = f.product_sk
        GROUP BY p.category, p.product_name
    ),
    ranked AS (
        SELECT
            category,
            product_name,
            total_rev_sar,
            RANK() OVER (PARTITION BY category ORDER BY total_rev_sar DESC) AS cat_rank
        FROM prod_rev
    )
    SELECT * FROM ranked ORDER BY category, cat_rank
    """

    running_ltv_sql = """
    SELECT
        c.customer_name,
        f.date_key,
        f.net_revenue_sar,
        ROUND(SUM(f.net_revenue_sar) OVER (
            PARTITION BY c.customer_id
            ORDER BY f.date_key, f.line_id
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ), 2) AS cumulative_ltv_sar
    FROM fact_order_lines f
    JOIN dim_customers c ON c.customer_sk = f.customer_sk
    WHERE c.customer_id = 'C01'
    ORDER BY f.date_key
    """

    mom_lag_sql = """
    WITH monthly AS (
        SELECT d.year_month, ROUND(SUM(f.net_revenue_sar), 2) AS month_rev_sar
        FROM fact_order_lines f
        JOIN dim_date d ON d.date_key = f.date_key
        GROUP BY d.year_month
    )
    SELECT
        year_month,
        month_rev_sar,
        LAG(month_rev_sar) OVER (ORDER BY year_month) AS prev_month_sar,
        ROUND(
            (month_rev_sar - LAG(month_rev_sar) OVER (ORDER BY year_month))
            / LAG(month_rev_sar) OVER (ORDER BY year_month) * 100.0,
            2
        ) AS mom_growth_pct
    FROM monthly
    ORDER BY year_month
    """

    return {
        "top_products": [dict(r) for r in conn.execute(top_per_cat_sql)],
        "c01_running_ltv": [dict(r) for r in conn.execute(running_ltv_sql)],
        "monthly_mom": [dict(r) for r in conn.execute(mom_lag_sql)],
    }


def main() -> int:
    conn = build_star_schema_db()
    results = run_advanced_window_queries(conn)

    print("=== Top Ranked Products per Category (RANK() OVER) ===")
    for row in results["top_products"]:
        print(" ", row)
    print("\n=== Customer C01 Running Cumulative LTV ===")
    for row in results["c01_running_ltv"]:
        print(" ", row)
    print("\n=== Monthly Revenue & MoM Growth (LAG() OVER) ===")
    for row in results["monthly_mom"]:
        print(" ", row)

    assert results["c01_running_ltv"][-1]["cumulative_ltv_sar"] == 3550.0
    assert results["monthly_mom"][-1]["mom_growth_pct"] == 58.0
    assert results["top_products"][0]["cat_rank"] == 1
    print("\nAll Star Schema & Window Function SQL checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
