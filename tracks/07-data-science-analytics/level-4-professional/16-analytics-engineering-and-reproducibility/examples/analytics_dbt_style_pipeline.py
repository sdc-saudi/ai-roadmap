#!/usr/bin/env python3
"""Station 16 Example: dbt-Style Layered SQLite Pipeline (raw -> stg -> int -> mart) with Idempotent Runs & Tests."""

from __future__ import annotations

import hashlib
import json
import sqlite3


def seed_raw_sources(conn: sqlite3.Connection) -> None:
    """Create raw operational tables with realistic duplicates and dirty casing."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS raw_customers (
            customer_id TEXT,
            city TEXT,
            segment TEXT,
            updated_at TEXT
        );
        CREATE TABLE IF NOT EXISTS raw_orders (
            order_id TEXT,
            customer_id TEXT,
            order_date TEXT,
            gross_sar REAL,
            discount_sar REAL,
            status TEXT,
            ingested_at TEXT
        );
        """
    )
    conn.execute("DELETE FROM raw_customers")
    conn.execute("DELETE FROM raw_orders")
    conn.executemany(
        "INSERT INTO raw_customers VALUES (?, ?, ?, ?)",
        [
            ("C1", "riyadh", "Enterprise", "2025-03-01T08:00:00Z"),
            ("C1", "Riyadh", "Enterprise", "2025-03-02T09:00:00Z"),  # newer update
            ("C2", "jeddah", "SMB", "2025-03-01T10:00:00Z"),
            ("C3", "Dammam", "Enterprise", "2025-03-01T11:00:00Z"),
        ],
    )
    conn.executemany(
        "INSERT INTO raw_orders VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            ("O101", "C1", "2025-03-01", 1200.0, 100.0, "completed", "2025-03-01T12:00:00Z"),
            ("O101", "C1", "2025-03-01", 1200.0, 100.0, "completed", "2025-03-01T12:05:00Z"),  # dup ingestion
            ("O102", "C2", "2025-03-01", 500.0, 0.0, "completed", "2025-03-01T14:00:00Z"),
            ("O103", "C3", "2025-03-02", 1600.0, 200.0, "completed", "2025-03-02T15:00:00Z"),
            ("O104", "C2", "2025-03-02", 400.0, 0.0, "refunded", "2025-03-02T16:00:00Z"),
        ],
    )
    conn.commit()


def build_analytics_models(conn: sqlite3.Connection) -> dict[str, object]:
    """Run idempotent dbt-style transformations: stg -> int -> mart."""
    conn.executescript(
        """
        DROP TABLE IF EXISTS stg_customers;
        CREATE TABLE stg_customers AS
        WITH ranked AS (
            SELECT
                TRIM(customer_id) AS customer_id,
                UPPER(SUBSTR(TRIM(city), 1, 1)) || LOWER(SUBSTR(TRIM(city), 2)) AS city,
                TRIM(segment) AS segment,
                ROW_NUMBER() OVER (PARTITION BY TRIM(customer_id) ORDER BY updated_at DESC) AS rn
            FROM raw_customers
        )
        SELECT customer_id, city, segment FROM ranked WHERE rn = 1;

        DROP TABLE IF EXISTS stg_orders;
        CREATE TABLE stg_orders AS
        WITH ranked AS (
            SELECT
                TRIM(order_id) AS order_id,
                TRIM(customer_id) AS customer_id,
                order_date,
                ROUND(gross_sar - discount_sar, 2) AS net_sar,
                LOWER(TRIM(status)) AS status,
                ROW_NUMBER() OVER (PARTITION BY TRIM(order_id) ORDER BY ingested_at DESC) AS rn
            FROM raw_orders
        )
        SELECT order_id, customer_id, order_date, net_sar, status FROM ranked WHERE rn = 1;

        DROP TABLE IF EXISTS int_completed_orders_enriched;
        CREATE TABLE int_completed_orders_enriched AS
        SELECT
            o.order_id,
            o.customer_id,
            c.city,
            c.segment,
            o.order_date,
            o.net_sar
        FROM stg_orders o
        JOIN stg_customers c ON c.customer_id = o.customer_id
        WHERE o.status = 'completed';

        DROP TABLE IF EXISTS mart_daily_revenue;
        CREATE TABLE mart_daily_revenue AS
        SELECT
            order_date,
            segment,
            COUNT(*) AS orders_count,
            ROUND(SUM(net_sar), 2) AS net_revenue_sar
        FROM int_completed_orders_enriched
        GROUP BY order_date, segment
        ORDER BY order_date, segment;
        """
    )
    conn.commit()
    mart_rows = [dict(r) for r in conn.execute("SELECT * FROM mart_daily_revenue")]
    digest = hashlib.sha256(json.dumps(mart_rows, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    return {"mart_rows": mart_rows, "mart_sha256": digest}


def run_schema_and_business_tests(conn: sqlite3.Connection) -> list[tuple[str, bool]]:
    """Execute automated dbt-like tests: unique, not_null, relationships, non_negative."""
    tests: list[tuple[str, bool]] = []
    dup_cust = conn.execute(
        "SELECT COUNT(*) FROM (SELECT customer_id FROM stg_customers GROUP BY customer_id HAVING COUNT(*) > 1)"
    ).fetchone()[0]
    tests.append(("unique(stg_customers.customer_id)", dup_cust == 0))

    dup_ord = conn.execute(
        "SELECT COUNT(*) FROM (SELECT order_id FROM stg_orders GROUP BY order_id HAVING COUNT(*) > 1)"
    ).fetchone()[0]
    tests.append(("unique(stg_orders.order_id)", dup_ord == 0))

    orphans = conn.execute(
        "SELECT COUNT(*) FROM stg_orders o LEFT JOIN stg_customers c ON c.customer_id = o.customer_id WHERE c.customer_id IS NULL"
    ).fetchone()[0]
    tests.append(("relationships(stg_orders.customer_id -> stg_customers)", orphans == 0))

    neg_rev = conn.execute("SELECT COUNT(*) FROM mart_daily_revenue WHERE net_revenue_sar < 0").fetchone()[0]
    tests.append(("non_negative(mart_daily_revenue.net_revenue_sar)", neg_rev == 0))
    return tests


def main() -> int:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    seed_raw_sources(conn)

    run1 = build_analytics_models(conn)
    run2 = build_analytics_models(conn)  # Idempotency check
    tests = run_schema_and_business_tests(conn)

    print("=== Analytics Engineering Mart (mart_daily_revenue) ===")
    for row in run1["mart_rows"]:
        print(" ", row)
    print("\n=== Automated Schema & Business Tests ===")
    for name, ok in tests:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    print(f"\nIdempotency SHA-256 Check: run1={run1['mart_sha256']} == run2={run2['mart_sha256']}")

    assert run1["mart_sha256"] == run2["mart_sha256"]
    assert all(ok for _, ok in tests)
    assert sum(float(r["net_revenue_sar"]) for r in run1["mart_rows"]) == 3000.0
    print("\nAll analytics engineering & reproducibility checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
