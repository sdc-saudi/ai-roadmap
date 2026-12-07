#!/usr/bin/env python3
"""Level 1 Capstone Starter: End-to-End SQLite Cleaning, Descriptive EDA Report & KPI Dashboard."""

from __future__ import annotations

import sqlite3
import statistics
from dataclasses import dataclass


@dataclass(frozen=True)
class QualitySummary:
    raw_rows: int
    clean_rows: int
    quarantined_rows: int
    duplicate_rows_removed: int


def seed_and_clean_warehouse() -> tuple[sqlite3.Connection, QualitySummary]:
    """Ingest raw messy commerce rows into SQLite, deduplicate, normalize, and quarantine anomalies."""
    raw_records = [
        ("ORD-01", "C101", "Riyadh", "Software", "2025-01-05", 1200.0, 1, "completed"),
        ("ORD-02", "C102", "jeddah", "Training", "2025-01-06", 450.0, 2, "completed"),
        ("ORD-02", "C102", "Jeddah", "Training", "2025-01-06", 480.0, 2, "completed"),  # dup
        ("ORD-03", "C103", "Dammam", "Software", "2025-01-08", 950.0, 1, "completed"),
        ("ORD-04", "C104", "Riyadh", "Training", "2025-01-12", 300.0, -1, "completed"),  # invalid qty
        ("ORD-05", "C101", "Riyadh", "Consulting", "2025-01-15", 1800.0, 1, "completed"),
        ("ORD-06", "C105", "Khobar", "Software", "2025-01-18", 620.0, 1, "refunded"),
        ("ORD-07", "C106", "Jeddah", "Consulting", "2025-01-22", 2100.0, 1, "completed"),
        ("ORD-08", "C107", "Riyadh", "Software", "2025-01-25", 540.0, 1, "completed"),
        ("ORD-09", "C102", "Jeddah", "Software", "2025-01-29", 760.0, 1, "completed"),
    ]

    deduped: dict[str, tuple[object, ...]] = {}
    for row in raw_records:
        deduped[str(row[0])] = row
    dup_removed = len(raw_records) - len(deduped)

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE clean_orders (
            order_id TEXT PRIMARY KEY,
            customer_id TEXT NOT NULL,
            city TEXT NOT NULL,
            category TEXT NOT NULL,
            order_date TEXT NOT NULL,
            amount_sar REAL NOT NULL,
            qty INTEGER NOT NULL,
            status TEXT NOT NULL
        );
        CREATE TABLE quarantine_orders (
            order_id TEXT PRIMARY KEY,
            reason TEXT NOT NULL
        );
        """
    )

    clean_count = 0
    quar_count = 0
    for oid, cid, city, cat, dt, amt, qty, status in deduped.values():
        if float(amt) <= 0 or int(qty) <= 0:
            conn.execute(
                "INSERT INTO quarantine_orders VALUES (?, ?)",
                (oid, "non_positive_qty_or_amount"),
            )
            quar_count += 1
        else:
            conn.execute(
                "INSERT INTO clean_orders VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (oid, cid, str(city).strip().title(), cat, dt, float(amt), int(qty), status),
            )
            clean_count += 1
    conn.commit()
    return conn, QualitySummary(len(raw_records), clean_count, quar_count, dup_removed)


def build_kpi_dashboard(conn: sqlite3.Connection) -> dict[str, object]:
    """Compute core KPIs, robust stats, city breakdown, and Unicode bars."""
    completed_amounts = [
        float(r["amount_sar"])
        for r in conn.execute(
            "SELECT amount_sar FROM clean_orders WHERE status = 'completed' ORDER BY amount_sar"
        )
    ]
    total_orders = conn.execute("SELECT COUNT(*) FROM clean_orders").fetchone()[0]
    refunded_orders = conn.execute(
        "SELECT COUNT(*) FROM clean_orders WHERE status = 'refunded'"
    ).fetchone()[0]

    repeat_customers = conn.execute(
        """
        SELECT COUNT(*) FROM (
            SELECT customer_id
            FROM clean_orders
            WHERE status = 'completed'
            GROUP BY customer_id
            HAVING COUNT(*) >= 2
        )
        """
    ).fetchone()[0]
    active_customers = conn.execute(
        "SELECT COUNT(DISTINCT customer_id) FROM clean_orders WHERE status = 'completed'"
    ).fetchone()[0]

    city_breakdown = [
        dict(r)
        for r in conn.execute(
            """
            SELECT city, COUNT(*) AS orders, ROUND(SUM(amount_sar), 2) AS revenue_sar
            FROM clean_orders
            WHERE status = 'completed'
            GROUP BY city
            ORDER BY revenue_sar DESC
            """
        )
    ]

    return {
        "net_gmv_sar": round(sum(completed_amounts), 2),
        "completed_orders": len(completed_amounts),
        "mean_aov_sar": round(statistics.mean(completed_amounts), 2),
        "median_aov_sar": round(statistics.median(completed_amounts), 2),
        "refund_rate_pct": round((refunded_orders / total_orders) * 100.0, 2),
        "repeat_customer_rate_pct": round((repeat_customers / active_customers) * 100.0, 2),
        "city_breakdown": city_breakdown,
    }


def format_dashboard_report(quality: QualitySummary, kpis: dict[str, object]) -> str:
    """Format an executive-ready terminal EDA dashboard summary."""
    lines = [
        "=== LEVEL 1 CAPSTONE: EDA REPORT & KPI DASHBOARD ===",
        f"Data Quality : raw={quality.raw_rows} | clean={quality.clean_rows} | quarantined={quality.quarantined_rows} | dups_removed={quality.duplicate_rows_removed}",
        f"Net GMV      : {kpis['net_gmv_sar']:,.2f} SAR ({kpis['completed_orders']} completed orders)",
        f"AOV (Mean/Med): {kpis['mean_aov_sar']:,.2f} SAR / {kpis['median_aov_sar']:,.2f} SAR",
        f"Repeat Rate  : {kpis['repeat_customer_rate_pct']}% | Refund Rate (Guardrail): {kpis['refund_rate_pct']}%",
        "",
        "City Revenue Breakdown:",
    ]
    rows = kpis["city_breakdown"]
    top_rev = max(float(r["revenue_sar"]) for r in rows) or 1.0
    for row in rows:
        bar = "█" * int(round((float(row["revenue_sar"]) / top_rev) * 20))
        lines.append(f"  {row['city']:<10} | {bar:<20} {row['revenue_sar']:>8,.2f} SAR ({row['orders']} orders)")
    return "\n".join(lines)


def main() -> int:
    conn, quality = seed_and_clean_warehouse()
    kpis = build_kpi_dashboard(conn)
    print(format_dashboard_report(quality, kpis))

    assert quality.clean_rows == 8
    assert quality.quarantined_rows == 1
    assert quality.duplicate_rows_removed == 1
    assert kpis["net_gmv_sar"] == 7830.0
    assert kpis["completed_orders"] == 7
    assert kpis["repeat_customer_rate_pct"] == 40.0
    print("\nLevel 1 Capstone starter self-checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
