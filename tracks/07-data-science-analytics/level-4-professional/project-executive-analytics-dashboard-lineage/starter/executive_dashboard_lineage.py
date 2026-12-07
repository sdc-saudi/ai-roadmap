#!/usr/bin/env python3
"""Level 4 Capstone Starter: Executive Analytics Dashboard with Governed Metrics, Contracts & Lineage."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass


@dataclass(frozen=True)
class CertifiedMetric:
    name: str
    tier: str
    owner: str
    grain: str
    sql_expr: str


class ExecutiveAnalyticsPlatform:
    """Layered SQLite warehouse + Data Contracts + Semantic Layer + Column Lineage."""

    def __init__(self) -> None:
        self.conn = sqlite3.connect(":memory:")
        self.conn.row_factory = sqlite3.Row
        self.lineage_edges: list[tuple[str, str]] = [
            ("raw_customers.customer_id", "stg_customers.customer_id"),
            ("raw_customers.segment", "stg_customers.segment"),
            ("raw_orders.order_id", "stg_orders.order_id"),
            ("raw_orders.gross_sar", "stg_orders.net_sar"),
            ("raw_orders.discount_sar", "stg_orders.net_sar"),
            ("raw_orders.refund_sar", "stg_orders.net_sar"),
            ("stg_customers.segment", "mart_exec_dashboard.segment"),
            ("stg_orders.net_sar", "mart_exec_dashboard.net_mrr_sar"),
            ("stg_orders.order_id", "mart_exec_dashboard.completed_orders"),
        ]
        self.certified_metrics = {
            "net_mrr_sar": CertifiedMetric(
                name="Net MRR (SAR)",
                tier="Gold",
                owner="VP Finance & Analytics Engineering",
                grain="month_segment",
                sql_expr="SUM(gross_sar - discount_sar - refund_sar) WHERE status='completed'",
            )
        }

    def ingest_raw_sources(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS raw_customers (
                customer_id TEXT, city TEXT, segment TEXT, updated_at TEXT
            );
            CREATE TABLE IF NOT EXISTS raw_orders (
                order_id TEXT, customer_id TEXT, order_month TEXT,
                gross_sar REAL, discount_sar REAL, refund_sar REAL, status TEXT, ingested_at TEXT
            );
            DELETE FROM raw_customers;
            DELETE FROM raw_orders;
            """
        )
        self.conn.executemany(
            "INSERT INTO raw_customers VALUES (?, ?, ?, ?)",
            [
                ("C01", "Riyadh", "Enterprise", "2025-03-01T08:00Z"),
                ("C01", "Riyadh", "Enterprise", "2025-03-05T09:00Z"),  # newer
                ("C02", "Jeddah", "SMB", "2025-03-01T08:00Z"),
                ("C03", "Dammam", "Enterprise", "2025-03-01T08:00Z"),
                ("C04", "Khobar", "SMB", "2025-03-01T08:00Z"),
            ],
        )
        self.conn.executemany(
            "INSERT INTO raw_orders VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("O101", "C01", "2025-02", 2400.0, 200.0, 0.0, "completed", "2025-02-28T10:00Z"),
                ("O101", "C01", "2025-02", 2400.0, 200.0, 0.0, "completed", "2025-02-28T10:05Z"),  # dup
                ("O102", "C02", "2025-02", 800.0, 50.0, 0.0, "completed", "2025-02-28T11:00Z"),
                ("O103", "C03", "2025-03", 3200.0, 300.0, 100.0, "completed", "2025-03-20T12:00Z"),
                ("O104", "C01", "2025-03", 2800.0, 0.0, 0.0, "completed", "2025-03-22T14:00Z"),
                ("O105", "C04", "2025-03", 950.0, 0.0, 0.0, "completed", "2025-03-25T16:00Z"),
                ("O106", "C02", "2025-03", 600.0, 0.0, 600.0, "refunded", "2025-03-26T17:00Z"),
            ],
        )
        self.conn.commit()

    def build_layered_models(self) -> str:
        """Execute idempotent stg -> int -> mart SQL models and return SHA-256 build hash."""
        self.conn.executescript(
            """
            DROP TABLE IF EXISTS stg_customers;
            CREATE TABLE stg_customers AS
            WITH r AS (
                SELECT customer_id, city, segment,
                       ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY updated_at DESC) AS rn
                FROM raw_customers
            )
            SELECT customer_id, city, segment FROM r WHERE rn = 1;

            DROP TABLE IF EXISTS stg_orders;
            CREATE TABLE stg_orders AS
            WITH r AS (
                SELECT order_id, customer_id, order_month,
                       ROUND(gross_sar - discount_sar - refund_sar, 2) AS net_sar,
                       status,
                       ROW_NUMBER() OVER (PARTITION BY order_id ORDER BY ingested_at DESC) AS rn
                FROM raw_orders
            )
            SELECT order_id, customer_id, order_month, net_sar, status FROM r WHERE rn = 1;

            DROP TABLE IF EXISTS mart_exec_dashboard;
            CREATE TABLE mart_exec_dashboard AS
            SELECT
                o.order_month,
                c.segment,
                COUNT(DISTINCT o.order_id) AS completed_orders,
                COUNT(DISTINCT o.customer_id) AS active_accounts,
                ROUND(SUM(o.net_sar), 2) AS net_mrr_sar
            FROM stg_orders o
            JOIN stg_customers c ON c.customer_id = o.customer_id
            WHERE o.status = 'completed'
            GROUP BY o.order_month, c.segment
            ORDER BY o.order_month, c.segment;
            """
        )
        self.conn.commit()
        rows = [dict(r) for r in self.conn.execute("SELECT * FROM mart_exec_dashboard")]
        return hashlib.sha256(json.dumps(rows, sort_keys=True).encode("utf-8")).hexdigest()[:12]

    def run_contracts_gate(self) -> list[tuple[str, bool]]:
        """Verify uniqueness, referential integrity, and non-negativity before publishing."""
        checks = [
            (
                "unique(stg_orders.order_id)",
                self.conn.execute(
                    "SELECT COUNT(*) FROM (SELECT order_id FROM stg_orders GROUP BY order_id HAVING COUNT(*) > 1)"
                ).fetchone()[0] == 0,
            ),
            (
                "fk(stg_orders -> stg_customers)",
                self.conn.execute(
                    "SELECT COUNT(*) FROM stg_orders o LEFT JOIN stg_customers c ON c.customer_id=o.customer_id WHERE c.customer_id IS NULL"
                ).fetchone()[0] == 0,
            ),
            (
                "non_negative(mart_exec_dashboard.net_mrr_sar)",
                self.conn.execute(
                    "SELECT COUNT(*) FROM mart_exec_dashboard WHERE net_mrr_sar < 0"
                ).fetchone()[0] == 0,
            ),
        ]
        if not all(ok for _, ok in checks):
            raise RuntimeError(f"Data quality gate blocked publish: {checks}")
        return checks

    def trace_upstream(self, target_col: str) -> list[str]:
        up: dict[str, list[str]] = {}
        for src, dst in self.lineage_edges:
            up.setdefault(dst, []).append(src)
        visited: list[str] = []
        queue = list(up.get(target_col, []))
        while queue:
            node = queue.pop(0)
            if node not in visited:
                visited.append(node)
                queue.extend(up.get(node, []))
        return visited

    def render_executive_pack(self, build_hash: str, contracts: list[tuple[str, bool]]) -> str:
        mart_rows = [dict(r) for r in self.conn.execute("SELECT * FROM mart_exec_dashboard")]
        monthly = [dict(r) for r in self.conn.execute(
            "SELECT order_month, SUM(net_mrr_sar) AS mrr, SUM(completed_orders) AS orders FROM mart_exec_dashboard GROUP BY order_month ORDER BY order_month"
        )]
        mom_pct = round(((monthly[-1]["mrr"] - monthly[0]["mrr"]) / monthly[0]["mrr"]) * 100.0, 2)
        gold = self.certified_metrics["net_mrr_sar"]
        upstream = self.trace_upstream("mart_exec_dashboard.net_mrr_sar")

        lines = [
            "=== LEVEL 4 CAPSTONE: EXECUTIVE ANALYTICS DASHBOARD WITH LINEAGE ===",
            f"BLUF / SUMMARY : Net MRR grew +{mom_pct}% MoM from SAR {monthly[0]['mrr']:,.2f} to SAR {monthly[-1]['mrr']:,.2f}.",
            f"CERTIFIED SPEC : {gold.name} [{gold.tier}] | Owner: {gold.owner} | Grain: {gold.grain}",
            f"BUILD MANIFEST : Idempotent Hash={build_hash} | Quality Contracts={len(contracts)}/3 PASSED",
            f"LINEAGE TRACE  : mart_exec_dashboard.net_mrr_sar <- {upstream}",
            "",
            "Segment Monthly Scorecard:",
        ]
        for row in mart_rows:
            lines.append(
                f"  {row['order_month']} | {row['segment']:<10} | Orders: {row['completed_orders']} | "
                f"Accounts: {row['active_accounts']} | Net MRR: SAR {row['net_mrr_sar']:>9,.2f}"
            )
        return "\n".join(lines)


def main() -> int:
    platform = ExecutiveAnalyticsPlatform()
    platform.ingest_raw_sources()
    h1 = platform.build_layered_models()
    h2 = platform.build_layered_models()  # Idempotent rebuild
    contracts = platform.run_contracts_gate()
    report = platform.render_executive_pack(h1, contracts)
    print(report)

    assert h1 == h2
    assert all(ok for _, ok in contracts)
    upstream = platform.trace_upstream("mart_exec_dashboard.net_mrr_sar")
    assert "raw_orders.discount_sar" in upstream and "raw_orders.refund_sar" in upstream
    total_net = sum(
        float(r[0]) for r in platform.conn.execute("SELECT net_mrr_sar FROM mart_exec_dashboard")
    )
    assert total_net == 9500.0
    print("\nLevel 4 Capstone starter self-checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
