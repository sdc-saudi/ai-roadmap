#!/usr/bin/env python3
"""Station 15 Example: Automated Data Quality Contracts & Column/Table Lineage Blast-Radius Tracer."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class QualityCheckResult:
    table: str
    rule: str
    passed: bool
    details: str


def run_data_contracts(
    orders: list[dict[str, object]],
    valid_customers: set[str],
    freshness_age_hours: float,
    max_sla_hours: float = 6.0,
) -> list[QualityCheckResult]:
    """Validate uniqueness, non-nulls, domain bounds, referential integrity, and freshness SLA."""
    results: list[QualityCheckResult] = []
    seen_ids: set[str] = set()
    dup_ids: list[str] = []
    null_amounts = 0
    bad_amounts = 0
    orphan_customers: list[str] = []

    for row in orders:
        oid = str(row.get("order_id", "")).strip()
        if oid in seen_ids:
            dup_ids.append(oid)
        seen_ids.add(oid)

        amt = row.get("net_amount_sar")
        if amt is None:
            null_amounts += 1
        elif float(amt) < 0:
            bad_amounts += 1

        cid = str(row.get("customer_id", ""))
        if cid not in valid_customers:
            orphan_customers.append(cid)

    results.append(QualityCheckResult("stg_orders", "unique(order_id)", len(dup_ids) == 0, f"dups={dup_ids}"))
    results.append(QualityCheckResult("stg_orders", "not_null(net_amount_sar)", null_amounts == 0, f"nulls={null_amounts}"))
    results.append(QualityCheckResult("stg_orders", "non_negative(net_amount_sar)", bad_amounts == 0, f"neg={bad_amounts}"))
    results.append(QualityCheckResult("stg_orders", "fk(customer_id -> dim_customers)", len(orphan_customers) == 0, f"orphans={orphan_customers}"))
    results.append(QualityCheckResult("stg_orders", f"freshness <= {max_sla_hours}h", freshness_age_hours <= max_sla_hours, f"age={freshness_age_hours}h"))
    return results


class LineageDAG:
    """Directed Acyclic Graph tracking upstream and downstream table/column dependencies."""

    def __init__(self, edges: list[tuple[str, str]]) -> None:
        self.downstream: dict[str, list[str]] = {}
        self.upstream: dict[str, list[str]] = {}
        for src, dst in edges:
            self.downstream.setdefault(src, []).append(dst)
            self.upstream.setdefault(dst, []).append(src)

    def trace_downstream_blast_radius(self, node: str) -> list[str]:
        visited: list[str] = []
        queue = list(self.downstream.get(node, []))
        while queue:
            curr = queue.pop(0)
            if curr not in visited:
                visited.append(curr)
                queue.extend(self.downstream.get(curr, []))
        return visited

    def trace_upstream_sources(self, node: str) -> list[str]:
        visited: list[str] = []
        queue = list(self.upstream.get(node, []))
        while queue:
            curr = queue.pop(0)
            if curr not in visited:
                visited.append(curr)
                queue.extend(self.upstream.get(curr, []))
        return visited


def main() -> int:
    lineage = LineageDAG(
        [
            ("raw_orders.discount_sar", "stg_orders.net_amount_sar"),
            ("raw_orders.order_id", "stg_orders.order_id"),
            ("raw_users.customer_id", "dim_customers.customer_id"),
            ("stg_orders.net_amount_sar", "fct_daily_revenue.net_gmv_sar"),
            ("dim_customers.customer_id", "fct_daily_revenue.active_customers"),
            ("fct_daily_revenue.net_gmv_sar", "exec_kpi_mart.net_mrr_sar"),
            ("fct_daily_revenue.net_gmv_sar", "finance_board_pack.q_revenue"),
        ]
    )

    healthy_orders = [
        {"order_id": "O1", "customer_id": "C1", "net_amount_sar": 450.0},
        {"order_id": "O2", "customer_id": "C2", "net_amount_sar": 820.0},
    ]
    broken_orders = [
        {"order_id": "O1", "customer_id": "C1", "net_amount_sar": 450.0},
        {"order_id": "O1", "customer_id": "C999", "net_amount_sar": -50.0},
    ]

    pass_checks = run_data_contracts(healthy_orders, {"C1", "C2"}, freshness_age_hours=2.5)
    fail_checks = run_data_contracts(broken_orders, {"C1", "C2"}, freshness_age_hours=9.0)
    blast = lineage.trace_downstream_blast_radius("raw_orders.discount_sar")
    sources = lineage.trace_upstream_sources("exec_kpi_mart.net_mrr_sar")

    print("=== Healthy Contract Run ===")
    for c in pass_checks:
        print(f"  [{'PASS' if c.passed else 'FAIL'}] {c.rule} -> {c.details}")

    print("\n=== Broken Contract Run ===")
    for c in fail_checks:
        print(f"  [{'PASS' if c.passed else 'FAIL'}] {c.rule} -> {c.details}")

    print(f"\nBlast Radius of raw_orders.discount_sar : {blast}")
    print(f"Upstream Sources of exec_kpi_mart.net_mrr: {sources}")

    assert all(c.passed for c in pass_checks)
    assert sum(1 for c in fail_checks if not c.passed) == 4
    assert "exec_kpi_mart.net_mrr_sar" in blast and "finance_board_pack.q_revenue" in blast
    assert "raw_orders.discount_sar" in sources
    print("\nAll data quality contract & lineage checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
