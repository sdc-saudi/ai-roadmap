#!/usr/bin/env python3
"""Station 17 Example: Enterprise Semantic Metric Registry Drift & Governance Auditor."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TeamMetricClaim:
    metric_name: str
    team: str
    formula_sql: str
    grain: str
    includes_tax: bool
    excludes_refunds: bool
    owner: str | None
    reported_value_sar: float


@dataclass(frozen=True)
class CanonicalMetricSpec:
    metric_name: str
    tier: str  # "Gold" | "Silver"
    owner: str
    canonical_sql: str
    grain: str
    includes_tax: bool
    excludes_refunds: bool


def audit_metric_conflicts(
    claims: list[TeamMetricClaim],
    canonical: CanonicalMetricSpec,
) -> dict[str, object]:
    """Compare team metric definitions against certified Gold canonical spec."""
    findings: list[dict[str, object]] = []
    for claim in claims:
        reasons: list[str] = []
        if claim.includes_tax != canonical.includes_tax:
            reasons.append("tax_rule_mismatch")
        if claim.excludes_refunds != canonical.excludes_refunds:
            reasons.append("refund_exclusion_mismatch")
        if claim.grain != canonical.grain:
            reasons.append(f"grain_mismatch({claim.grain}!={canonical.grain})")
        if not claim.owner:
            reasons.append("missing_owner")
        findings.append(
            {
                "team": claim.team,
                "reported_sar": claim.reported_value_sar,
                "compliant": len(reasons) == 0,
                "drift_reasons": reasons,
            }
        )

    values = [c.reported_value_sar for c in claims]
    spread_sar = round(max(values) - min(values), 2)
    return {
        "metric": canonical.metric_name,
        "tier": canonical.tier,
        "canonical_owner": canonical.owner,
        "reported_spread_sar": spread_sar,
        "team_audits": findings,
    }


def main() -> int:
    gold_mrr = CanonicalMetricSpec(
        metric_name="Net Monthly Recurring Revenue (Net MRR)",
        tier="Gold",
        owner="VP Finance & Analytics Engineering",
        canonical_sql="SUM(sub_price_sar - discount_sar - refund_sar) WHERE status='active' AND is_trial=0",
        grain="account_month",
        includes_tax=False,
        excludes_refunds=True,
    )
    claims = [
        TeamMetricClaim(
            "Net Monthly Recurring Revenue (Net MRR)", "Finance",
            "SUM(net_excl_vat - refunds)", "account_month", False, True, "Finance Controller", 1_420_000.0
        ),
        TeamMetricClaim(
            "Net Monthly Recurring Revenue (Net MRR)", "Growth",
            "SUM(gross_incl_vat_and_trials)", "invoice_line", True, False, None, 1_760_000.0
        ),
        TeamMetricClaim(
            "Net Monthly Recurring Revenue (Net MRR)", "Product",
            "SUM(sub_price_sar)", "account_month", False, False, "Product Lead", 1_510_000.0
        ),
    ]

    report = audit_metric_conflicts(claims, gold_mrr)
    print(f"=== METRICS GOVERNANCE AUDIT: {report['metric']} ({report['tier']}) ===")
    print(f"Certified Owner : {report['canonical_owner']}")
    print(f"Board Discrepancy Spread: SAR {report['reported_spread_sar']:,.2f}\n")
    for item in report["team_audits"]:
        status = "COMPLIANT" if item["compliant"] else f"DRIFT -> {item['drift_reasons']}"
        print(f"  Team: {item['team']:<10} | Reported: SAR {item['reported_sar']:>10,.2f} | {status}")

    assert report["reported_spread_sar"] == 340_000.0
    assert report["team_audits"][0]["compliant"] is True
    assert report["team_audits"][1]["compliant"] is False
    assert "missing_owner" in report["team_audits"][1]["drift_reasons"]
    print("\nAll metrics governance audit checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
