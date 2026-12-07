#!/usr/bin/env python3
"""Station 06 Example: Executive BI Dashboard Layout Engine with KPI Cards, Alerts & Slice Table."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class KPICard:
    name: str
    actual: float
    target: float
    prior: float
    unit: str
    higher_is_better: bool = True
    amber_tolerance_pct: float = 5.0

    def status(self) -> str:
        if self.higher_is_better:
            gap_pct = ((self.target - self.actual) / self.target) * 100.0
        else:
            gap_pct = ((self.actual - self.target) / self.target) * 100.0
        if gap_pct <= 0.0:
            return "GREEN"
        if gap_pct <= self.amber_tolerance_pct:
            return "AMBER"
        return "RED"

    def delta_prior_pct(self) -> float:
        return round(((self.actual - self.prior) / self.prior) * 100.0, 2)


def validate_executive_layout(cards: list[KPICard], max_hero_cards: int = 5) -> None:
    """Enforce information hierarchy: avoid cluttered wall-of-metrics dashboards."""
    if not 1 <= len(cards) <= max_hero_cards:
        raise ValueError(f"Executive hero row must have 1..{max_hero_cards} KPI cards, got {len(cards)}.")
    names = [c.name for c in cards]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate KPI card names detected.")


def build_regional_slice_table(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """Aggregate BI slice metrics by region with revenue-per-active-account ratio."""
    grouped: dict[str, dict[str, float]] = {}
    for row in rows:
        reg = str(row["region"])
        slot = grouped.setdefault(reg, {"revenue": 0.0, "accounts": 0.0, "churned": 0.0})
        slot["revenue"] += float(row["revenue_sar"])
        slot["accounts"] += float(row["active_accounts"])
        slot["churned"] += float(row["churned_accounts"])

    table: list[dict[str, object]] = []
    for reg, vals in grouped.items():
        arpu = vals["revenue"] / vals["accounts"]
        churn_pct = (vals["churned"] / vals["accounts"]) * 100.0
        table.append(
            {
                "region": reg,
                "revenue_sar": round(vals["revenue"], 2),
                "active_accounts": int(vals["accounts"]),
                "arpu_sar": round(arpu, 2),
                "churn_pct": round(churn_pct, 2),
            }
        )
    return sorted(table, key=lambda r: float(r["revenue_sar"]), reverse=True)


def render_dashboard(cards: list[KPICard], slices: list[dict[str, object]]) -> str:
    validate_executive_layout(cards)
    lines = ["=== EXECUTIVE BI DASHBOARD (ABOVE THE FOLD) ==="]
    alerts: list[str] = []
    for card in cards:
        st = card.status()
        delta = card.delta_prior_pct()
        sign = "+" if delta >= 0 else ""
        lines.append(
            f"  [{st:<5}] {card.name:<24} | Actual: {card.actual:>9,.2f} {card.unit:<4} | "
            f"Target: {card.target:>9,.2f} | MoM: {sign}{delta}%"
        )
        if st in {"AMBER", "RED"}:
            alerts.append(f"ALERT ({st}): {card.name} missed target ({card.actual} vs {card.target} {card.unit})")

    lines.append("\n=== REGIONAL DRILL-DOWN TABLE ===")
    for s in slices:
        lines.append(
            f"  {s['region']:<10} | Rev: {s['revenue_sar']:>10,.2f} SAR | "
            f"Accounts: {s['active_accounts']:>4} | ARPU: {s['arpu_sar']:>6,.2f} | Churn: {s['churn_pct']}%"
        )

    lines.append("\n=== ACTIONABLE THRESHOLD ALERTS ===")
    lines.extend(f"  - {a}" for a in (alerts or ["No threshold breaches."]))
    return "\n".join(lines)


def main() -> int:
    hero_cards = [
        KPICard("Net MRR", 482_000.0, 500_000.0, 455_000.0, "SAR", higher_is_better=True, amber_tolerance_pct=5.0),
        KPICard("Active Teams", 1_420.0, 1_400.0, 1_310.0, "acct", higher_is_better=True),
        KPICard("Day-7 Activation", 44.5, 45.0, 41.0, "%", higher_is_better=True),
        KPICard("Monthly Logo Churn", 4.2, 3.0, 3.4, "%", higher_is_better=False, amber_tolerance_pct=15.0),
    ]
    channel_rows = [
        {"region": "Riyadh", "channel": "Direct", "revenue_sar": 195_000, "active_accounts": 520, "churned_accounts": 14},
        {"region": "Riyadh", "channel": "Partner", "revenue_sar": 75_000, "active_accounts": 210, "churned_accounts": 7},
        {"region": "Jeddah", "channel": "Direct", "revenue_sar": 122_000, "active_accounts": 390, "churned_accounts": 26},
        {"region": "Dammam", "channel": "Direct", "revenue_sar": 90_000, "active_accounts": 300, "churned_accounts": 13},
    ]

    slices = build_regional_slice_table(channel_rows)
    print(render_dashboard(hero_cards, slices))

    assert hero_cards[0].status() == "AMBER"
    assert hero_cards[1].status() == "GREEN"
    assert hero_cards[3].status() == "RED"
    assert slices[0]["region"] == "Riyadh"
    assert sum(int(s["active_accounts"]) for s in slices) == 1420
    print("\nAll BI dashboard design & alert checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
