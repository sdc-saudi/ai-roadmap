#!/usr/bin/env python3
"""Station 18 Example: RICE Prioritization, Expected Value Decision Tree & Reversibility Matrix."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Initiative:
    name: str
    reach_users_q: int
    impact_score: float       # 3.0=massive, 2.0=high, 1.0=medium, 0.5=low
    confidence_pct: float     # 0.0..1.0
    effort_person_wks: float
    door_type: str            # "two_way_reversible" | "one_way_irreversible"
    cost_sar: float
    scenarios: tuple[tuple[str, float, float], ...]  # (label, prob, gross_value_sar)

    def rice_score(self) -> float:
        return round((self.reach_users_q * self.impact_score * self.confidence_pct) / self.effort_person_wks, 2)

    def expected_net_value_sar(self) -> float:
        prob_sum = sum(p for _, p, _ in self.scenarios)
        if abs(prob_sum - 1.0) > 1e-6:
            raise ValueError(f"{self.name}: scenario probabilities must sum to 1.0 (got {prob_sum})")
        ev_gross = sum(p * val for _, p, val in self.scenarios)
        return round(ev_gross - self.cost_sar, 2)


def evaluate_portfolio(initiatives: list[Initiative]) -> list[dict[str, object]]:
    """Rank initiatives by Expected Net Value while flagging RICE and One-Way Door governance."""
    rows: list[dict[str, object]] = []
    for item in initiatives:
        ev_net = item.expected_net_value_sar()
        rice = item.rice_score()
        gate = "FAST_PILOT" if item.door_type == "two_way_reversible" else "PRE_MORTEM_REQUIRED"
        rows.append(
            {
                "name": item.name,
                "rice": rice,
                "expected_net_sar": ev_net,
                "roi_multiple": round(ev_net / item.cost_sar, 2),
                "door_type": item.door_type,
                "governance_gate": gate,
            }
        )
    return sorted(rows, key=lambda r: float(r["expected_net_sar"]), reverse=True)


def main() -> int:
    candidates = [
        Initiative(
            name="Guided Onboarding Checklist",
            reach_users_q=2_400,
            impact_score=2.0,
            confidence_pct=0.85,
            effort_person_wks=4.0,
            door_type="two_way_reversible",
            cost_sar=45_000.0,
            scenarios=(("Best", 0.25, 340_000), ("Base", 0.55, 220_000), ("Worst", 0.20, 60_000)),
        ),
        Initiative(
            name="Annual Contract Pricing Overhaul",
            reach_users_q=1_800,
            impact_score=3.0,
            confidence_pct=0.55,
            effort_person_wks=8.0,
            door_type="one_way_irreversible",
            cost_sar=120_000.0,
            scenarios=(("Best", 0.20, 500_000), ("Base", 0.50, 190_000), ("Worst", 0.30, -40_000)),
        ),
        Initiative(
            name="Automated Invoice Pre-Expiry Alert",
            reach_users_q=1_500,
            impact_score=1.0,
            confidence_pct=0.90,
            effort_person_wks=2.0,
            door_type="two_way_reversible",
            cost_sar=18_000.0,
            scenarios=(("Best", 0.30, 110_000), ("Base", 0.60, 80_000), ("Worst", 0.10, 20_000)),
        ),
    ]

    ranked = evaluate_portfolio(candidates)
    print("=== DATA-DRIVEN DECISION MATRIX (RICE + EXPECTED VALUE + DOOR TYPE) ===")
    for r in ranked:
        print(
            f"  {r['name']:<35} | EV Net: SAR {r['expected_net_sar']:>9,.2f} | "
            f"ROI: {r['roi_multiple']:>4.2f}x | RICE: {r['rice']:>6.1f} | Gate: {r['governance_gate']}"
        )

    assert ranked[0]["name"] == "Guided Onboarding Checklist"
    assert ranked[0]["expected_net_sar"] == 173_000.0
    assert any(r["governance_gate"] == "PRE_MORTEM_REQUIRED" for r in ranked)
    print("\nAll decision framework & EV scoring checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
