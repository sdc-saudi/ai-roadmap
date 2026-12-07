#!/usr/bin/env python3
"""Station 01 Example: North Star Metric & KPI Driver Tree decomposition with guardrail checks."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class KPISpec:
    """Formal specification for a business KPI."""

    name: str
    kind: str  # "leading" or "lagging"
    owner: str
    unit: str
    baseline: float
    target: float
    guardrail_max: float | None = None

    def validate_smart(self) -> None:
        if self.kind not in {"leading", "lagging"}:
            raise ValueError(f"Unsupported KPI kind: {self.kind}")
        if not self.owner.strip() or not self.unit.strip():
            raise ValueError(f"KPI {self.name} requires non-empty owner and unit.")


@dataclass(frozen=True)
class FunnelState:
    """Multiplicative KPI driver tree inputs for a subscription platform."""

    monthly_visitors: int
    signup_rate: float
    activation_rate: float
    paid_conversion_rate: float
    arpa_sar: float
    refund_rate: float


def compute_kpi_tree(state: FunnelState) -> dict[str, float]:
    """Compute intermediate funnel counts, North Star metric, and net MRR."""
    signups = state.monthly_visitors * state.signup_rate
    activated = signups * state.activation_rate
    paying_teams = activated * state.paid_conversion_rate
    gross_mrr = paying_teams * state.arpa_sar
    net_mrr = gross_mrr * (1.0 - state.refund_rate)
    return {
        "signups": round(signups, 1),
        "activated_teams": round(activated, 1),
        "paying_teams": round(paying_teams, 1),
        "gross_mrr_sar": round(gross_mrr, 2),
        "net_mrr_sar": round(net_mrr, 2),
        "refund_rate_pct": round(state.refund_rate * 100.0, 2),
    }


def evaluate_intervention(
    baseline: FunnelState,
    candidate: FunnelState,
    max_refund_rate: float = 0.04,
) -> dict[str, object]:
    """Compare a proposed initiative against baseline while enforcing guardrail limits."""
    base_metrics = compute_kpi_tree(baseline)
    cand_metrics = compute_kpi_tree(candidate)
    uplift_sar = round(cand_metrics["net_mrr_sar"] - base_metrics["net_mrr_sar"], 2)
    uplift_pct = round((uplift_sar / base_metrics["net_mrr_sar"]) * 100.0, 2)
    guardrail_ok = candidate.refund_rate <= max_refund_rate
    verdict = "APPROVE" if uplift_sar > 0 and guardrail_ok else "REJECT_GUARDRAIL_BREACH"
    return {
        "baseline_net_mrr_sar": base_metrics["net_mrr_sar"],
        "candidate_net_mrr_sar": cand_metrics["net_mrr_sar"],
        "net_uplift_sar": uplift_sar,
        "net_uplift_pct": uplift_pct,
        "guardrail_ok": guardrail_ok,
        "verdict": verdict,
    }


def main() -> int:
    kpis = [
        KPISpec("Activation Rate (Day-7)", "leading", "Product Growth", "%", 38.0, 45.0),
        KPISpec("Weekly Paying Teams (North Star)", "lagging", "Revenue Ops", "teams", 456.0, 540.0),
        KPISpec("Refund Rate", "leading", "Customer Success", "%", 2.5, 2.0, guardrail_max=4.0),
    ]
    for kpi in kpis:
        kpi.validate_smart()

    baseline = FunnelState(
        monthly_visitors=25_000,
        signup_rate=0.12,
        activation_rate=0.38,
        paid_conversion_rate=0.40,
        arpa_sar=320.0,
        refund_rate=0.025,
    )
    guided_onboarding = FunnelState(
        monthly_visitors=25_000,
        signup_rate=0.12,
        activation_rate=0.45,
        paid_conversion_rate=0.40,
        arpa_sar=320.0,
        refund_rate=0.026,
    )
    aggressive_promo = FunnelState(
        monthly_visitors=32_000,
        signup_rate=0.14,
        activation_rate=0.38,
        paid_conversion_rate=0.40,
        arpa_sar=320.0,
        refund_rate=0.068,
    )

    base_res = compute_kpi_tree(baseline)
    eval_onboarding = evaluate_intervention(baseline, guided_onboarding)
    eval_promo = evaluate_intervention(baseline, aggressive_promo)

    print("=== Baseline KPI Driver Tree ===")
    for key, val in base_res.items():
        print(f"  {key:<24}: {val}")
    print("\n=== Scenario A (Guided Onboarding -> Activation +7pp) ===")
    print(" ", eval_onboarding)
    print("\n=== Scenario B (Aggressive Promo -> High Refunds) ===")
    print(" ", eval_promo)

    assert base_res["paying_teams"] == 456.0
    assert eval_onboarding["verdict"] == "APPROVE"
    assert eval_onboarding["net_uplift_pct"] > 18.0
    assert eval_promo["verdict"] == "REJECT_GUARDRAIL_BREACH"
    print("\nAll KPI driver tree & guardrail checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
