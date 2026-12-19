#!/usr/bin/env python3
"""Station 17 Example: Multi-Region Failover, RTO/RPO, Burn Rate & Canary Rollback Drill."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RegionStatus:
    name: str
    healthy: bool
    replication_lag_s: float
    failover_switch_s: float


def simulate_multi_region_failover(
    regions: list[RegionStatus],
    rto_target_s: float = 30.0,
    rpo_target_s: float = 10.0,
) -> dict[str, object]:
    """Route traffic to first healthy region and evaluate RTO/RPO SLA compliance."""
    primary = regions[0]
    if primary.healthy:
        return {
            "active_region": primary.name,
            "failover_triggered": False,
            "actual_rto_s": 0.0,
            "actual_rpo_s": 0.0,
            "dr_sla_met": True,
        }

    for candidate in regions[1:]:
        if candidate.healthy:
            rto_ok = candidate.failover_switch_s <= rto_target_s
            rpo_ok = candidate.replication_lag_s <= rpo_target_s
            return {
                "active_region": candidate.name,
                "failover_triggered": True,
                "actual_rto_s": candidate.failover_switch_s,
                "actual_rpo_s": candidate.replication_lag_s,
                "dr_sla_met": rto_ok and rpo_ok,
            }

    return {
        "active_region": None,
        "failover_triggered": True,
        "actual_rto_s": float("inf"),
        "actual_rpo_s": float("inf"),
        "dr_sla_met": False,
    }


def evaluate_error_budget_burn(
    slo_target: float,
    observed_error_rate_5m: float,
    observed_error_rate_1h: float,
    observed_error_rate_30m: float,
    observed_error_rate_6h: float,
    observed_error_rate_3d: float = 0.0,
    slo_window_hours: float = 720.0,
) -> dict[str, object]:
    """Evaluate Google SRE multi-window, multi-burn-rate alerting (paired short + long AND gates).

    For a 30-day (720h) SLO window:
    - 14.4x burn rate consumes 2% of the monthly budget in 1h (full exhaustion in 720 / 14.4 = 50h).
    - 6.0x burn rate consumes 5% of the monthly budget in 6h (full exhaustion in 720 / 6.0 = 120h).
    """
    error_budget = max(1e-9, 1.0 - slo_target)
    burn_5m = round(observed_error_rate_5m / error_budget, 2)
    burn_1h = round(observed_error_rate_1h / error_budget, 2)
    burn_30m = round(observed_error_rate_30m / error_budget, 2)
    burn_6h = round(observed_error_rate_6h / error_budget, 2)
    burn_3d = round(observed_error_rate_3d / error_budget, 2)

    fast_burn_page = burn_1h >= 14.4 and burn_5m >= 14.4
    med_burn_page = burn_6h >= 6.0 and burn_30m >= 6.0
    slow_burn_ticket = (burn_3d >= 1.0 and burn_6h >= 1.0) or (burn_6h >= 2.0 and burn_30m >= 2.0)

    severity = "OK"
    if fast_burn_page or med_burn_page:
        severity = "PAGE_SEV1"
    elif slow_burn_ticket:
        severity = "TICKET_SEV2"

    hours_to_exhaustion_1h = round(slo_window_hours / burn_1h, 2) if burn_1h > 0 else float("inf")
    budget_consumed_1h_pct = round((burn_1h / slo_window_hours) * 100.0, 2)

    return {
        "error_budget": round(error_budget, 5),
        "burn_5m": burn_5m,
        "burn_1h": burn_1h,
        "burn_30m": burn_30m,
        "burn_6h": burn_6h,
        "burn_3d": burn_3d,
        "budget_consumed_1h_pct": budget_consumed_1h_pct,
        "hours_to_exhaustion_1h": hours_to_exhaustion_1h,
        "severity": severity,
    }


def run_canary_rollback_drill(
    stages: list[tuple[int, float, float]],
    max_error_rate: float = 0.015,
    max_p95_ms: float = 200.0,
) -> dict[str, object]:
    """Simulate progressive canary traffic shift with automated rollback on SLO breach."""
    progression: list[dict[str, object]] = []
    final_weight = 0
    rolled_back = False
    rollback_reason: str | None = None

    for weight_pct, err_rate, p95_ms in stages:
        breached = err_rate > max_error_rate or p95_ms > max_p95_ms
        progression.append(
            {
                "canary_pct": weight_pct,
                "error_rate": err_rate,
                "p95_ms": p95_ms,
                "status": "BREACH" if breached else "PASS",
            }
        )
        if breached:
            rolled_back = True
            final_weight = 0
            rollback_reason = f"Breach at {weight_pct}% (err={err_rate}, p95={p95_ms}ms)"
            break
        final_weight = weight_pct

    return {
        "final_canary_pct": final_weight,
        "rolled_back": rolled_back,
        "rollback_reason": rollback_reason,
        "stages": progression,
    }


def main() -> int:
    dr = simulate_multi_region_failover(
        [
            RegionStatus("me-central-1", healthy=False, replication_lag_s=0.0, failover_switch_s=0.0),
            RegionStatus("eu-west-1", healthy=True, replication_lag_s=4.2, failover_switch_s=18.5),
        ],
        rto_target_s=30.0,
        rpo_target_s=10.0,
    )
    print("Multi-Region Failover Drill:", dr)

    burn = evaluate_error_budget_burn(
        slo_target=0.999,
        observed_error_rate_5m=0.0144,
        observed_error_rate_1h=0.0144,
        observed_error_rate_30m=0.008,
        observed_error_rate_6h=0.008,
    )
    print("Error Budget Burn (Active Fast Burn):", burn)

    # Recovered incident: long 1h window still high, but short 5m/30m windows recovered -> must NOT page
    recovered_burn = evaluate_error_budget_burn(
        slo_target=0.999,
        observed_error_rate_5m=0.0,
        observed_error_rate_1h=0.018,
        observed_error_rate_30m=0.0,
        observed_error_rate_6h=0.008,
    )
    print("Error Budget Burn (Recovered)       :", recovered_burn)

    canary_drill = run_canary_rollback_drill(
        stages=[(5, 0.005, 130.0), (25, 0.008, 145.0), (50, 0.032, 240.0), (100, 0.035, 260.0)]
    )
    print("Canary Rollback Drill:", canary_drill)

    assert dr["active_region"] == "eu-west-1" and dr["dr_sla_met"] is True
    assert burn["severity"] == "PAGE_SEV1"
    assert burn["hours_to_exhaustion_1h"] == 50.0
    assert burn["budget_consumed_1h_pct"] == 2.0
    assert recovered_burn["severity"] == "OK"
    assert canary_drill["rolled_back"] is True and canary_drill["final_canary_pct"] == 0
    assert len(canary_drill["stages"]) == 3  # Stopped immediately at 50% before 100%
    print("Station 17 reliability & DR checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
