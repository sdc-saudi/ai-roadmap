#!/usr/bin/env python3
"""Level 4 Capstone Starter: Scalable Model Serving Platform (Gates, HPA, DR & FinOps)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ReleaseSpec:
    version: str
    prod_f1: float
    cand_f1: float
    baseline_psi: float
    security_clean: bool
    rollback_ready: bool
    hourly_cost_usd: float
    expected_rps_per_replica: float
    p95_estimate_ms: float
    budget_cap_per_1m: float = 1.20

    @property
    def cost_per_1m_usd(self) -> float:
        return round((self.hourly_cost_usd / (self.expected_rps_per_replica * 3600.0)) * 1_000_000.0, 4)


@dataclass
class ScalableServingPlatform:
    """Integrated serving platform combining release gates, HPA scaling, failover & canary rollback."""

    min_replicas: int = 2
    max_replicas: int = 12
    target_util: float = 0.70
    replica_rps_cap: float = 55.0
    replicas: int = 2
    active_version: str = "model-v1.0"
    canary_version: str | None = None
    canary_pct: int = 0
    cooldown: int = 0
    audit_trail: list[dict[str, object]] = field(default_factory=list)

    def submit_release(self, spec: ReleaseSpec) -> dict[str, object]:
        gates = {
            "accuracy": spec.cand_f1 >= (spec.prod_f1 - 0.005),
            "drift_baseline": spec.baseline_psi <= 0.10,
            "security": spec.security_clean,
            "rollback_drill": spec.rollback_ready,
            "finops_budget": spec.cost_per_1m_usd <= spec.budget_cap_per_1m,
        }
        blockers = [k for k, ok in gates.items() if not ok]
        approved = len(blockers) == 0
        if approved:
            self.canary_version = spec.version
            self.canary_pct = 10
        entry = {
            "version": spec.version,
            "decision": "APPROVED" if approved else "BLOCKED",
            "blockers": blockers,
            "cost_per_1m_usd": spec.cost_per_1m_usd,
        }
        self.audit_trail.append(entry)
        return entry

    def autoscale_step(self, rps: int) -> dict[str, object]:
        util = rps / max(1.0, self.replicas * self.replica_rps_cap)
        desired = max(self.min_replicas, min(self.max_replicas, math.ceil(self.replicas * (util / self.target_util))))
        action = "HOLD"
        if desired > self.replicas:
            self.replicas = desired
            self.cooldown = 2
            action = "SCALE_UP"
        elif desired < self.replicas:
            if self.cooldown == 0:
                self.replicas = desired
                self.cooldown = 2
                action = "SCALE_DOWN"
            else:
                self.cooldown -= 1
                action = "COOLDOWN_HOLD"
        elif self.cooldown > 0:
            self.cooldown -= 1

        post_util = round(rps / (self.replicas * self.replica_rps_cap), 3)
        p95_ms = round(38.0 + max(0.0, (post_util - 0.72) * 200.0), 2)
        return {"rps": rps, "action": action, "replicas": self.replicas, "util": post_util, "p95_ms": p95_ms}

    def check_resilience_and_canary(
        self,
        primary_healthy: bool,
        secondary_rto_s: float,
        canary_err_rate: float,
    ) -> dict[str, object]:
        active_region = "me-central-1" if primary_healthy else "eu-west-1"
        failover_ok = True if primary_healthy else (secondary_rto_s <= 30.0)
        rolled_back = False
        if self.canary_version and canary_err_rate > 0.02:
            self.canary_pct = 0
            self.canary_version = None
            rolled_back = True
        return {
            "active_region": active_region,
            "failover_sla_met": failover_ok,
            "canary_rolled_back": rolled_back,
            "canary_pct": self.canary_pct,
            "serving_version": self.active_version,
        }


def main() -> int:
    platform = ScalableServingPlatform()

    blocked_rc = ReleaseSpec("model-v2.0-rc1", 0.91, 0.92, 0.04, False, True, 0.39, 170.0, 52.0)
    approved_rc = ReleaseSpec("model-v2.0-rc2", 0.91, 0.925, 0.03, True, True, 0.39, 170.0, 52.0)

    r_block = platform.submit_release(blocked_rc)
    r_ok = platform.submit_release(approved_rc)
    print("Blocked RC:", r_block)
    print("Approved RC:", r_ok)

    scale_trace = [platform.autoscale_step(rps) for rps in (70, 180, 340, 140, 80, 70)]
    print("Autoscale Peak Replicas:", max(int(s["replicas"]) for s in scale_trace), "| Final:", scale_trace[-1]["replicas"])

    resilience = platform.check_resilience_and_canary(
        primary_healthy=False,
        secondary_rto_s=18.0,
        canary_err_rate=0.035,
    )
    print("Resilience & Rollback Check:", resilience)

    assert r_block["decision"] == "BLOCKED" and r_block["blockers"] == ["security"]
    assert r_ok["decision"] == "APPROVED" and r_ok["cost_per_1m_usd"] < 1.20
    assert all(float(s["p95_ms"]) <= 160.0 for s in scale_trace)
    assert resilience["active_region"] == "eu-west-1" and resilience["failover_sla_met"] is True
    assert resilience["canary_rolled_back"] is True and resilience["canary_pct"] == 0
    print("Level 4 Capstone starter checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
