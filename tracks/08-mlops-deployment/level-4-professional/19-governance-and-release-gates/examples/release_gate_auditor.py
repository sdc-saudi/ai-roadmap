#!/usr/bin/env python3
"""Station 19 Example: Enterprise MLOps Release-Gate & CAB Readiness Auditor."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass


@dataclass(frozen=True)
class ReleaseCandidate:
    """Release candidate metadata submitted to the Change Advisory Board (CAB)."""

    version: str
    prod_f1: float
    candidate_f1: float
    baseline_psi: float
    critical_vulns: int
    leaked_secrets: int
    rollback_drill_passed: bool
    rollback_rto_s: float
    cost_per_1m_usd: float
    budget_cap_usd: float = 1.20


def audit_release_candidate(rc: ReleaseCandidate) -> dict[str, object]:
    """Evaluate all 5 mandatory enterprise release gates and generate an audit record."""
    gate_results = {
        "accuracy_regression": rc.candidate_f1 >= (rc.prod_f1 - 0.005),
        "drift_baseline": rc.baseline_psi <= 0.10,
        "security_scan": rc.critical_vulns == 0 and rc.leaked_secrets == 0,
        "rollback_drill": rc.rollback_drill_passed and rc.rollback_rto_s <= 60.0,
        "finops_signoff": rc.cost_per_1m_usd <= rc.budget_cap_usd,
    }
    blockers = [gate for gate, passed in gate_results.items() if not passed]
    decision = "APPROVED" if not blockers else "BLOCKED"
    digest_payload = json.dumps(
        {"version": rc.version, "decision": decision, "gates": gate_results},
        sort_keys=True,
    )
    audit_digest = hashlib.sha256(digest_payload.encode("utf-8")).hexdigest()[:12]

    return {
        "version": rc.version,
        "decision": decision,
        "failed_count": len(blockers),
        "blockers": blockers,
        "gates": gate_results,
        "audit_digest": audit_digest,
    }


def main() -> int:
    rc_bad = ReleaseCandidate(
        version="fraud-v4.2-rc1",
        prod_f1=0.915,
        candidate_f1=0.922,
        baseline_psi=0.18,
        critical_vulns=1,
        leaked_secrets=0,
        rollback_drill_passed=False,
        rollback_rto_s=110.0,
        cost_per_1m_usd=1.08,
    )
    rc_good = ReleaseCandidate(
        version="fraud-v4.3-rc2",
        prod_f1=0.915,
        candidate_f1=0.924,
        baseline_psi=0.04,
        critical_vulns=0,
        leaked_secrets=0,
        rollback_drill_passed=True,
        rollback_rto_s=22.0,
        cost_per_1m_usd=0.84,
    )

    rep_bad = audit_release_candidate(rc_bad)
    rep_good = audit_release_candidate(rc_good)
    print("CAB Audit v4.2-rc1:", rep_bad)
    print("CAB Audit v4.3-rc2:", rep_good)

    assert rep_bad["decision"] == "BLOCKED" and rep_bad["failed_count"] == 3
    assert set(rep_bad["blockers"]) == {"drift_baseline", "security_scan", "rollback_drill"}  # type: ignore[arg-type]
    assert rep_good["decision"] == "APPROVED" and rep_good["failed_count"] == 0
    print("Station 19 release-gate audit checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
