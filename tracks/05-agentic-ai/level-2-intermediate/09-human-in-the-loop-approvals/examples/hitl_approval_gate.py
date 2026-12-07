#!/usr/bin/env python3
"""Station 09: Human-in-the-Loop (HITL) Risk Classifier & Approval Checkpoint."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


RISK_LEVELS = {
    "get_account_balance": "LOW",
    "send_status_email": "MEDIUM",
    "issue_refund": "HIGH",
    "delete_production_table": "HIGH",
}


@dataclass
class ApprovalCheckpoint:
    approval_id: str
    action_name: str
    arguments: dict[str, Any]
    risk_level: str
    status: str = "PENDING"  # "PENDING" | "APPROVED" | "REJECTED"
    reviewer: str | None = None
    note: str = ""


class HITLGateAgent:
    """Routes LOW-risk calls immediately and pauses HIGH/MEDIUM actions for human sign-off."""

    def __init__(self, executors: dict[str, Callable[[dict[str, Any]], str]]) -> None:
        self._executors = executors
        self.checkpoints: dict[str, ApprovalCheckpoint] = {}
        self.audit_events: list[str] = []
        self._seq = 0

    def classify_risk(self, action: str, args: dict[str, Any]) -> str:
        base = RISK_LEVELS.get(action, "HIGH")
        if action == "issue_refund" and float(args.get("amount_sar", 0)) < 100:
            return "LOW"
        return base

    def submit_action(self, action: str, args: dict[str, Any]) -> dict[str, Any]:
        if action not in self._executors:
            return {"status": "error", "error": f"Unknown tool: {action}"}

        risk = self.classify_risk(action, args)
        if risk == "LOW":
            result = self._executors[action](args)
            self.audit_events.append(f"AUTO_EXECUTED:{action}:{args}")
            return {"status": "executed", "risk": risk, "result": result}

        self._seq += 1
        aid = f"HITL-{self._seq:03d}"
        cp = ApprovalCheckpoint(aid, action, dict(args), risk)
        self.checkpoints[aid] = cp
        self.audit_events.append(f"PAUSED:{aid}:{action}:{risk}")
        return {
            "status": "paused_for_approval",
            "approval_id": aid,
            "risk": risk,
            "preview": f"Approve {action} with {args}?",
        }

    def resolve(self, approval_id: str, approved: bool, reviewer: str, note: str = "") -> dict[str, Any]:
        cp = self.checkpoints.get(approval_id)
        if cp is None:
            raise KeyError(f"Unknown approval_id: {approval_id}")
        if cp.status != "PENDING":
            return {"status": "already_resolved", "approval_id": approval_id, "final_status": cp.status}

        cp.reviewer = reviewer
        cp.note = note
        if not approved:
            cp.status = "REJECTED"
            self.audit_events.append(f"REJECTED:{approval_id}:by={reviewer}")
            return {"status": "rejected", "approval_id": approval_id, "reviewer": reviewer, "note": note}

        cp.status = "APPROVED"
        result = self._executors[cp.action_name](cp.arguments)
        self.audit_events.append(f"APPROVED_AND_EXECUTED:{approval_id}:by={reviewer}")
        return {"status": "executed", "approval_id": approval_id, "reviewer": reviewer, "result": result}


def main() -> int:
    executors = {
        "get_account_balance": lambda a: f"Balance for {a['account_id']}: 1,240 SAR",
        "issue_refund": lambda a: f"Refunded {a['amount_sar']} SAR to {a['account_id']}",
        "delete_production_table": lambda a: f"Dropped {a['table']}",
    }
    agent = HITLGateAgent(executors)

    r_low = agent.submit_action("get_account_balance", {"account_id": "ACC-10"})
    r_small_refund = agent.submit_action("issue_refund", {"account_id": "ACC-10", "amount_sar": 50})
    r_big_refund = agent.submit_action("issue_refund", {"account_id": "ACC-10", "amount_sar": 850})
    r_drop = agent.submit_action("delete_production_table", {"table": "invoices"})

    res_approved = agent.resolve(r_big_refund["approval_id"], approved=True, reviewer="ops-lead@sdc.sa", note="Verified duplicate charge")
    res_rejected = agent.resolve(r_drop["approval_id"], approved=False, reviewer="sec-lead@sdc.sa", note="Destructive drop forbidden")

    print("Low risk    :", r_low)
    print("Small refund:", r_small_refund)
    print("Big paused  :", r_big_refund)
    print("Big resumed :", res_approved)
    print("Drop paused :", r_drop)
    print("Drop reject :", res_rejected)

    assert r_low["status"] == "executed"
    assert r_small_refund["status"] == "executed"
    assert r_big_refund["status"] == "paused_for_approval"
    assert res_approved["status"] == "executed" and "850 SAR" in res_approved["result"]
    assert res_rejected["status"] == "rejected"
    assert not any("Dropped" in ev for ev in agent.audit_events)
    print("\nStation 09 checks passed: HITL risk gate, pause/resume & rejection verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
