"""Proof-of-Build Checkpoint tests for Track 05 / Station 09 (Human-in-the-Loop Approvals)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError


def test_dynamic_risk_classification_emails_and_refund_tiers(hitl_mod: Any) -> None:
    """Verify LOW/MEDIUM/HIGH tiering across reads, @sdc.sa vs external emails, refund thresholds, and drops."""
    assert hitl_mod.classify_risk("get_account_balance", {"account_id": "ACC-1"}) == "LOW"
    assert hitl_mod.classify_risk("send_status_email", {"recipient": "alerts@sdc.sa"}) == "LOW"
    assert hitl_mod.classify_risk("send_status_email", {"recipient": "ALERTS@SDC.SA"}) == "LOW"
    assert hitl_mod.classify_risk("send_status_email", {"recipient": "client@external.com"}) == "MEDIUM"
    assert hitl_mod.classify_risk("issue_refund", {"account_id": "ACC-1", "amount_sar": 99.5}) == "LOW"
    assert hitl_mod.classify_risk("issue_refund", {"account_id": "ACC-1", "amount_sar": 100.0}) == "MEDIUM"
    assert hitl_mod.classify_risk("issue_refund", {"account_id": "ACC-1", "amount_sar": 4999.99}) == "MEDIUM"
    assert hitl_mod.classify_risk("issue_refund", {"account_id": "ACC-1", "amount_sar": 5000.0}) == "HIGH"
    assert hitl_mod.classify_risk("delete_production_table", {"table": "invoices"}) == "HIGH"
    assert hitl_mod.classify_risk("unregistered_tool", {}) == "HIGH"

    with pytest.raises(ValidationError):
        hitl_mod.ActionRequest(action_name="get_account_balance", arguments={}, extra_bad_key=1)


def test_canonical_sha256_hash_is_key_order_invariant_and_tamper_sensitive(hitl_mod: Any) -> None:
    """Canonical SHA-256 binding ignores dict key order but changes on any argument mutation."""
    h1 = hitl_mod.canonical_action_hash("issue_refund", {"account_id": "ACC-10", "amount_sar": 850})
    h2 = hitl_mod.canonical_action_hash("issue_refund", {"amount_sar": 850, "account_id": "ACC-10"})
    h3 = hitl_mod.canonical_action_hash("issue_refund", {"account_id": "ACC-10", "amount_sar": 851})
    assert h1 == h2
    assert len(h1) == 64
    assert h1 != h3


def test_low_risk_actions_auto_execute_without_interrupt(hitl_mod: Any) -> None:
    """LOW-risk calls (balance read, small refund <100 SAR, internal @sdc.sa email) execute without pausing."""
    with hitl_mod.DurableHITLGate() as gate:
        app = hitl_mod.build_hitl_graph(gate)

        r1 = hitl_mod.run_hitl_workflow(
            app,
            hitl_mod.ActionRequest(action_name="get_account_balance", arguments={"account_id": "ACC-7"}),
            thread_id="t-low-1",
        )
        r2 = hitl_mod.run_hitl_workflow(
            app,
            hitl_mod.ActionRequest(action_name="issue_refund", arguments={"account_id": "ACC-7", "amount_sar": 50}),
            thread_id="t-low-2",
        )
        r3 = hitl_mod.run_hitl_workflow(
            app,
            hitl_mod.ActionRequest(
                action_name="send_status_email",
                arguments={"recipient": "sre@sdc.sa", "subject": "Health OK"},
            ),
            thread_id="t-low-3",
        )

        for out in (r1, r2, r3):
            assert out["status"] == "executed"
            assert out["reason_code"] == "AUTO_EXECUTED"
            assert out["risk_level"] == "LOW"
        assert gate.list_tickets() == []


def test_langgraph_interrupt_and_resume_approval_flow(hitl_mod: Any) -> None:
    """MEDIUM/HIGH actions pause via real LangGraph interrupt() and execute on Command(resume=...)."""
    with hitl_mod.DurableHITLGate() as gate:
        app = hitl_mod.build_hitl_graph(gate)

        paused = hitl_mod.run_hitl_workflow(
            app,
            hitl_mod.ActionRequest(
                action_name="send_status_email",
                arguments={"recipient": "partner@client.example", "subject": "Settlement Ready"},
            ),
            thread_id="t-ext-mail",
        )
        assert paused["status"] == "paused_for_approval"
        assert paused["risk_level"] == "MEDIUM"
        assert paused["interrupt_payload"]["approval_id"] == paused["approval_id"]

        resumed = hitl_mod.resume_hitl_workflow(
            app,
            thread_id="t-ext-mail",
            decision=hitl_mod.ApprovalDecision(
                approved=True,
                reviewer="ops-lead@sdc.sa",
                rationale="Approved customer notification",
            ),
        )
        assert resumed["status"] == "executed"
        assert resumed["reason_code"] == "APPROVED_AND_EXECUTED"
        assert "partner@client.example" in resumed["result"]
        ticket = gate.get_ticket(paused["approval_id"])
        assert ticket is not None and ticket.status == "CONSUMED"


def test_langgraph_interrupt_and_human_rejection_prevents_execution(hitl_mod: Any) -> None:
    """Rejecting a paused HIGH-risk destructive action aborts execution and logs HUMAN_REJECTED."""
    executed_calls: list[dict[str, Any]] = []
    executors = hitl_mod.default_demo_executors()
    executors["delete_production_table"] = lambda a: (executed_calls.append(a) or f"Dropped {a['table']}")

    with hitl_mod.DurableHITLGate(executors=executors) as gate:
        app = hitl_mod.build_hitl_graph(gate)
        paused = hitl_mod.run_hitl_workflow(
            app,
            hitl_mod.ActionRequest(action_name="delete_production_table", arguments={"table": "ledger"}),
            thread_id="t-reject-drop",
        )
        assert paused["status"] == "paused_for_approval"
        assert paused["risk_level"] == "HIGH"

        rejected = hitl_mod.resume_hitl_workflow(
            app,
            thread_id="t-reject-drop",
            decision=hitl_mod.ApprovalDecision(
                approved=False,
                reviewer="sec-lead@sdc.sa",
                rationale="Production table drops forbidden outside change window",
            ),
        )
        assert rejected["status"] == "rejected"
        assert rejected["reason_code"] == "HUMAN_REJECTED"
        assert executed_calls == []
        ticket = gate.get_ticket(paused["approval_id"])
        assert ticket is not None and ticket.status == "REJECTED"


def test_high_risk_approval_requires_documented_rationale(hitl_mod: Any) -> None:
    """HIGH-risk refunds (>=5000 SAR) require a non-empty rationale and stay PENDING if omitted."""
    with hitl_mod.DurableHITLGate() as gate:
        _, ticket, _ = gate.evaluate_and_prepare(
            hitl_mod.ActionRequest(
                action_name="issue_refund",
                arguments={"account_id": "ACC-99", "amount_sar": 7500},
            ),
            thread_id="t-high-rationale",
        )
        assert ticket is not None and ticket.risk_level == "HIGH"

        blocked = gate.verify_and_execute(
            ticket.approval_id,
            hitl_mod.ApprovalDecision(approved=True, reviewer="director@sdc.sa", rationale="   "),
        )
        assert blocked.status == "blocked"
        assert blocked.reason_code == "RATIONALE_REQUIRED"
        assert gate.get_ticket(ticket.approval_id).status == "PENDING"

        approved = gate.verify_and_execute(
            ticket.approval_id,
            hitl_mod.ApprovalDecision(
                approved=True,
                reviewer="director@sdc.sa",
                rationale="Verified duplicate wire settlement #INV-2041",
            ),
        )
        assert approved.status == "executed"
        assert approved.reason_code == "APPROVED_AND_EXECUTED"


def test_single_approval_ceiling_blocks_excessive_refund(hitl_mod: Any) -> None:
    """Refund exceeding max_single_approval_sar is blocked immediately with APPROVAL_CEILING_EXCEEDED."""
    with hitl_mod.DurableHITLGate(max_single_approval_sar=10000.0) as gate:
        app = hitl_mod.build_hitl_graph(gate)
        outcome = hitl_mod.run_hitl_workflow(
            app,
            hitl_mod.ActionRequest(
                action_name="issue_refund",
                arguments={"account_id": "ACC-55", "amount_sar": 15000.0},
            ),
            thread_id="t-ceiling",
        )
        assert outcome["status"] == "blocked"
        assert outcome["reason_code"] == "APPROVAL_CEILING_EXCEEDED"
        assert gate.list_tickets() == []


def test_toctou_argument_tampering_blocked_via_sha256_binding(hitl_mod: Any) -> None:
    """Mutating execution arguments after human approval fails SHA-256 verification with TOCTOU_ARGUMENT_MISMATCH."""
    executed_refunds: list[dict[str, Any]] = []
    executors = hitl_mod.default_demo_executors()
    executors["issue_refund"] = lambda a: (executed_refunds.append(a) or f"Refunded {a['amount_sar']} SAR")

    with hitl_mod.DurableHITLGate(executors=executors) as gate:
        app = hitl_mod.build_hitl_graph(gate)
        paused = hitl_mod.run_hitl_workflow(
            app,
            hitl_mod.ActionRequest(
                action_name="issue_refund",
                arguments={"account_id": "ACC-10", "amount_sar": 450},
            ),
            thread_id="t-toctou",
        )
        outcome = hitl_mod.resume_hitl_workflow(
            app,
            thread_id="t-toctou",
            decision=hitl_mod.ApprovalDecision(approved=True, reviewer="ops@sdc.sa", rationale="Approved 450 SAR"),
            execution_arguments={"account_id": "ACC-10", "amount_sar": 4500},
        )
        assert outcome["status"] == "blocked"
        assert outcome["reason_code"] == "TOCTOU_ARGUMENT_MISMATCH"
        assert executed_refunds == []
        assert gate.get_ticket(paused["approval_id"]).status == "TOCTOU_BLOCKED"


def test_monotonic_clock_ttl_expiration_blocks_stale_ticket(hitl_mod: Any) -> None:
    """Advancing the injectable monotonic clock past ttl_seconds expires the ticket with APPROVAL_EXPIRED."""
    now = [500.0]
    with hitl_mod.DurableHITLGate(default_ttl_seconds=60.0, clock=lambda: now[0]) as gate:
        app = hitl_mod.build_hitl_graph(gate)
        paused = hitl_mod.run_hitl_workflow(
            app,
            hitl_mod.ActionRequest(
                action_name="issue_refund",
                arguments={"account_id": "ACC-40", "amount_sar": 600},
            ),
            thread_id="t-ttl",
        )
        now[0] += 61.0
        outcome = hitl_mod.resume_hitl_workflow(
            app,
            thread_id="t-ttl",
            decision=hitl_mod.ApprovalDecision(approved=True, reviewer="ops@sdc.sa", rationale="Delayed approval"),
        )
        assert outcome["status"] == "blocked"
        assert outcome["reason_code"] == "APPROVAL_EXPIRED"
        assert gate.get_ticket(paused["approval_id"]).status == "EXPIRED"


def test_single_use_replay_rejection_for_consumed_and_rejected_tickets(hitl_mod: Any) -> None:
    """Replaying a consumed ticket yields APPROVAL_ALREADY_CONSUMED; re-resolving rejected yields APPROVAL_ALREADY_RESOLVED."""
    with hitl_mod.DurableHITLGate() as gate:
        _, t_approve, _ = gate.evaluate_and_prepare(
            hitl_mod.ActionRequest(action_name="issue_refund", arguments={"account_id": "ACC-1", "amount_sar": 300}),
            thread_id="t-rep-1",
        )
        _, t_reject, _ = gate.evaluate_and_prepare(
            hitl_mod.ActionRequest(action_name="delete_production_table", arguments={"table": "orders"}),
            thread_id="t-rep-2",
        )
        assert t_approve is not None and t_reject is not None

        first_ok = gate.verify_and_execute(
            t_approve.approval_id,
            hitl_mod.ApprovalDecision(approved=True, reviewer="ops@sdc.sa"),
        )
        assert first_ok.status == "executed"

        replay_consumed = gate.verify_and_execute(
            t_approve.approval_id,
            hitl_mod.ApprovalDecision(approved=True, reviewer="ops@sdc.sa"),
        )
        assert replay_consumed.status == "blocked"
        assert replay_consumed.reason_code == "APPROVAL_ALREADY_CONSUMED"

        first_rej = gate.verify_and_execute(
            t_reject.approval_id,
            hitl_mod.ApprovalDecision(approved=False, reviewer="sec@sdc.sa", rationale="Denied"),
        )
        assert first_rej.status == "rejected"

        replay_rej = gate.verify_and_execute(
            t_reject.approval_id,
            hitl_mod.ApprovalDecision(approved=True, reviewer="sec@sdc.sa", rationale="Retry override"),
        )
        assert replay_rej.status == "blocked"
        assert replay_rej.reason_code == "APPROVAL_ALREADY_RESOLVED"


def test_durable_sqlite_restart_survival_preserves_tickets_hashes_and_replay_defense(
    hitl_mod: Any, tmp_path: Path
) -> None:
    """Opening a fresh DurableHITLGate on the same SQLite DB retains pending/consumed tickets, hashes, and audit log."""
    db_file = tmp_path / "durable_hitl.sqlite3"
    now = [2000.0]

    with hitl_mod.DurableHITLGate(db_path=db_file, default_ttl_seconds=300.0, clock=lambda: now[0]) as gate1:
        _, pending_t, _ = gate1.evaluate_and_prepare(
            hitl_mod.ActionRequest(
                action_name="issue_refund",
                arguments={"account_id": "ACC-88", "amount_sar": 1200},
            ),
            thread_id="t-restart-pending",
        )
        _, consumed_t, _ = gate1.evaluate_and_prepare(
            hitl_mod.ActionRequest(
                action_name="send_status_email",
                arguments={"recipient": "partner@outside.sa", "subject": "Update"},
            ),
            thread_id="t-restart-consumed",
        )
        assert pending_t is not None and consumed_t is not None
        gate1.verify_and_execute(
            consumed_t.approval_id,
            hitl_mod.ApprovalDecision(approved=True, reviewer="ops@sdc.sa"),
        )
        pending_id, pending_sha = pending_t.approval_id, pending_t.args_sha256
        consumed_id = consumed_t.approval_id

    # Simulate service restart with a brand-new DurableHITLGate instance
    with hitl_mod.DurableHITLGate(db_path=db_file, default_ttl_seconds=300.0, clock=lambda: now[0]) as gate2:
        reloaded_pending = gate2.get_ticket(pending_id)
        assert reloaded_pending is not None
        assert reloaded_pending.status == "PENDING"
        assert reloaded_pending.args_sha256 == pending_sha

        # Replay of consumed ticket from before restart is still blocked
        replay_after_restart = gate2.verify_and_execute(
            consumed_id,
            hitl_mod.ApprovalDecision(approved=True, reviewer="ops@sdc.sa"),
        )
        assert replay_after_restart.reason_code == "APPROVAL_ALREADY_CONSUMED"

        # Pending ticket created before restart can still be legitimately approved after restart
        ok_after_restart = gate2.verify_and_execute(
            pending_id,
            hitl_mod.ApprovalDecision(approved=True, reviewer="finance@sdc.sa", rationale="Verified post-restart"),
        )
        assert ok_after_restart.status == "executed"
        assert "1200 SAR" in (ok_after_restart.result or "")
        assert len(gate2.list_audit_events()) >= 5


def test_cli_main_exits_zero(hitl_mod: Any, capsys: pytest.CaptureFixture[str]) -> None:
    """Running examples/hitl_approval_gate.py main() executes cleanly and exits 0."""
    exit_code = hitl_mod.main()
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "Durable SQLite + LangGraph HITL Approval Gate" in captured.out
