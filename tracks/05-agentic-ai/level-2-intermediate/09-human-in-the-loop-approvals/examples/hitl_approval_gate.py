#!/usr/bin/env python3
"""Station 09: Durable SQLite + LangGraph Human-in-the-Loop (HITL) Approval Gate.

Implements a production-grade HITL workflow combining:
- Dynamic risk classification (LOW / MEDIUM / HIGH) with internal @sdc.sa vs external email rules,
  refund tiers (<100 LOW, 100..4999.99 MEDIUM, >=5000 HIGH), and single-approval SAR ceiling.
- Real LangGraph StateGraph + InMemorySaver checkpointer + interrupt() / Command(resume=...).
- Canonical SHA-256 argument binding at interrupt time to block TOCTOU parameter tampering.
- Monotonic-clock TTL expiration and strict single-use replay rejection.
- Durable SQLite ticket & audit log persistence surviving gate restarts.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, ConfigDict, Field

RiskLevel = Literal["LOW", "MEDIUM", "HIGH"]
TicketStatus = Literal["PENDING", "APPROVED", "REJECTED", "EXPIRED", "CONSUMED", "TOCTOU_BLOCKED"]
OutcomeStatus = Literal["executed", "paused_for_approval", "rejected", "blocked"]

INTERNAL_EMAIL_DOMAIN = "@sdc.sa"
SMALL_REFUND_MAX_SAR = 100.0
MEDIUM_REFUND_MAX_SAR = 5000.0
DEFAULT_MAX_SINGLE_APPROVAL_SAR = 25000.0


def canonical_action_hash(action_name: str, arguments: dict[str, Any]) -> str:
    """Compute a key-order-invariant canonical SHA-256 digest binding tool name and exact arguments."""
    payload = {"action_name": action_name, "arguments": arguments}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def classify_risk(
    action_name: str,
    arguments: dict[str, Any],
    *,
    internal_domain: str = INTERNAL_EMAIL_DOMAIN,
) -> RiskLevel:
    """Classify tool invocation risk dynamically using action type and argument impact."""
    if action_name == "get_account_balance":
        return "LOW"

    if action_name == "send_status_email":
        recipient = str(arguments.get("recipient", "")).strip().lower()
        if recipient.endswith(internal_domain.lower()) and "@" in recipient:
            return "LOW"
        return "MEDIUM"

    if action_name == "issue_refund":
        amount_raw = arguments.get("amount_sar", 0.0)
        if isinstance(amount_raw, bool):
            return "HIGH"
        amount = float(amount_raw)
        if amount < SMALL_REFUND_MAX_SAR:
            return "LOW"
        if amount < MEDIUM_REFUND_MAX_SAR:
            return "MEDIUM"
        return "HIGH"

    if action_name == "delete_production_table":
        return "HIGH"

    # Fail-closed for any unregistered/unknown action
    return "HIGH"


class ActionRequest(BaseModel):
    """Strict input contract for an agent tool invocation entering the HITL gate."""

    model_config = ConfigDict(extra="forbid")

    action_name: str = Field(..., min_length=1, max_length=128)
    arguments: dict[str, Any] = Field(default_factory=dict)
    requester_id: str = Field(default="ops-agent", min_length=1, max_length=128)


class ApprovalTicket(BaseModel):
    """Durable SQLite approval ticket binding canonical SHA-256 arguments and monotonic TTL."""

    model_config = ConfigDict(extra="forbid")

    approval_id: str
    thread_id: str
    action_name: str
    arguments: dict[str, Any]
    args_sha256: str
    risk_level: RiskLevel
    status: TicketStatus
    requester_id: str
    reviewer: str | None = None
    rationale: str = ""
    created_at_utc: str
    created_mono: float
    ttl_seconds: float
    resolved_at_utc: str | None = None
    execution_result: str | None = None


class ApprovalDecision(BaseModel):
    """Human reviewer decision supplied when resuming an interrupted HITL workflow."""

    model_config = ConfigDict(extra="forbid")

    approved: bool
    reviewer: str = Field(..., min_length=1, max_length=128)
    rationale: str = ""
    submitted_arguments: dict[str, Any] | None = None


class GateOutcome(BaseModel):
    """Structured final or paused outcome emitted by the HITL approval gate."""

    model_config = ConfigDict(extra="forbid")

    status: OutcomeStatus
    reason_code: str
    risk_level: RiskLevel
    approval_id: str | None = None
    thread_id: str | None = None
    args_sha256: str
    reviewer: str | None = None
    result: str | None = None
    detail: str = ""


def default_demo_executors() -> dict[str, Callable[[dict[str, Any]], str]]:
    """Deterministic local tool executors for demonstration and checkpoint verification."""
    return {
        "get_account_balance": lambda a: f"Balance for {a['account_id']}: 1,240 SAR",
        "send_status_email": lambda a: f"Status email sent to {a['recipient']}: {a.get('subject', 'Update')}",
        "issue_refund": lambda a: f"Refunded {a['amount_sar']} SAR to {a['account_id']}",
        "delete_production_table": lambda a: f"Dropped table {a['table']}",
    }


class DurableHITLGate:
    """SQLite-backed approval gate enforcing SHA-256 argument binding, monotonic TTL, and single-use replay defense."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        executors: dict[str, Callable[[dict[str, Any]], str]] | None = None,
        default_ttl_seconds: float = 300.0,
        max_single_approval_sar: float = DEFAULT_MAX_SINGLE_APPROVAL_SAR,
        internal_domain: str = INTERNAL_EMAIL_DOMAIN,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if default_ttl_seconds <= 0.0:
            raise ValueError("default_ttl_seconds must be positive")
        if max_single_approval_sar <= 0.0:
            raise ValueError("max_single_approval_sar must be positive")

        self.db_path = str(db_path)
        self._executors = dict(executors) if executors is not None else default_demo_executors()
        self.default_ttl_seconds = float(default_ttl_seconds)
        self.max_single_approval_sar = float(max_single_approval_sar)
        self.internal_domain = internal_domain
        self._clock = clock

        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    def __enter__(self) -> DurableHITLGate:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the SQLite connection cleanly."""
        self._conn.close()

    def _init_db(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS approval_tickets (
                    approval_id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    action_name TEXT NOT NULL,
                    arguments_json TEXT NOT NULL,
                    args_sha256 TEXT NOT NULL,
                    risk_level TEXT NOT NULL,
                    status TEXT NOT NULL,
                    requester_id TEXT NOT NULL,
                    reviewer TEXT,
                    rationale TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    created_mono REAL NOT NULL,
                    ttl_seconds REAL NOT NULL,
                    resolved_at_utc TEXT,
                    execution_result TEXT
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_time_utc TEXT NOT NULL,
                    approval_id TEXT,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    detail TEXT NOT NULL
                )
                """
            )

    def _append_audit(self, approval_id: str | None, event_type: str, actor: str, detail: str) -> None:
        now_iso = datetime.now(UTC).isoformat()
        self._conn.execute(
            """
            INSERT INTO audit_log (event_time_utc, approval_id, event_type, actor, detail)
            VALUES (?, ?, ?, ?, ?)
            """,
            (now_iso, approval_id, event_type, actor, detail),
        )

    def _row_to_ticket(self, row: sqlite3.Row) -> ApprovalTicket:
        return ApprovalTicket(
            approval_id=row["approval_id"],
            thread_id=row["thread_id"],
            action_name=row["action_name"],
            arguments=json.loads(row["arguments_json"]),
            args_sha256=row["args_sha256"],
            risk_level=row["risk_level"],
            status=row["status"],
            requester_id=row["requester_id"],
            reviewer=row["reviewer"],
            rationale=row["rationale"],
            created_at_utc=row["created_at_utc"],
            created_mono=float(row["created_mono"]),
            ttl_seconds=float(row["ttl_seconds"]),
            resolved_at_utc=row["resolved_at_utc"],
            execution_result=row["execution_result"],
        )

    def get_ticket(self, approval_id: str) -> ApprovalTicket | None:
        """Fetch an ApprovalTicket from SQLite by approval_id."""
        row = self._conn.execute(
            "SELECT * FROM approval_tickets WHERE approval_id = ?",
            (approval_id,),
        ).fetchone()
        return self._row_to_ticket(row) if row is not None else None

    def list_tickets(self, status: TicketStatus | None = None) -> list[ApprovalTicket]:
        """List persisted tickets optionally filtered by status."""
        if status is None:
            rows = self._conn.execute("SELECT * FROM approval_tickets ORDER BY rowid ASC").fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM approval_tickets WHERE status = ? ORDER BY rowid ASC",
                (status,),
            ).fetchall()
        return [self._row_to_ticket(r) for r in rows]

    def list_audit_events(self, approval_id: str | None = None) -> list[dict[str, Any]]:
        """Return ordered audit trail records from SQLite."""
        if approval_id is None:
            rows = self._conn.execute("SELECT * FROM audit_log ORDER BY id ASC").fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM audit_log WHERE approval_id = ? ORDER BY id ASC",
                (approval_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def evaluate_and_prepare(
        self,
        request: ActionRequest,
        *,
        thread_id: str,
        ttl_seconds: float | None = None,
    ) -> tuple[RiskLevel, ApprovalTicket | None, GateOutcome | None]:
        """Classify risk, auto-execute LOW actions, block ceiling/unknown violations, or persist PENDING ticket."""
        args_hash = canonical_action_hash(request.action_name, request.arguments)
        risk = classify_risk(
            request.action_name,
            request.arguments,
            internal_domain=self.internal_domain,
        )

        if request.action_name not in self._executors:
            with self._conn:
                self._append_audit(
                    None,
                    "UNKNOWN_TOOL_BLOCKED",
                    request.requester_id,
                    f"Unknown tool '{request.action_name}' rejected.",
                )
            return (
                risk,
                None,
                GateOutcome(
                    status="blocked",
                    reason_code="UNKNOWN_TOOL",
                    risk_level=risk,
                    thread_id=thread_id,
                    args_sha256=args_hash,
                    detail=f"Tool '{request.action_name}' is not registered in the gate.",
                ),
            )

        if request.action_name == "issue_refund":
            raw_amt = request.arguments.get("amount_sar", 0.0)
            if isinstance(raw_amt, bool) or float(raw_amt) <= 0.0:
                with self._conn:
                    self._append_audit(
                        None,
                        "INVALID_REFUND_AMOUNT",
                        request.requester_id,
                        f"Rejected non-positive or boolean refund amount: {raw_amt!r}",
                    )
                return (
                    risk,
                    None,
                    GateOutcome(
                        status="blocked",
                        reason_code="INVALID_ARGUMENT",
                        risk_level="HIGH",
                        thread_id=thread_id,
                        args_sha256=args_hash,
                        detail="Refund amount_sar must be a positive number.",
                    ),
                )
            if float(raw_amt) > self.max_single_approval_sar:
                with self._conn:
                    self._append_audit(
                        None,
                        "APPROVAL_CEILING_EXCEEDED",
                        request.requester_id,
                        f"Refund {raw_amt} SAR exceeds max_single_approval_sar={self.max_single_approval_sar}.",
                    )
                return (
                    "HIGH",
                    None,
                    GateOutcome(
                        status="blocked",
                        reason_code="APPROVAL_CEILING_EXCEEDED",
                        risk_level="HIGH",
                        thread_id=thread_id,
                        args_sha256=args_hash,
                        detail=(
                            f"Refund {float(raw_amt):.2f} SAR exceeds single-reviewer ceiling "
                            f"({self.max_single_approval_sar:.2f} SAR); requires dual-control treasury workflow."
                        ),
                    ),
                )

        if risk == "LOW":
            result = self._executors[request.action_name](dict(request.arguments))
            with self._conn:
                self._append_audit(
                    None,
                    "AUTO_EXECUTED",
                    request.requester_id,
                    f"LOW-risk '{request.action_name}' executed immediately (sha256={args_hash[:12]}).",
                )
            return (
                risk,
                None,
                GateOutcome(
                    status="executed",
                    reason_code="AUTO_EXECUTED",
                    risk_level=risk,
                    thread_id=thread_id,
                    args_sha256=args_hash,
                    result=result,
                    detail="Low-risk action executed immediately without human interrupt.",
                ),
            )

        effective_ttl = self.default_ttl_seconds if ttl_seconds is None else float(ttl_seconds)
        if effective_ttl <= 0.0:
            raise ValueError("ttl_seconds must be positive")

        approval_id = f"HITL-{uuid.uuid4().hex[:10].upper()}"
        now_iso = datetime.now(UTC).isoformat()
        now_mono = float(self._clock())

        ticket = ApprovalTicket(
            approval_id=approval_id,
            thread_id=thread_id,
            action_name=request.action_name,
            arguments=dict(request.arguments),
            args_sha256=args_hash,
            risk_level=risk,
            status="PENDING",
            requester_id=request.requester_id,
            reviewer=None,
            rationale="",
            created_at_utc=now_iso,
            created_mono=now_mono,
            ttl_seconds=effective_ttl,
            resolved_at_utc=None,
            execution_result=None,
        )

        with self._conn:
            self._conn.execute(
                """
                INSERT INTO approval_tickets (
                    approval_id, thread_id, action_name, arguments_json, args_sha256,
                    risk_level, status, requester_id, reviewer, rationale,
                    created_at_utc, created_mono, ttl_seconds, resolved_at_utc, execution_result
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ticket.approval_id,
                    ticket.thread_id,
                    ticket.action_name,
                    json.dumps(ticket.arguments, ensure_ascii=False),
                    ticket.args_sha256,
                    ticket.risk_level,
                    ticket.status,
                    ticket.requester_id,
                    ticket.reviewer,
                    ticket.rationale,
                    ticket.created_at_utc,
                    ticket.created_mono,
                    ticket.ttl_seconds,
                    ticket.resolved_at_utc,
                    ticket.execution_result,
                ),
            )
            self._append_audit(
                ticket.approval_id,
                "PAUSED_FOR_APPROVAL",
                request.requester_id,
                f"Created {risk} ticket for '{ticket.action_name}' (sha256={args_hash[:12]}, ttl={effective_ttl}s).",
            )

        return risk, ticket, None

    def verify_and_execute(
        self,
        approval_id: str,
        decision: ApprovalDecision,
        *,
        execution_arguments: dict[str, Any] | None = None,
    ) -> GateOutcome:
        """Verify replay state, monotonic TTL, rationale, and SHA-256 argument binding before executing."""
        ticket = self.get_ticket(approval_id)
        if ticket is None:
            raise KeyError(f"Unknown approval_id: {approval_id}")

        # 1. Strict single-use replay rejection
        if ticket.status == "CONSUMED":
            with self._conn:
                self._append_audit(
                    approval_id,
                    "REPLAY_REJECTED",
                    decision.reviewer,
                    "Attempted to replay an already consumed approval ticket.",
                )
            return GateOutcome(
                status="blocked",
                reason_code="APPROVAL_ALREADY_CONSUMED",
                risk_level=ticket.risk_level,
                approval_id=approval_id,
                thread_id=ticket.thread_id,
                args_sha256=ticket.args_sha256,
                reviewer=ticket.reviewer,
                detail="Approval ticket was already approved and consumed; single-use replay rejected.",
            )

        if ticket.status != "PENDING":
            with self._conn:
                self._append_audit(
                    approval_id,
                    "REPLAY_REJECTED",
                    decision.reviewer,
                    f"Attempted to resolve terminal ticket in status={ticket.status}.",
                )
            return GateOutcome(
                status="blocked",
                reason_code="APPROVAL_ALREADY_RESOLVED",
                risk_level=ticket.risk_level,
                approval_id=approval_id,
                thread_id=ticket.thread_id,
                args_sha256=ticket.args_sha256,
                reviewer=ticket.reviewer,
                detail=f"Approval ticket is already in terminal state '{ticket.status}'.",
            )

        now_iso = datetime.now(UTC).isoformat()

        # 2. Monotonic TTL expiration check
        elapsed_mono = float(self._clock()) - ticket.created_mono
        if elapsed_mono > ticket.ttl_seconds:
            with self._conn:
                self._conn.execute(
                    """
                    UPDATE approval_tickets
                    SET status = 'EXPIRED', resolved_at_utc = ?, reviewer = ?, rationale = ?
                    WHERE approval_id = ?
                    """,
                    (now_iso, decision.reviewer, "Expired prior to resolution", approval_id),
                )
                self._append_audit(
                    approval_id,
                    "APPROVAL_EXPIRED",
                    decision.reviewer,
                    f"Ticket expired after {elapsed_mono:.2f}s (ttl={ticket.ttl_seconds:.2f}s).",
                )
            return GateOutcome(
                status="blocked",
                reason_code="APPROVAL_EXPIRED",
                risk_level=ticket.risk_level,
                approval_id=approval_id,
                thread_id=ticket.thread_id,
                args_sha256=ticket.args_sha256,
                reviewer=decision.reviewer,
                detail=f"Approval ticket expired ({elapsed_mono:.2f}s > TTL {ticket.ttl_seconds:.2f}s).",
            )

        # 3. Human rejection path
        if not decision.approved:
            with self._conn:
                self._conn.execute(
                    """
                    UPDATE approval_tickets
                    SET status = 'REJECTED', reviewer = ?, rationale = ?, resolved_at_utc = ?
                    WHERE approval_id = ?
                    """,
                    (decision.reviewer, decision.rationale, now_iso, approval_id),
                )
                self._append_audit(
                    approval_id,
                    "HUMAN_REJECTED",
                    decision.reviewer,
                    f"Rejected '{ticket.action_name}': {decision.rationale or 'No rationale provided'}.",
                )
            return GateOutcome(
                status="rejected",
                reason_code="HUMAN_REJECTED",
                risk_level=ticket.risk_level,
                approval_id=approval_id,
                thread_id=ticket.thread_id,
                args_sha256=ticket.args_sha256,
                reviewer=decision.reviewer,
                detail=decision.rationale or "Action rejected by human reviewer.",
            )

        # 4. Enforce documented rationale on HIGH-risk approvals
        if ticket.risk_level == "HIGH" and not decision.rationale.strip():
            with self._conn:
                self._append_audit(
                    approval_id,
                    "RATIONALE_MISSING",
                    decision.reviewer,
                    "HIGH-risk approval blocked because rationale was empty.",
                )
            return GateOutcome(
                status="blocked",
                reason_code="RATIONALE_REQUIRED",
                risk_level=ticket.risk_level,
                approval_id=approval_id,
                thread_id=ticket.thread_id,
                args_sha256=ticket.args_sha256,
                reviewer=decision.reviewer,
                detail="HIGH-risk actions require a non-empty documented rationale from a senior reviewer.",
            )

        # 5. Canonical SHA-256 argument binding verification (TOCTOU defense)
        if execution_arguments is not None:
            effective_args = dict(execution_arguments)
        elif decision.submitted_arguments is not None:
            effective_args = dict(decision.submitted_arguments)
        else:
            effective_args = dict(ticket.arguments)

        submitted_hash = canonical_action_hash(ticket.action_name, effective_args)
        if submitted_hash != ticket.args_sha256:
            with self._conn:
                self._conn.execute(
                    """
                    UPDATE approval_tickets
                    SET status = 'TOCTOU_BLOCKED', reviewer = ?, rationale = ?, resolved_at_utc = ?
                    WHERE approval_id = ?
                    """,
                    (
                        decision.reviewer,
                        f"TOCTOU mismatch: expected {ticket.args_sha256[:12]}, got {submitted_hash[:12]}",
                        now_iso,
                        approval_id,
                    ),
                )
                self._append_audit(
                    approval_id,
                    "TOCTOU_ARGUMENT_MISMATCH",
                    decision.reviewer,
                    f"Blocked tampered arguments (expected={ticket.args_sha256[:12]}, got={submitted_hash[:12]}).",
                )
            return GateOutcome(
                status="blocked",
                reason_code="TOCTOU_ARGUMENT_MISMATCH",
                risk_level=ticket.risk_level,
                approval_id=approval_id,
                thread_id=ticket.thread_id,
                args_sha256=submitted_hash,
                reviewer=decision.reviewer,
                detail="Execution arguments do not match the canonical SHA-256 hash approved by the reviewer.",
            )

        # 6. Execute tool and mark ticket CONSUMED atomically
        result = self._executors[ticket.action_name](effective_args)
        with self._conn:
            self._conn.execute(
                """
                UPDATE approval_tickets
                SET status = 'CONSUMED', reviewer = ?, rationale = ?,
                    resolved_at_utc = ?, execution_result = ?
                WHERE approval_id = ?
                """,
                (decision.reviewer, decision.rationale, now_iso, result, approval_id),
            )
            self._append_audit(
                approval_id,
                "APPROVED_AND_CONSUMED",
                decision.reviewer,
                f"Executed '{ticket.action_name}' after SHA-256 verification (sha256={ticket.args_sha256[:12]}).",
            )

        return GateOutcome(
            status="executed",
            reason_code="APPROVED_AND_EXECUTED",
            risk_level=ticket.risk_level,
            approval_id=approval_id,
            thread_id=ticket.thread_id,
            args_sha256=ticket.args_sha256,
            reviewer=decision.reviewer,
            result=result,
            detail="Approved, verified via SHA-256 binding, executed, and marked single-use CONSUMED.",
        )


class HITLGraphState(TypedDict, total=False):
    """LangGraph workflow state for risk classification, interrupt pause, and verified resume."""

    action_name: str
    arguments: dict[str, Any]
    requester_id: str
    thread_id: str
    ttl_seconds: float | None
    risk_level: str
    approval_id: str | None
    args_sha256: str
    outcome: dict[str, Any] | None


def build_hitl_graph(
    gate: DurableHITLGate,
    checkpointer: InMemorySaver | None = None,
) -> Any:
    """Build a compiled LangGraph StateGraph using interrupt() and InMemorySaver checkpointing."""

    def classify_and_route(state: HITLGraphState) -> dict[str, Any]:
        req = ActionRequest(
            action_name=state["action_name"],
            arguments=state.get("arguments", {}),
            requester_id=state.get("requester_id", "ops-agent"),
        )
        risk, ticket, immediate_outcome = gate.evaluate_and_prepare(
            req,
            thread_id=state["thread_id"],
            ttl_seconds=state.get("ttl_seconds"),
        )
        if immediate_outcome is not None:
            return {
                "risk_level": risk,
                "approval_id": None,
                "args_sha256": immediate_outcome.args_sha256,
                "outcome": immediate_outcome.model_dump(),
            }
        assert ticket is not None
        return {
            "risk_level": risk,
            "approval_id": ticket.approval_id,
            "args_sha256": ticket.args_sha256,
            "outcome": None,
        }

    def route_after_classify(state: HITLGraphState) -> str:
        return END if state.get("outcome") is not None else "human_approval_node"

    def human_approval_node(state: HITLGraphState) -> dict[str, Any]:
        approval_id = state["approval_id"]
        assert approval_id is not None
        interrupt_payload = {
            "approval_id": approval_id,
            "action_name": state["action_name"],
            "arguments": state.get("arguments", {}),
            "risk_level": state["risk_level"],
            "args_sha256": state["args_sha256"],
            "preview": f"Approve {state['action_name']} with {state.get('arguments', {})}?",
        }
        resume_data = interrupt(interrupt_payload)
        if not isinstance(resume_data, dict):
            raise TypeError("Command(resume=...) payload must be a dict")

        execution_arguments = resume_data.get("execution_arguments")
        decision = ApprovalDecision(
            approved=bool(resume_data["approved"]),
            reviewer=str(resume_data["reviewer"]),
            rationale=str(resume_data.get("rationale", "")),
            submitted_arguments=resume_data.get("submitted_arguments"),
        )
        outcome = gate.verify_and_execute(
            approval_id,
            decision,
            execution_arguments=execution_arguments,
        )
        return {"outcome": outcome.model_dump()}

    graph = StateGraph(HITLGraphState)
    graph.add_node("classify_and_route", classify_and_route)
    graph.add_node("human_approval_node", human_approval_node)
    graph.add_edge(START, "classify_and_route")
    graph.add_conditional_edges(
        "classify_and_route",
        route_after_classify,
        {"human_approval_node": "human_approval_node", END: END},
    )
    graph.add_edge("human_approval_node", END)
    return graph.compile(checkpointer=checkpointer or InMemorySaver())


def run_hitl_workflow(
    app: Any,
    request: ActionRequest,
    *,
    thread_id: str,
    ttl_seconds: float | None = None,
) -> dict[str, Any]:
    """Run the HITL LangGraph workflow; returns executed/blocked outcome or paused interrupt payload."""
    result = app.invoke(
        {
            "action_name": request.action_name,
            "arguments": dict(request.arguments),
            "requester_id": request.requester_id,
            "thread_id": thread_id,
            "ttl_seconds": ttl_seconds,
            "outcome": None,
        },
        config={"configurable": {"thread_id": thread_id}},
    )
    interrupts = result.get("__interrupt__")
    if interrupts:
        payload = interrupts[0].value
        return {
            "status": "paused_for_approval",
            "reason_code": "AWAITING_HUMAN_APPROVAL",
            "approval_id": payload["approval_id"],
            "thread_id": thread_id,
            "risk_level": payload["risk_level"],
            "args_sha256": payload["args_sha256"],
            "interrupt_payload": payload,
        }
    return dict(result["outcome"])


def resume_hitl_workflow(
    app: Any,
    *,
    thread_id: str,
    decision: ApprovalDecision,
    execution_arguments: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resume a paused LangGraph HITL thread via Command(resume=...) and return the verified outcome."""
    resume_payload: dict[str, Any] = decision.model_dump()
    if execution_arguments is not None:
        resume_payload["execution_arguments"] = dict(execution_arguments)
    result = app.invoke(
        Command(resume=resume_payload),
        config={"configurable": {"thread_id": thread_id}},
    )
    return dict(result["outcome"])


def main() -> int:
    """Demonstrate LangGraph interrupt/resume, SHA-256 TOCTOU defense, TTL expiry, replay defense, and restart survival."""
    fake_now = [1000.0]

    def mono_clock() -> float:
        return fake_now[0]

    with tempfile.TemporaryDirectory(prefix="sdc_station09_") as tmp_dir:
        db_file = Path(tmp_dir) / "hitl_gate.sqlite3"

        with DurableHITLGate(db_path=db_file, default_ttl_seconds=120.0, clock=mono_clock) as gate:
            app = build_hitl_graph(gate)

            # 1. LOW-risk actions auto-execute immediately
            r_bal = run_hitl_workflow(
                app,
                ActionRequest(action_name="get_account_balance", arguments={"account_id": "ACC-10"}),
                thread_id="th-low-bal",
            )
            r_internal_mail = run_hitl_workflow(
                app,
                ActionRequest(
                    action_name="send_status_email",
                    arguments={"recipient": "ops-team@sdc.sa", "subject": "Daily sync"},
                ),
                thread_id="th-low-mail",
            )
            assert r_bal["status"] == "executed" and r_bal["risk_level"] == "LOW"
            assert r_internal_mail["status"] == "executed" and r_internal_mail["risk_level"] == "LOW"

            # 2. MEDIUM-risk external email pauses via LangGraph interrupt() and resumes cleanly
            p_ext = run_hitl_workflow(
                app,
                ActionRequest(
                    action_name="send_status_email",
                    arguments={"recipient": "partner@external.example", "subject": "Invoice notice"},
                ),
                thread_id="th-med-mail",
            )
            assert p_ext["status"] == "paused_for_approval" and p_ext["risk_level"] == "MEDIUM"
            r_ext = resume_hitl_workflow(
                app,
                thread_id="th-med-mail",
                decision=ApprovalDecision(approved=True, reviewer="ops-lead@sdc.sa", rationale="Verified partner address"),
            )
            assert r_ext["status"] == "executed" and r_ext["reason_code"] == "APPROVED_AND_EXECUTED"

            # 3. Single-use replay rejection on already consumed ticket
            replay_res = gate.verify_and_execute(
                p_ext["approval_id"],
                ApprovalDecision(approved=True, reviewer="ops-lead@sdc.sa", rationale="Duplicate webhook"),
            )
            assert replay_res.status == "blocked" and replay_res.reason_code == "APPROVAL_ALREADY_CONSUMED"

            # 4. TOCTOU argument tampering blocked via SHA-256 verification
            p_toctou = run_hitl_workflow(
                app,
                ActionRequest(
                    action_name="issue_refund",
                    arguments={"account_id": "ACC-10", "amount_sar": 850},
                ),
                thread_id="th-toctou",
            )
            assert p_toctou["status"] == "paused_for_approval"
            r_toctou = resume_hitl_workflow(
                app,
                thread_id="th-toctou",
                decision=ApprovalDecision(approved=True, reviewer="finance@sdc.sa", rationale="Approved 850 SAR"),
                execution_arguments={"account_id": "ACC-10", "amount_sar": 8500},
            )
            assert r_toctou["status"] == "blocked" and r_toctou["reason_code"] == "TOCTOU_ARGUMENT_MISMATCH"

            # 5. Monotonic TTL expiration check
            p_ttl = run_hitl_workflow(
                app,
                ActionRequest(action_name="delete_production_table", arguments={"table": "invoices"}),
                thread_id="th-ttl",
                ttl_seconds=60.0,
            )
            assert p_ttl["status"] == "paused_for_approval"
            fake_now[0] += 75.0
            r_ttl = resume_hitl_workflow(
                app,
                thread_id="th-ttl",
                decision=ApprovalDecision(approved=True, reviewer="sec-lead@sdc.sa", rationale="Late approval"),
            )
            assert r_ttl["status"] == "blocked" and r_ttl["reason_code"] == "APPROVAL_EXPIRED"

            saved_approval_id = p_ext["approval_id"]
            saved_sha = p_ext["args_sha256"]

        # 6. Durable SQLite restart survival across fresh DurableHITLGate instance
        with DurableHITLGate(db_path=db_file, default_ttl_seconds=120.0, clock=mono_clock) as reopened:
            persisted = reopened.get_ticket(saved_approval_id)
            assert persisted is not None
            assert persisted.status == "CONSUMED"
            assert persisted.args_sha256 == saved_sha
            post_restart_replay = reopened.verify_and_execute(
                saved_approval_id,
                ApprovalDecision(approved=True, reviewer="ops-lead@sdc.sa"),
            )
            assert post_restart_replay.reason_code == "APPROVAL_ALREADY_CONSUMED"
            audit_count = len(reopened.list_audit_events())
            assert audit_count >= 8

            print("Station 09 — Durable SQLite + LangGraph HITL Approval Gate")
            print(f"  LOW auto-exec     : balance={r_bal['reason_code']}, @sdc.sa mail={r_internal_mail['reason_code']}")
            print(f"  LangGraph resume  : external mail={r_ext['reason_code']} (ticket={saved_approval_id})")
            print(f"  TOCTOU defense    : {r_toctou['reason_code']}")
            print(f"  Monotonic TTL     : {r_ttl['reason_code']}")
            print(f"  Restart survival  : post-restart replay={post_restart_replay.reason_code}, audit_events={audit_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
