"""Durable SQLite HITL approval gate for destructive MCP tools with SHA-256 argument binding, monotonic TTL, and single-use replay defense."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import uuid
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .security import is_tool_destructive

TicketStatus = Literal["PENDING", "APPROVED", "REJECTED", "EXPIRED", "CONSUMED", "TOCTOU_BLOCKED"]


def canonical_tool_action_hash(tool_name: str, arguments: Mapping[str, Any]) -> str:
    """Compute a key-order-invariant canonical SHA-256 digest binding tool_name and exact arguments."""
    payload = {"tool_name": tool_name, "arguments": dict(arguments)}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ApprovalTicket(BaseModel):
    """Durable SQLite HITL ticket persisted across agent and process restarts."""

    model_config = ConfigDict(extra="forbid")

    approval_id: str
    tool_name: str
    arguments: dict[str, Any]
    args_sha256: str = Field(min_length=64, max_length=64)
    policy_excerpt: str
    requester_id: str
    status: TicketStatus
    reviewer: str | None = None
    rationale: str = ""
    created_at_utc: str
    created_mono: float
    ttl_seconds: float
    resolved_at_utc: str | None = None
    execution_result: str | None = None


class ApprovalDecision(BaseModel):
    """Human reviewer decision supplied to approve or reject a paused MCP destructive call."""

    model_config = ConfigDict(extra="forbid")

    approved: bool
    reviewer: str = Field(min_length=2, max_length=128)
    rationale: str = ""


class GateVerificationResult(BaseModel):
    """Structured result of verifying a ticket before executing an MCP tool call."""

    model_config = ConfigDict(extra="forbid")

    can_execute: bool
    status: Literal["approved_ready", "rejected", "blocked"]
    reason_code: str
    approval_id: str
    tool_name: str
    args_sha256: str
    reviewer: str | None = None
    detail: str = ""


class DurableMCPApprovalGate:
    """SQLite-backed HITL gate enforcing SHA-256 argument binding, monotonic TTL, and single-use consumption."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        default_ttl_seconds: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if default_ttl_seconds <= 0.0:
            raise ValueError("default_ttl_seconds must be positive")
        self.db_path = str(db_path)
        self.default_ttl_seconds = float(default_ttl_seconds)
        self._clock = clock
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    def __enter__(self) -> DurableMCPApprovalGate:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def close(self) -> None:
        self._conn.close()

    def _init_db(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS mcp_approval_tickets (
                    approval_id TEXT PRIMARY KEY,
                    tool_name TEXT NOT NULL,
                    arguments_json TEXT NOT NULL,
                    args_sha256 TEXT NOT NULL,
                    policy_excerpt TEXT NOT NULL,
                    requester_id TEXT NOT NULL,
                    status TEXT NOT NULL,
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
                CREATE TABLE IF NOT EXISTS mcp_audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_time_utc TEXT NOT NULL,
                    approval_id TEXT,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    detail TEXT NOT NULL
                )
                """
            )

    def append_audit(self, approval_id: str | None, event_type: str, actor: str, detail: str) -> None:
        now_iso = datetime.now(UTC).isoformat()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO mcp_audit_log (event_time_utc, approval_id, event_type, actor, detail)
                VALUES (?, ?, ?, ?, ?)
                """,
                (now_iso, approval_id, event_type, actor, detail),
            )

    def _row_to_ticket(self, row: sqlite3.Row) -> ApprovalTicket:
        return ApprovalTicket(
            approval_id=row["approval_id"],
            tool_name=row["tool_name"],
            arguments=json.loads(row["arguments_json"]),
            args_sha256=row["args_sha256"],
            policy_excerpt=row["policy_excerpt"],
            requester_id=row["requester_id"],
            status=row["status"],
            reviewer=row["reviewer"],
            rationale=row["rationale"],
            created_at_utc=row["created_at_utc"],
            created_mono=float(row["created_mono"]),
            ttl_seconds=float(row["ttl_seconds"]),
            resolved_at_utc=row["resolved_at_utc"],
            execution_result=row["execution_result"],
        )

    def get_ticket(self, approval_id: str) -> ApprovalTicket | None:
        row = self._conn.execute(
            "SELECT * FROM mcp_approval_tickets WHERE approval_id = ?",
            (approval_id,),
        ).fetchone()
        return self._row_to_ticket(row) if row is not None else None

    def list_audit_events(self, approval_id: str | None = None) -> list[dict[str, Any]]:
        if approval_id is None:
            rows = self._conn.execute("SELECT * FROM mcp_audit_log ORDER BY id ASC").fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM mcp_audit_log WHERE approval_id = ? ORDER BY id ASC",
                (approval_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def requires_approval(self, tool_spec: Mapping[str, Any]) -> bool:
        """Delegate gating strictly to standard MCP ToolAnnotations (`destructiveHint`)."""
        return is_tool_destructive(tool_spec)

    def create_ticket(
        self,
        *,
        tool_name: str,
        arguments: Mapping[str, Any],
        policy_excerpt: str,
        requester_id: str = "mcp-ops-agent",
        ttl_seconds: float | None = None,
    ) -> ApprovalTicket:
        effective_ttl = self.default_ttl_seconds if ttl_seconds is None else float(ttl_seconds)
        if effective_ttl <= 0.0:
            raise ValueError("ttl_seconds must be positive")

        approval_id = f"MCP-HITL-{uuid.uuid4().hex[:10].upper()}"
        args_dict = dict(arguments)
        args_hash = canonical_tool_action_hash(tool_name, args_dict)
        now_iso = datetime.now(UTC).isoformat()
        now_mono = float(self._clock())

        ticket = ApprovalTicket(
            approval_id=approval_id,
            tool_name=tool_name,
            arguments=args_dict,
            args_sha256=args_hash,
            policy_excerpt=policy_excerpt,
            requester_id=requester_id,
            status="PENDING",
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
                INSERT INTO mcp_approval_tickets (
                    approval_id, tool_name, arguments_json, args_sha256, policy_excerpt,
                    requester_id, status, reviewer, rationale, created_at_utc,
                    created_mono, ttl_seconds, resolved_at_utc, execution_result
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ticket.approval_id,
                    ticket.tool_name,
                    json.dumps(ticket.arguments, ensure_ascii=False),
                    ticket.args_sha256,
                    ticket.policy_excerpt,
                    ticket.requester_id,
                    ticket.status,
                    ticket.reviewer,
                    ticket.rationale,
                    ticket.created_at_utc,
                    ticket.created_mono,
                    ticket.ttl_seconds,
                    ticket.resolved_at_utc,
                    ticket.execution_result,
                ),
            )
        self.append_audit(
            ticket.approval_id,
            "PAUSED_FOR_APPROVAL",
            requester_id,
            f"Paused destructive MCP tool '{tool_name}' (sha256={args_hash[:12]}, ttl={effective_ttl}s).",
        )
        return ticket

    def verify_before_execution(
        self,
        approval_id: str,
        decision: ApprovalDecision,
        *,
        execution_arguments: Mapping[str, Any] | None = None,
    ) -> GateVerificationResult:
        """Verify replay state, monotonic TTL, rationale, and SHA-256 argument binding prior to MCP call_tool."""
        ticket = self.get_ticket(approval_id)
        if ticket is None:
            raise KeyError(f"Unknown approval_id: {approval_id}")

        # 1. Single-use replay rejection
        if ticket.status == "CONSUMED":
            self.append_audit(
                approval_id,
                "REPLAY_REJECTED",
                decision.reviewer,
                "Attempted to replay an already consumed MCP approval ticket.",
            )
            return GateVerificationResult(
                can_execute=False,
                status="blocked",
                reason_code="APPROVAL_ALREADY_CONSUMED",
                approval_id=approval_id,
                tool_name=ticket.tool_name,
                args_sha256=ticket.args_sha256,
                reviewer=ticket.reviewer,
                detail="Approval ticket was already executed and consumed; replay blocked.",
            )

        if ticket.status != "PENDING":
            self.append_audit(
                approval_id,
                "REPLAY_REJECTED",
                decision.reviewer,
                f"Attempted to re-resolve terminal ticket in state={ticket.status}.",
            )
            return GateVerificationResult(
                can_execute=False,
                status="blocked",
                reason_code="APPROVAL_ALREADY_RESOLVED",
                approval_id=approval_id,
                tool_name=ticket.tool_name,
                args_sha256=ticket.args_sha256,
                reviewer=ticket.reviewer,
                detail=f"Ticket is already in terminal state '{ticket.status}'.",
            )

        now_iso = datetime.now(UTC).isoformat()

        # 2. Monotonic TTL expiration check
        elapsed = float(self._clock()) - ticket.created_mono
        if elapsed > ticket.ttl_seconds:
            with self._conn:
                self._conn.execute(
                    """
                    UPDATE mcp_approval_tickets
                    SET status = 'EXPIRED', reviewer = ?, rationale = ?, resolved_at_utc = ?
                    WHERE approval_id = ?
                    """,
                    (decision.reviewer, "Expired prior to resolution", now_iso, approval_id),
                )
            self.append_audit(
                approval_id,
                "APPROVAL_EXPIRED",
                decision.reviewer,
                f"Ticket expired after {elapsed:.2f}s (ttl={ticket.ttl_seconds:.2f}s).",
            )
            return GateVerificationResult(
                can_execute=False,
                status="blocked",
                reason_code="APPROVAL_EXPIRED",
                approval_id=approval_id,
                tool_name=ticket.tool_name,
                args_sha256=ticket.args_sha256,
                reviewer=decision.reviewer,
                detail=f"Approval ticket expired ({elapsed:.2f}s > {ticket.ttl_seconds:.2f}s).",
            )

        # 3. Human rejection
        if not decision.approved:
            with self._conn:
                self._conn.execute(
                    """
                    UPDATE mcp_approval_tickets
                    SET status = 'REJECTED', reviewer = ?, rationale = ?, resolved_at_utc = ?
                    WHERE approval_id = ?
                    """,
                    (decision.reviewer, decision.rationale, now_iso, approval_id),
                )
            self.append_audit(
                approval_id,
                "HUMAN_REJECTED",
                decision.reviewer,
                f"Rejected '{ticket.tool_name}': {decision.rationale or 'No rationale'}.",
            )
            return GateVerificationResult(
                can_execute=False,
                status="rejected",
                reason_code="HUMAN_REJECTED",
                approval_id=approval_id,
                tool_name=ticket.tool_name,
                args_sha256=ticket.args_sha256,
                reviewer=decision.reviewer,
                detail=decision.rationale or "Destructive MCP action rejected by reviewer.",
            )

        # 4. Require non-empty rationale on destructive approvals
        if not decision.rationale.strip():
            self.append_audit(
                approval_id,
                "RATIONALE_MISSING",
                decision.reviewer,
                "Destructive MCP approval blocked due to empty rationale.",
            )
            return GateVerificationResult(
                can_execute=False,
                status="blocked",
                reason_code="RATIONALE_REQUIRED",
                approval_id=approval_id,
                tool_name=ticket.tool_name,
                args_sha256=ticket.args_sha256,
                reviewer=decision.reviewer,
                detail="Destructive MCP tools require a non-empty reviewer rationale.",
            )

        # 5. Canonical SHA-256 argument binding (TOCTOU defense)
        effective_args = dict(ticket.arguments) if execution_arguments is None else dict(execution_arguments)
        actual_hash = canonical_tool_action_hash(ticket.tool_name, effective_args)
        if actual_hash != ticket.args_sha256:
            with self._conn:
                self._conn.execute(
                    """
                    UPDATE mcp_approval_tickets
                    SET status = 'TOCTOU_BLOCKED', reviewer = ?, rationale = ?, resolved_at_utc = ?
                    WHERE approval_id = ?
                    """,
                    (
                        decision.reviewer,
                        f"TOCTOU mismatch expected={ticket.args_sha256[:12]} got={actual_hash[:12]}",
                        now_iso,
                        approval_id,
                    ),
                )
            self.append_audit(
                approval_id,
                "TOCTOU_ARGUMENT_MISMATCH",
                decision.reviewer,
                f"Blocked tampered arguments (expected={ticket.args_sha256[:12]}, got={actual_hash[:12]}).",
            )
            return GateVerificationResult(
                can_execute=False,
                status="blocked",
                reason_code="TOCTOU_ARGUMENT_MISMATCH",
                approval_id=approval_id,
                tool_name=ticket.tool_name,
                args_sha256=actual_hash,
                reviewer=decision.reviewer,
                detail="Execution arguments do not match the canonical SHA-256 hash approved by the human reviewer.",
            )

        return GateVerificationResult(
            can_execute=True,
            status="approved_ready",
            reason_code="VERIFIED_FOR_EXECUTION",
            approval_id=approval_id,
            tool_name=ticket.tool_name,
            args_sha256=ticket.args_sha256,
            reviewer=decision.reviewer,
            detail="Approved and verified via SHA-256 argument binding and monotonic TTL.",
        )

    def mark_consumed(
        self,
        approval_id: str,
        *,
        reviewer: str,
        rationale: str,
        execution_result: str,
    ) -> None:
        """Atomically mark a verified approval ticket as single-use CONSUMED after MCP tool execution."""
        now_iso = datetime.now(UTC).isoformat()
        with self._conn:
            self._conn.execute(
                """
                UPDATE mcp_approval_tickets
                SET status = 'CONSUMED', reviewer = ?, rationale = ?,
                    resolved_at_utc = ?, execution_result = ?
                WHERE approval_id = ?
                """,
                (reviewer, rationale, now_iso, execution_result, approval_id),
            )
        self.append_audit(
            approval_id,
            "APPROVED_AND_CONSUMED",
            reviewer,
            f"Executed destructive MCP tool and marked single-use CONSUMED ({len(execution_result)} chars).",
        )
