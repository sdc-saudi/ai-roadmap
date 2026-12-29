"""Level 4 Capstone: Durable SQLite WAL HITL Gate (TOCTOU + TTL) & Dynamic Persistent Kill-Switch."""

from __future__ import annotations

import hashlib
import hmac
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Literal
from collections.abc import Callable

from .security import redact_pdpl_pii_and_secrets

KillSwitchMode = Literal["NORMAL", "DEGRADED_READ_ONLY", "FULL_HALT"]


def canonical_tool_digest(tool_name: str, args: dict[str, Any]) -> str:
    payload = json.dumps({"tool": tool_name, "args": args}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class DurableGovernanceStore:
    """SQLite WAL backing both HITL approval tickets and the persistent Kill-Switch state."""

    def __init__(
        self,
        db_path: Path,
        *,
        clock: Callable[[], float] = time.monotonic,
        hitl_ttl_seconds: float = 300.0,
    ) -> None:
        self.db_path = db_path
        self.clock = clock
        self.hitl_ttl_seconds = hitl_ttl_seconds
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS hitl_approvals (
                    approval_id TEXT PRIMARY KEY,
                    acting_human_id TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    args_json TEXT NOT NULL,
                    args_sha256 TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    approver_id TEXT,
                    decision_note TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kill_switch_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    mode TEXT NOT NULL,
                    operator_id TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            row = conn.execute("SELECT mode FROM kill_switch_state WHERE id = 1").fetchone()
            if row is None:
                conn.execute(
                    """
                    INSERT INTO kill_switch_state (id, mode, operator_id, reason, updated_at)
                    VALUES (1, 'NORMAL', 'system-init', 'Default normal operation', ?)
                    """,
                    (self.clock(),),
                )

    # ---- Persistent Kill-Switch ----

    def get_kill_switch(self) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM kill_switch_state WHERE id = 1").fetchone()
        assert row is not None
        return dict(row)

    def set_kill_switch(
        self,
        mode: KillSwitchMode,
        *,
        operator_id: str,
        reason: str,
    ) -> dict[str, Any]:
        if mode not in {"NORMAL", "DEGRADED_READ_ONLY", "FULL_HALT"}:
            raise ValueError(f"Unsupported kill-switch mode: {mode!r}")
        now = self.clock()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE kill_switch_state
                SET mode = ?, operator_id = ?, reason = ?, updated_at = ?
                WHERE id = 1
                """,
                (mode, operator_id, redact_pdpl_pii_and_secrets(reason), now),
            )
        return self.get_kill_switch()

    def check_kill_switch_allows(self, *, is_destructive: bool) -> tuple[bool, str]:
        state = self.get_kill_switch()
        mode = state["mode"]
        if mode == "FULL_HALT":
            return False, "KILL_SWITCH_FULL_HALT"
        if mode == "DEGRADED_READ_ONLY" and is_destructive:
            return False, "KILL_SWITCH_DEGRADED_READ_ONLY"
        return True, mode

    # ---- Durable SQLite WAL HITL Gate ----

    def create_approval(
        self,
        *,
        acting_human_id: str,
        tool_name: str,
        args: dict[str, Any],
    ) -> dict[str, Any]:
        now = self.clock()
        digest = canonical_tool_digest(tool_name, args)
        with self._connect() as conn:
            seq = int(conn.execute("SELECT COUNT(*) FROM hitl_approvals").fetchone()[0]) + 1
            approval_id = f"APR-{seq:04d}-{digest[:6].upper()}"
            conn.execute(
                """
                INSERT INTO hitl_approvals (
                    approval_id, acting_human_id, tool_name, args_json, args_sha256,
                    status, created_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, 'PENDING', ?, ?)
                """,
                (
                    approval_id,
                    acting_human_id,
                    tool_name,
                    json.dumps(args, sort_keys=True),
                    digest,
                    now,
                    now + self.hitl_ttl_seconds,
                ),
            )
        return {
            "approval_id": approval_id,
            "tool_name": tool_name,
            "args_sha256": digest,
            "status": "PENDING",
            "expires_at": now + self.hitl_ttl_seconds,
        }

    def get_approval(self, approval_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM hitl_approvals WHERE approval_id = ?", (approval_id,)
            ).fetchone()
        return dict(row) if row is not None else None

    def resolve_approval(
        self,
        approval_id: str,
        *,
        approver_id: str,
        decision: Literal["APPROVE", "REJECT"],
        note: str = "",
        expected_args: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        rec = self.get_approval(approval_id)
        if rec is None:
            raise KeyError(f"Unknown approval_id: {approval_id}")
        if rec["status"] != "PENDING":
            raise ValueError(f"Approval {approval_id} already resolved as {rec['status']}")
        if self.clock() > float(rec["expires_at"]):
            with self._connect() as conn:
                conn.execute(
                    "UPDATE hitl_approvals SET status = 'EXPIRED' WHERE approval_id = ?",
                    (approval_id,),
                )
            raise TimeoutError(f"Approval {approval_id} expired")

        stored_args = json.loads(rec["args_json"])
        verify_args = expected_args if expected_args is not None else stored_args
        actual_digest = canonical_tool_digest(rec["tool_name"], verify_args)
        if not hmac.compare_digest(actual_digest, rec["args_sha256"]):
            raise PermissionError("HITL_TOCTOU_MISMATCH: tool arguments altered after approval request")

        final_status = "APPROVED" if decision == "APPROVE" else "REJECTED"
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE hitl_approvals
                SET status = ?, approver_id = ?, decision_note = ?
                WHERE approval_id = ?
                """,
                (final_status, approver_id, redact_pdpl_pii_and_secrets(note), approval_id),
            )
        updated = self.get_approval(approval_id)
        assert updated is not None
        return updated
