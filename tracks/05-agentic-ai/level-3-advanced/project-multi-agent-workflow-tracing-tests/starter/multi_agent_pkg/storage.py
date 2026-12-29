"""File-backed SQLite WAL durable checkpoints, injectable-clock lease/fencing, and transactional outbox."""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict


class StaleFenceError(RuntimeError):
    """Raised when a worker attempts to write state using an outdated fencing token."""


class LeaseToken(BaseModel):
    """Active run lease bound to a monotonically increasing fencing token."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    owner_id: str
    fence_token: int
    expires_at: float


class OutboxRecord(BaseModel):
    """Transactional outbox entry guaranteeing exactly-once side-effect delivery across crashes."""

    model_config = ConfigDict(extra="forbid")

    event_id: str
    run_id: str
    idempotency_key: str
    event_type: str
    payload: dict[str, Any]
    status: str
    dispatch_count: int


class DurableWorkflowStore:
    """SQLite WAL durable state store for checkpoints, fencing leases, and transactional outbox."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS run_leases (
                    run_id TEXT PRIMARY KEY,
                    owner_id TEXT NOT NULL,
                    fence_token INTEGER NOT NULL,
                    expires_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS step_checkpoints (
                    run_id TEXT NOT NULL,
                    step_key TEXT NOT NULL,
                    fence_token INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    PRIMARY KEY (run_id, step_key)
                );
                CREATE TABLE IF NOT EXISTS transactional_outbox (
                    event_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    dispatch_count INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    dispatched_at REAL
                );
                """
            )

    def journal_mode(self) -> str:
        with self._connect() as conn:
            row = conn.execute("PRAGMA journal_mode").fetchone()
            return str(row[0]).lower() if row else ""

    def acquire_lease(
        self,
        run_id: str,
        owner_id: str,
        *,
        ttl_seconds: float = 30.0,
    ) -> LeaseToken:
        """Acquire or renew an exclusive run lease, incrementing the monotonic fencing token."""
        now = self._clock()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT owner_id, fence_token, expires_at FROM run_leases WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if row is not None and float(row["expires_at"]) > now and row["owner_id"] != owner_id:
                raise StaleFenceError(
                    f"LEASE_HELD: run {run_id!r} currently leased by {row['owner_id']!r} "
                    f"until {float(row['expires_at']):.2f} (now={now:.2f})."
                )
            next_fence = 1 if row is None else int(row["fence_token"]) + 1
            expires_at = now + ttl_seconds
            conn.execute(
                """
                INSERT INTO run_leases (run_id, owner_id, fence_token, expires_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    owner_id = excluded.owner_id,
                    fence_token = excluded.fence_token,
                    expires_at = excluded.expires_at
                """,
                (run_id, owner_id, next_fence, expires_at),
            )
            conn.commit()
        return LeaseToken(
            run_id=run_id,
            owner_id=owner_id,
            fence_token=next_fence,
            expires_at=expires_at,
        )

    def _assert_fence_valid(self, conn: sqlite3.Connection, lease: LeaseToken) -> None:
        now = self._clock()
        row = conn.execute(
            "SELECT owner_id, fence_token, expires_at FROM run_leases WHERE run_id = ?",
            (lease.run_id,),
        ).fetchone()
        if row is None:
            raise StaleFenceError(f"NO_ACTIVE_LEASE for run {lease.run_id!r}")
        if int(row["fence_token"]) != lease.fence_token or row["owner_id"] != lease.owner_id:
            raise StaleFenceError(
                f"STALE_FENCE_TOKEN: worker {lease.owner_id!r} fence={lease.fence_token} "
                f"superseded by {row['owner_id']!r} fence={int(row['fence_token'])}."
            )
        if now > float(row["expires_at"]):
            raise StaleFenceError(
                f"LEASE_EXPIRED: run {lease.run_id!r} lease expired at {float(row['expires_at']):.2f} (now={now:.2f})."
            )

    def load_checkpoints(self, run_id: str) -> dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT step_key, payload_json FROM step_checkpoints WHERE run_id = ?",
                (run_id,),
            ).fetchall()
            return {str(r["step_key"]): json.loads(str(r["payload_json"])) for r in rows}

    def save_checkpoint(
        self,
        lease: LeaseToken,
        step_key: str,
        payload: dict[str, Any],
    ) -> None:
        """Atomically persist a step checkpoint guarded by fencing-token verification."""
        now = self._clock()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._assert_fence_valid(conn, lease)
            conn.execute(
                """
                INSERT INTO step_checkpoints (run_id, step_key, fence_token, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(run_id, step_key) DO UPDATE SET
                    fence_token = excluded.fence_token,
                    payload_json = excluded.payload_json,
                    created_at = excluded.created_at
                """,
                (
                    lease.run_id,
                    step_key,
                    lease.fence_token,
                    json.dumps(payload, ensure_ascii=False),
                    now,
                ),
            )
            conn.commit()

    def save_checkpoint_and_outbox(
        self,
        lease: LeaseToken,
        step_key: str,
        step_payload: dict[str, Any],
        *,
        event_id: str,
        idempotency_key: str,
        event_type: str,
        outbox_payload: dict[str, Any],
    ) -> OutboxRecord:
        """Single ACID transaction committing both final step checkpoint and outbox event."""
        now = self._clock()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._assert_fence_valid(conn, lease)
            conn.execute(
                """
                INSERT INTO step_checkpoints (run_id, step_key, fence_token, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(run_id, step_key) DO UPDATE SET
                    fence_token = excluded.fence_token,
                    payload_json = excluded.payload_json,
                    created_at = excluded.created_at
                """,
                (
                    lease.run_id,
                    step_key,
                    lease.fence_token,
                    json.dumps(step_payload, ensure_ascii=False),
                    now,
                ),
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO transactional_outbox (
                    event_id, run_id, idempotency_key, event_type, payload_json, status, dispatch_count, created_at
                ) VALUES (?, ?, ?, ?, ?, 'PENDING', 0, ?)
                """,
                (
                    event_id,
                    lease.run_id,
                    idempotency_key,
                    event_type,
                    json.dumps(outbox_payload, ensure_ascii=False),
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM transactional_outbox WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            conn.commit()
        assert row is not None
        return OutboxRecord(
            event_id=str(row["event_id"]),
            run_id=str(row["run_id"]),
            idempotency_key=str(row["idempotency_key"]),
            event_type=str(row["event_type"]),
            payload=json.loads(str(row["payload_json"])),
            status=str(row["status"]),
            dispatch_count=int(row["dispatch_count"]),
        )

    def dispatch_pending_outbox(
        self,
        run_id: str,
        sink: Callable[[OutboxRecord], None],
    ) -> list[OutboxRecord]:
        """Dispatch PENDING outbox events exactly once, guaranteeing dispatch_count == 1 across retries."""
        dispatched: list[OutboxRecord] = []
        now = self._clock()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM transactional_outbox WHERE run_id = ? AND status = 'PENDING' ORDER BY created_at",
                (run_id,),
            ).fetchall()
            for row in rows:
                rec = OutboxRecord(
                    event_id=str(row["event_id"]),
                    run_id=str(row["run_id"]),
                    idempotency_key=str(row["idempotency_key"]),
                    event_type=str(row["event_type"]),
                    payload=json.loads(str(row["payload_json"])),
                    status=str(row["status"]),
                    dispatch_count=int(row["dispatch_count"]),
                )
                sink(rec)
                conn.execute(
                    """
                    UPDATE transactional_outbox
                    SET status = 'DISPATCHED', dispatch_count = dispatch_count + 1, dispatched_at = ?
                    WHERE event_id = ? AND status = 'PENDING'
                    """,
                    (now, rec.event_id),
                )
                conn.commit()
                updated = conn.execute(
                    "SELECT * FROM transactional_outbox WHERE event_id = ?",
                    (rec.event_id,),
                ).fetchone()
                if updated is not None:
                    dispatched.append(
                        OutboxRecord(
                            event_id=str(updated["event_id"]),
                            run_id=str(updated["run_id"]),
                            idempotency_key=str(updated["idempotency_key"]),
                            event_type=str(updated["event_type"]),
                            payload=json.loads(str(updated["payload_json"])),
                            status=str(updated["status"]),
                            dispatch_count=int(updated["dispatch_count"]),
                        )
                    )
        return dispatched

    def get_outbox_records(self, run_id: str) -> list[OutboxRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM transactional_outbox WHERE run_id = ? ORDER BY created_at",
                (run_id,),
            ).fetchall()
            return [
                OutboxRecord(
                    event_id=str(r["event_id"]),
                    run_id=str(r["run_id"]),
                    idempotency_key=str(r["idempotency_key"]),
                    event_type=str(r["event_type"]),
                    payload=json.loads(str(r["payload_json"])),
                    status=str(r["status"]),
                    dispatch_count=int(r["dispatch_count"]),
                )
                for r in rows
            ]
