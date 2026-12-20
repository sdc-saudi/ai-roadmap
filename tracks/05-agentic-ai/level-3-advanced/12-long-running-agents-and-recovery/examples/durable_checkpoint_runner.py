#!/usr/bin/env python3
"""Station 12: File-Backed SQLite WAL Durable Execution, Lease Fencing & Transactional Outbox Engine.

Production-grade durable workflow engine implementing:
1. File-backed SQLite WAL persistence (`PRAGMA journal_mode=WAL`, `synchronous=NORMAL`,
   `foreign_keys=ON`, `busy_timeout=5000`) with `BEGIN IMMEDIATE` write transactions.
2. Atomic step-level checkpoints (`runs` + `step_checkpoints`) with deterministic `run_id`,
   `step_index`, `step_key`, and canonical SHA-256 payload integrity verification.
3. Lease & heartbeat expiration recovery with monotonic `fencing_token` and injectable
   deterministic `clock: Callable[[], float] = time.monotonic` (zero `time.sleep`):
   - Active lease blocks duplicate workers (`LeaseHeldByAnotherWorkerError`).
   - Advancing clock past `lease_expires_at` allows Worker B takeover (`fencing_token + 1`).
   - Zombie Worker A writes with stale `fencing_token` are strictly rejected (`StaleFencingTokenError`).
4. Transactional Outbox / Idempotency-Key table (`outbox_effects`) proving `external_dispatch_count == 1`
   even across mid-step crash-recovery replay from a brand-new engine instance opening the same DB file.
5. Selective replay (`replay_from_step`) clearing downstream checkpoints while preserving already-dispatched
   outbox idempotency keys.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

# Hex-safe boundaries prevent false positives inside SHA-256 payload digests.
_SAUDI_ID_RE = re.compile(r"(?<![A-Za-z0-9_])[12]\d{9}(?![A-Za-z0-9_])")
_SAUDI_MOBILE_RE = re.compile(r"(?<![A-Za-z0-9_])(?:\+966|0)5\d{8}(?![A-Za-z0-9_])")
_SECRET_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:sk-proj-|sk-ant-|sk-|ghp_|hf_)[A-Za-z0-9_-]{12,}(?![A-Za-z0-9_])"
)


class DurableRecoveryError(RuntimeError):
    """Base error for durable execution and recovery failures."""


class LeaseHeldByAnotherWorkerError(DurableRecoveryError):
    """Raised when a worker attempts to claim a run whose lease is still active."""


class StaleFencingTokenError(DurableRecoveryError):
    """Raised when a zombie worker attempts a heartbeat, outbox, or checkpoint write with an old token."""


class CheckpointIntegrityError(DurableRecoveryError):
    """Raised when a persisted step checkpoint fails SHA-256 integrity verification."""


class SimulatedCrashError(DurableRecoveryError):
    """Deterministic worker crash injected for recovery verification."""


def redact_sensitive_pii(text: str) -> tuple[str, int]:
    """Redact Saudi IDs, Saudi mobiles, and secret tokens hex-safely without corrupting SHA-256 hashes."""
    count = 0

    def _sub(pat: re.Pattern[str], label: str, src: str) -> str:
        nonlocal count
        updated, hits = pat.subn(label, src)
        count += hits
        return updated

    cleaned = _sub(_SECRET_TOKEN_RE, "[REDACTED_SECRET]", text)
    cleaned = _sub(_SAUDI_MOBILE_RE, "[REDACTED_SA_MOBILE]", cleaned)
    cleaned = _sub(_SAUDI_ID_RE, "[REDACTED_SA_ID]", cleaned)
    return cleaned, count


def canonical_json(data: Any) -> str:
    """Serialize any JSON-compatible object deterministically for hashing and storage."""
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def compute_payload_sha256(data: Any) -> str:
    """Compute SHA-256 hex digest of a canonical JSON payload."""
    return hashlib.sha256(canonical_json(data).encode("utf-8")).hexdigest()


def build_idempotency_key(run_id: str, step_key: str, effect_name: str) -> str:
    """Build a deterministic, collision-resistant idempotency key for an external side effect."""
    raw = f"{run_id}::{step_key}::{effect_name}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"idem:{run_id}:{step_key}:{effect_name}:{digest}"


def compute_checkpoint_savings_ratio(total_steps: int, failed_at_step_index: int) -> float:
    """Fraction of prior work saved by step-level checkpointing: S = k / N for crash at step k+1."""
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if not (0 <= failed_at_step_index < total_steps):
        raise ValueError("failed_at_step_index must be in [0, total_steps)")
    return round(failed_at_step_index / total_steps, 4)


def compute_worst_case_takeover_latency(lease_ttl_seconds: float, poll_interval_seconds: float) -> float:
    """Upper-bound failover latency T_takeover_max = TTL_lease + Delta_poll."""
    if lease_ttl_seconds <= 0 or poll_interval_seconds < 0:
        raise ValueError("lease_ttl_seconds must be > 0 and poll_interval_seconds >= 0")
    return round(lease_ttl_seconds + poll_interval_seconds, 4)


# ---------------------------------------------------------------------------
# Pydantic v2 Durable State Models
# ---------------------------------------------------------------------------


class LeaseRecord(BaseModel):
    """Active worker lease with monotonic fencing token."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    owner_worker_id: str
    fencing_token: int = Field(ge=1)
    acquired_at: float
    heartbeat_at: float
    lease_expires_at: float


class StepCheckpointRecord(BaseModel):
    """Immutable record of one atomically committed step checkpoint."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    step_index: int = Field(ge=0)
    step_key: str
    fencing_token: int = Field(ge=1)
    payload_sha256: str
    output: dict[str, Any]
    committed_at: float


class OutboxEffectRecord(BaseModel):
    """Transactional outbox record guaranteeing at-most-once external dispatch per idempotency_key."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    effect_id: str
    run_id: str
    step_key: str
    idempotency_key: str
    target_service: str
    payload_sha256: str
    status: Literal["PENDING", "DISPATCHED"]
    dispatch_attempts: int = Field(ge=0)
    response: dict[str, Any] | None = None
    created_at: float
    dispatched_at: float | None = None


class RunSnapshot(BaseModel):
    """Complete inspectable SQLite snapshot of a durable workflow run."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    status: Literal["PENDING", "RUNNING", "CRASHED", "COMPLETED", "FAILED"]
    lease_owner: str | None
    fencing_token: int = Field(ge=0)
    heartbeat_at: float | None
    lease_expires_at: float | None
    completed_steps: list[StepCheckpointRecord] = Field(default_factory=list)
    outbox_effects: list[OutboxEffectRecord] = Field(default_factory=list)


class WorkflowRunReport(BaseModel):
    """Execution summary returned by DurableExecutionEngine.execute_run()."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    status: Literal["COMPLETED", "CRASHED"]
    worker_id: str
    fencing_token: int = Field(ge=1)
    executed_now: list[str] = Field(default_factory=list)
    skipped_from_checkpoint: list[str] = Field(default_factory=list)
    outbox_dispatched_now: list[str] = Field(default_factory=list)
    outbox_reused_from_store: list[str] = Field(default_factory=list)
    elapsed_seconds: float = Field(ge=0.0)
    outputs: dict[str, dict[str, Any]] = Field(default_factory=dict)


class ReplayResetReport(BaseModel):
    """Result of selectively clearing downstream checkpoints while retaining outbox idempotency."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    from_step_key: str
    from_step_index: int = Field(ge=0)
    cleared_step_keys: list[str] = Field(default_factory=list)
    preserved_step_keys: list[str] = Field(default_factory=list)
    preserved_outbox_keys: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Step Definition & Execution Context
# ---------------------------------------------------------------------------


class StepContext:
    """Execution context handed to each durable step with fenced heartbeat & idempotent outbox helpers."""

    def __init__(
        self,
        *,
        engine: DurableExecutionEngine,
        run_id: str,
        step_index: int,
        step_key: str,
        worker_id: str,
        fencing_token: int,
        lease_ttl_seconds: float,
        outputs: dict[str, dict[str, Any]],
        dispatched_now: list[str],
        reused_from_store: list[str],
    ) -> None:
        self._engine = engine
        self.run_id = run_id
        self.step_index = step_index
        self.step_key = step_key
        self.worker_id = worker_id
        self.fencing_token = fencing_token
        self._lease_ttl_seconds = lease_ttl_seconds
        self.outputs = outputs
        self._dispatched_now = dispatched_now
        self._reused_from_store = reused_from_store

    def renew_heartbeat(self) -> LeaseRecord:
        """Renew the active worker lease using the current fencing token."""
        return self._engine.renew_heartbeat(
            self.run_id,
            self.worker_id,
            self.fencing_token,
            lease_ttl_seconds=self._lease_ttl_seconds,
        )

    def dispatch_idempotent_effect(
        self,
        *,
        effect_name: str,
        target_service: str,
        payload: dict[str, Any],
        dispatcher: Callable[[str, dict[str, Any]], dict[str, Any]],
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Execute an external side effect at most once via SQLite transactional outbox."""
        key = idempotency_key or build_idempotency_key(self.run_id, self.step_key, effect_name)
        record, reused = self._engine.execute_outbox_effect(
            run_id=self.run_id,
            step_key=self.step_key,
            worker_id=self.worker_id,
            fencing_token=self.fencing_token,
            idempotency_key=key,
            target_service=target_service,
            payload=payload,
            dispatcher=dispatcher,
        )
        if reused:
            self._reused_from_store.append(key)
        else:
            self._dispatched_now.append(key)
        assert record.response is not None
        return dict(record.response)


@dataclass(frozen=True)
class DurableStep:
    """Named workflow step whose JSON-serializable dict output is checkpointed atomically."""

    step_key: str
    fn: Callable[[StepContext], dict[str, Any]]


# ---------------------------------------------------------------------------
# File-Backed SQLite WAL Durable Execution Engine
# ---------------------------------------------------------------------------


class DurableExecutionEngine:
    """File-backed SQLite WAL durable workflow engine with lease fencing and transactional outbox."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.db_path = Path(db_path)
        if str(db_path) == ":memory:":
            raise ValueError("DurableExecutionEngine requires a file-backed SQLite path, not ':memory:'.")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.clock = clock
        self._conn = sqlite3.connect(
            str(self.db_path),
            timeout=5.0,
            isolation_level=None,  # Explicit BEGIN IMMEDIATE transactions
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._configure_pragmas()
        self._init_schema()

    def _configure_pragmas(self) -> None:
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.execute("PRAGMA busy_timeout=5000;")

    def verify_wal_pragmas(self) -> dict[str, Any]:
        """Inspect live SQLite durability PRAGMAs on the open connection."""
        return {
            "journal_mode": str(self._conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower(),
            "synchronous": int(self._conn.execute("PRAGMA synchronous;").fetchone()[0]),
            "foreign_keys": int(self._conn.execute("PRAGMA foreign_keys;").fetchone()[0]),
            "busy_timeout": int(self._conn.execute("PRAGMA busy_timeout;").fetchone()[0]),
            "db_file_exists": self.db_path.is_file(),
        }

    def _init_schema(self) -> None:
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    lease_owner TEXT,
                    fencing_token INTEGER NOT NULL DEFAULT 0,
                    heartbeat_at REAL,
                    lease_expires_at REAL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS step_checkpoints (
                    run_id TEXT NOT NULL,
                    step_index INTEGER NOT NULL,
                    step_key TEXT NOT NULL,
                    fencing_token INTEGER NOT NULL,
                    payload_sha256 TEXT NOT NULL,
                    output_json TEXT NOT NULL,
                    committed_at REAL NOT NULL,
                    PRIMARY KEY (run_id, step_key),
                    UNIQUE (run_id, step_index),
                    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS outbox_effects (
                    idempotency_key TEXT PRIMARY KEY,
                    effect_id TEXT NOT NULL UNIQUE,
                    run_id TEXT NOT NULL,
                    step_key TEXT NOT NULL,
                    target_service TEXT NOT NULL,
                    payload_sha256 TEXT NOT NULL,
                    status TEXT NOT NULL,
                    dispatch_attempts INTEGER NOT NULL DEFAULT 0,
                    response_json TEXT,
                    created_at REAL NOT NULL,
                    dispatched_at REAL,
                    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
                )
                """
            )
            self._conn.execute("COMMIT;")
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> DurableExecutionEngine:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Lease & Monotonic Fencing Token Control
    # ------------------------------------------------------------------

    def acquire_lease(
        self,
        run_id: str,
        worker_id: str,
        *,
        lease_ttl_seconds: float = 30.0,
    ) -> LeaseRecord:
        """Atomically acquire or reclaim a run lease, incrementing monotonic fencing_token."""
        if lease_ttl_seconds <= 0:
            raise ValueError("lease_ttl_seconds must be positive")
        now = self.clock()
        expires_at = now + lease_ttl_seconds

        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            row = self._conn.execute(
                "SELECT status, lease_owner, fencing_token, lease_expires_at FROM runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()

            if row is None:
                token = 1
                self._conn.execute(
                    """
                    INSERT INTO runs(
                        run_id, status, lease_owner, fencing_token,
                        heartbeat_at, lease_expires_at, created_at, updated_at
                    ) VALUES (?, 'RUNNING', ?, ?, ?, ?, ?, ?)
                    """,
                    (run_id, worker_id, token, now, expires_at, now, now),
                )
            else:
                cur_owner = row["lease_owner"]
                cur_exp = row["lease_expires_at"]
                cur_token = int(row["fencing_token"])
                lease_active = (
                    cur_owner is not None
                    and cur_exp is not None
                    and now < float(cur_exp)
                    and cur_owner != worker_id
                )
                if lease_active:
                    raise LeaseHeldByAnotherWorkerError(
                        f"Run '{run_id}' is actively leased by '{cur_owner}' until {float(cur_exp):.3f} (now={now:.3f})"
                    )
                token = cur_token + 1
                self._conn.execute(
                    """
                    UPDATE runs
                    SET status = 'RUNNING',
                        lease_owner = ?,
                        fencing_token = ?,
                        heartbeat_at = ?,
                        lease_expires_at = ?,
                        updated_at = ?
                    WHERE run_id = ?
                    """,
                    (worker_id, token, now, expires_at, now, run_id),
                )
            self._conn.execute("COMMIT;")
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

        return LeaseRecord(
            run_id=run_id,
            owner_worker_id=worker_id,
            fencing_token=token,
            acquired_at=now,
            heartbeat_at=now,
            lease_expires_at=expires_at,
        )

    def _assert_active_fencing_in_tx(
        self,
        run_id: str,
        worker_id: str,
        fencing_token: int,
    ) -> None:
        row = self._conn.execute(
            "SELECT lease_owner, fencing_token FROM runs WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        if row is None:
            raise StaleFencingTokenError(f"Run '{run_id}' does not exist.")
        if row["lease_owner"] != worker_id or int(row["fencing_token"]) != fencing_token:
            raise StaleFencingTokenError(
                f"Stale fencing token for run '{run_id}': worker '{worker_id}' sent token={fencing_token}, "
                f"but active owner is '{row['lease_owner']}' with token={row['fencing_token']}"
            )

    def renew_heartbeat(
        self,
        run_id: str,
        worker_id: str,
        fencing_token: int,
        *,
        lease_ttl_seconds: float = 30.0,
    ) -> LeaseRecord:
        """Extend lease_expires_at only if (worker_id, fencing_token) still matches the active lease."""
        now = self.clock()
        expires_at = now + lease_ttl_seconds

        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            self._assert_active_fencing_in_tx(run_id, worker_id, fencing_token)
            self._conn.execute(
                """
                UPDATE runs
                SET heartbeat_at = ?, lease_expires_at = ?, updated_at = ?
                WHERE run_id = ? AND lease_owner = ? AND fencing_token = ?
                """,
                (now, expires_at, now, run_id, worker_id, fencing_token),
            )
            self._conn.execute("COMMIT;")
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

        return LeaseRecord(
            run_id=run_id,
            owner_worker_id=worker_id,
            fencing_token=fencing_token,
            acquired_at=now,
            heartbeat_at=now,
            lease_expires_at=expires_at,
        )

    # ------------------------------------------------------------------
    # Atomic Checkpoints & Transactional Outbox
    # ------------------------------------------------------------------

    def commit_step_checkpoint(
        self,
        *,
        run_id: str,
        step_index: int,
        step_key: str,
        worker_id: str,
        fencing_token: int,
        output: dict[str, Any],
    ) -> StepCheckpointRecord:
        """Persist one step checkpoint guarded by the active fencing_token and SHA-256 digest."""
        now = self.clock()
        encoded = canonical_json(output)
        digest = compute_payload_sha256(output)

        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            self._assert_active_fencing_in_tx(run_id, worker_id, fencing_token)
            self._conn.execute(
                """
                INSERT INTO step_checkpoints(
                    run_id, step_index, step_key, fencing_token,
                    payload_sha256, output_json, committed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (run_id, step_index, step_key, fencing_token, digest, encoded, now),
            )
            self._conn.execute(
                "UPDATE runs SET updated_at = ? WHERE run_id = ?",
                (now, run_id),
            )
            self._conn.execute("COMMIT;")
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

        return StepCheckpointRecord(
            run_id=run_id,
            step_index=step_index,
            step_key=step_key,
            fencing_token=fencing_token,
            payload_sha256=digest,
            output=dict(output),
            committed_at=now,
        )

    def execute_outbox_effect(
        self,
        *,
        run_id: str,
        step_key: str,
        worker_id: str,
        fencing_token: int,
        idempotency_key: str,
        target_service: str,
        payload: dict[str, Any],
        dispatcher: Callable[[str, dict[str, Any]], dict[str, Any]],
    ) -> tuple[OutboxEffectRecord, bool]:
        """Dispatch external side effect at most once via transactional outbox; returns (record, reused)."""
        now = self.clock()
        payload_digest = compute_payload_sha256(payload)
        effect_id = f"eff_{hashlib.sha256(idempotency_key.encode('utf-8')).hexdigest()[:12]}"

        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            self._assert_active_fencing_in_tx(run_id, worker_id, fencing_token)
            existing = self._conn.execute(
                "SELECT * FROM outbox_effects WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if existing is not None and existing["status"] == "DISPATCHED":
                rec = self._row_to_outbox_record(existing)
                self._conn.execute("COMMIT;")
                return rec, True

            if existing is None:
                self._conn.execute(
                    """
                    INSERT INTO outbox_effects(
                        idempotency_key, effect_id, run_id, step_key, target_service,
                        payload_sha256, status, dispatch_attempts, response_json, created_at, dispatched_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 'PENDING', 1, NULL, ?, NULL)
                    """,
                    (idempotency_key, effect_id, run_id, step_key, target_service, payload_digest, now),
                )
            else:
                self._conn.execute(
                    """
                    UPDATE outbox_effects
                    SET dispatch_attempts = dispatch_attempts + 1
                    WHERE idempotency_key = ?
                    """,
                    (idempotency_key,),
                )
            self._conn.execute("COMMIT;")
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

        # Perform the external side effect outside the SQLite write lock.
        external_response = dispatcher(idempotency_key, dict(payload))
        dispatched_at = self.clock()

        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            self._assert_active_fencing_in_tx(run_id, worker_id, fencing_token)
            self._conn.execute(
                """
                UPDATE outbox_effects
                SET status = 'DISPATCHED',
                    response_json = ?,
                    dispatched_at = ?
                WHERE idempotency_key = ?
                """,
                (canonical_json(external_response), dispatched_at, idempotency_key),
            )
            row = self._conn.execute(
                "SELECT * FROM outbox_effects WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            self._conn.execute("COMMIT;")
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

        assert row is not None
        return self._row_to_outbox_record(row), False

    def _row_to_outbox_record(self, row: sqlite3.Row) -> OutboxEffectRecord:
        return OutboxEffectRecord(
            effect_id=str(row["effect_id"]),
            run_id=str(row["run_id"]),
            step_key=str(row["step_key"]),
            idempotency_key=str(row["idempotency_key"]),
            target_service=str(row["target_service"]),
            payload_sha256=str(row["payload_sha256"]),
            status=row["status"],
            dispatch_attempts=int(row["dispatch_attempts"]),
            response=json.loads(row["response_json"]) if row["response_json"] is not None else None,
            created_at=float(row["created_at"]),
            dispatched_at=float(row["dispatched_at"]) if row["dispatched_at"] is not None else None,
        )

    def _load_verified_checkpoints(self, run_id: str) -> list[StepCheckpointRecord]:
        rows = self._conn.execute(
            """
            SELECT run_id, step_index, step_key, fencing_token, payload_sha256, output_json, committed_at
            FROM step_checkpoints
            WHERE run_id = ?
            ORDER BY step_index ASC
            """,
            (run_id,),
        ).fetchall()
        records: list[StepCheckpointRecord] = []
        for row in rows:
            output = json.loads(row["output_json"])
            expected_digest = compute_payload_sha256(output)
            if expected_digest != row["payload_sha256"]:
                raise CheckpointIntegrityError(
                    f"SHA-256 mismatch for ({run_id}, {row['step_key']}): "
                    f"stored={row['payload_sha256']} computed={expected_digest}"
                )
            records.append(
                StepCheckpointRecord(
                    run_id=str(row["run_id"]),
                    step_index=int(row["step_index"]),
                    step_key=str(row["step_key"]),
                    fencing_token=int(row["fencing_token"]),
                    payload_sha256=str(row["payload_sha256"]),
                    output=output,
                    committed_at=float(row["committed_at"]),
                )
            )
        return records

    def get_run_snapshot(self, run_id: str) -> RunSnapshot:
        """Read full durable state (run metadata, verified step checkpoints, and outbox effects)."""
        row = self._conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown run_id: {run_id!r}")
        outbox_rows = self._conn.execute(
            "SELECT * FROM outbox_effects WHERE run_id = ? ORDER BY created_at ASC",
            (run_id,),
        ).fetchall()
        return RunSnapshot(
            run_id=str(row["run_id"]),
            status=row["status"],
            lease_owner=row["lease_owner"],
            fencing_token=int(row["fencing_token"]),
            heartbeat_at=float(row["heartbeat_at"]) if row["heartbeat_at"] is not None else None,
            lease_expires_at=float(row["lease_expires_at"]) if row["lease_expires_at"] is not None else None,
            completed_steps=self._load_verified_checkpoints(run_id),
            outbox_effects=[self._row_to_outbox_record(r) for r in outbox_rows],
        )

    # ------------------------------------------------------------------
    # Durable Workflow Execution & Selective Replay
    # ------------------------------------------------------------------

    def execute_run(
        self,
        *,
        run_id: str,
        steps: Sequence[DurableStep],
        worker_id: str,
        lease_ttl_seconds: float = 30.0,
        crash_before_step: str | None = None,
        crash_after_step_before_checkpoint: str | None = None,
    ) -> WorkflowRunReport:
        """Execute or resume a durable workflow run with fenced leases and step-level checkpoints."""
        t0 = self.clock()
        lease = self.acquire_lease(run_id, worker_id, lease_ttl_seconds=lease_ttl_seconds)

        existing = self._load_verified_checkpoints(run_id)
        outputs: dict[str, dict[str, Any]] = {rec.step_key: dict(rec.output) for rec in existing}
        executed_now: list[str] = []
        skipped: list[str] = []
        outbox_dispatched_now: list[str] = []
        outbox_reused: list[str] = []

        for idx, step in enumerate(steps):
            if step.step_key in outputs:
                skipped.append(step.step_key)
                continue

            if crash_before_step == step.step_key:
                self._mark_run_status(run_id, worker_id, lease.fencing_token, "CRASHED")
                raise SimulatedCrashError(
                    f"Simulated worker '{worker_id}' crash before step '{step.step_key}'"
                )

            ctx = StepContext(
                engine=self,
                run_id=run_id,
                step_index=idx,
                step_key=step.step_key,
                worker_id=worker_id,
                fencing_token=lease.fencing_token,
                lease_ttl_seconds=lease_ttl_seconds,
                outputs=outputs,
                dispatched_now=outbox_dispatched_now,
                reused_from_store=outbox_reused,
            )
            step_output = step.fn(ctx)

            if crash_after_step_before_checkpoint == step.step_key:
                # Realistic worst-case crash: step side-effect ran & persisted to outbox_effects,
                # but process died BEFORE committing step_checkpoints!
                self._mark_run_status(run_id, worker_id, lease.fencing_token, "CRASHED")
                raise SimulatedCrashError(
                    f"Simulated mid-step crash after '{step.step_key}' body before checkpoint commit"
                )

            self.commit_step_checkpoint(
                run_id=run_id,
                step_index=idx,
                step_key=step.step_key,
                worker_id=worker_id,
                fencing_token=lease.fencing_token,
                output=step_output,
            )
            outputs[step.step_key] = dict(step_output)
            executed_now.append(step.step_key)

        self._mark_run_status(run_id, worker_id, lease.fencing_token, "COMPLETED", release_lease=True)
        elapsed = round(max(0.0, self.clock() - t0), 6)
        return WorkflowRunReport(
            run_id=run_id,
            status="COMPLETED",
            worker_id=worker_id,
            fencing_token=lease.fencing_token,
            executed_now=executed_now,
            skipped_from_checkpoint=skipped,
            outbox_dispatched_now=outbox_dispatched_now,
            outbox_reused_from_store=outbox_reused,
            elapsed_seconds=elapsed,
            outputs=outputs,
        )

    def _mark_run_status(
        self,
        run_id: str,
        worker_id: str,
        fencing_token: int,
        status: Literal["RUNNING", "CRASHED", "COMPLETED", "FAILED"],
        *,
        release_lease: bool = False,
    ) -> None:
        now = self.clock()
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            self._assert_active_fencing_in_tx(run_id, worker_id, fencing_token)
            if release_lease:
                self._conn.execute(
                    """
                    UPDATE runs
                    SET status = ?, lease_owner = NULL, lease_expires_at = NULL, updated_at = ?
                    WHERE run_id = ?
                    """,
                    (status, now, run_id),
                )
            else:
                self._conn.execute(
                    "UPDATE runs SET status = ?, updated_at = ? WHERE run_id = ?",
                    (status, now, run_id),
                )
            self._conn.execute("COMMIT;")
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def replay_from_step(
        self,
        *,
        run_id: str,
        from_step_key: str,
        steps: Sequence[DurableStep],
        worker_id: str,
        lease_ttl_seconds: float = 30.0,
    ) -> ReplayResetReport:
        """Clear step_checkpoints from from_step_key onward while preserving outbox idempotency keys."""
        step_keys = [s.step_key for s in steps]
        if from_step_key not in step_keys:
            raise ValueError(f"Unknown step_key {from_step_key!r}; expected one of {step_keys}")
        target_index = step_keys.index(from_step_key)

        lease = self.acquire_lease(run_id, worker_id, lease_ttl_seconds=lease_ttl_seconds)
        now = self.clock()

        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            self._assert_active_fencing_in_tx(run_id, worker_id, lease.fencing_token)
            rows = self._conn.execute(
                "SELECT step_index, step_key FROM step_checkpoints WHERE run_id = ? ORDER BY step_index ASC",
                (run_id,),
            ).fetchall()
            cleared = [str(r["step_key"]) for r in rows if int(r["step_index"]) >= target_index]
            preserved = [str(r["step_key"]) for r in rows if int(r["step_index"]) < target_index]
            self._conn.execute(
                "DELETE FROM step_checkpoints WHERE run_id = ? AND step_index >= ?",
                (run_id, target_index),
            )
            outbox_rows = self._conn.execute(
                "SELECT idempotency_key FROM outbox_effects WHERE run_id = ? ORDER BY created_at ASC",
                (run_id,),
            ).fetchall()
            preserved_outbox = [str(r["idempotency_key"]) for r in outbox_rows]
            self._conn.execute(
                """
                UPDATE runs
                SET status = 'PENDING', lease_owner = NULL, lease_expires_at = NULL, updated_at = ?
                WHERE run_id = ?
                """,
                (now, run_id),
            )
            self._conn.execute("COMMIT;")
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

        return ReplayResetReport(
            run_id=run_id,
            from_step_key=from_step_key,
            from_step_index=target_index,
            cleared_step_keys=cleared,
            preserved_step_keys=preserved,
            preserved_outbox_keys=preserved_outbox,
        )


# ---------------------------------------------------------------------------
# Reference Multi-Step Workflow & Demo Harness
# ---------------------------------------------------------------------------


class FakeClock:
    """Deterministic controllable clock for tests and demonstrations (zero time.sleep)."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


class MockExternalBillingGateway:
    """Tracks actual external side-effect dispatches to prove exactly-once outbox behavior."""

    def __init__(self) -> None:
        self.dispatch_count = 0
        self.dispatched_keys: list[str] = []

    def charge_settlement(self, idempotency_key: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.dispatch_count += 1
        self.dispatched_keys.append(idempotency_key)
        return {
            "receipt_id": f"RCPT-{self.dispatch_count:04d}",
            "amount_sar": payload["amount_sar"],
            "idempotency_key": idempotency_key,
            "status": "settled",
        }


def build_invoice_settlement_steps(
    gateway: MockExternalBillingGateway,
    *,
    exec_counts: dict[str, int] | None = None,
) -> list[DurableStep]:
    """Build a realistic 4-step SAR invoice settlement workflow with an external outbox effect."""
    counts = exec_counts if exec_counts is not None else {}

    def _bump(key: str) -> None:
        counts[key] = counts.get(key, 0) + 1

    def fetch_invoices(ctx: StepContext) -> dict[str, Any]:
        _bump("fetch_invoices")
        ctx.renew_heartbeat()
        return {"batch_id": "BATCH-2026-09", "invoice_count": 3, "subtotal_sar": 1000.0}

    def compute_vat(ctx: StepContext) -> dict[str, Any]:
        _bump("compute_vat")
        sub = float(ctx.outputs["fetch_invoices"]["subtotal_sar"])
        vat = round(sub * 0.15, 2)
        return {"subtotal_sar": sub, "vat_sar": vat, "total_sar": round(sub + vat, 2)}

    def settle_payment(ctx: StepContext) -> dict[str, Any]:
        _bump("settle_payment")
        total_sar = float(ctx.outputs["compute_vat"]["total_sar"])
        receipt = ctx.dispatch_idempotent_effect(
            effect_name="sar_settlement_charge",
            target_service="sar_billing_gateway",
            payload={"batch_id": ctx.outputs["fetch_invoices"]["batch_id"], "amount_sar": total_sar},
            dispatcher=gateway.charge_settlement,
        )
        return {"receipt": receipt, "settled_sar": total_sar}

    def publish_audit_summary(ctx: StepContext) -> dict[str, Any]:
        _bump("publish_audit_summary")
        receipt_id = ctx.outputs["settle_payment"]["receipt"]["receipt_id"]
        total_sar = ctx.outputs["settle_payment"]["settled_sar"]
        return {
            "summary": f"Settled {total_sar:.2f} SAR under receipt {receipt_id}",
            "receipt_id": receipt_id,
        }

    return [
        DurableStep("fetch_invoices", fetch_invoices),
        DurableStep("compute_vat", compute_vat),
        DurableStep("settle_payment", settle_payment),
        DurableStep("publish_audit_summary", publish_audit_summary),
    ]


def main() -> int:
    clock = FakeClock(start=1000.0)
    gateway = MockExternalBillingGateway()
    exec_counts: dict[str, int] = {}
    steps = build_invoice_settlement_steps(gateway, exec_counts=exec_counts)

    with tempfile.TemporaryDirectory(prefix="sdc_t05_s12_") as tmp_dir:
        db_file = Path(tmp_dir) / "durable_agent.sqlite3"

        # Worker A crashes AFTER dispatching the external payment outbox effect, BEFORE step checkpoint!
        with DurableExecutionEngine(db_file, clock=clock) as engine_a:
            pragmas = engine_a.verify_wal_pragmas()
            print("SQLite WAL pragmas:", pragmas)
            try:
                engine_a.execute_run(
                    run_id="RUN-SAR-900",
                    steps=steps,
                    worker_id="worker-A",
                    lease_ttl_seconds=30.0,
                    crash_after_step_before_checkpoint="settle_payment",
                )
            except SimulatedCrashError as exc:
                print("Worker A crashed mid-step:", exc)
            print("External gateway dispatches right after crash:", gateway.dispatch_count)

            # While lease is still active (t=1010 < 1030), Worker B is blocked!
            clock.advance(10.0)
            with DurableExecutionEngine(db_file, clock=clock) as engine_b:
                try:
                    engine_b.acquire_lease("RUN-SAR-900", "worker-B", lease_ttl_seconds=30.0)
                    raise AssertionError("Expected LeaseHeldByAnotherWorkerError")
                except LeaseHeldByAnotherWorkerError as exc:
                    print("Duplicate Worker B blocked while lease active:", exc)

                # Advance deterministic clock past TTL -> Worker B reclaims with fencing_token=2
                clock.advance(25.0)
                resumed = engine_b.execute_run(
                    run_id="RUN-SAR-900",
                    steps=steps,
                    worker_id="worker-B",
                    lease_ttl_seconds=30.0,
                )
                print(
                    f"Worker B resumed -> status={resumed.status} | fencing_token={resumed.fencing_token} | "
                    f"skipped={resumed.skipped_from_checkpoint} | executed={resumed.executed_now} | "
                    f"outbox_reused={len(resumed.outbox_reused_from_store)}"
                )

                # Zombie Worker A attempting stale write is strictly rejected
                try:
                    engine_a.commit_step_checkpoint(
                        run_id="RUN-SAR-900",
                        step_index=99,
                        step_key="zombie_write",
                        worker_id="worker-A",
                        fencing_token=1,
                        output={"bad": True},
                    )
                    raise AssertionError("Expected StaleFencingTokenError")
                except StaleFencingTokenError as exc:
                    print("Zombie Worker A stale write rejected:", exc)

                # Selective replay from step 2 preserves fetch_invoices AND outbox_effects!
                reset = engine_b.replay_from_step(
                    run_id="RUN-SAR-900",
                    from_step_key="compute_vat",
                    steps=steps,
                    worker_id="worker-B",
                )
                replayed = engine_b.execute_run(
                    run_id="RUN-SAR-900",
                    steps=steps,
                    worker_id="worker-B",
                )
                print(
                    f"Selective replay -> cleared={reset.cleared_step_keys} | "
                    f"preserved={reset.preserved_step_keys} | external_dispatch_count={gateway.dispatch_count}"
                )

        assert pragmas["journal_mode"] == "wal"
        assert resumed.fencing_token == 2
        assert resumed.skipped_from_checkpoint == ["fetch_invoices", "compute_vat"]
        assert len(resumed.outbox_reused_from_store) == 1
        assert replayed.status == "COMPLETED"
        assert gateway.dispatch_count == 1
        print("\nStation 12 checks passed: WAL checkpoints, lease fencing, outbox idempotency & selective replay verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
