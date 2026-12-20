"""Proof-of-Build Checkpoint Tests for Station 12 (Long-Running Agents & Durable Recovery)."""

from __future__ import annotations

import ast
import hashlib
import sqlite3
from pathlib import Path
from typing import Any

import pytest


def test_file_backed_sqlite_wal_pragmas_and_rejects_in_memory(
    sdc_t05_s12_mod: Any,
    sdc_t05_s12_db_path: Path,
) -> None:
    """Engine enforces file-backed SQLite WAL, synchronous=NORMAL, foreign_keys=ON, busy_timeout=5000."""
    with pytest.raises(ValueError, match="file-backed"):
        sdc_t05_s12_mod.DurableExecutionEngine(":memory:")

    with sdc_t05_s12_mod.DurableExecutionEngine(sdc_t05_s12_db_path) as engine:
        pragmas = engine.verify_wal_pragmas()
        assert pragmas["journal_mode"] == "wal"
        assert pragmas["synchronous"] == 1
        assert pragmas["foreign_keys"] == 1
        assert pragmas["busy_timeout"] == 5000
        assert pragmas["db_file_exists"] is True


def test_crash_before_step_and_brand_new_runner_resumes_idempotently(
    sdc_t05_s12_mod: Any,
    sdc_t05_s12_db_path: Path,
) -> None:
    """A brand-new engine opening the same SQLite file skips committed steps and finishes cleanly."""
    clock = sdc_t05_s12_mod.FakeClock(start=500.0)
    gateway = sdc_t05_s12_mod.MockExternalBillingGateway()
    counts: dict[str, int] = {}
    steps = sdc_t05_s12_mod.build_invoice_settlement_steps(gateway, exec_counts=counts)

    with (
        sdc_t05_s12_mod.DurableExecutionEngine(sdc_t05_s12_db_path, clock=clock) as engine_1,
        pytest.raises(sdc_t05_s12_mod.SimulatedCrashError),
    ):
        engine_1.execute_run(
            run_id="RUN-CRASH-1",
            steps=steps,
            worker_id="worker-A",
            lease_ttl_seconds=20.0,
            crash_before_step="settle_payment",
        )

    # Advance deterministic clock past TTL and reopen the exact same SQLite file from a new instance
    clock.advance(25.0)
    with sdc_t05_s12_mod.DurableExecutionEngine(sdc_t05_s12_db_path, clock=clock) as engine_2:
        report = engine_2.execute_run(
            run_id="RUN-CRASH-1",
            steps=steps,
            worker_id="worker-B",
            lease_ttl_seconds=20.0,
        )
        assert report.status == "COMPLETED"
        assert report.fencing_token == 2
        assert report.skipped_from_checkpoint == ["fetch_invoices", "compute_vat"]
        assert report.executed_now == ["settle_payment", "publish_audit_summary"]
        assert all(v == 1 for v in counts.values())
        assert gateway.dispatch_count == 1


def test_mid_step_crash_after_outbox_dispatch_prevents_duplicate_side_effect(
    sdc_t05_s12_mod: Any,
    sdc_t05_s12_db_path: Path,
) -> None:
    """Crash after external dispatch but before step checkpoint still guarantees external_dispatch_count == 1."""
    clock = sdc_t05_s12_mod.FakeClock(start=1000.0)
    gateway = sdc_t05_s12_mod.MockExternalBillingGateway()
    counts: dict[str, int] = {}
    steps = sdc_t05_s12_mod.build_invoice_settlement_steps(gateway, exec_counts=counts)

    with (
        sdc_t05_s12_mod.DurableExecutionEngine(sdc_t05_s12_db_path, clock=clock) as engine_a,
        pytest.raises(sdc_t05_s12_mod.SimulatedCrashError),
    ):
        engine_a.execute_run(
            run_id="RUN-OUTBOX-1",
            steps=steps,
            worker_id="worker-A",
            lease_ttl_seconds=30.0,
            crash_after_step_before_checkpoint="settle_payment",
        )
    assert gateway.dispatch_count == 1

    clock.advance(31.0)
    with sdc_t05_s12_mod.DurableExecutionEngine(sdc_t05_s12_db_path, clock=clock) as engine_b:
        resumed = engine_b.execute_run(
            run_id="RUN-OUTBOX-1",
            steps=steps,
            worker_id="worker-B",
            lease_ttl_seconds=30.0,
        )
        assert resumed.status == "COMPLETED"
        assert resumed.skipped_from_checkpoint == ["fetch_invoices", "compute_vat"]
        assert resumed.executed_now == ["settle_payment", "publish_audit_summary"]
        assert len(resumed.outbox_reused_from_store) == 1
        assert len(resumed.outbox_dispatched_now) == 0
        assert gateway.dispatch_count == 1  # Strictly at-most-once external side effect!
        assert resumed.outputs["publish_audit_summary"]["receipt_id"] == "RCPT-0001"


def test_active_lease_blocks_duplicate_worker_until_ttl_expires(
    sdc_t05_s12_mod: Any,
    sdc_t05_s12_db_path: Path,
) -> None:
    """Worker B is blocked while Worker A's lease is active, then reclaims with fencing_token + 1 after TTL."""
    clock = sdc_t05_s12_mod.FakeClock(start=200.0)
    with (
        sdc_t05_s12_mod.DurableExecutionEngine(sdc_t05_s12_db_path, clock=clock) as eng_a,
        sdc_t05_s12_mod.DurableExecutionEngine(sdc_t05_s12_db_path, clock=clock) as eng_b,
    ):
        lease_a = eng_a.acquire_lease("RUN-LEASE-1", "worker-A", lease_ttl_seconds=30.0)
        assert lease_a.fencing_token == 1
        assert lease_a.lease_expires_at == pytest.approx(230.0)

        clock.advance(15.0)
        with pytest.raises(sdc_t05_s12_mod.LeaseHeldByAnotherWorkerError):
            eng_b.acquire_lease("RUN-LEASE-1", "worker-B", lease_ttl_seconds=30.0)

        # Heartbeat extends TTL from 215 -> 245
        renewed = eng_a.renew_heartbeat("RUN-LEASE-1", "worker-A", lease_a.fencing_token, lease_ttl_seconds=30.0)
        assert renewed.lease_expires_at == pytest.approx(245.0)

        clock.advance(20.0)  # t = 235 < 245 -> still blocked!
        with pytest.raises(sdc_t05_s12_mod.LeaseHeldByAnotherWorkerError):
            eng_b.acquire_lease("RUN-LEASE-1", "worker-B", lease_ttl_seconds=30.0)

        clock.advance(10.0)  # t = 245 >= 245 -> expired!
        lease_b = eng_b.acquire_lease("RUN-LEASE-1", "worker-B", lease_ttl_seconds=30.0)
        assert lease_b.owner_worker_id == "worker-B"
        assert lease_b.fencing_token == 2


def test_zombie_worker_stale_fencing_token_writes_are_rejected(
    sdc_t05_s12_mod: Any,
    sdc_t05_s12_db_path: Path,
) -> None:
    """After Worker B reclaims lease, zombie Worker A is rejected on heartbeat, checkpoint, and outbox writes."""
    clock = sdc_t05_s12_mod.FakeClock(start=300.0)
    with (
        sdc_t05_s12_mod.DurableExecutionEngine(sdc_t05_s12_db_path, clock=clock) as eng_a,
        sdc_t05_s12_mod.DurableExecutionEngine(sdc_t05_s12_db_path, clock=clock) as eng_b,
    ):
        lease_a = eng_a.acquire_lease("RUN-ZOMBIE-1", "worker-A", lease_ttl_seconds=10.0)
        clock.advance(12.0)
        lease_b = eng_b.acquire_lease("RUN-ZOMBIE-1", "worker-B", lease_ttl_seconds=10.0)
        assert lease_b.fencing_token == lease_a.fencing_token + 1

        with pytest.raises(sdc_t05_s12_mod.StaleFencingTokenError):
            eng_a.renew_heartbeat("RUN-ZOMBIE-1", "worker-A", lease_a.fencing_token)

        with pytest.raises(sdc_t05_s12_mod.StaleFencingTokenError):
            eng_a.commit_step_checkpoint(
                run_id="RUN-ZOMBIE-1",
                step_index=0,
                step_key="stale_step",
                worker_id="worker-A",
                fencing_token=lease_a.fencing_token,
                output={"poison": True},
            )

        with pytest.raises(sdc_t05_s12_mod.StaleFencingTokenError):
            eng_a.execute_outbox_effect(
                run_id="RUN-ZOMBIE-1",
                step_key="stale_step",
                worker_id="worker-A",
                fencing_token=lease_a.fencing_token,
                idempotency_key="idem:zombie:1",
                target_service="billing",
                payload={"amount": 100},
                dispatcher=lambda k, p: {"ok": True},
            )

        snap = eng_b.get_run_snapshot("RUN-ZOMBIE-1")
        assert snap.completed_steps == []
        assert snap.outbox_effects == []


def test_selective_replay_resets_downstream_steps_and_preserves_outbox(
    sdc_t05_s12_mod: Any,
    sdc_t05_s12_db_path: Path,
) -> None:
    """replay_from_step clears target and downstream checkpoints while respecting dispatched outbox keys."""
    clock = sdc_t05_s12_mod.FakeClock(start=400.0)
    gateway = sdc_t05_s12_mod.MockExternalBillingGateway()
    counts: dict[str, int] = {}
    steps = sdc_t05_s12_mod.build_invoice_settlement_steps(gateway, exec_counts=counts)

    with sdc_t05_s12_mod.DurableExecutionEngine(sdc_t05_s12_db_path, clock=clock) as engine:
        first = engine.execute_run(run_id="RUN-REPLAY-1", steps=steps, worker_id="worker-1")
        assert first.status == "COMPLETED"
        assert gateway.dispatch_count == 1

        reset = engine.replay_from_step(
            run_id="RUN-REPLAY-1",
            from_step_key="compute_vat",
            steps=steps,
            worker_id="worker-1",
        )
        assert reset.preserved_step_keys == ["fetch_invoices"]
        assert reset.cleared_step_keys == ["compute_vat", "settle_payment", "publish_audit_summary"]
        assert len(reset.preserved_outbox_keys) == 1

        second = engine.execute_run(run_id="RUN-REPLAY-1", steps=steps, worker_id="worker-1")
        assert second.status == "COMPLETED"
        assert second.skipped_from_checkpoint == ["fetch_invoices"]
        assert second.executed_now == ["compute_vat", "settle_payment", "publish_audit_summary"]
        assert counts["fetch_invoices"] == 1
        assert counts["compute_vat"] == 2
        assert gateway.dispatch_count == 1  # Outbox prevented duplicate external charge!


def test_replay_from_unknown_step_raises_value_error(
    sdc_t05_s12_mod: Any,
    sdc_t05_s12_db_path: Path,
) -> None:
    """replay_from_step validates step_key membership before mutating state."""
    gateway = sdc_t05_s12_mod.MockExternalBillingGateway()
    steps = sdc_t05_s12_mod.build_invoice_settlement_steps(gateway)
    with (
        sdc_t05_s12_mod.DurableExecutionEngine(sdc_t05_s12_db_path) as engine,
        pytest.raises(ValueError, match="Unknown step_key"),
    ):
        engine.replay_from_step(
            run_id="RUN-X",
            from_step_key="does_not_exist",
            steps=steps,
            worker_id="worker-1",
        )


def test_checkpoint_sha256_integrity_tamper_detection(
    sdc_t05_s12_mod: Any,
    sdc_t05_s12_db_path: Path,
) -> None:
    """Corrupting persisted output_json triggers CheckpointIntegrityError on snapshot/resume."""
    clock = sdc_t05_s12_mod.FakeClock(start=700.0)
    gateway = sdc_t05_s12_mod.MockExternalBillingGateway()
    steps = sdc_t05_s12_mod.build_invoice_settlement_steps(gateway)

    with sdc_t05_s12_mod.DurableExecutionEngine(sdc_t05_s12_db_path, clock=clock) as engine:
        engine.execute_run(run_id="RUN-TAMPER-1", steps=steps, worker_id="worker-1")

    raw_conn = sqlite3.connect(str(sdc_t05_s12_db_path))
    try:
        raw_conn.execute(
            "UPDATE step_checkpoints SET output_json = ? WHERE run_id = ? AND step_key = ?",
            ('{"subtotal_sar":999999}', "RUN-TAMPER-1", "compute_vat"),
        )
        raw_conn.commit()
    finally:
        raw_conn.close()

    with (
        sdc_t05_s12_mod.DurableExecutionEngine(sdc_t05_s12_db_path, clock=clock) as engine,
        pytest.raises(sdc_t05_s12_mod.CheckpointIntegrityError, match="SHA-256 mismatch"),
    ):
        engine.get_run_snapshot("RUN-TAMPER-1")


def test_multiple_independent_runs_isolated_in_same_sqlite_db(
    sdc_t05_s12_mod: Any,
    sdc_t05_s12_db_path: Path,
) -> None:
    """Two distinct run_ids execute independently on the same WAL file with separate outbox keys."""
    clock = sdc_t05_s12_mod.FakeClock(start=800.0)
    gateway = sdc_t05_s12_mod.MockExternalBillingGateway()
    steps = sdc_t05_s12_mod.build_invoice_settlement_steps(gateway)

    with sdc_t05_s12_mod.DurableExecutionEngine(sdc_t05_s12_db_path, clock=clock) as engine:
        r1 = engine.execute_run(run_id="RUN-ISO-A", steps=steps, worker_id="worker-1")
        r2 = engine.execute_run(run_id="RUN-ISO-B", steps=steps, worker_id="worker-2")

        assert r1.status == "COMPLETED" and r2.status == "COMPLETED"
        assert gateway.dispatch_count == 2
        assert r1.outputs["publish_audit_summary"]["receipt_id"] == "RCPT-0001"
        assert r2.outputs["publish_audit_summary"]["receipt_id"] == "RCPT-0002"


def test_recovery_math_helpers_exact_formulas(sdc_t05_s12_mod: Any) -> None:
    """Verify savings ratio S = k / N and worst-case failover latency TTL + poll."""
    assert sdc_t05_s12_mod.compute_checkpoint_savings_ratio(4, 2) == 0.5
    assert sdc_t05_s12_mod.compute_checkpoint_savings_ratio(5, 4) == 0.8
    assert sdc_t05_s12_mod.compute_worst_case_takeover_latency(30.0, 2.5) == 32.5


def test_hex_safe_pii_redaction_preserves_sha256_digests(sdc_t05_s12_mod: Any) -> None:
    """Redaction hides Saudi IDs, mobiles, and API tokens without corrupting embedded SHA-256 hex."""
    digest = hashlib.sha256(b"durable-checkpoint-payload").hexdigest()
    safe_hex = f"ff{1023456789}ab{digest[:24]}"
    text = f"owner=1023456789 phone=0551234567 token=sk-proj-AbcDefGhIjKlMnOp sha256={safe_hex}"
    cleaned, hits = sdc_t05_s12_mod.redact_sensitive_pii(text)
    assert hits == 3
    assert "0551234567" not in cleaned
    assert "sk-proj-" not in cleaned
    assert safe_hex in cleaned


def test_run_snapshot_and_idempotency_key_determinism(
    sdc_t05_s12_mod: Any,
    sdc_t05_s12_db_path: Path,
) -> None:
    """RunSnapshot captures ordered checkpoints + dispatched outbox records and deterministic keys."""
    k1 = sdc_t05_s12_mod.build_idempotency_key("RUN-1", "settle_payment", "sar_charge")
    k2 = sdc_t05_s12_mod.build_idempotency_key("RUN-1", "settle_payment", "sar_charge")
    k3 = sdc_t05_s12_mod.build_idempotency_key("RUN-2", "settle_payment", "sar_charge")
    assert k1 == k2 and k1 != k3

    clock = sdc_t05_s12_mod.FakeClock(start=900.0)
    gateway = sdc_t05_s12_mod.MockExternalBillingGateway()
    steps = sdc_t05_s12_mod.build_invoice_settlement_steps(gateway)

    with sdc_t05_s12_mod.DurableExecutionEngine(sdc_t05_s12_db_path, clock=clock) as engine:
        engine.execute_run(run_id="RUN-SNAP-1", steps=steps, worker_id="worker-1")
        snap = engine.get_run_snapshot("RUN-SNAP-1")
        assert snap.status == "COMPLETED"
        assert snap.lease_owner is None
        assert [s.step_key for s in snap.completed_steps] == [
            "fetch_invoices",
            "compute_vat",
            "settle_payment",
            "publish_audit_summary",
        ]
        assert len(snap.outbox_effects) == 1
        assert snap.outbox_effects[0].status == "DISPATCHED"
        assert snap.outbox_effects[0].dispatch_attempts == 1


def test_zero_time_sleep_in_engine_and_test_suite(sdc_t05_s12_mod: Any) -> None:
    """Verify neither durable_checkpoint_runner.py nor this test suite calls sleep()."""
    for path in (Path(sdc_t05_s12_mod.__file__), Path(__file__)):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "sleep":
                raise AssertionError(f"Forbidden .sleep() call detected in {path.name}")
