"""Proof-of-Build checkpoint tests for Track 08 / Station 11 (Orchestration & Scheduled Retraining)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest


def test_sdc_t08_s11_no_deprecated_stages_or_sleep_theater() -> None:
    src = (
        Path(__file__).resolve().parent.parent / "examples" / "retraining_dag_orchestrator.py"
    ).read_text(encoding="utf-8")
    assert "transition_model_version_stage" not in src
    assert "time.sleep" not in src
    assert "asyncio.sleep" not in src


def test_sdc_t08_s11_isolated_mlflow_sqlite_backend_and_alembic(
    sdc_t08_s11_demo_result: dict[str, Any],
) -> None:
    backend = sdc_t08_s11_demo_result["backend"]
    assert backend["registry_tables_present"] is True
    assert backend["alembic_revision"] is not None
    assert "registered_model_aliases" in backend["tables"]
    station_dir = Path(__file__).resolve().parent.parent
    assert not (station_dir / "mlruns").exists()
    assert not (station_dir / "mlflow.db").exists()


def test_sdc_t08_s11_topological_sort_and_cycle_detection(
    sdc_t08_s11_mod: Any, tmp_path: Path
) -> None:
    db = tmp_path / "cycle_check.duckdb"
    sdc_t08_s11_mod.init_warehouse_and_ledger(db)
    with pytest.raises(ValueError, match="Cycle detected"):
        sdc_t08_s11_mod.AssetDAGOrchestrator(
            [
                sdc_t08_s11_mod.AssetNode("a", ("b",), lambda _: {}),
                sdc_t08_s11_mod.AssetNode("b", ("a",), lambda _: {}),
            ],
            duckdb_path=db,
        )


def test_sdc_t08_s11_unknown_dependency_rejected(sdc_t08_s11_mod: Any, tmp_path: Path) -> None:
    db = tmp_path / "unknown_dep.duckdb"
    sdc_t08_s11_mod.init_warehouse_and_ledger(db)
    with pytest.raises(ValueError, match="unknown asset"):
        sdc_t08_s11_mod.AssetDAGOrchestrator(
            [sdc_t08_s11_mod.AssetNode("child", ("ghost_parent",), lambda _: {})],
            duckdb_path=db,
        )


def test_sdc_t08_s11_retraining_trigger_freeze_window_and_emergency_drift(
    sdc_t08_s11_mod: Any,
) -> None:
    normal = sdc_t08_s11_mod.should_trigger_retraining(
        hours_since_last_train=30.0, new_labeled_rows=1200, psi_score=0.07, freeze_window=False
    )
    assert normal.trigger is True
    assert "scheduled_staleness_with_minimum_samples" in normal.reasons
    assert "new_labeled_volume_threshold" in normal.reasons

    frozen = sdc_t08_s11_mod.should_trigger_retraining(
        hours_since_last_train=30.0, new_labeled_rows=1200, psi_score=0.07, freeze_window=True
    )
    assert frozen.trigger is False
    assert frozen.blocked_by_freeze_window is True

    emergency = sdc_t08_s11_mod.should_trigger_retraining(
        hours_since_last_train=1.0, new_labeled_rows=10, psi_score=0.31, freeze_window=True
    )
    assert emergency.trigger is True
    assert emergency.reasons == ["emergency_drift_psi_breach"]


def test_sdc_t08_s11_p1_recovers_transient_glitch_via_virtual_clock_retry(
    sdc_t08_s11_demo_result: dict[str, Any],
) -> None:
    p1 = sdc_t08_s11_demo_result["runs"]["p1"]
    ingest = p1.outcomes["ingest_partition_duckdb"]
    assert ingest.status == "SUCCESS"
    assert ingest.attempts == 2
    assert ingest.backoff_total_ms == 100.0
    assert ingest.duration_ms == 160.0  # 2 * 30ms step_cost + 100ms exponential backoff
    assert p1.champion_version_after == "1"


def test_sdc_t08_s11_p1_and_p2_onnx_parity_and_alias_promotion_saves_rollback(
    sdc_t08_s11_demo_result: dict[str, Any],
) -> None:
    p1 = sdc_t08_s11_demo_result["runs"]["p1"]
    p2 = sdc_t08_s11_demo_result["runs"]["p2"]
    assert p1.outcomes["train_and_export_onnx"].metadata["parity_max_diff"] <= 1e-5
    assert p2.outcomes["train_and_export_onnx"].metadata["parity_max_diff"] <= 1e-5
    assert p2.promoted_version == "2"
    assert p2.champion_version_after == "2"
    assert p2.rollback_version_after == "1"


def test_sdc_t08_s11_idempotent_partition_backfill_skips_duplicate_writes(
    sdc_t08_s11_demo_result: dict[str, Any],
) -> None:
    replay = sdc_t08_s11_demo_result["runs"]["p2_replay"]
    assert replay.idempotent_cache_hit is True
    assert replay.total_clock_ms == 0.0
    for outcome in replay.outcomes.values():
        assert outcome.status == "CACHED_IDEMPOTENT"
        assert outcome.attempts == 0
    # Versions are v1 (p1), v2 (p2), v3 (noisy rejected) -> no duplicate version from p2_replay!
    assert sdc_t08_s11_demo_result["total_registered_versions"] == 3


def test_sdc_t08_s11_poisoned_partition_quarantined_and_champion_untouched(
    sdc_t08_s11_demo_result: dict[str, Any],
) -> None:
    poisoned = sdc_t08_s11_demo_result["runs"]["poisoned"]
    assert poisoned.quarantined is True
    assert poisoned.outcomes["validate_contract_pandera"].status == "QUARANTINED"
    assert poisoned.outcomes["train_and_export_onnx"].status == "SKIPPED"
    assert poisoned.outcomes["log_and_register_challenger_mlflow"].status == "SKIPPED"
    assert poisoned.outcomes["evaluate_and_promote_champion"].status == "SKIPPED"
    assert poisoned.champion_version_after == "2"

    q_records = sdc_t08_s11_demo_result["quarantined"]
    assert any(r["partition_key"] == "2026-10-03-poisoned" for r in q_records)


def test_sdc_t08_s11_noisy_partition_rejected_at_promotion_gate(
    sdc_t08_s11_demo_result: dict[str, Any],
) -> None:
    noisy = sdc_t08_s11_demo_result["runs"]["noisy"]
    assert noisy.promoted_version is None
    assert noisy.champion_version_after == "2"
    client = sdc_t08_s11_demo_result["client"]
    mv3 = client.get_model_version(sdc_t08_s11_demo_result["model_name"], "3")
    assert mv3.tags["gate_status"] == "rejected"


def test_sdc_t08_s11_provenance_tags_on_champion_version(
    sdc_t08_s11_demo_result: dict[str, Any],
) -> None:
    client = sdc_t08_s11_demo_result["client"]
    mv2 = client.get_model_version_by_alias(sdc_t08_s11_demo_result["model_name"], "champion")
    assert str(mv2.version) == "2"
    assert mv2.tags["partition_key"] == "2026-10-02"
    assert len(mv2.tags["dataset_sha256"]) == 64
    assert len(mv2.tags["onnx_sha256"]) == 64
    assert mv2.tags["gate_status"] == "passed"


def test_sdc_t08_s11_bounded_retry_exhaustion_and_sla_breach_detection(
    sdc_t08_s11_mod: Any, tmp_path: Path
) -> None:
    db = tmp_path / "retry_exhaust.duckdb"
    sdc_t08_s11_mod.init_warehouse_and_ledger(db)
    clock = sdc_t08_s11_mod.VirtualClock(0.0)

    def always_transient(_: dict[str, Any]) -> dict[str, Any]:
        raise sdc_t08_s11_mod.TransientOrchestrationError("upstream 503")

    dag = sdc_t08_s11_mod.AssetDAGOrchestrator(
        [
            sdc_t08_s11_mod.AssetNode(
                "extract",
                (),
                always_transient,
                max_retries=2,
                base_backoff_ms=100.0,
                step_cost_ms=40.0,
                sla_ms=250.0,
            ),
            sdc_t08_s11_mod.AssetNode("train", ("extract",), lambda _: {"ok": True}),
        ],
        duckdb_path=db,
        clock=clock,
    )
    summary = dag.run_partition("2026-10-99")
    assert summary.outcomes["extract"].status == "FAILED"
    assert summary.outcomes["extract"].attempts == 3
    # Backoffs: 100ms + 200ms = 300ms; steps: 3 * 40ms = 120ms; total = 420ms > 250ms SLA
    assert summary.outcomes["extract"].backoff_total_ms == 300.0
    assert summary.outcomes["extract"].duration_ms == 420.0
    assert summary.outcomes["extract"].sla_breached is True
    assert summary.outcomes["train"].status == "SKIPPED"


def test_sdc_t08_s11_virtual_clock_rejects_negative_advance(sdc_t08_s11_mod: Any) -> None:
    clock = sdc_t08_s11_mod.VirtualClock(50.0)
    with pytest.raises(ValueError, match="backwards"):
        clock.advance(-5.0)


def test_sdc_t08_s11_cli_main_exits_zero(sdc_t08_s11_mod: Any) -> None:
    assert sdc_t08_s11_mod.main() == 0
