"""Proof-of-Build checkpoint tests for Track 08 / Station 09 (Model Registry Aliases & Pipelines)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest


def test_sqlite_registry_backend_creates_registry_tables_and_alembic_revision(
    sdc_t08_s09_pipeline_result: dict[str, Any],
) -> None:
    backend = sdc_t08_s09_pipeline_result["backend"]
    assert backend.registry_tables_present is True
    assert backend.alembic_revision is not None
    assert "registered_models" in backend.tables
    assert "model_versions" in backend.tables
    assert "registered_model_aliases" in backend.tables


def test_no_deprecated_mlflow_stages_api_used_in_module() -> None:
    src_path = Path(__file__).resolve().parent.parent / "examples" / "model_registry_pipeline.py"
    source = src_path.read_text(encoding="utf-8")
    assert "transition_model_version_stage" not in source


def test_three_immutable_model_versions_registered_with_provenance_tags(
    sdc_t08_s09_pipeline_result: dict[str, Any],
) -> None:
    client = sdc_t08_s09_pipeline_result["client"]
    model_name = sdc_t08_s09_pipeline_result["model_name"]
    versions = sdc_t08_s09_pipeline_result["versions"]
    assert [versions["v1"], versions["v2"], versions["v3"]] == ["1", "2", "3"]

    for ver in ("1", "2", "3"):
        mv = client.get_model_version(model_name, ver)
        assert len(mv.tags.get("git_sha", "")) >= 7
        assert len(mv.tags.get("dataset_sha256", "")) == 64
        assert len(mv.tags.get("onnx_sha256", "")) == 64


def test_v1_and_v2_pass_signature_and_onnx_skew_parity_gate(
    sdc_t08_s09_pipeline_result: dict[str, Any],
) -> None:
    g1 = sdc_t08_s09_pipeline_result["gates"]["v1"]
    g2 = sdc_t08_s09_pipeline_result["gates"]["v2"]
    assert g1.passed is True and g1.signature_valid is True and g1.tags_valid is True
    assert g1.parity_max_diff <= 1e-5
    assert g2.passed is True and g2.signature_valid is True and g2.tags_valid is True
    assert g2.parity_max_diff <= 1e-5
    assert g2.champion_f1 is not None


def test_v3_degraded_challenger_rejected_at_gate_and_tagged_rejected(
    sdc_t08_s09_pipeline_result: dict[str, Any],
) -> None:
    g3 = sdc_t08_s09_pipeline_result["gates"]["v3"]
    client = sdc_t08_s09_pipeline_result["client"]
    model_name = sdc_t08_s09_pipeline_result["model_name"]

    assert g3.passed is False
    mv3 = client.get_model_version(model_name, "3")
    assert mv3.tags["gate_status"] == "rejected"


def test_promote_blocks_rejected_or_unvalidated_challenger(
    sdc_t08_s09_mod: Any, sdc_t08_s09_pipeline_result: dict[str, Any]
) -> None:
    client = sdc_t08_s09_pipeline_result["client"]
    model_name = sdc_t08_s09_pipeline_result["model_name"]
    # @challenger currently points to rejected v3
    with pytest.raises(PermissionError, match="gate_status='rejected'"):
        sdc_t08_s09_mod.promote_to_champion_saving_rollback(
            client, model_name, approved_by="release-mgr", ticket_id="CHG-999"
        )


def test_v2_promotion_saved_v1_as_rollback_alias_and_recorded_approval_tags(
    sdc_t08_s09_pipeline_result: dict[str, Any],
) -> None:
    promo_v2 = sdc_t08_s09_pipeline_result["promotions"]["v2"]
    assert promo_v2.promoted_version == "2"
    assert promo_v2.previous_champion_version == "1"
    assert promo_v2.rollback_alias_version == "1"

    client = sdc_t08_s09_pipeline_result["client"]
    mv2 = client.get_model_version(sdc_t08_s09_pipeline_result["model_name"], "2")
    assert mv2.tags["approved_by"] == "mlops-release-bot"
    assert mv2.tags["ticket_id"] == "CHG-202"


def test_instant_alias_rollback_restored_v1_as_champion_and_tagged_incident(
    sdc_t08_s09_pipeline_result: dict[str, Any],
) -> None:
    rb = sdc_t08_s09_pipeline_result["rollback"]
    client = sdc_t08_s09_pipeline_result["client"]
    model_name = sdc_t08_s09_pipeline_result["model_name"]

    assert rb.triggered is True
    assert rb.from_version == "2"
    assert rb.to_version == "1"

    champ_mv = client.get_model_version_by_alias(model_name, "champion")
    assert str(champ_mv.version) == "1"

    mv2 = client.get_model_version(model_name, "2")
    assert mv2.tags["incident_status"] == "rolled_back"
    assert mv2.tags["incident_id"] == "INC-2026-091"


def test_rollback_does_not_trigger_when_error_rate_within_slo(
    sdc_t08_s09_mod: Any, sdc_t08_s09_pipeline_result: dict[str, Any]
) -> None:
    client = sdc_t08_s09_pipeline_result["client"]
    model_name = sdc_t08_s09_pipeline_result["model_name"]
    report = sdc_t08_s09_mod.instant_alias_rollback(
        client, model_name, observed_error_rate=0.012, max_error_rate=0.03
    )
    assert report.triggered is False
    assert report.from_version == report.to_version


def test_model_signature_artifact_contains_expected_feature_schema(
    sdc_t08_s09_mod: Any, sdc_t08_s09_pipeline_result: dict[str, Any], tmp_path: Path
) -> None:
    client = sdc_t08_s09_pipeline_result["client"]
    model_name = sdc_t08_s09_pipeline_result["model_name"]
    champ = client.get_model_version_by_alias(model_name, "champion")

    sig_path = Path(
        client.download_artifacts(champ.run_id, "metadata/model_signature.json", dst_path=str(tmp_path))
    )
    payload = json.loads(sig_path.read_text(encoding="utf-8"))
    inputs = json.loads(payload["inputs"])
    assert [col["name"] for col in inputs] == list(sdc_t08_s09_mod.FEATURE_NAMES)
    assert payload.get("outputs")


def test_signature_gate_rejects_mismatched_feature_columns(
    sdc_t08_s09_mod: Any, tmp_path: Path
) -> None:
    client, _, exp_id, _ = sdc_t08_s09_mod.create_isolated_registry_client(tmp_path)
    x_tr, y_tr, x_val, y_val, d_sha = sdc_t08_s09_mod.generate_registry_dataset(n_samples=320, seed=7)
    art, pipe = sdc_t08_s09_mod.train_export_onnx(
        client,
        exp_id,
        run_name="sig-test",
        x_train=x_tr,
        y_train=y_tr,
        x_val=x_val,
        y_val=y_val,
        dataset_sha256=d_sha,
        git_sha="aaaa1111",
        staging_dir=tmp_path / "stage",
    )
    sdc_t08_s09_mod.register_challenger(client, "sig-mismatch-model", art)
    renamed_val = x_val.rename(columns={"debt_ratio": "renamed_col"})
    report = sdc_t08_s09_mod.signature_and_skew_parity_gate(
        client, "sig-mismatch-model", renamed_val, y_val, pipe, tmp_path / "dl"
    )
    assert report.passed is False
    assert report.signature_valid is False


def test_promote_rejects_empty_approval_metadata(
    sdc_t08_s09_mod: Any, sdc_t08_s09_pipeline_result: dict[str, Any]
) -> None:
    client = sdc_t08_s09_pipeline_result["client"]
    with pytest.raises(PermissionError, match="approved_by"):
        sdc_t08_s09_mod.promote_to_champion_saving_rollback(
            client, sdc_t08_s09_pipeline_result["model_name"], approved_by="  ", ticket_id="CHG-1"
        )


def test_isolated_registry_leaves_zero_stray_mlruns_in_cwd(
    sdc_t08_s09_mod: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work_cwd = tmp_path / "clean_cwd"
    work_cwd.mkdir()
    monkeypatch.chdir(work_cwd)

    store_dir = tmp_path / "isolated_store"
    sdc_t08_s09_mod.run_automated_registry_pipeline(store_dir)
    assert not (work_cwd / "mlruns").exists()
    assert not (work_cwd / "mlflow.db").exists()


def test_station09_main_entrypoint_succeeds(sdc_t08_s09_mod: Any) -> None:
    assert sdc_t08_s09_mod.main() == 0
