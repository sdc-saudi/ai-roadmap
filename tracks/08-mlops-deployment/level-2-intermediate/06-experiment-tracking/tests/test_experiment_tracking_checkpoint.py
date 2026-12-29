"""Proof-of-Build test suite (14 tests) for Track 08 / Station 06 (MLflow Experiment Tracking)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pytest


def test_sqlite_backend_creates_mlflow_tables_and_alembic_revision(
    sdc_t08_s06_mod: Any, sdc_t08_s06_sweep: tuple[Any, str, str, list[Any]]
) -> None:
    _, tracking_uri, _, _ = sdc_t08_s06_sweep
    schema = sdc_t08_s06_mod.inspect_sqlite_tracking_backend(tracking_uri)

    assert schema.tracking_uri.startswith("sqlite:///")
    assert schema.required_tables_present is True
    assert schema.alembic_revision is not None and len(schema.alembic_revision) >= 8
    for expected_table in ("experiments", "runs", "params", "metrics", "tags", "alembic_version"):
        assert expected_table in schema.tables


def test_sweep_logs_all_five_runs_with_hyperparameters_and_finished_status(
    sdc_t08_s06_sweep: tuple[Any, str, str, list[Any]],
) -> None:
    client, _, exp_id, summaries = sdc_t08_s06_sweep
    assert len(summaries) == 5

    runs = client.search_runs(experiment_ids=[exp_id])
    assert len(runs) == 5
    for summary in summaries:
        assert summary.status == "FINISHED"
        assert summary.params["model_family"] == "sgd_logistic"
        assert "alpha" in summary.params
        assert "penalty" in summary.params
        assert summary.params["epochs"] == "12"


def test_stepwise_epoch_metric_history_logged_via_get_metric_history(
    sdc_t08_s06_sweep: tuple[Any, str, str, list[Any]],
) -> None:
    client, _, _, summaries = sdc_t08_s06_sweep
    run_id = summaries[1].run_id

    val_loss_hist = client.get_metric_history(run_id, "val_loss")
    val_f1_hist = client.get_metric_history(run_id, "val_f1")
    train_loss_hist = client.get_metric_history(run_id, "train_loss")

    assert [m.step for m in val_loss_hist] == list(range(1, 13))
    assert [m.step for m in val_f1_hist] == list(range(1, 13))
    assert len(train_loss_hist) == 12
    assert all(0.0 <= m.value <= 1.0 for m in val_f1_hist)


def test_provenance_tags_git_dataset_and_uv_lock_are_persisted(
    sdc_t08_s06_sweep: tuple[Any, str, str, list[Any]],
) -> None:
    client, _, _, summaries = sdc_t08_s06_sweep
    run = client.get_run(summaries[0].run_id)
    tags = run.data.tags

    assert tags["git_sha"] == "9f2c8d1a4b6e"
    assert len(tags["dataset_sha256"]) == 64
    assert len(tags["uv_lock_sha256"]) == 64


def test_confusion_matrix_json_artifact_is_logged_and_valid(
    sdc_t08_s06_sweep: tuple[Any, str, str, list[Any]], tmp_path: Path
) -> None:
    client, _, _, summaries = sdc_t08_s06_sweep
    run_id = summaries[0].run_id

    downloaded = Path(client.download_artifacts(run_id, "evaluation/confusion_matrix.json", dst_path=str(tmp_path)))
    payload = json.loads(downloaded.read_text(encoding="utf-8"))

    assert payload["labels"] == [0, 1]
    assert len(payload["matrix"]) == 2 and len(payload["matrix"][0]) == 2
    assert payload["tn"] + payload["fp"] + payload["fn"] + payload["tp"] == 160


def test_mlflow_model_signature_json_artifact_contains_inputs_and_outputs(
    sdc_t08_s06_sweep: tuple[Any, str, str, list[Any]], tmp_path: Path
) -> None:
    client, _, _, summaries = sdc_t08_s06_sweep
    run_id = summaries[0].run_id

    downloaded = Path(client.download_artifacts(run_id, "metadata/model_signature.json", dst_path=str(tmp_path)))
    sig_dict = json.loads(downloaded.read_text(encoding="utf-8"))

    assert "inputs" in sig_dict and "outputs" in sig_dict
    assert "debt_ratio" in sig_dict["inputs"]
    assert "credit_utilization" in sig_dict["inputs"]


def test_onnx_model_artifact_loads_in_onnxruntime_with_verified_parity(
    sdc_t08_s06_sweep: tuple[Any, str, str, list[Any]], tmp_path: Path
) -> None:
    client, _, _, summaries = sdc_t08_s06_sweep
    summary = summaries[0]
    assert summary.onnx_parity_max_diff <= 1e-5
    assert "model/model.onnx" in summary.artifact_paths

    onnx_file = Path(client.download_artifacts(summary.run_id, "model/model.onnx", dst_path=str(tmp_path)))
    session = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
    sample = np.array([[0.9, 5.0, -1.0, 0.85], [0.1, 0.0, 1.5, 0.15]], dtype=np.float32)
    labels, probs = session.run(None, {"float_input": sample})

    assert labels.shape == (2,)
    assert probs.shape == (2, 2)
    assert probs[0, 1] > probs[1, 1]


def test_search_runs_selects_best_candidate_by_val_f1_desc(
    sdc_t08_s06_mod: Any, sdc_t08_s06_sweep: tuple[Any, str, str, list[Any]]
) -> None:
    client, _, exp_id, summaries = sdc_t08_s06_sweep
    best = sdc_t08_s06_mod.select_best_candidate_run(client, exp_id)
    max_f1 = max(s.metrics["val_f1"] for s in summaries)

    assert best["val_f1"] == pytest.approx(max_f1, abs=1e-9)
    assert best["total_matched_runs"] == 5
    assert best["val_f1"] >= 0.80


def test_search_runs_supports_val_loss_budget_filtering(
    sdc_t08_s06_mod: Any, sdc_t08_s06_sweep: tuple[Any, str, str, list[Any]]
) -> None:
    client, _, exp_id, _ = sdc_t08_s06_sweep
    best_strict = sdc_t08_s06_mod.select_best_candidate_run(client, exp_id, max_val_loss=0.45)
    assert best_strict["val_loss"] <= 0.45

    with pytest.raises(LookupError):
        sdc_t08_s06_mod.select_best_candidate_run(client, exp_id, max_val_loss=0.0001)


def test_leaderboard_table_formats_all_runs_in_descending_f1_order(
    sdc_t08_s06_mod: Any, sdc_t08_s06_sweep: tuple[Any, str, str, list[Any]]
) -> None:
    client, _, exp_id, _ = sdc_t08_s06_sweep
    table = sdc_t08_s06_mod.render_leaderboard_table(client, exp_id)
    lines = table.splitlines()

    assert len(lines) == 7  # header + divider + 5 runs
    assert "+0.0000" in lines[2]


def test_dataset_split_is_deterministic_with_stable_sha256(sdc_t08_s06_mod: Any) -> None:
    _, _, _, _, sha_a = sdc_t08_s06_mod.generate_churn_risk_split(n_samples=200, seed=42)
    _, _, _, _, sha_b = sdc_t08_s06_mod.generate_churn_risk_split(n_samples=200, seed=42)
    _, _, _, _, sha_c = sdc_t08_s06_mod.generate_churn_risk_split(n_samples=200, seed=7)

    assert sha_a == sha_b
    assert sha_a != sha_c


def test_isolated_store_leaves_zero_stray_mlruns_in_cwd(
    sdc_t08_s06_mod: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cwd_dir = tmp_path / "clean_cwd"
    cwd_dir.mkdir()
    store_dir = tmp_path / "isolated_store"
    monkeypatch.chdir(cwd_dir)

    sdc_t08_s06_mod.run_hyperparameter_sweep(
        store_dir,
        configs=[
            sdc_t08_s06_mod.ExperimentRunConfig(
                run_name="iso-check", alpha=1e-2, penalty="l2", epochs=4, seed=42
            )
        ],
    )
    assert not (cwd_dir / "mlruns").exists()
    assert not (cwd_dir / "mlflow.db").exists()
    assert (store_dir / "mlflow.db").is_file()


def test_custom_config_validation_rejects_non_positive_alpha(sdc_t08_s06_mod: Any) -> None:
    with pytest.raises(ValueError):
        sdc_t08_s06_mod.ExperimentRunConfig(run_name="bad", alpha=0.0, epochs=5)


def test_station06_main_entrypoint_succeeds(sdc_t08_s06_mod: Any) -> None:
    assert sdc_t08_s06_mod.main() == 0
