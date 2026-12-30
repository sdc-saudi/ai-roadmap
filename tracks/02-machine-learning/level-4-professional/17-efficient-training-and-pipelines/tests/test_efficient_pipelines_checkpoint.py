"""Proof-of-Build checkpoint tests for Track 02 / Station 17 (Polars -> ONNX & Offline MLflow Provenance)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError


def test_polars_lazy_feature_parity_and_speedup(sdc_t02_s17_mod: Any, sdc_t02_s17_results: dict[str, Any]) -> None:
    rep = sdc_t02_s17_results["report"]

    assert rep.n_raw_rows == 60_000
    assert rep.n_accounts == 2_500
    assert rep.feature_parity_max_diff < 1e-6
    assert rep.all_null_column_handled is True
    assert rep.polars_lazy_ms > 0.0 and rep.pandas_eager_ms > 0.0
    assert rep.polars_speedup > 1.5

    with pytest.raises(ValidationError):
        sdc_t02_s17_mod.EfficientPipelineConfig(unexpected_param=123)


def test_onnx_zero_train_serving_skew_and_all_null_row_safety(
    sdc_t02_s17_mod: Any, sdc_t02_s17_results: dict[str, Any]
) -> None:
    rep = sdc_t02_s17_results["report"]

    # Both sklearn Pipeline and LightGBM achieve strong discrimination on engineered Polars features
    assert rep.sklearn_roc_auc > 0.80
    assert rep.lgbm_roc_auc > 0.80
    assert rep.onnx_size_kb > 0.5

    # Strict zero training-serving skew gate (< 1e-5)
    assert rep.train_serve_max_abs_diff < 1e-5

    # Explicit all-null single-row serving must return valid probability in [0, 1] with zero skew
    assert 0.0 <= rep.all_null_row_prob_sklearn <= 1.0
    assert 0.0 <= rep.all_null_row_prob_onnx <= 1.0
    assert rep.all_null_row_max_diff < 1e-5

    # Direct unit test: fitting pipeline when an entire feature column is NaN never crashes
    rng = np.random.default_rng(7)
    X_syn = rng.normal(size=(120, len(sdc_t02_s17_mod.FEATURE_COLS))).astype(np.float32)
    X_syn[:, -1] = np.nan
    y_syn = (X_syn[:, 1] > 0.0).astype(int)
    pipe = sdc_t02_s17_mod.build_safe_sklearn_pipeline(seed=7).fit(X_syn, y_syn)
    all_nan = np.full((2, X_syn.shape[1]), np.nan, dtype=np.float32)
    preds = pipe.predict_proba(all_nan)[:, 1]
    assert np.all(np.isfinite(preds)) and np.all((preds >= 0.0) & (preds <= 1.0))


def test_onnx_batch_throughput_scales_over_single_row(sdc_t02_s17_results: dict[str, Any]) -> None:
    rep = sdc_t02_s17_results["report"]

    assert len(rep.batch_scaling) == 5
    assert rep.batch_scaling[0].batch_size == 1
    assert rep.max_batch_rows_per_sec > rep.single_row_rows_per_sec * 5.0
    assert rep.batch_throughput_speedup > 5.0
    for pt in rep.batch_scaling:
        assert pt.rows_per_sec > 0.0
        assert pt.p95_ms >= pt.p50_ms > 0.0


def test_isolated_mlflow_sqlite_provenance_and_no_stray_root_artifacts(
    sdc_t02_s17_results: dict[str, Any], sdc_t02_s17_station_dir: Path
) -> None:
    prov = sdc_t02_s17_results["report"].provenance

    assert len(prov.dataset_sha256) == 64
    assert len(prov.environment_sha256) == 64
    assert len(prov.onnx_artifact_sha256) == 64
    assert prov.mlflow_run_status == "FINISHED"
    assert prov.artifact_verified is True
    assert "float32" in prov.signature_inputs

    # Confirm zero stray mlruns/ or mlflow.db created inside station or repo root
    repo_root = sdc_t02_s17_station_dir.parents[3]
    assert not (sdc_t02_s17_station_dir / "mlruns").exists()
    assert not (sdc_t02_s17_station_dir / "mlflow.db").exists()
    assert not (repo_root / "mlruns").exists()
    assert not (repo_root / "mlflow.db").exists()


def test_cli_figure_export_and_json_output(
    sdc_t02_s17_station_dir: Path, tmp_path: Path
) -> None:
    out_png = tmp_path / "station17_diag.png"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["LOKY_MAX_CPU_COUNT"] = "1"

    proc = subprocess.run(
        [
            sys.executable,
            str(sdc_t02_s17_station_dir / "examples" / "modular_ml_pipeline.py"),
            "--out",
            str(out_png),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_png.is_file() and out_png.stat().st_size > 10_000
    assert not (tmp_path / "mlruns").exists()
    assert not (tmp_path / "mlflow.db").exists()
