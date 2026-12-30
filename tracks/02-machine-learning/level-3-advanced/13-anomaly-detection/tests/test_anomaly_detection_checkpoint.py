"""Proof-of-Build Checkpoint tests for Track 02 / Station 13 (Anomaly Detection)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib
import pytest
from pydantic import ValidationError

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_novelty_split_zero_leakage_and_config_validation(
    sdc_t02_s13_mod: Any, sdc_t02_s13_benchmark: dict[str, Any]
) -> None:
    sa = sdc_t02_s13_benchmark["split_audit"]
    assert sa["zero_leakage"] is True
    assert sa["train_anomaly_count"] == 0
    assert sa["total_rows"] == 2200
    assert sa["test_global_count"] >= 15
    assert sa["test_contextual_count"] >= 15
    assert 0.02 <= sa["overall_anomaly_rate"] <= 0.06

    with pytest.raises(ValidationError):
        sdc_t02_s13_mod.AnomalyLabConfig(fpr_budget=0.50)
    with pytest.raises(ValidationError):
        sdc_t02_s13_mod.AnomalyLabConfig(n_normal_train=50)


def test_contextual_residual_beats_isolation_forest_on_contextual_anomalies(
    sdc_t02_s13_benchmark: dict[str, Any],
) -> None:
    det = sdc_t02_s13_benchmark["detectors"]
    iso = det["IsolationForest"]
    lof = det["LOF (novelty=True)"]
    ee = det["EllipticEnvelope"]
    ctx = det["Contextual Residual (LGBM)"]
    hyb = det["Hybrid (LOF + Contextual)"]

    # Global detectors catch global spikes well, but IsolationForest & LOF miss contextual anomalies
    assert iso["global_recall"] >= 0.65
    assert iso["contextual_recall"] <= 0.25
    assert lof["global_recall"] >= 0.90
    assert lof["contextual_recall"] <= 0.30
    assert ee["global_recall"] >= 0.90

    # Contextual Residual (LGBM) catches contextual anomalies decisively better than IsolationForest & LOF
    assert ctx["contextual_recall"] >= 0.90
    assert ctx["contextual_recall"] > iso["contextual_recall"] + 0.60
    assert ctx["pr_auc"] > iso["pr_auc"] + 0.20

    # Hybrid fusion dominates overall PR-AUC, Precision@K, and both anomaly regimes
    assert hyb["pr_auc"] >= 0.95
    assert hyb["precision_at_k"] >= 0.92
    assert hyb["global_recall"] >= 0.90
    assert hyb["contextual_recall"] >= 0.90


def test_alert_budget_calibration_on_val_controls_false_alarms(
    sdc_t02_s13_benchmark: dict[str, Any],
) -> None:
    budget = sdc_t02_s13_benchmark["config"]["fpr_budget"]
    for name, m in sdc_t02_s13_benchmark["detectors"].items():
        assert m["val_fpr"] <= budget, f"{name} exceeded val FPR budget: {m['val_fpr']}"
        assert m["test_fpr"] <= budget + 0.02, f"{name} drifted far above FPR budget on test: {m['test_fpr']}"


def test_anomaly_figure_and_cli_out_export(
    sdc_t02_s13_mod: Any,
    sdc_t02_s13_benchmark: dict[str, Any],
    sdc_t02_s13_script_path: Path,
    tmp_path: Path,
) -> None:
    fig, axes = sdc_t02_s13_mod.build_anomaly_figure(sdc_t02_s13_benchmark, dpi=100)
    try:
        ax_pr, ax_bar, ax_bud = axes
        assert "PR Curves" in ax_pr.get_title()
        assert "Global vs Contextual" in ax_bar.get_title()
        assert "Alert-Budget" in ax_bud.get_title()
        assert not ax_pr.spines["top"].get_visible()
        assert not ax_bud.spines["right"].get_visible()
    finally:
        plt.close(fig)

    out_png = tmp_path / "anomaly_diag.png"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, str(sdc_t02_s13_script_path), "--out", str(out_png), "--dpi", "100"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_png.is_file()
    raw = out_png.read_bytes()
    assert raw.startswith(PNG_MAGIC)
    assert len(raw) > 5_000

    station_dir = sdc_t02_s13_script_path.parent.parent
    before_pngs = set(station_dir.rglob("*.png"))
    assert sdc_t02_s13_mod.main([]) == 0
    assert set(station_dir.rglob("*.png")) == before_pngs
