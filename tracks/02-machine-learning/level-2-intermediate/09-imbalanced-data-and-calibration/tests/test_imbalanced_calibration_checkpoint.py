"""Proof-of-Build Checkpoint tests for Track 02 / Station 09 (Imbalanced Data & Calibration)."""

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


def test_dataset_prevalence_and_prior_shift_distortion(
    sdc_t02_s09_mod: Any, sdc_t02_s09_benchmark: dict[str, Any]
) -> None:
    ds = sdc_t02_s09_benchmark["dataset_summary"]
    ps = sdc_t02_s09_benchmark["prior_shift_audit"]

    # Strict ~2% minority-class prevalence agreement across code, README & locked test split
    assert ds["n_total"] == 4000
    assert 0.015 <= ds["overall_prevalence"] <= 0.026
    assert 0.015 <= ds["test_prevalence"] <= 0.026
    assert ds["n_train"] + ds["n_val"] + ds["n_test"] == ds["n_total"]

    # Theoretical prior-shift log-odds bias for ~2% -> 50% is ~+3.89; empirical shift must be strongly positive
    assert ps["theoretical_log_odds_shift"] > 3.4
    assert ps["empirical_smote_log_odds_shift"] > 1.5
    assert ps["empirical_weighted_log_odds_shift"] > 1.5

    with pytest.raises(ValidationError):
        sdc_t02_s09_mod.ImbalancedCalibrationConfig(target_prevalence=0.50)
    with pytest.raises(ValidationError):
        sdc_t02_s09_mod.ImbalancedCalibrationConfig(cost_fn=0.5)


def test_calibration_brier_decomposition_and_ece_improvement(
    sdc_t02_s09_benchmark: dict[str, Any],
) -> None:
    tm = sdc_t02_s09_benchmark["test_metrics"]

    # Exact Murphy Brier decomposition identity (Reliability - Resolution + Uncertainty) holds for all models
    for metrics in tm.values():
        bd = metrics["brier_decomp"]
        assert bd["murphy_identity_error"] < 1e-12
        assert bd["reliability"] >= 0.0
        assert bd["resolution"] >= 0.0
        assert bd["uncertainty"] > 0.0

    # Platt calibration dramatically repairs Brier & ECE distorted by class_weight="balanced" and SMOTE 50/50
    platt_brier = tm["calibrated_platt"]["brier_decomp"]["brier_score"]
    platt_ece = tm["calibrated_platt"]["ece"]
    weighted_brier = tm["class_weight_balanced"]["brier_decomp"]["brier_score"]
    weighted_ece = tm["class_weight_balanced"]["ece"]
    smote_brier = tm["oversampled_50_50"]["brier_decomp"]["brier_score"]
    smote_ece = tm["oversampled_50_50"]["ece"]

    assert platt_brier < weighted_brier
    assert platt_brier < smote_brier
    assert platt_ece < weighted_ece
    assert platt_ece < smote_ece
    assert platt_ece < 0.025
    # Calibrated mean predicted probability aligns closely with the ~2% true test prevalence
    assert abs(tm["calibrated_platt"]["mean_pred_prob"] - sdc_t02_s09_benchmark["dataset_summary"]["test_prevalence"]) < 0.015


def test_tuned_threshold_classifier_cv_reduces_locked_test_cost(
    sdc_t02_s09_benchmark: dict[str, Any],
) -> None:
    to = sdc_t02_s09_benchmark["threshold_optimization"]

    # TunedThresholdClassifierCV selects threshold far below 0.50 on train_val and slashes locked-test business cost
    assert to["tuned_cv_threshold"] < 0.30
    assert to["tuned_cv_test_cost"] < to["default_050_test_cost"]
    assert to["cost_reduction_pct"] > 20.0
    assert len(to["cost_curve"]) == 60


def test_calibration_figure_and_cli_out_export(
    sdc_t02_s09_mod: Any,
    sdc_t02_s09_benchmark: dict[str, Any],
    sdc_t02_s09_script_path: Path,
    tmp_path: Path,
) -> None:
    fig, axes = sdc_t02_s09_mod.build_calibration_figure(sdc_t02_s09_benchmark, dpi=100)
    try:
        ax_rel, ax_cost, ax_brier = axes
        assert "Reliability" in ax_rel.get_title()
        assert "Cost vs Threshold" in ax_cost.get_title()
        assert "Calibration Error" in ax_brier.get_title()
        assert not ax_rel.spines["top"].get_visible()
        assert not ax_brier.spines["right"].get_visible()
    finally:
        plt.close(fig)

    out_png = tmp_path / "imbalanced_calibration_diag.png"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, str(sdc_t02_s09_script_path), "--out", str(out_png), "--dpi", "100"],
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

    station_dir = sdc_t02_s09_script_path.parent.parent
    before_pngs = set(station_dir.rglob("*.png"))
    assert sdc_t02_s09_mod.main([]) == 0
    assert set(station_dir.rglob("*.png")) == before_pngs
