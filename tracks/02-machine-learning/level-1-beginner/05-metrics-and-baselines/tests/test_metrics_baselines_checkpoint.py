"""Proof-of-Build Checkpoint tests for Track 02 / Station 05 (Metrics & Baselines)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pytest
from pydantic import ValidationError

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_imbalanced_dummy_accuracy_trap_and_trained_model_superiority(sdc_t02_s05_metrics_mod: Any) -> None:
    results = sdc_t02_s05_metrics_mod.run_metrics_and_baselines_benchmark(seed=42)

    # Realistic ~5% positive rate across ~1,200 rows
    assert results["n_samples"] == 1200
    pos_rate = results["positive_rates"]["test"]
    assert 0.03 <= pos_rate <= 0.08

    metrics = results["test_metrics_default"]
    dummy_mf = metrics["dummy_most_frequent"]
    dummy_st = metrics["dummy_stratified"]
    lr = metrics["logistic_pipeline"]
    hgb = metrics["hgb_pipeline"]

    # Most-frequent Dummy gets ~95% accuracy yet has MCC=0, F1=0, and PR-AUC == prevalence
    assert dummy_mf["accuracy"] >= 0.92
    assert dummy_mf["f1"] == 0.0
    assert dummy_mf["mcc"] == 0.0
    assert abs(dummy_mf["pr_auc"] - pos_rate) < 1e-9

    # Stratified Dummy also stays near no-skill ROC-AUC and low PR-AUC
    assert dummy_st["pr_auc"] < 0.20

    # Both trained pipelines crush Dummy on PR-AUC, ROC-AUC, LogLoss, Brier, and MCC
    for trained in (lr, hgb):
        assert trained["pr_auc"] > dummy_mf["pr_auc"] * 6.0
        assert trained["roc_auc"] > 0.88
        assert trained["log_loss"] < dummy_mf["log_loss"]
        assert trained["brier_score"] < dummy_mf["brier_score"]
        assert trained["mcc"] > 0.35


def test_validation_tuned_cost_matrix_threshold_saves_money_on_locked_test(sdc_t02_s05_metrics_mod: Any) -> None:
    results = sdc_t02_s05_metrics_mod.run_metrics_and_baselines_benchmark(seed=42)
    contract = results["cost_contract"]

    # Theoretical Bayes threshold for C_FP=15, C_FN=300 is 15/315 ~ 0.0476
    assert abs(contract.bayes_optimal_threshold() - (15.0 / 315.0)) < 1e-9

    for model_name in ("logistic_pipeline", "hgb_pipeline"):
        ct = results["cost_tuning"][model_name]
        # Asymmetric FN >> FP pushes optimal validation threshold well below naive 0.50
        assert 0.01 <= ct["tau_star"] < 0.35
        # Strictly positive financial savings on the LOCKED test split vs both Dummy and naive 0.50
        assert ct["savings_vs_dummy_sar"] > 1_000.0
        assert ct["savings_vs_default_05_sar"] > 200.0

    with pytest.raises(ValidationError):
        sdc_t02_s05_metrics_mod.CostMatrixContract(fp_cost_sar=-10.0, fn_cost_sar=300.0)
    with pytest.raises(ValidationError):
        sdc_t02_s05_metrics_mod.CostMatrixContract(fp_cost_sar=15.0, fn_cost_sar=0.0)


def test_regression_baselines_and_wmape_stability(sdc_t02_s05_metrics_mod: Any) -> None:
    reg = sdc_t02_s05_metrics_mod.benchmark_regression_baselines(seed=42)
    assert reg["dummy_mean"]["r2"] <= 0.05
    assert reg["dummy_median"]["r2"] <= 0.05
    assert reg["ridge_pipeline"]["r2"] > 0.78
    assert reg["ridge_pipeline"]["mae"] < reg["dummy_median"]["mae"] * 0.45
    assert reg["ridge_pipeline"]["wmape"] < reg["dummy_mean"]["wmape"] * 0.50

    # Verify wMAPE remains finite when individual targets include exact zeros
    y_true = np.array([0.0, 10.0, 30.0, 60.0])
    y_pred = np.array([2.0, 12.0, 27.0, 57.0])
    val = sdc_t02_s05_metrics_mod.wmape_score(y_true, y_pred)
    assert abs(val - 0.10) < 1e-9


def test_metrics_diagnostic_figure_and_cli_out_export(
    sdc_t02_s05_metrics_mod: Any, sdc_t02_s05_script_path: Path, tmp_path: Path
) -> None:
    results = sdc_t02_s05_metrics_mod.run_metrics_and_baselines_benchmark(seed=42)
    fig, (ax_pr, ax_roc, ax_cost) = sdc_t02_s05_metrics_mod.build_metrics_baselines_figure(results, dpi=100)
    try:
        assert "PR Curve" in ax_pr.get_title()
        assert "ROC Curve" in ax_roc.get_title()
        assert "Cost-Matrix" in ax_cost.get_title()
        assert not ax_pr.spines["top"].get_visible()
        assert not ax_cost.spines["right"].get_visible()
    finally:
        plt.close(fig)

    out_png = tmp_path / "metrics_baselines_diag.png"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, str(sdc_t02_s05_script_path), "--out", str(out_png), "--dpi", "100"],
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

    station_dir = sdc_t02_s05_script_path.parent.parent
    before_pngs = set(station_dir.rglob("*.png"))
    assert sdc_t02_s05_metrics_mod.main([]) == 0
    assert set(station_dir.rglob("*.png")) == before_pngs
