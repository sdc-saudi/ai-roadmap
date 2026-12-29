"""Proof-of-Build Checkpoint tests for Track 02 / Station 04 (Regression & Classification)."""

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


def test_gradcheck_and_regularized_loss_history_tracking(sdc_t02_s04_reg_clf_mod: Any) -> None:
    gd = sdc_t02_s04_reg_clf_mod.run_gradcheck_and_gd_sanity(seed=42)

    # Centered finite-difference gradcheck proves analytical gradients match exact regularized objectives
    assert gd["ridge_gradcheck"]["max_rel_err"] < 1e-6
    assert gd["logistic_gradcheck"]["max_rel_err"] < 1e-6

    # Regularized loss_history strictly includes regularization penalty (not MSE/BCE only) and descends monotonically
    assert gd["ridge_monotonic"] is True
    assert gd["logistic_monotonic"] is True
    assert gd["ridge_penalty_gap"] > 0.10
    assert gd["logistic_penalty_gap"] > 0.05
    assert gd["ridge_end_loss"] < gd["ridge_start_loss"] * 0.25
    assert gd["logistic_end_loss"] < gd["logistic_start_loss"] * 0.85
    assert gd["ridge_test_r2"] > 0.90
    assert gd["logistic_test_acc"] > 0.82

    # Stronger L2 penalty shrinks learned weight norm
    assert gd["l2_strong_norm"] < gd["l2_weak_norm"] * 0.5


def test_ridge_lasso_elasticnet_pipelines_and_lasso_sparsity_path(sdc_t02_s04_reg_clf_mod: Any) -> None:
    reg = sdc_t02_s04_reg_clf_mod.benchmark_regularized_regression_and_lasso_path(seed=42)
    models = reg["models"]

    # All three regularized models achieve high generalization R2 inside StandardScaler Pipelines
    for name in ("ridge", "lasso", "elastic_net"):
        assert models[name]["test_r2"] > 0.94
        assert models[name]["signal_nonzero"] == sdc_t02_s04_reg_clf_mod.N_SIGNAL_FEATURES

    # Lasso drives irrelevant noise features to EXACT zero while Ridge keeps dense non-zero noise weights
    assert models["lasso"]["noise_zero_exact"] >= 7
    assert models["ridge"]["noise_zero_exact"] == 0
    assert models["elastic_net"]["noise_zero_exact"] >= 5

    # Along the full alpha path, high alpha drives all 10 noise features to exact zero
    assert int(reg["noise_zeros_by_alpha"][-1]) == sdc_t02_s04_reg_clf_mod.N_NOISE_FEATURES
    assert int(reg["noise_zeros_by_alpha"][0]) < int(reg["noise_zeros_by_alpha"][-1])


def test_multiclass_softmax_logistic_pipeline_and_contract(sdc_t02_s04_reg_clf_mod: Any) -> None:
    mc = sdc_t02_s04_reg_clf_mod.benchmark_multiclass_softmax_logistic(seed=42)

    assert mc["n_classes"] == 4
    assert mc["coef_shape"] == (4, 6)
    assert mc["max_prob_sum_err"] < 1e-12
    assert mc["test_accuracy"] > 0.90
    assert mc["test_macro_f1"] > 0.90
    assert mc["test_log_loss"] < 0.35

    with pytest.raises(ValidationError):
        sdc_t02_s04_reg_clf_mod.LinearModelContract(alpha=-0.5, l1_ratio=0.5, learning_rate=0.1, epochs=100)
    with pytest.raises(ValidationError):
        sdc_t02_s04_reg_clf_mod.LinearModelContract(alpha=0.1, l1_ratio=1.5, learning_rate=0.1, epochs=100)


def test_residual_heteroscedasticity_diagnostics(sdc_t02_s04_reg_clf_mod: Any) -> None:
    res = sdc_t02_s04_reg_clf_mod.benchmark_residual_heteroscedasticity(seed=42)
    homo = res["homo_stats"]
    hetero = res["hetero_stats"]

    # Homoscedastic residuals keep stable variance across fitted quartiles
    assert 0.5 < homo["top_to_bottom_var_ratio"] < 2.2
    assert abs(homo["abs_residual_fitted_corr"]) < 0.15

    # Heteroscedastic residuals exhibit strong variance inflation across fitted quartiles
    assert hetero["top_to_bottom_var_ratio"] > 5.0
    assert hetero["abs_residual_fitted_corr"] > 0.40


def test_diagnostic_figure_and_cli_out_export(
    sdc_t02_s04_reg_clf_mod: Any, sdc_t02_s04_script_path: Path, tmp_path: Path
) -> None:
    results = sdc_t02_s04_reg_clf_mod.run_regression_classification_benchmark(seed=42)
    fig, (ax_lasso, ax_resid) = sdc_t02_s04_reg_clf_mod.build_regression_classification_figure(results, dpi=100)
    try:
        assert "Lasso" in ax_lasso.get_title()
        assert "Heteroscedasticity" in ax_resid.get_title()
        assert not ax_lasso.spines["top"].get_visible()
        assert not ax_resid.spines["right"].get_visible()
    finally:
        plt.close(fig)

    out_png = tmp_path / "reg_clf_diag.png"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, str(sdc_t02_s04_script_path), "--out", str(out_png), "--dpi", "100"],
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

    station_dir = sdc_t02_s04_script_path.parent.parent
    before_pngs = set(station_dir.rglob("*.png"))
    assert sdc_t02_s04_reg_clf_mod.main([]) == 0
    assert set(station_dir.rglob("*.png")) == before_pngs
