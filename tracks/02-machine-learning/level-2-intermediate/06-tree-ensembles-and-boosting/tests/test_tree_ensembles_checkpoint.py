"""Proof-of-Build Checkpoint tests for Track 02 / Station 06 (Tree Ensembles & Boosting)."""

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


def test_exact_newton_leaf_weight_and_split_gain_formulas(sdc_t02_s06_ensembles_mod: Any) -> None:
    y = np.array([1.0, 1.0, 0.0, 0.0])
    logits = np.zeros(4)
    g, h = sdc_t02_s06_ensembles_mod.binary_logloss_grad_hess(y, logits)

    # At logit=0, p=0.5 so g = p - y = [-0.5, -0.5, 0.5, 0.5] and h = 0.25 everywhere
    assert np.allclose(g, np.array([-0.5, -0.5, 0.5, 0.5]))
    assert np.allclose(h, np.full(4, 0.25))

    # Leaf weight for pure positive left node: G=-1.0, H=0.5, lambda=1.0 -> w* = 1.0 / 1.5
    w_left = sdc_t02_s06_ensembles_mod.exact_newton_leaf_weight(g[:2], h[:2], reg_lambda=1.0)
    assert abs(w_left - (1.0 / 1.5)) < 1e-12

    # Exact regularized split gain separating pure classes: G_L=-1, H_L=0.5; G_R=+1, H_R=0.5; G_tot=0
    gain = sdc_t02_s06_ensembles_mod.exact_split_gain(
        g[:2], h[:2], g[2:], h[2:], reg_lambda=1.0, gamma=0.1
    )
    expected_gain = 0.5 * ((1.0 / 1.5) + (1.0 / 1.5) - 0.0) - 0.1
    assert abs(gain - expected_gain) < 1e-12
    assert gain > 0.5

    # Invalid Pydantic contract values must fail fast
    with pytest.raises(ValidationError):
        sdc_t02_s06_ensembles_mod.GBDTNewtonConfig(reg_lambda=0.0)
    with pytest.raises(ValidationError):
        sdc_t02_s06_ensembles_mod.GBDTNewtonConfig(gamma=-0.2)


def test_newton_gbdt_convergence_and_bagging_vs_boosting_early_stopping(
    sdc_t02_s06_benchmark: dict[str, Any],
) -> None:
    results = sdc_t02_s06_benchmark
    assert results["n_samples"] == 1500

    # 1) Exact 2nd-order Newton GBDT converges monotonically on train and improves val log-loss
    nc = results["newton_core"]
    tr_hist = nc["train_logloss_history"]
    va_hist = nc["val_logloss_history"]
    assert nc["root_split_gains"][0] > 5.0
    assert tr_hist[-1] < tr_hist[0] - 0.12
    assert va_hist[-1] < va_hist[0] - 0.08
    # Every single Newton step strictly decreases training log-loss
    assert all(tr_hist[i + 1] <= tr_hist[i] + 1e-9 for i in range(len(tr_hist) - 1))

    # 2) Ensembles decisively beat single deep tree on locked test set
    tm = results["test_metrics"]
    for ens in ("exact_newton_gbdt", "random_forest", "hist_gradient_boosting", "lightgbm_early_stopped"):
        assert tm[ens]["log_loss"] < tm["single_tree_deep"]["log_loss"] - 0.15
        assert tm[ens]["roc_auc"] > tm["single_tree_deep"]["roc_auc"] + 0.05

    # 3) Bagging (RandomForest) stabilizes variance as trees grow (final val <= initial 10-tree val)
    c = results["curves"]
    assert c["rf_val_logloss"][-1] < c["rf_val_logloss"][0]

    # 4) LightGBM early stopping stops before max iterations and prevents tail overfitting
    best_it = c["lgb_best_iteration"]
    assert 10 <= best_it < c["lgb_total_iterations"] - 30
    assert c["lgb_val_logloss"][best_it - 1] < c["lgb_val_logloss"][-1] - 0.02
    assert tm["lightgbm_early_stopped"]["log_loss"] < tm["lightgbm_unstopped"]["log_loss"]


def test_tree_ensembles_figure_and_cli_out_export(
    sdc_t02_s06_ensembles_mod: Any,
    sdc_t02_s06_benchmark: dict[str, Any],
    sdc_t02_s06_script_path: Path,
    tmp_path: Path,
) -> None:
    results = sdc_t02_s06_benchmark
    fig, (ax_newton, ax_curves) = sdc_t02_s06_ensembles_mod.build_tree_ensembles_figure(results, dpi=100)
    try:
        assert "Newton GBDT" in ax_newton.get_title()
        assert "Early Stopping" in ax_curves.get_title()
        assert not ax_newton.spines["top"].get_visible()
        assert not ax_curves.spines["right"].get_visible()
    finally:
        plt.close(fig)

    out_png = tmp_path / "tree_ensembles_diag.png"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, str(sdc_t02_s06_script_path), "--out", str(out_png), "--dpi", "100"],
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

    station_dir = sdc_t02_s06_script_path.parent.parent
    before_pngs = set(station_dir.rglob("*.png"))
    assert sdc_t02_s06_ensembles_mod.main([]) == 0
    assert set(station_dir.rglob("*.png")) == before_pngs
