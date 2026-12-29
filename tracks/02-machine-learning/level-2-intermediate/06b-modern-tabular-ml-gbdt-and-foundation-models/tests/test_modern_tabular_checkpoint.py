"""Proof-of-Build Checkpoint tests for Track 02 / Station 06b (Modern Tabular ML: GBDTs & Foundation Models)."""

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


def test_fisher_categorical_sort_and_native_vs_ohe(
    sdc_t02_s06b_tabular_mod: Any, sdc_t02_s06b_playbook: dict[str, Any]
) -> None:
    # Verify exact Fisher sort statistic G_k / (H_k + lambda)
    cats = np.array(["A", "A", "B", "B", "C", "C"])
    g = np.array([0.8, 0.6, -0.7, -0.5, 0.1, -0.1])
    h = np.full(6, 0.25)
    sorted_scores = sdc_t02_s06b_tabular_mod.fisher_category_sort_scores(cats, g, h, reg_lambda=1.0)
    assert [c for c, _ in sorted_scores] == ["B", "C", "A"]
    assert abs(sorted_scores[0][1] - (-1.2 / 1.5)) < 1e-12
    assert abs(sorted_scores[-1][1] - (1.4 / 1.5)) < 1e-12

    cat_res = sdc_t02_s06b_playbook["categorical"]
    # Native categorical avoids feature explosion (>100 OHE cols -> 5 cols) and matches/beats PR-AUC
    assert cat_res["ohe"]["n_features"] > 100
    assert cat_res["native_categorical"]["n_features"] == 5
    assert cat_res["native_categorical"]["pr_auc"] >= cat_res["ohe"]["pr_auc"]
    assert cat_res["native_categorical"]["pr_auc"] > 0.72


def test_native_nan_routing_beats_destructive_mean_imputation(
    sdc_t02_s06b_playbook: dict[str, Any],
) -> None:
    nan_res = sdc_t02_s06b_playbook["mnar_nan"]
    assert 0.20 <= nan_res["missing_rate"] <= 0.60
    # Both native NaN routers decisively outperform destructive median/mean imputation under MNAR missingness
    assert nan_res["native_nan_lgbm"]["pr_auc"] > nan_res["mean_imputed_lgbm"]["pr_auc"] + 0.03
    assert nan_res["native_nan_hgb"]["pr_auc"] > nan_res["mean_imputed_lgbm"]["pr_auc"] + 0.03
    assert nan_res["native_nan_lgbm"]["log_loss"] < nan_res["mean_imputed_lgbm"]["log_loss"] - 0.02


def test_monotonic_constraints_guarantee_zero_violations(
    sdc_t02_s06b_playbook: dict[str, Any],
) -> None:
    mono = sdc_t02_s06b_playbook["monotonic"]
    # Unconstrained tree exhibits non-monotonic inversions; constrained tree achieves MATHEMATICAL ZERO
    assert mono["unconstrained"]["violations"] > 0
    assert mono["constrained"]["violations"] == 0
    assert mono["constrained"]["grid_violations"] == 0
    assert mono["constrained"]["roc_auc"] > 0.80


def test_sample_efficiency_and_tabpfn_regime_policy(
    sdc_t02_s06b_tabular_mod: Any, sdc_t02_s06b_playbook: dict[str, Any]
) -> None:
    se = sdc_t02_s06b_playbook["sample_efficiency"]
    assert se["sizes"] == [120, 300, 800, 2000]
    recs = se["records"]
    # GBDT performance improves strongly with sample scale (N=2000 vs N=120) and overtakes linear model at scale
    assert recs[-1]["lgbm_pr_auc"] > recs[0]["lgbm_pr_auc"] + 0.08
    assert recs[-1]["lgbm_pr_auc"] > recs[-1]["logistic_pr_auc"] + 0.04

    # Policy hard boundaries
    Req = sdc_t02_s06b_tabular_mod.TabPFNRegimeRequest
    rec_small = sdc_t02_s06b_tabular_mod.recommend_tabular_engine(
        Req(n_rows=1500, n_features=40, latency_sla_ms=100.0, has_gpu=True)
    )
    assert rec_small.use_tabular_foundation_model is True
    assert rec_small.recommended_engine == "TabPFN-v2"

    rec_large = sdc_t02_s06b_tabular_mod.recommend_tabular_engine(
        Req(n_rows=120_000, n_features=60, latency_sla_ms=2.0, has_gpu=False, requires_extrapolation=True)
    )
    assert rec_large.use_tabular_foundation_model is False
    assert rec_large.recommended_engine == "LightGBM"
    assert len(rec_large.rejection_reasons) >= 3

    with pytest.raises(ValidationError):
        Req(n_rows=5, n_features=10, latency_sla_ms=50.0)


def test_modern_tabular_figure_and_cli_out_export(
    sdc_t02_s06b_tabular_mod: Any,
    sdc_t02_s06b_playbook: dict[str, Any],
    sdc_t02_s06b_script_path: Path,
    tmp_path: Path,
) -> None:
    res = sdc_t02_s06b_playbook
    fig, (ax_mono, ax_regime) = sdc_t02_s06b_tabular_mod.build_modern_tabular_figure(res, dpi=100)
    try:
        assert "Monotonic" in ax_mono.get_title()
        assert "Sample-Efficiency" in ax_regime.get_title()
        assert not ax_mono.spines["top"].get_visible()
        assert not ax_regime.spines["right"].get_visible()
    finally:
        plt.close(fig)

    out_png = tmp_path / "modern_tabular_diag.png"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, str(sdc_t02_s06b_script_path), "--out", str(out_png), "--dpi", "100"],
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

    station_dir = sdc_t02_s06b_script_path.parent.parent
    before_pngs = set(station_dir.rglob("*.png"))
    assert sdc_t02_s06b_tabular_mod.main([]) == 0
    assert set(station_dir.rglob("*.png")) == before_pngs
