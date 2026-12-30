"""Proof-of-Build Checkpoint tests for Track 02 / Station 10 (Explainability & Error Analysis)."""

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


def test_exact_treeshap_additivity_and_pred_contrib_parity(
    sdc_t02_s10_mod: Any, sdc_t02_s10_suite: dict[str, Any]
) -> None:
    ts = sdc_t02_s10_suite["treeshap"]

    # Real LightGBM achieves strong held-out discrimination
    assert sdc_t02_s10_suite["test_roc_auc"] > 0.85

    # Exact Shapley additivity (phi_0 + sum(phi_i) == f(x)) holds within < 1e-5 on every test row
    assert ts["max_additivity_error"] < 1e-5
    assert ts["max_pred_contrib_diff"] < 1e-5
    assert ts["local_case"]["sum_check_error"] < 1e-5

    # Pure noise feature sits at the very bottom of global TreeSHAP ranking
    ranking = ts["global_ranking"]
    assert ranking[-1]["feature"] == "pure_noise_feature"
    assert ranking[0]["mean_abs_shap"] > 4.0 * ranking[-1]["mean_abs_shap"]

    with pytest.raises(ValidationError):
        sdc_t02_s10_mod.ExplainabilityConfig(n_samples=100)
    with pytest.raises(ValidationError):
        sdc_t02_s10_mod.ExplainabilityConfig(n_perm_repeats=1)


def test_permutation_collinearity_dilution_trap(
    sdc_t02_s10_suite: dict[str, Any],
) -> None:
    pa = sdc_t02_s10_suite["permutation_audit"]

    # Dataset enforces strong collinearity r > 0.92 between utilization & revolving balance
    assert pa["collinear_pearson_r"] > 0.92
    # Permuting both collinear features jointly reveals far more importance than single-feature dilution
    assert pa["grouped_collinear_importance_mean"] > pa["single_collinear_sum"] * 1.30
    assert pa["grouped_collinear_importance_mean"] > pa["single_collinear_max"] * 2.0
    # Pure noise feature has near-zero held-out permutation importance
    assert abs(pa["single_feature_importance"]["pure_noise_feature"]["mean"]) < 0.015


def test_pdp_ice_heterogeneity_and_subgroup_error_slicing(
    sdc_t02_s10_suite: dict[str, Any],
) -> None:
    pi = sdc_t02_s10_suite["pdp_ice"]
    es = sdc_t02_s10_suite["error_slicing"]

    # ICE exposes genuine opposing positive & negative slopes hidden by flat average PDP
    assert pi["ice_positive_slope_frac"] > 0.20
    assert pi["ice_negative_slope_frac"] > 0.30
    assert pi["ice_delta_std"] > 0.15

    # Automated subgroup error slicer flags new_thin_file as worst cohort with significantly higher FNR
    assert es["worst_cohort"]["slice_name"] == "new_thin_file"
    assert es["fnr_gap_worst_vs_best"] > 0.10
    assert len(es["slices"]) == 7  # 3 segments + 4 utilization quartiles


def test_explainability_figure_and_cli_out_export(
    sdc_t02_s10_mod: Any,
    sdc_t02_s10_suite: dict[str, Any],
    sdc_t02_s10_script_path: Path,
    tmp_path: Path,
) -> None:
    fig, axes = sdc_t02_s10_mod.build_explainability_figure(sdc_t02_s10_suite, dpi=100)
    try:
        ax_global, ax_local, ax_pdp, ax_slice = axes.ravel()
        assert "TreeSHAP" in ax_global.get_title()
        assert "Local TreeSHAP" in ax_local.get_title()
        assert "PDP vs ICE" in ax_pdp.get_title()
        assert "Subgroup Error Slicing" in ax_slice.get_title()
        assert not ax_global.spines["top"].get_visible()
        assert not ax_slice.spines["right"].get_visible()
    finally:
        plt.close(fig)

    out_png = tmp_path / "explainability_diag.png"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, str(sdc_t02_s10_script_path), "--out", str(out_png), "--dpi", "100"],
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

    station_dir = sdc_t02_s10_script_path.parent.parent
    before_pngs = set(station_dir.rglob("*.png"))
    assert sdc_t02_s10_mod.main([]) == 0
    assert set(station_dir.rglob("*.png")) == before_pngs
