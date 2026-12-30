"""Proof-of-Build Checkpoint tests for Track 02 / Station 10b (Conformal Prediction)."""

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


def test_clean_splits_config_validation_and_exact_quantile(
    sdc_t02_s10b_mod: Any, sdc_t02_s10b_benchmark: dict[str, Any]
) -> None:
    sa = sdc_t02_s10b_benchmark["split_audit"]
    reg = sdc_t02_s10b_benchmark["regression"]

    assert sa["reg_zero_leakage"] is True
    assert sa["clf_zero_leakage"] is True
    assert sa["reg_n_train"] + sa["reg_n_cal"] + sa["reg_n_test"] == 3800
    assert sa["clf_n_train"] + sa["clf_n_cal"] + sa["clf_n_test"] == 3600

    # Exact finite-sample order statistic matches MAPIE v1 SplitConformalRegressor to floating-point epsilon
    assert reg["exact_vs_mapie_max_diff"] < 1e-9

    with pytest.raises(ValidationError):
        sdc_t02_s10b_mod.ConformalLabConfig(alpha=0.80)
    with pytest.raises(ValidationError):
        sdc_t02_s10b_mod.ConformalLabConfig(n_reg=100)


def test_split_conformal_vs_cqr_heteroscedastic_adaptivity(
    sdc_t02_s10b_benchmark: dict[str, Any],
) -> None:
    target = sdc_t02_s10b_benchmark["target_coverage"]
    scr = sdc_t02_s10b_benchmark["regression"]["split_conformal"]
    cqr = sdc_t02_s10b_benchmark["regression"]["cqr"]

    # Both Split Conformal and CQR achieve empirical coverage >= 1 - alpha on test
    assert scr["coverage"] >= target
    assert cqr["coverage"] >= target

    # Split Conformal uses a constant band width, while CQR adapts sharply to heteroscedasticity
    assert abs(scr["low_noise_width"] - scr["high_noise_width"]) < 1e-6
    assert cqr["low_noise_width"] < scr["low_noise_width"] * 0.72
    assert cqr["high_noise_width"] > cqr["low_noise_width"] * 1.80
    assert cqr["mean_width"] < scr["mean_width"]


def test_multiclass_lac_and_aps_prediction_sets(
    sdc_t02_s10b_benchmark: dict[str, Any],
) -> None:
    target = sdc_t02_s10b_benchmark["target_coverage"]
    clf = sdc_t02_s10b_benchmark["classification"]

    for method in ("lac", "aps"):
        m = clf[method]
        assert m["coverage"] >= target
        assert m["confident_singleton_rate"] > 0.80
        assert m["ambiguous_avg_size"] > m["confident_avg_size"] + 0.50
        assert m["ambiguous_multi_rate"] > 0.40


def test_mondrian_restores_high_noise_subgroup_coverage(
    sdc_t02_s10b_benchmark: dict[str, Any],
) -> None:
    target = sdc_t02_s10b_benchmark["target_coverage"]
    mon = sdc_t02_s10b_benchmark["mondrian"]

    # Marginal Split Conformal severely under-covers the volatile minority subgroup (group 1)
    assert mon["marginal_group_1_cov"] < target - 0.15
    assert mon["marginal_group_0_cov"] > target

    # Mondrian group-calibrated quantiles restore coverage >= 1 - alpha for BOTH subgroups
    assert mon["mondrian_group_0_cov"] >= target
    assert mon["mondrian_group_1_cov"] >= target
    assert mon["mondrian_group_1_width"] > mon["mondrian_group_0_width"] * 2.0


def test_conformal_figure_and_cli_out_export(
    sdc_t02_s10b_mod: Any,
    sdc_t02_s10b_benchmark: dict[str, Any],
    sdc_t02_s10b_script_path: Path,
    tmp_path: Path,
) -> None:
    fig, axes = sdc_t02_s10b_mod.build_conformal_figure(sdc_t02_s10b_benchmark, dpi=100)
    try:
        ax_band, ax_sets, ax_mon = axes
        assert "Split vs CQR" in ax_band.get_title()
        assert "Set-Size" in ax_sets.get_title()
        assert "Mondrian" in ax_mon.get_title()
        assert not ax_band.spines["top"].get_visible()
        assert not ax_mon.spines["right"].get_visible()
    finally:
        plt.close(fig)

    out_png = tmp_path / "conformal_diag.png"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, str(sdc_t02_s10b_script_path), "--out", str(out_png), "--dpi", "100"],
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

    station_dir = sdc_t02_s10b_script_path.parent.parent
    before_pngs = set(station_dir.rglob("*.png"))
    assert sdc_t02_s10b_mod.main([]) == 0
    assert set(station_dir.rglob("*.png")) == before_pngs
