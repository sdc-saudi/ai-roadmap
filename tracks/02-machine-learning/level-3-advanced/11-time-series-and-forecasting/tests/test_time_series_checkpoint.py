"""Proof-of-Build Checkpoint tests for Track 02 / Station 11 (Time Series & Forecasting)."""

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


def test_panel_schema_and_zero_future_leakage_invariant(
    sdc_t02_s11_mod: Any, sdc_t02_s11_benchmark: dict[str, Any]
) -> None:
    ps = sdc_t02_s11_benchmark["panel_summary"]
    la = sdc_t02_s11_benchmark["leakage_audit"]

    assert ps["n_series"] == 12
    assert ps["n_days"] == 240
    assert ps["n_rows"] == 2880
    assert len(ps["cutoffs"]) == 4
    assert ps["cutoffs"] == sorted(ps["cutoffs"])

    # Strict perturbation audit: mutating future y by +10,000 produces 0.0 change in causal features
    assert la["zero_leakage_verified"] is True
    assert la["max_abs_feature_diff"] == 0.0
    assert la["checked_rows"] > 2000

    with pytest.raises(ValidationError):
        sdc_t02_s11_mod.ForecastConfig(n_series=1)
    with pytest.raises(ValidationError):
        sdc_t02_s11_mod.ForecastConfig(horizon=2)


def test_true_hyndman_mase_distinct_from_relmae_and_exact(
    sdc_t02_s11_mod: Any, sdc_t02_s11_benchmark: dict[str, Any]
) -> None:
    # Exact analytical verification of Hyndman MASE formula
    y_train = np.array([10.0, 20.0, 12.0, 24.0, 14.0, 28.0], dtype=float)
    # m=2 in-sample seasonal diffs: |12-10|=2, |24-20|=4, |14-12|=2, |28-24|=4 -> mean scale = 3.0
    y_true = np.array([16.0, 32.0], dtype=float)
    y_pred = np.array([13.0, 29.0], dtype=float)  # forecast MAE = 3.0 -> MASE = 1.0
    assert abs(sdc_t02_s11_mod.hyndman_mase(y_train, y_true, y_pred, season_length=2) - 1.0) < 1e-12

    # Confirm SeasonalNaive out-of-sample Hyndman MASE is NOT identically 1.0 (unlike mislabeled RelMAE)
    audit = sdc_t02_s11_benchmark["mase_vs_relmae_audit"]
    assert audit["differs_from_relmae"] is True


def test_global_lightgbm_beats_baselines_and_probabilistic_quantiles(
    sdc_t02_s11_benchmark: dict[str, Any],
) -> None:
    models = sdc_t02_s11_benchmark["models"]
    prob = sdc_t02_s11_benchmark["probabilistic"]

    sn_mase = models["SeasonalNaive"]["mean_mase"]
    hw_mase = models["HoltWinters"]["mean_mase"]
    lgb_mase = models["GlobalLightGBM"]["mean_mase"]

    assert lgb_mase < hw_mase < sn_mase
    assert lgb_mase < 0.65
    assert models["GlobalLightGBM"]["mean_smape"] < models["HoltWinters"]["mean_smape"]

    # Quantile LightGBM beats naive Gaussian intervals on pinball loss and hits reasonable 80% coverage
    assert prob["mean_pinball_lgb"] < prob["mean_pinball_naive"] * 0.65
    assert 0.65 <= prob["interval_80_coverage"] <= 0.92


def test_forecasting_figure_and_cli_out_export(
    sdc_t02_s11_mod: Any,
    sdc_t02_s11_benchmark: dict[str, Any],
    sdc_t02_s11_script_path: Path,
    tmp_path: Path,
) -> None:
    fig, axes = sdc_t02_s11_mod.build_forecasting_figure(sdc_t02_s11_benchmark, dpi=100)
    try:
        ax_fan, ax_folds, ax_series = axes
        assert "Interval Fan" in ax_fan.get_title()
        assert "Hyndman MASE" in ax_folds.get_title()
        assert "Per-Series" in ax_series.get_title()
        assert not ax_fan.spines["top"].get_visible()
        assert not ax_series.spines["right"].get_visible()
    finally:
        plt.close(fig)

    out_png = tmp_path / "forecasting_diag.png"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, str(sdc_t02_s11_script_path), "--out", str(out_png), "--dpi", "100"],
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

    station_dir = sdc_t02_s11_script_path.parent.parent
    before_pngs = set(station_dir.rglob("*.png"))
    assert sdc_t02_s11_mod.main([]) == 0
    assert set(station_dir.rglob("*.png")) == before_pngs
