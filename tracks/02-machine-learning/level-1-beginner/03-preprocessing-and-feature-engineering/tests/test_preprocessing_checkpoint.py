"""Proof-of-Build Checkpoint tests for Track 02 / Station 03 (Preprocessing & Feature Engineering)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_mnar_missingness_diagnostic_and_indicator_rescue(sdc_t02_s03_prep_mod: Any) -> None:
    df = sdc_t02_s03_prep_mod.generate_messy_fintech_dataset(n_samples=960, seed=42)
    assert len(df) == 960
    miss = sdc_t02_s03_prep_mod.benchmark_missingness_mechanisms(df, seed=42)

    # MNAR missingness correlates strongly with target, unlike MCAR
    assert miss["mnar_target_abs_corr"] > 0.30
    assert miss["mcar_target_abs_corr"] < 0.12
    assert miss["mar_tenure_abs_corr"] > 0.25

    # Adding missingness indicator dramatically rescues MNAR predictive AUC
    assert miss["mnar_auc_with_indicator"] > miss["mnar_auc_without_indicator"] + 0.12


def test_cross_fitted_target_encoder_eliminates_in_fold_overfitting_gap(sdc_t02_s03_prep_mod: Any) -> None:
    df = sdc_t02_s03_prep_mod.generate_messy_fintech_dataset(n_samples=960, seed=42)
    te = sdc_t02_s03_prep_mod.benchmark_target_encoding_leakage(df, seed=42)

    # Naive in-fold encoder severely overfits train vs val and degrades validation AUC
    assert te["naive_overfit_gap"] > 0.18
    assert te["oof_overfit_gap"] < 0.08
    assert te["oof_val_auc"] > te["naive_val_auc"] + 0.10


def test_robust_scaler_outlier_resilience_and_periodic_spline_continuity(sdc_t02_s03_prep_mod: Any) -> None:
    df = sdc_t02_s03_prep_mod.generate_messy_fintech_dataset(n_samples=960, seed=42)

    sc = sdc_t02_s03_prep_mod.benchmark_outlier_scaling(df)
    assert sc["robust_normal_iqr"] > 0.80
    assert sc["standard_normal_iqr"] < 0.10
    assert sc["iqr_preservation_ratio"] > 10.0

    cyc = sdc_t02_s03_prep_mod.benchmark_cyclical_encoding(df, seed=42)
    # Periodic SplineTransformer guarantees exact wraparound f(0.0) == f(24.0)
    assert cyc["spline_wraparound_diff"] < 1e-9
    # Beats raw linear hour and single-harmonic sin/cos on dual-peak midnight-wraparound risk
    assert cyc["aucs"]["periodic_spline"] > cyc["aucs"]["raw_linear"] + 0.12
    assert cyc["aucs"]["periodic_spline"] > cyc["aucs"]["sin_cos"] + 0.04


def test_full_column_transformer_pipeline_handles_unseen_categories_and_all_nans(sdc_t02_s03_prep_mod: Any) -> None:
    results = sdc_t02_s03_prep_mod.run_preprocessing_benchmark(seed=42)

    assert results["full_pipeline_roc_auc"] > 0.80
    assert results["full_pipeline_pr_auc"] > 0.65
    stress_probs = np.asarray(results["stress_probs"], dtype=float)
    assert np.all(np.isfinite(stress_probs))
    assert np.all((stress_probs > 0.0) & (stress_probs < 1.0))


def test_preprocessing_diagnostic_figure_and_cli_out_export(
    sdc_t02_s03_prep_mod: Any, sdc_t02_s03_script_path: Path, tmp_path: Path
) -> None:
    results = sdc_t02_s03_prep_mod.run_preprocessing_benchmark(seed=42)
    fig, (ax_cyc, ax_te) = sdc_t02_s03_prep_mod.build_preprocessing_diagnostic_figure(results, dpi=100)
    try:
        assert "SplineTransformer" in ax_cyc.get_title()
        assert "TargetEncoder" in ax_te.get_title()
        assert not ax_cyc.spines["top"].get_visible()
        assert not ax_te.spines["right"].get_visible()
    finally:
        plt.close(fig)

    out_png = tmp_path / "preprocessing_diag.png"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, str(sdc_t02_s03_script_path), "--out", str(out_png), "--dpi", "100"],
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

    station_dir = sdc_t02_s03_script_path.parent.parent
    before_pngs = set(station_dir.rglob("*.png"))
    assert sdc_t02_s03_prep_mod.main([]) == 0
    assert set(station_dir.rglob("*.png")) == before_pngs
