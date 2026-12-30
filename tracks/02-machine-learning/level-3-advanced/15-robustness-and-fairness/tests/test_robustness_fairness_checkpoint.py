"""Proof-of-Build Checkpoint tests for Track 02 / Station 15 (Robustness & Fairness)."""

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


def test_strict_train_cal_test_split_and_config_validation(
    sdc_t02_s15_mod: Any, sdc_t02_s15_benchmark: dict[str, Any]
) -> None:
    sa = sdc_t02_s15_benchmark["split_audit"]
    assert sa["zero_leakage"] is True
    assert sa["n_train"] == 1500
    assert sa["n_cal"] == 750
    assert sa["n_test"] == 750
    assert sa["total_rows"] == 3000

    # Unequal base rates trigger Kleinberg-Chouldechova impossibility trade-off
    br = sa["test_group_base_rates"]
    assert abs(br["Group_A"] - br["Group_B"]) > 0.15

    with pytest.raises(ValidationError):
        sdc_t02_s15_mod.FairnessRobustnessConfig(train_frac=0.90)
    with pytest.raises(ValidationError):
        sdc_t02_s15_mod.FairnessRobustnessConfig(n_samples=200)


def test_fairlearn_threshold_optimizer_reduces_eod_and_reveals_impossibility_tradeoff(
    sdc_t02_s15_benchmark: dict[str, Any],
) -> None:
    raw = sdc_t02_s15_benchmark["fairness"]["lgbm_unmitigated"]
    mit = sdc_t02_s15_benchmark["fairness"]["lgbm_threshold_optimizer"]
    lr = sdc_t02_s15_benchmark["fairness"]["logreg_unmitigated"]

    # Unawareness fails: even without protected column, proxies create large EOD & DPD gaps on test
    assert raw["equalized_odds_diff"] > 0.15
    assert raw["demographic_parity_diff"] > 0.20
    assert lr["pr_auc"] > 0.80

    # ThresholdOptimizer fit strictly on `cal` slashes Equalized Odds gap on locked `test` with minimal accuracy cost
    assert mit["equalized_odds_diff"] < 0.08
    assert mit["equalized_odds_diff"] < raw["equalized_odds_diff"] * 0.45
    assert raw["overall_accuracy"] - mit["overall_accuracy"] < 0.05

    # Kleinberg-Chouldechova trade-off: enforcing Equalized Odds under unequal base rates widens PPV gap
    assert mit["ppv_gap"] > raw["ppv_gap"]


def test_robustness_stress_suite_noise_shift_and_missingness(
    sdc_t02_s15_benchmark: dict[str, Any],
) -> None:
    rob = sdc_t02_s15_benchmark["robustness"]
    for m_name in ("LGBMClassifier", "LogisticRegression"):
        m = rob[m_name]
        # Flip rate rises monotonically with Gaussian perturbation noise
        flips = [r["flip_rate"] for r in m["noise_sweep"]]
        assert flips[0] == 0.0
        assert flips[-1] > flips[1] > 0.0

        # 30% missingness causes measurable PR-AUC degradation vs clean test
        miss_pr = [r["pr_auc"] for r in m["missingness_sweep"]]
        assert miss_pr[0] > miss_pr[-1]
        assert miss_pr[-1] > 0.70

        # Covariate shift induces non-zero prediction flips
        assert m["covariate_shift"]["flip_rate"] > 0.05


def test_fairness_figure_and_cli_out_export(
    sdc_t02_s15_mod: Any,
    sdc_t02_s15_benchmark: dict[str, Any],
    sdc_t02_s15_script_path: Path,
    tmp_path: Path,
) -> None:
    fig, axes = sdc_t02_s15_mod.build_fairness_robustness_figure(sdc_t02_s15_benchmark, dpi=100)
    try:
        ax_fair, ax_noise, ax_shift = axes
        assert "MetricFrame" in ax_fair.get_title()
        assert "Gaussian Noise" in ax_noise.get_title()
        assert "Missingness" in ax_shift.get_title()
        assert not ax_fair.spines["top"].get_visible()
        assert not ax_shift.spines["right"].get_visible()
    finally:
        plt.close(fig)

    out_png = tmp_path / "fairness_diag.png"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, str(sdc_t02_s15_script_path), "--out", str(out_png), "--dpi", "100"],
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

    station_dir = sdc_t02_s15_script_path.parent.parent
    before_pngs = set(station_dir.rglob("*.png"))
    assert sdc_t02_s15_mod.main([]) == 0
    assert set(station_dir.rglob("*.png")) == before_pngs
