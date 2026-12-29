"""Proof-of-Build acceptance tests for Track 02 / Level 2 Capstone (3-Model Benchmark + Optuna + Calibration + TreeSHAP)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError


def test_dataset_imbalance_and_zero_entity_leakage(
    sdc_t02_p2_pkg: Any, sdc_t02_p2_split: Any
) -> None:
    split = sdc_t02_p2_split

    # Realistic ~4% minority prevalence across ~2,000 rows with zero entity overlap
    assert len(split.y_train_val) + len(split.y_test) == 2000
    assert 0.028 <= split.overall_prevalence <= 0.055
    assert split.shared_entity_count == 0
    assert len(set(split.groups_train_val).intersection(set(split.groups_test))) == 0
    # Missing values are genuinely injected to exercise leak-free SimpleImputer
    assert int(split.X_train_val.isna().sum().sum()) > 20

    with pytest.raises(ValidationError):
        sdc_t02_p2_pkg.DatasetConfig(target_prevalence=0.50)
    with pytest.raises(ValidationError):
        sdc_t02_p2_pkg.HPOConfig(n_splits=2)


def test_identical_cv_folds_and_optuna_hpo_leaderboard(
    sdc_t02_p2_report: Any,
) -> None:
    report = sdc_t02_p2_report

    assert report.identical_folds_verified is True
    assert len(report.leaderboard) == 3
    model_names = {entry.model_name for entry in report.leaderboard}
    assert model_names == {"LogisticRegression", "RandomForest", "LightGBM_Optuna"}
    assert len({entry.fold_signature for entry in report.leaderboard}) == 1

    # Optuna selects valid LightGBM parameters and achieves strong OOF PR-AUC
    assert report.optuna_best_cv_pr_auc > 0.35
    for required_param in ("n_estimators", "learning_rate", "num_leaves", "min_child_samples", "reg_lambda"):
        assert required_param in report.optuna_best_params

    # All 3 families achieve meaningful OOF discrimination (ROC-AUC > 0.80)
    for entry in report.leaderboard:
        assert entry.oof_roc_auc > 0.80
        assert entry.oof_pr_auc > 0.25


def test_calibration_and_leak_free_threshold_tuning_on_locked_test(
    sdc_t02_p2_report: Any,
) -> None:
    report = sdc_t02_p2_report

    assert report.selected_calibration_method in {"sigmoid", "isotonic"}
    assert report.calibrated_test_brier < 0.06
    assert report.calibrated_test_ece < 0.04
    assert report.calibrated_test_roc_auc > 0.80

    # Threshold tuned strictly on train_val reduces locked-test asymmetric business cost vs default 0.50
    assert report.tuned_threshold < 0.35
    assert report.tuned_test_cost < report.default_050_test_cost
    assert report.cost_reduction_pct > 10.0


def test_treeshap_additivity_and_degraded_cohort_diagnosis(
    sdc_t02_p2_report: Any,
) -> None:
    report = sdc_t02_p2_report

    # Exact TreeSHAP additivity holds to < 1e-5 across all locked test samples
    assert report.treeshap_max_additivity_error < 1e-5
    assert len(report.top_global_drivers) == 5
    assert report.top_global_drivers[0]["mean_abs_shap"] > 0.0

    # Error slicer identifies all 3 cohorts and surfaces the embedded degraded cohort
    cohorts = {s.cohort for s in report.cohort_slices}
    assert cohorts == {"enterprise", "midmarket", "new_thin_file"}
    assert report.worst_cohort == "new_thin_file"
    assert report.worst_cohort_fn_rate > report.best_cohort_fn_rate


def test_cli_entrypoint_and_clean_starter_package(
    sdc_t02_p2_starter_dir: Path,
) -> None:
    assert (sdc_t02_p2_starter_dir / "pyproject.toml").is_file()
    assert not (sdc_t02_p2_starter_dir / "benchmark_suite.py").exists()

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["LOKY_MAX_CPU_COUNT"] = "1"

    proc = subprocess.run(
        [sys.executable, str(sdc_t02_p2_starter_dir / "benchmark_pkg" / "run_benchmark.py")],
        cwd=sdc_t02_p2_starter_dir,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "3-Model CV Leaderboard:" in proc.stdout
    assert "Exact TreeSHAP Additivity Max Error" in proc.stdout
