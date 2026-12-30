"""Proof-of-Build checkpoint tests for Track 02 / Station 20 (End-to-End Case Study & Shadow Validation)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError


def test_entity_disjoint_temporal_split_and_strict_config(
    sdc_t02_s20_mod: Any, sdc_t02_s20_results: dict[str, Any]
) -> None:
    rep = sdc_t02_s20_results["report"]

    assert rep.n_in_dist_rows == 3_200
    assert rep.n_train_rows == 1_920
    assert rep.n_cal_rows == 640
    assert rep.n_test_rows == 640
    assert rep.n_stress_rows == 600
    assert len(rep.dataset_sha256) == 64
    assert rep.entity_disjoint_verified is True
    assert rep.temporal_order_verified is True

    with pytest.raises(ValidationError):
        sdc_t02_s20_mod.CaseStudyConfig(unexpected_field=True)


def test_challenger_beats_champion_with_paired_bootstrap_ci_calibration_and_conformal(
    sdc_t02_s20_results: dict[str, Any],
) -> None:
    rep = sdc_t02_s20_results["report"]

    # Challenger LightGBM significantly beats Champion LogisticRegression on locked test
    assert rep.challenger_cal_pr_auc > rep.champion_pr_auc + 0.05
    assert rep.challenger_cal_roc_auc > rep.champion_roc_auc + 0.03
    assert rep.challenger_cal_brier < rep.champion_brier

    # Paired bootstrap 95% CIs strictly confirm significant lift and Brier reduction
    assert rep.bootstrap_delta_pr_auc.ci_low > 0.0
    assert rep.bootstrap_delta_brier.ci_high < 0.0

    # Calibration ECE, asymmetric cost optimization, and MAPIE v1 conformal coverage hold
    assert rep.challenger_cal_ece <= 0.06
    assert rep.test_cost_optimal_thr <= rep.test_cost_default_050
    assert rep.conformal_empirical_coverage >= 0.85
    assert 1.0 <= rep.conformal_avg_set_size <= 2.0


def test_treeshap_exact_additivity_slice_audit_and_fairlearn_parity(
    sdc_t02_s20_results: dict[str, Any],
) -> None:
    rep = sdc_t02_s20_results["report"]

    # Exact TreeSHAP additivity (< 1e-5) and non-empty global feature importance ranking
    assert rep.shap_max_additivity_error < 1e-5
    assert len(rep.top_shap_features) == 5

    # Automated worst-slice error audit covers all 3 operational segments
    assert len(rep.slice_audit) == 3
    assert rep.worst_slice_name in {s.slice_name for s in rep.slice_audit}
    assert 0.0 <= rep.worst_slice_fnr <= 1.0

    # Fairlearn MetricFrame subgroup parity passes promotion policy on equitable cohort
    assert len(rep.fairness_by_group) == 3
    assert rep.fairness_eod <= 0.10
    assert rep.fairness_dpd <= 0.10


def test_ten_quantile_psi_ks_stress_blocks_shadow_promotion_and_mlflow_isolated(
    sdc_t02_s20_mod: Any, sdc_t02_s20_results: dict[str, Any], sdc_t02_s20_station_dir: Path
) -> None:
    rep = sdc_t02_s20_results["report"]

    # In-distribution test passes low PSI (< 0.15) and promotes challenger
    assert rep.in_dist_max_psi < 0.15
    assert rep.in_dist_gate.passed is True
    assert rep.in_dist_gate.decision == "PROMOTE_CHALLENGER"

    # Shifted stress cohort breaches 10-quantile PSI (>= 0.25) & KS p-value -> blocks promotion
    assert rep.stress_max_psi >= 0.25
    assert any(d.ks_pvalue < 0.01 for d in rep.stress_drift)
    assert rep.stress_gate.passed is False
    assert rep.stress_gate.decision == "BLOCK_PROMOTION"

    # Tie-safe PSI check on heavily tied data never returns NaN/inf
    tied_ref = np.array([0.0] * 100 + [1.0] * 50 + [5.0] * 50)
    tied_act = np.array([0.0] * 40 + [1.0] * 60 + [5.0] * 100)
    psi_tied = sdc_t02_s20_mod.compute_psi_10_quantile(tied_ref, tied_act)
    assert np.isfinite(psi_tied) and psi_tied > 0.0

    # Isolated MLflow SQLite run completed with zero stray artifacts in station or repo root
    assert rep.mlflow_run_status == "FINISHED"
    assert rep.mlflow_artifact_verified is True
    repo_root = sdc_t02_s20_station_dir.parents[3]
    assert not (sdc_t02_s20_station_dir / "mlruns").exists()
    assert not (sdc_t02_s20_station_dir / "mlflow.db").exists()
    assert not (repo_root / "mlruns").exists()
    assert not (repo_root / "mlflow.db").exists()


def test_cli_figure_export_and_zero_stray_mlflow(
    sdc_t02_s20_station_dir: Path, tmp_path: Path
) -> None:
    out_png = tmp_path / "station20_shadow_audit.png"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["LOKY_MAX_CPU_COUNT"] = "1"

    proc = subprocess.run(
        [
            sys.executable,
            str(sdc_t02_s20_station_dir / "examples" / "e2e_churn_case_study.py"),
            "--out",
            str(out_png),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_png.is_file() and out_png.stat().st_size > 15_000
    assert not (tmp_path / "mlruns").exists()
    assert not (tmp_path / "mlflow.db").exists()
