"""Proof-of-Build acceptance tests for Track 02 / Level 3 Capstone (Forecasting + Two-Stage RecSys Benchmark)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError


def test_forecasting_zero_future_leakage_and_hyndman_mase_beat(
    sdc_t02_p3_pkg: Any, sdc_t02_p3_report: Any
) -> None:
    fc = sdc_t02_p3_report.forecasting

    assert fc.n_series == 8
    assert fc.n_days == 210
    assert fc.n_rows == 1680
    assert fc.zero_leakage_verified is True
    assert fc.max_abs_leakage_diff == 0.0

    # Global LightGBM must beat SeasonalNaive decisively on true Hyndman MASE and sMAPE
    assert fc.global_lgbm_mean_mase < fc.seasonal_naive_mean_mase
    assert fc.global_lgbm_mean_mase < 0.70
    assert fc.global_lgbm_mean_smape < fc.seasonal_naive_mean_smape
    assert len(fc.folds) == 3

    with pytest.raises(ValidationError):
        sdc_t02_p3_pkg.ForecastingBenchConfig(extra_bad_param=1)


def test_forecasting_mapie_cqr_conformal_coverage(sdc_t02_p3_report: Any) -> None:
    fc = sdc_t02_p3_report.forecasting

    assert fc.cqr_non_crossing_verified is True
    assert fc.cqr_cal_rows > 0 and fc.cqr_test_rows > 0
    assert fc.cqr_mean_interval_width > 0.0
    assert 0.65 <= fc.cqr_empirical_coverage <= 0.99


def test_recsys_zero_temporal_leakage_and_stage2_ndcg_lift(
    sdc_t02_p3_pkg: Any, sdc_t02_p3_report: Any
) -> None:
    rc = sdc_t02_p3_report.recsys

    assert rc.n_users == 200
    assert rc.n_items == 100
    assert rc.matrix_sparsity > 0.70
    assert rc.temporal_leakage_violations == 0
    assert rc.seen_mask_violations == 0

    pop = rc.metrics["Popularity"]
    cf = rc.metrics["ItemCF_Sparse"]
    als = rc.metrics["Implicit_ALS"]
    s2 = rc.metrics["Stage2_LGBMRanker"]

    # Stage-2 LGBMRanker delivers measurable NDCG@K lift over Popularity and Stage-1 retrievers
    assert s2.ndcg_at_k > pop.ndcg_at_k + 0.05
    assert s2.ndcg_at_k > max(cf.ndcg_at_k, als.ndcg_at_k)
    assert rc.stage2_ndcg_lift_over_popularity > 0.05
    assert rc.stage2_ndcg_lift_over_best_stage1 > 0.0

    # Popularity-bias diagnostics: personalized retrievers/ranker broaden catalog coverage vs Popularity
    assert s2.catalog_coverage > pop.catalog_coverage
    assert s2.exposure_gini < pop.exposure_gini

    with pytest.raises(ValidationError):
        sdc_t02_p3_pkg.RecSysBenchConfig(unknown_flag=True)


def test_recsys_cold_start_fallback_valid_and_non_empty(sdc_t02_p3_report: Any) -> None:
    cs = sdc_t02_p3_report.recsys.cold_start

    assert cs.n_cold_users == 10
    assert cs.n_cold_items == 8
    assert cs.all_valid_length is True
    assert cs.mean_category_match_rate > 0.40
    assert cs.cold_item_exposures > 0


def test_cli_runner_json_report_and_legacy_file_removed(
    sdc_t02_p3_starter_dir: Path, sdc_t02_p3_report: Any
) -> None:
    assert sdc_t02_p3_report.all_gates_passed is True
    assert (sdc_t02_p3_starter_dir / "pyproject.toml").is_file()
    assert not (sdc_t02_p3_starter_dir / "benchmark_ts_rec.py").exists()

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["LOKY_MAX_CPU_COUNT"] = "1"

    proc = subprocess.run(
        [sys.executable, str(sdc_t02_p3_starter_dir / "l3_benchmark_pkg" / "run_l3_benchmark.py"), "--json"],
        cwd=sdc_t02_p3_starter_dir,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["all_gates_passed"] is True
    assert payload["forecasting"]["zero_leakage_verified"] is True
    assert payload["recsys"]["temporal_leakage_violations"] == 0
