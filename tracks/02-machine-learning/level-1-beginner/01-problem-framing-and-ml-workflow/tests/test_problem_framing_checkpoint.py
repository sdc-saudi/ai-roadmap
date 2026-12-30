"""Proof-of-Build Checkpoint tests for Track 02 / Station 01 (Problem Framing & ML Workflow)."""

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


def test_pydantic_problem_spec_enforces_prediction_point_contract(sdc_t02_s01_framing_mod: Any) -> None:
    contract = sdc_t02_s01_framing_mod.build_default_contract()
    cost_model = sdc_t02_s01_framing_mod.build_default_cost_model()

    # Valid pre-prediction spec passes strictly
    clean_spec = sdc_t02_s01_framing_mod.ProblemSpec(
        name="Clean Churn Spec",
        task_type="binary_classification",
        target_name=sdc_t02_s01_framing_mod.TARGET_COL,
        business_kpi="Expected Net Retention Value",
        offline_primary_metric="PR-AUC",
        baseline_strategy="DummyClassifier(most_frequent)",
        cost_model=cost_model,
        contract=contract,
        candidate_features=sdc_t02_s01_framing_mod.CLEAN_FEATURES,
        enforce_contract=True,
    )
    assert contract.audit_features(clean_spec.candidate_features) == []

    # Post-outcome feature MUST be rejected under enforce_contract=True
    with pytest.raises(ValidationError, match="retention_coupon_issued"):
        sdc_t02_s01_framing_mod.ProblemSpec(
            name="Leaky Churn Spec",
            task_type="binary_classification",
            target_name=sdc_t02_s01_framing_mod.TARGET_COL,
            business_kpi="Expected Net Retention Value",
            offline_primary_metric="PR-AUC",
            baseline_strategy="DummyClassifier(most_frequent)",
            cost_model=cost_model,
            contract=contract,
            candidate_features=(*sdc_t02_s01_framing_mod.CLEAN_FEATURES, "retention_coupon_issued"),
            enforce_contract=True,
        )

    # Contradictory FeatureAvailability (available=True with positive post-prediction minutes) fails
    with pytest.raises(ValidationError, match="minutes_relative_to_prediction"):
        sdc_t02_s01_framing_mod.FeatureAvailability(
            name="future_flag",
            available_at_prediction_point=True,
            minutes_relative_to_prediction=60,
        )


def test_business_cost_model_threshold_and_expected_value_math(sdc_t02_s01_framing_mod: Any) -> None:
    costs = sdc_t02_s01_framing_mod.BusinessCostModel(
        tp_value_sar=200.0,
        fp_cost_sar=-50.0,
        fn_cost_sar=-100.0,
        tn_value_sar=0.0,
    )
    # tau* = (0 - (-50)) / ((200 - (-100)) + (0 - (-50))) = 50 / 350 = 1/7
    assert np.isclose(costs.optimal_probability_threshold(), 50.0 / 350.0, atol=1e-12)

    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([1, 0, 1, 0])  # 1 TP (+200), 1 FN (-100), 1 FP (-50), 1 TN (0) -> +50 / 4 = +12.5
    assert np.isclose(costs.expected_net_value_per_sample(y_true, y_pred), 12.5, atol=1e-12)


def test_dummy_vs_clean_vs_leaky_production_pr_auc_collapse(sdc_t02_s01_framing_mod: Any) -> None:
    df = sdc_t02_s01_framing_mod.generate_churn_dataset(n_samples=840, seed=42)
    assert len(df) == 840
    assert set(sdc_t02_s01_framing_mod.CLEAN_FEATURES).issubset(df.columns)
    assert set(sdc_t02_s01_framing_mod.POST_OUTCOME_FEATURES).issubset(df.columns)

    results = sdc_t02_s01_framing_mod.run_framing_benchmark(df=df, seed=42)

    dummy_pr = results["dummy"]["pr_auc"]
    clean_pr = results["clean_prod"]["pr_auc"]
    leaky_val_pr = results["leaky_val"]["pr_auc"]
    leaky_prod_pr = results["leaky_prod"]["pr_auc"]

    # Clean pipeline decisively beats Dummy baseline
    assert clean_pr > dummy_pr + 0.35
    # Leaky pipeline looks unrealistically strong on historical validation dump (>= 0.95)
    assert leaky_val_pr >= 0.95
    # When post-outcome features are absent in production, leaky pipeline collapses sharply
    assert (leaky_val_pr - leaky_prod_pr) >= 0.45
    assert leaky_prod_pr < clean_pr - 0.15

    # Business KPI: Clean pipeline delivers strongly positive net value while Dummy & Leaky Prod lose money
    assert results["clean_prod"]["expected_net_value_sar"] > 10.0
    assert results["clean_prod"]["expected_net_value_sar"] > results["dummy"]["expected_net_value_sar"] + 30.0
    assert results["clean_prod"]["expected_net_value_sar"] > results["leaky_prod"]["expected_net_value_sar"] + 30.0
    assert results["clean_prod"]["log_loss"] < results["leaky_prod"]["log_loss"]


def test_diagnostic_figure_and_cli_out_export(
    sdc_t02_s01_framing_mod: Any, sdc_t02_s01_script_path: Path, tmp_path: Path
) -> None:
    results = sdc_t02_s01_framing_mod.run_framing_benchmark(seed=42)
    fig, (ax_pr, ax_val) = sdc_t02_s01_framing_mod.build_framing_diagnostic_figure(results, dpi=100)
    try:
        assert "PR-AUC" in ax_pr.get_title()
        assert "Business KPI" in ax_val.get_title()
        assert not ax_pr.spines["top"].get_visible()
        assert not ax_val.spines["right"].get_visible()
    finally:
        plt.close(fig)

    out_png = tmp_path / "framing_collapse.png"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, str(sdc_t02_s01_script_path), "--out", str(out_png), "--dpi", "100"],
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

    station_dir = sdc_t02_s01_script_path.parent.parent
    before_pngs = set(station_dir.rglob("*.png"))
    assert sdc_t02_s01_framing_mod.main([]) == 0
    assert set(station_dir.rglob("*.png")) == before_pngs
