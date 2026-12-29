"""Proof-of-Build acceptance tests for Track 02 / Level 1 Capstone (Leakage-Safe Predictive Model)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError


def test_dataset_schema_entity_structure_and_leakage_traps(
    sdc_t02_p1_pkg: Any, sdc_t02_p1_dataset: pd.DataFrame
) -> None:
    df = sdc_t02_p1_dataset
    assert len(df) == 1200
    assert df[sdc_t02_p1_pkg.ENTITY_COL].nunique() == 150

    # Verify realistic imperfections exist: missing values, extreme outliers, high-cardinality clusters, leakage traps
    assert df["monthly_spend_sar"].isna().sum() > 20
    assert df["utilization_ratio_mnar"].isna().sum() > 80
    assert df["merchant_cluster"].nunique() >= 20
    for leaky_col in sdc_t02_p1_pkg.POST_EVENT_LEAKY_COLUMNS:
        assert leaky_col in df.columns


def test_prediction_point_contract_blocks_post_event_leaky_columns(
    sdc_t02_p1_pkg: Any, sdc_t02_p1_dataset: pd.DataFrame
) -> None:
    contract = sdc_t02_p1_pkg.PredictionPointContract()

    # Clean extraction excludes all post-event trap columns and metadata columns
    X_safe = contract.extract_safe_features(sdc_t02_p1_dataset)
    assert list(X_safe.columns) == list(sdc_t02_p1_pkg.SAFE_FEATURES)
    for leaky_col in sdc_t02_p1_pkg.POST_EVENT_LEAKY_COLUMNS:
        assert leaky_col not in X_safe.columns

    # Attempting to pass any post-event leaky column MUST be rejected immediately
    for leaky_col in sdc_t02_p1_pkg.POST_EVENT_LEAKY_COLUMNS:
        with pytest.raises(ValueError, match="Post-event leakage blocked"):
            contract.extract_safe_features(
                sdc_t02_p1_dataset,
                requested_features=[*sdc_t02_p1_pkg.SAFE_FEATURES, leaky_col],
            )

    # Attempting to construct a contract that allows a forbidden post-event column fails Pydantic validation
    with pytest.raises(ValidationError):
        sdc_t02_p1_pkg.PredictionPointContract(
            allowed_features=(*sdc_t02_p1_pkg.SAFE_FEATURES, "post_churn_exit_survey_score")
        )

    # Attempting to leak target or entity identifier into features is also rejected
    with pytest.raises(ValueError, match="Identifier/target column"):
        contract.validate_feature_columns([*sdc_t02_p1_pkg.SAFE_FEATURES, sdc_t02_p1_pkg.TARGET_COL])


def test_strict_entity_disjoint_and_purged_embargoed_temporal_invariants(
    sdc_t02_p1_pkg: Any, sdc_t02_p1_dataset: pd.DataFrame
) -> None:
    split = sdc_t02_p1_pkg.build_locked_entity_temporal_split(
        sdc_t02_p1_dataset,
        label_horizon_days=7,
        embargo_days=7,
        seed=42,
    )

    # Zero entity overlap across Train/Val and Dev/Test
    assert split.train_val_audit.shared_entities == 0
    assert split.train_val_audit.entity_disjoint_ok is True
    assert split.train_val_vs_test_audit.shared_entities == 0
    assert split.train_val_vs_test_audit.entity_disjoint_ok is True

    # Strict '<' temporal purge + embargo gap: max(dev_time) + H + embargo < min(test_time)
    assert split.train_val_vs_test_audit.strict_temporal_ok is True
    assert (
        split.train_val_vs_test_audit.max_train_time + 14
        < split.train_val_vs_test_audit.min_eval_time
    )

    # Verify StratifiedGroupKFold produces zero shared entities across every fold
    sgkf = sdc_t02_p1_pkg.build_stratified_group_cv(n_splits=5, seed=42)
    for tr_idx, va_idx in sgkf.split(
        sdc_t02_p1_dataset,
        sdc_t02_p1_dataset[sdc_t02_p1_pkg.TARGET_COL],
        sdc_t02_p1_dataset[sdc_t02_p1_pkg.ENTITY_COL],
    ):
        audit = sdc_t02_p1_pkg.assert_leakage_free_split(
            sdc_t02_p1_dataset,
            tr_idx,
            va_idx,
            require_entity_disjoint=True,
            require_strict_temporal=False,
        )
        assert audit.shared_entities == 0

    # Verify PurgedEmbargoedTimeSeriesSplit obeys strict '<' embargo + zero entity overlap in every fold
    purged_cv = sdc_t02_p1_pkg.PurgedEmbargoedTimeSeriesSplit(
        n_splits=3,
        label_horizon_days=7,
        embargo_days=7,
        min_train_rows=40,
        enforce_entity_disjoint=True,
    )
    folds = list(purged_cv.split(sdc_t02_p1_dataset))
    assert len(folds) >= 2
    for tr_idx, va_idx in folds:
        audit = sdc_t02_p1_pkg.assert_leakage_free_split(
            sdc_t02_p1_dataset,
            tr_idx,
            va_idx,
            label_horizon_days=7,
            embargo_days=7,
            require_entity_disjoint=True,
            require_strict_temporal=True,
        )
        assert audit.shared_entities == 0
        assert audit.max_train_time + 14 < audit.min_eval_time

    # Verify assert_leakage_free_split catches BOTH entity overlap AND boundary equality (not strict '<')
    bad_train = np.array([0, 1, 2])
    bad_eval_same_entity = np.array([0, 3, 4])
    with pytest.raises(AssertionError, match="Entity leakage"):
        sdc_t02_p1_pkg.assert_leakage_free_split(
            sdc_t02_p1_dataset, bad_train, bad_eval_same_entity, require_strict_temporal=False
        )

    # Create tiny boundary-equality frame where max_train + horizon + embargo == min_eval (MUST fail strict '<')
    boundary_df = pd.DataFrame(
        {
            sdc_t02_p1_pkg.ENTITY_COL: ["E1", "E2"],
            sdc_t02_p1_pkg.TIME_COL: [100, 114],
        }
    )
    with pytest.raises(AssertionError, match="Strict temporal embargo violation"):
        sdc_t02_p1_pkg.assert_leakage_free_split(
            boundary_df, [0], [1], label_horizon_days=7, embargo_days=7, require_entity_disjoint=True
        )


def test_zero_in_fold_target_encoding_leakage_and_unseen_category_resilience(
    sdc_t02_p1_pkg: Any, sdc_t02_p1_dataset: pd.DataFrame
) -> None:
    contract = sdc_t02_p1_pkg.PredictionPointContract()
    proof = sdc_t02_p1_pkg.verify_zero_target_encoding_leakage(sdc_t02_p1_dataset, contract, seed=42)

    # Flipping every test label CANNOT alter train or test feature encodings by even 1 bit
    assert proof["train_transform_identical_under_test_label_flip"] is True
    assert proof["test_transform_identical_under_test_label_flip"] is True
    # Out-of-fold cross-fitting inside TargetEncoder is genuinely active during fit_transform
    assert proof["cross_fitted_oof_active"] is True

    # Stress-test fitted pipeline on unseen high-card/low-card categories + all-NaN numerics
    X_safe = contract.extract_safe_features(sdc_t02_p1_dataset)
    y = sdc_t02_p1_dataset[contract.target_col].to_numpy(dtype=int)
    pipe = sdc_t02_p1_pkg.build_model_pipelines(seed=42)["logistic_regression"]
    pipe.fit(X_safe.iloc[:600], y[:600])

    stress_df = pd.DataFrame(
        [
            {
                "monthly_spend_sar": np.nan,
                "support_tickets_30d": np.nan,
                "tenure_months": np.nan,
                "payment_delay_days": np.nan,
                "utilization_ratio_mnar": np.nan,
                "merchant_cluster": "CLU-UNSEEN-999",
                "plan_tier": "enterprise_plus_unseen",
                "billing_channel": "crypto_unseen",
                "event_hour": 23.99,
            }
        ]
    )
    probs = pipe.predict_proba(stress_df)[:, 1]
    assert np.all(np.isfinite(probs))
    assert 0.0 < float(probs[0]) < 1.0


def test_trained_models_beat_dummy_on_locked_test_pr_auc_and_business_cost(
    sdc_t02_p1_benchmark: dict[str, Any]
) -> None:
    res = sdc_t02_p1_benchmark["locked_test_results"]
    dummy = res["dummy_most_frequent"]
    lr = res["logistic_regression"]
    hgb = res["hist_gradient_boosting"]

    assert dummy["mcc"] == 0.0
    assert dummy["f1"] == 0.0

    for model_metrics in (lr, hgb):
        assert model_metrics["pr_auc"] > dummy["pr_auc"] + 0.25
        assert model_metrics["roc_auc"] > 0.78
        assert model_metrics["log_loss"] < dummy["log_loss"]
        assert model_metrics["brier_score"] < dummy["brier_score"]
        assert model_metrics["mcc"] > 0.25
        # Validation-tuned threshold reduces locked test business cost substantially vs Dummy baseline
        assert model_metrics["cost"]["total_cost_sar"] < dummy["cost"]["total_cost_sar"] * 0.65


def test_starter_packaging_and_cli_runner(sdc_t02_p1_starter_dir: Path) -> None:
    assert (sdc_t02_p1_starter_dir / "pyproject.toml").is_file()
    assert (sdc_t02_p1_starter_dir / "README.md").is_file()
    assert not (sdc_t02_p1_starter_dir / "predictive_pipeline.py").exists()

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["LOKY_MAX_CPU_COUNT"] = "1"
    proc = subprocess.run(
        [sys.executable, str(sdc_t02_p1_starter_dir / "run_capstone.py"), "--seed", "42"],
        cwd=sdc_t02_p1_starter_dir,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Locked Test Audit: shared_entities=0" in proc.stdout
    assert "Zero Target-Encoding Leakage Proof: train_identical=True" in proc.stdout
