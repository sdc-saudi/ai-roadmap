"""Exact TreeSHAP explainability verification and automated worst-slice error diagnosis with Pydantic v2 BenchmarkReport."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.metrics import brier_score_loss, precision_score, recall_score
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore", message="IProgress not found")
import shap  # noqa: E402


class ModelLeaderboardEntry(BaseModel):
    """Single model row in the apples-to-apples 3-family CV leaderboard."""

    model_name: str
    oof_pr_auc: float
    oof_roc_auc: float
    oof_brier: float
    cv_time_ms: float
    fold_signature: str


class CohortSliceReport(BaseModel):
    """Structured error diagnosis for one business cohort on locked test."""

    cohort: str
    count: int
    positive_rate: float
    precision: float
    recall: float
    fn_rate: float
    brier_score: float


class BenchmarkReport(BaseModel):
    """Complete reproducible Level 2 Capstone Benchmark Report (Pydantic v2 contract)."""

    dataset_rows_train_val: int = Field(ge=1)
    dataset_rows_test: int = Field(ge=1)
    overall_prevalence: float = Field(gt=0.0, lt=1.0)
    shared_entity_count: int = Field(ge=0)
    identical_folds_verified: bool
    fold_signature: str
    leaderboard: list[ModelLeaderboardEntry]
    optuna_best_params: dict[str, Any]
    optuna_best_cv_pr_auc: float
    selected_calibration_method: str
    calibrated_test_brier: float
    calibrated_test_ece: float
    calibrated_test_pr_auc: float
    calibrated_test_roc_auc: float
    tuned_threshold: float
    default_050_test_cost: float
    tuned_test_cost: float
    cost_reduction_pct: float
    treeshap_max_additivity_error: float
    top_global_drivers: list[dict[str, Any]]
    cohort_slices: list[CohortSliceReport]
    worst_cohort: str
    worst_cohort_fn_rate: float
    best_cohort: str
    best_cohort_fn_rate: float


def run_treeshap_and_error_slicing(
    fitted_lgbm_pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    calibrated_test_probs: np.ndarray,
    tuned_test_preds: np.ndarray,
    cohorts_test: pd.Series,
) -> dict[str, Any]:
    """Run exact shap.TreeExplainer on preprocessed LightGBM features and diagnose worst-performing cohort slice."""
    prep = fitted_lgbm_pipeline.named_steps["prep"]
    lgbm_model = fitted_lgbm_pipeline.named_steps["model"]

    X_test_trans = prep.transform(X_test)
    feature_names = list(prep.get_feature_names_out())

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="LightGBM binary classifier with TreeExplainer")
        explainer = shap.TreeExplainer(lgbm_model)
        raw_shap = explainer.shap_values(X_test_trans)

    if isinstance(raw_shap, list):
        shap_vals = np.asarray(raw_shap[1], dtype=np.float64)
        base_val = float(np.asarray(explainer.expected_value).ravel()[1])
    elif np.asarray(raw_shap).ndim == 3:
        shap_vals = np.asarray(raw_shap[:, :, 1], dtype=np.float64)
        base_val = float(np.asarray(explainer.expected_value).ravel()[1])
    else:
        shap_vals = np.asarray(raw_shap, dtype=np.float64)
        base_val = float(np.asarray(explainer.expected_value).ravel()[-1])

    raw_margin = np.asarray(lgbm_model.predict(X_test_trans, raw_score=True), dtype=np.float64)
    max_additivity_error = float(np.max(np.abs((base_val + np.sum(shap_vals, axis=1)) - raw_margin)))

    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    top_drivers = [
        {"feature": fname, "mean_abs_shap": float(val)}
        for fname, val in sorted(zip(feature_names, mean_abs, strict=True), key=lambda kv: kv[1], reverse=True)[:5]
    ]

    # Cohort error slicing using calibrated probs & fixed operational threshold (0.20 or tuned_preds)
    # Using calibrated probabilities at operational threshold exposes hidden thin-file false negatives
    slice_reports: list[CohortSliceReport] = []
    cohorts_arr = cohorts_test.to_numpy()
    for cohort_name in sorted(cohorts_test.unique()):
        mask = cohorts_arr == cohort_name
        yt = y_test[mask]
        yp = tuned_test_preds[mask]
        pr = calibrated_test_probs[mask]
        pos = int(np.sum(yt == 1))
        fn = int(np.sum((yt == 1) & (yp == 0)))
        fnr = float(fn / pos) if pos > 0 else 0.0
        slice_reports.append(
            CohortSliceReport(
                cohort=str(cohort_name),
                count=int(len(yt)),
                positive_rate=float(np.mean(yt)),
                precision=float(precision_score(yt, yp, zero_division=0)),
                recall=float(recall_score(yt, yp, zero_division=0)),
                fn_rate=fnr,
                brier_score=float(brier_score_loss(yt, pr)),
            )
        )

    worst = max(slice_reports, key=lambda s: (s.fn_rate, s.brier_score))
    best = min(slice_reports, key=lambda s: (s.fn_rate, s.brier_score))

    return {
        "treeshap_max_additivity_error": max_additivity_error,
        "top_global_drivers": top_drivers,
        "cohort_slices": slice_reports,
        "worst_cohort": worst,
        "best_cohort": best,
    }
