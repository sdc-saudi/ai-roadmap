#!/usr/bin/env python3
"""Track 02 / Station 20: End-to-End B2B/FinTech ML Case Study & Offline Shadow Validation.

Integrates the full production machine learning lifecycle (absorbing pre-deployment Champion-vs-Challenger
offline shadow validation from legacy Station 19; continuous live drift telemetry is covered in Track 08
Station 12):
1. Realistic B2B/FinTech churn dataset (~3,200 in-distribution rows + 600 shifted-distribution stress rows)
   with entity IDs, chronological timestamps, protected cohort `region_group`, operational slices,
   missing values, skewed numerics, and categoricals under a strict entity-disjoint & temporal split.
2. Leak-free ColumnTransformer + regularized @champion (LogisticRegression) vs. @challenger
   (LGBMClassifier(n_jobs=1, verbose=-1)).
3. CalibratedClassifierCV (sigmoid via FrozenEstimator) + MAPIE v1 (SplitConformalClassifier) fit
   strictly on the calibration window and evaluated on the locked test set, alongside asymmetric
   cost-optimal threshold selection (FN=120, FP=15).
4. Exact shap.TreeExplainer additivity check (< 1e-5) + automated worst-slice error audit.
5. fairlearn.metrics.MetricFrame subgroup parity gate (EOD / DPD) across protected cohorts.
6. 10-quantile PSI + tie-safe scipy.stats.ks_2samp covariate-shift stress audit (in-distribution test
   vs. shifted stress cohort).
7. Paired bootstrap statistical promotion decision (95% CI on Delta PR-AUC & Delta Brier) +
   isolated local SQLite MLflow 3.x run & JSON artifact manifest strictly inside a temp directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import warnings
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import lightgbm as lgb
import matplotlib
import mlflow
import numpy as np
import pandas as pd
import shap
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    equalized_odds_difference,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)
from mapie.classification import SplitConformalClassifier
from pydantic import BaseModel, ConfigDict, Field
from scipy.stats import ks_2samp
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


NUMERIC_FEATURES = [
    "monthly_spend_sar",
    "usage_trend_30d",
    "support_tickets_30d",
    "api_latency_ms",
    "payment_delay_days",
    "tenure_months",
]
CATEGORICAL_FEATURES = ["industry", "plan_tier"]
ALL_MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
PROTECTED_COL = "region_group"
SLICE_COL = "onboarding_segment"


class CaseStudyConfig(BaseModel):
    """Strict configuration contract for Station 20 End-to-End Case Study & Shadow Validation."""

    model_config = ConfigDict(extra="forbid")

    n_train_entities: int = Field(default=960, ge=200, le=5000)
    n_cal_entities: int = Field(default=320, ge=100, le=2000)
    n_test_entities: int = Field(default=320, ge=100, le=2000)
    n_stress_entities: int = Field(default=300, ge=100, le=2000)
    obs_per_entity: int = Field(default=2, ge=1, le=4)
    fn_cost: float = Field(default=120.0, gt=0.0)
    fp_cost: float = Field(default=15.0, gt=0.0)
    conformal_confidence: float = Field(default=0.90, ge=0.70, le=0.98)
    n_bootstrap: int = Field(default=400, ge=100, le=2000)
    max_ece: float = Field(default=0.06, gt=0.0, le=0.25)
    min_conformal_coverage: float = Field(default=0.85, ge=0.50, le=0.99)
    max_eod: float = Field(default=0.10, gt=0.0, le=0.30)
    max_dpd: float = Field(default=0.10, gt=0.0, le=0.30)
    max_psi: float = Field(default=0.25, gt=0.05, le=1.0)
    seed: int = Field(default=42, ge=0)


class DriftFeatureMetric(BaseModel):
    """10-quantile PSI and tie-safe KS two-sample statistics for one feature."""

    model_config = ConfigDict(extra="forbid")

    feature: str
    psi: float
    ks_stat: float
    ks_pvalue: float


class SliceErrorMetric(BaseModel):
    """Operational cohort error audit metrics."""

    model_config = ConfigDict(extra="forbid")

    slice_name: str
    n_samples: int
    positive_rate: float
    recall: float
    fnr: float
    brier: float


class BootstrapDeltaCI(BaseModel):
    """Paired bootstrap 95% CI for Challenger minus Champion delta."""

    model_config = ConfigDict(extra="forbid")

    delta_mean: float
    ci_low: float
    ci_high: float
    n_bootstrap: int


class ShadowGateDecision(BaseModel):
    """Offline Champion-vs-Challenger shadow promotion verdict."""

    model_config = ConfigDict(extra="forbid")

    decision: str
    passed: bool
    failures: list[str]


class CaseStudyReport(BaseModel):
    """Validated end-to-end report covering data split, calibration, conformal, SHAP, fairness, drift & MLflow."""

    model_config = ConfigDict(extra="forbid")

    n_in_dist_rows: int
    n_train_rows: int
    n_cal_rows: int
    n_test_rows: int
    n_stress_rows: int
    dataset_sha256: str
    entity_disjoint_verified: bool
    temporal_order_verified: bool
    champion_roc_auc: float
    champion_pr_auc: float
    champion_brier: float
    champion_ece: float
    challenger_raw_roc_auc: float
    challenger_raw_pr_auc: float
    challenger_raw_brier: float
    challenger_raw_ece: float
    challenger_cal_roc_auc: float
    challenger_cal_pr_auc: float
    challenger_cal_brier: float
    challenger_cal_ece: float
    cost_optimal_threshold: float
    test_cost_default_050: float
    test_cost_optimal_thr: float
    conformal_target_coverage: float
    conformal_empirical_coverage: float
    conformal_avg_set_size: float
    conformal_singleton_rate: float
    conformal_ambiguous_rate: float
    shap_max_additivity_error: float
    top_shap_features: list[str]
    worst_slice_name: str
    worst_slice_fnr: float
    slice_audit: list[SliceErrorMetric]
    fairness_dpd: float
    fairness_eod: float
    fairness_by_group: dict[str, dict[str, float]]
    in_dist_max_psi: float
    stress_max_psi: float
    in_dist_drift: list[DriftFeatureMetric]
    stress_drift: list[DriftFeatureMetric]
    bootstrap_delta_pr_auc: BootstrapDeltaCI
    bootstrap_delta_brier: BootstrapDeltaCI
    in_dist_gate: ShadowGateDecision
    stress_gate: ShadowGateDecision
    mlflow_run_id: str
    mlflow_run_status: str
    mlflow_artifact_verified: bool


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width probability bins."""
    y_arr = np.asarray(y_true, dtype=np.float64)
    p_arr = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_arr)
    for idx in range(n_bins):
        lo, hi = edges[idx], edges[idx + 1]
        mask = (p_arr >= lo) & (p_arr <= hi) if idx == n_bins - 1 else (p_arr >= lo) & (p_arr < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(p_arr[mask])) - float(np.mean(y_arr[mask])))
    return float(ece)


def compute_psi_10_quantile(expected: np.ndarray, actual: np.ndarray, eps: float = 1e-4) -> float:
    """Compute 10-quantile Population Stability Index (PSI) with tie-safe deduplicated bin edges."""
    exp_clean = np.asarray(expected, dtype=np.float64)
    exp_clean = exp_clean[np.isfinite(exp_clean)]
    act_clean = np.asarray(actual, dtype=np.float64)
    act_clean = act_clean[np.isfinite(act_clean)]
    if len(exp_clean) == 0 or len(act_clean) == 0:
        return 0.0

    quantiles = np.quantile(exp_clean, np.linspace(0.0, 1.0, 11))
    inner = np.unique(quantiles[1:-1])
    edges = np.concatenate(([-np.inf], inner, [np.inf]))

    exp_counts, _ = np.histogram(exp_clean, bins=edges)
    act_counts, _ = np.histogram(act_clean, bins=edges)
    exp_props = np.clip(exp_counts / max(len(exp_clean), 1), eps, None)
    act_props = np.clip(act_counts / max(len(act_clean), 1), eps, None)
    return float(np.sum((act_props - exp_props) * np.log(act_props / exp_props)))


def compute_drift_suite(ref_df: pd.DataFrame, cur_df: pd.DataFrame, features: list[str]) -> list[DriftFeatureMetric]:
    """Compute 10-quantile PSI and tie-safe scipy.stats.ks_2samp for each numeric feature."""
    out: list[DriftFeatureMetric] = []
    for col in features:
        ref_vals = ref_df[col].to_numpy(dtype=np.float64)
        cur_vals = cur_df[col].to_numpy(dtype=np.float64)
        ref_vals = ref_vals[np.isfinite(ref_vals)]
        cur_vals = cur_vals[np.isfinite(cur_vals)]
        psi_val = compute_psi_10_quantile(ref_vals, cur_vals)
        ks_res = ks_2samp(ref_vals, cur_vals, method="auto")
        out.append(
            DriftFeatureMetric(
                feature=col,
                psi=round(psi_val, 4),
                ks_stat=round(float(ks_res.statistic), 4),
                ks_pvalue=float(f"{float(ks_res.pvalue):.3e}"),
            )
        )
    return out


def _simulate_cohort(
    rng: np.random.Generator,
    *,
    entity_prefix: str,
    n_entities: int,
    obs_per_entity: int,
    day_start: int,
    day_end: int,
    shifted: bool = False,
) -> pd.DataFrame:
    """Simulate a B2B/FinTech account cohort with missing values, skew, interactions, and optional shift."""
    n_rows = n_entities * obs_per_entity
    entity_ids = np.repeat([f"{entity_prefix}-{i:04d}" for i in range(n_entities)], obs_per_entity)

    # Assign strictly bounded chronological dates within [day_start, day_end]
    base_days = rng.integers(day_start, max(day_start + 1, day_end - obs_per_entity + 1), size=n_entities)
    offsets = np.tile(np.arange(obs_per_entity, dtype=int), n_entities)
    days = np.repeat(base_days, obs_per_entity) + offsets
    timestamps = pd.Timestamp("2025-01-01") + pd.to_timedelta(days, unit="D")

    # Protected cohort (not used as a feature; equitable true DGP)
    ent_region = rng.choice(["central_ksa", "western_ksa", "eastern_ksa"], size=n_entities, p=[0.44, 0.34, 0.22])
    region_group = np.repeat(ent_region, obs_per_entity)

    # Operational onboarding segment for error slicing
    ent_slice = rng.choice(
        ["established_enterprise", "growth_midmarket", "new_thin_file"],
        size=n_entities,
        p=[0.42, 0.38, 0.20],
    )
    onboarding_segment = np.repeat(ent_slice, obs_per_entity)

    ent_industry = rng.choice(["fintech", "logistics", "retail_saas", "healthcare"], size=n_entities, p=[0.30, 0.25, 0.30, 0.15])
    industry = np.repeat(ent_industry, obs_per_entity)

    ent_plan = rng.choice(["starter", "growth", "enterprise"], size=n_entities, p=[0.38, 0.40, 0.22])
    plan_tier = np.repeat(ent_plan, obs_per_entity)

    # Skewed numerical features
    monthly_spend = rng.lognormal(mean=8.2, sigma=0.72, size=n_rows)
    usage_trend = rng.normal(loc=0.04, scale=0.38, size=n_rows)
    support_tickets = rng.poisson(lam=2.4, size=n_rows).astype(np.float64)
    api_latency = 95.0 + rng.gamma(shape=2.6, scale=48.0, size=n_rows)
    payment_delay = np.where(rng.random(n_rows) < 0.48, 0.0, rng.exponential(scale=7.5, size=n_rows))
    tenure_months = np.clip(rng.gamma(shape=2.4, scale=8.5, size=n_rows), 1.0, 72.0)

    if shifted:
        # Macroeconomic & infrastructure covariate shift for shadow stress validation
        monthly_spend = monthly_spend * 1.65
        usage_trend = usage_trend - 0.52
        support_tickets = support_tickets + rng.poisson(lam=2.8, size=n_rows)
        api_latency = api_latency * 1.55 + 125.0
        payment_delay = payment_delay + rng.uniform(5.0, 14.0, size=n_rows)

    # Nonlinear B2B churn DGP so LightGBM decisively beats linear LogisticRegression
    latency_cliff = np.where(api_latency > 280.0, 1.85, 0.0)
    usage_drop_x_delay = np.where((usage_trend < -0.10) & (payment_delay > 4.0), 2.10, -0.35)
    ticket_burst = np.where(support_tickets >= 5.0, 1.45, 0.0)
    spend_sweetspot = np.where((monthly_spend < 2600.0) & (tenure_months < 9.0), 1.15, -0.25)
    enterprise_latency_shock = np.where((plan_tier == "enterprise") & (api_latency > 240.0), 1.30, 0.0)
    industry_fintech_delay = np.where((industry == "fintech") & (payment_delay > 6.0), 0.95, 0.0)
    # Unmodeled thin-file operational hazard (slice col is excluded from model features -> visible in slice audit!)
    thin_file_hazard = np.where((onboarding_segment == "new_thin_file") & (support_tickets >= 2.0), 1.35, 0.0)

    logits = (
        -2.25
        + 0.45 * np.clip(-usage_trend, -2.0, 2.0)
        + 0.07 * np.minimum(payment_delay, 25.0)
        + latency_cliff
        + usage_drop_x_delay
        + ticket_burst
        + spend_sweetspot
        + enterprise_latency_shock
        + industry_fintech_delay
        + thin_file_hazard
        - 0.025 * np.minimum(tenure_months, 36.0)
        + rng.normal(0.0, 0.42, size=n_rows)
    )
    churn = (rng.random(n_rows) < _sigmoid(logits)).astype(np.int64)

    # Inject realistic missing values (~4.5% numeric, ~3% categorical)
    monthly_spend = np.where(rng.random(n_rows) < 0.045, np.nan, np.round(monthly_spend, 2))
    api_latency = np.where(rng.random(n_rows) < 0.045, np.nan, np.round(api_latency, 2))
    payment_delay = np.where(rng.random(n_rows) < 0.040, np.nan, np.round(payment_delay, 2))
    industry_series = pd.Series(industry, dtype="object")
    industry_series.loc[rng.random(n_rows) < 0.03] = None

    return pd.DataFrame(
        {
            "account_id": entity_ids,
            "event_date": timestamps,
            "region_group": region_group,
            "onboarding_segment": onboarding_segment,
            "monthly_spend_sar": monthly_spend,
            "usage_trend_30d": np.round(usage_trend, 4),
            "support_tickets_30d": support_tickets,
            "api_latency_ms": api_latency,
            "payment_delay_days": payment_delay,
            "tenure_months": np.round(tenure_months, 2),
            "industry": industry_series,
            "plan_tier": plan_tier,
            "churn": churn,
        }
    )


def generate_fintech_churn_dataset(
    config: CaseStudyConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate entity-disjoint & strictly chronologically ordered train/cal/test + shifted stress cohorts."""
    cfg = config or CaseStudyConfig()
    rng = np.random.default_rng(cfg.seed)

    train_df = _simulate_cohort(
        rng,
        entity_prefix="TR",
        n_entities=cfg.n_train_entities,
        obs_per_entity=cfg.obs_per_entity,
        day_start=0,
        day_end=199,
        shifted=False,
    )
    cal_df = _simulate_cohort(
        rng,
        entity_prefix="CA",
        n_entities=cfg.n_cal_entities,
        obs_per_entity=cfg.obs_per_entity,
        day_start=200,
        day_end=269,
        shifted=False,
    )
    test_df = _simulate_cohort(
        rng,
        entity_prefix="TE",
        n_entities=cfg.n_test_entities,
        obs_per_entity=cfg.obs_per_entity,
        day_start=270,
        day_end=359,
        shifted=False,
    )
    stress_df = _simulate_cohort(
        rng,
        entity_prefix="ST",
        n_entities=cfg.n_stress_entities,
        obs_per_entity=cfg.obs_per_entity,
        day_start=360,
        day_end=419,
        shifted=True,
    )
    return train_df, cal_df, test_df, stress_df


def build_preprocessor() -> ColumnTransformer:
    """Build a leak-free ColumnTransformer for numeric & categorical features."""
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )


def select_cost_optimal_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    fn_cost: float,
    fp_cost: float,
) -> float:
    """Select the decision threshold minimizing expected business cost strictly on calibration data."""
    grid = np.linspace(0.08, 0.85, 78)
    best_thr = 0.50
    best_cost = float("inf")
    for thr in grid:
        preds = (probs >= thr).astype(int)
        fn = int(np.sum((y_true == 1) & (preds == 0)))
        fp = int(np.sum((y_true == 0) & (preds == 1)))
        cost = fn * fn_cost + fp * fp_cost
        if cost < best_cost:
            best_cost = cost
            best_thr = float(thr)
    return round(best_thr, 4)


def compute_business_cost(y_true: np.ndarray, probs: np.ndarray, threshold: float, fn_cost: float, fp_cost: float) -> float:
    """Compute asymmetric total business cost at a given decision threshold."""
    preds = (probs >= threshold).astype(int)
    fn = int(np.sum((y_true == 1) & (preds == 0)))
    fp = int(np.sum((y_true == 0) & (preds == 1)))
    return float(fn * fn_cost + fp * fp_cost)


def paired_bootstrap_deltas(
    y_true: np.ndarray,
    champ_probs: np.ndarray,
    chall_probs: np.ndarray,
    n_bootstrap: int = 400,
    seed: int = 42,
) -> tuple[BootstrapDeltaCI, BootstrapDeltaCI, np.ndarray, np.ndarray]:
    """Compute paired bootstrap 95% CIs for Delta PR-AUC and Delta Brier (Challenger - Champion)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    d_pr = np.empty(n_bootstrap, dtype=np.float64)
    d_brier = np.empty(n_bootstrap, dtype=np.float64)

    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if np.all(yb == 0) or np.all(yb == 1):
            idx = np.arange(n)
            yb = y_true
        d_pr[b] = float(average_precision_score(yb, chall_probs[idx]) - average_precision_score(yb, champ_probs[idx]))
        d_brier[b] = float(brier_score_loss(yb, chall_probs[idx]) - brier_score_loss(yb, champ_probs[idx]))

    pr_ci = BootstrapDeltaCI(
        delta_mean=round(float(np.mean(d_pr)), 4),
        ci_low=round(float(np.percentile(d_pr, 2.5)), 4),
        ci_high=round(float(np.percentile(d_pr, 97.5)), 4),
        n_bootstrap=n_bootstrap,
    )
    brier_ci = BootstrapDeltaCI(
        delta_mean=round(float(np.mean(d_brier)), 4),
        ci_low=round(float(np.percentile(d_brier, 2.5)), 4),
        ci_high=round(float(np.percentile(d_brier, 97.5)), 4),
        n_bootstrap=n_bootstrap,
    )
    return pr_ci, brier_ci, d_pr, d_brier


def audit_treeshap_and_slices(
    lgb_model: lgb.LGBMClassifier,
    X_test_proc: np.ndarray,
    feature_names: list[str],
    y_test: np.ndarray,
    probs_cal: np.ndarray,
    threshold: float,
    slices: np.ndarray,
) -> tuple[float, list[str], list[SliceErrorMetric], SliceErrorMetric]:
    """Run exact shap.TreeExplainer additivity verification and automated worst-slice error audit."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="LightGBM binary classifier with TreeExplainer")
        explainer = shap.TreeExplainer(lgb_model)
        raw_shap = explainer.shap_values(X_test_proc)

    if isinstance(raw_shap, list):
        shap_vals = np.asarray(raw_shap[1], dtype=np.float64)
        base_val = float(np.asarray(explainer.expected_value).ravel()[1])
    elif np.asarray(raw_shap).ndim == 3:
        shap_vals = np.asarray(raw_shap[:, :, 1], dtype=np.float64)
        base_val = float(np.asarray(explainer.expected_value).ravel()[1])
    else:
        shap_vals = np.asarray(raw_shap, dtype=np.float64)
        base_val = float(np.asarray(explainer.expected_value).ravel()[-1])

    raw_margin = np.asarray(lgb_model.predict(X_test_proc, raw_score=True), dtype=np.float64)
    reconstructed = base_val + np.sum(shap_vals, axis=1)
    max_add_err = float(np.max(np.abs(reconstructed - raw_margin)))

    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    ranked_cols = [
        col
        for col, _ in sorted(zip(feature_names, mean_abs, strict=True), key=lambda kv: kv[1], reverse=True)
    ]

    preds = (probs_cal >= threshold).astype(int)
    slice_rows: list[SliceErrorMetric] = []
    for sl in sorted(set(slices.tolist())):
        mask = slices == sl
        yt_s = y_test[mask]
        yp_s = preds[mask]
        pr_s = probs_cal[mask]
        pos_mask = yt_s == 1
        recall = float(np.mean(yp_s[pos_mask] == 1)) if np.any(pos_mask) else 1.0
        slice_rows.append(
            SliceErrorMetric(
                slice_name=str(sl),
                n_samples=int(np.sum(mask)),
                positive_rate=round(float(np.mean(yt_s)), 4),
                recall=round(recall, 4),
                fnr=round(1.0 - recall, 4),
                brier=round(float(brier_score_loss(yt_s, pr_s)), 4),
            )
        )
    worst_slice = max(slice_rows, key=lambda s: s.fnr)
    return max_add_err, ranked_cols[:5], slice_rows, worst_slice


def evaluate_shadow_promotion_gate(
    *,
    pr_ci: BootstrapDeltaCI,
    brier_ci: BootstrapDeltaCI,
    ece: float,
    conformal_coverage: float,
    eod: float,
    dpd: float,
    max_psi: float,
    cfg: CaseStudyConfig,
) -> ShadowGateDecision:
    """Apply strict Champion-vs-Challenger offline shadow promotion policy."""
    failures: list[str] = []
    if pr_ci.ci_low <= 0.0:
        failures.append(f"Paired bootstrap Delta PR-AUC 95% CI lower bound {pr_ci.ci_low:.4f} <= 0.0.")
    if brier_ci.ci_high >= 0.0:
        failures.append(f"Paired bootstrap Delta Brier 95% CI upper bound {brier_ci.ci_high:.4f} >= 0.0.")
    if ece > cfg.max_ece:
        failures.append(f"Calibrated ECE {ece:.4f} exceeds max_ece {cfg.max_ece:.4f}.")
    if conformal_coverage < cfg.min_conformal_coverage:
        failures.append(
            f"Conformal coverage {conformal_coverage:.4f} below floor {cfg.min_conformal_coverage:.4f}."
        )
    if eod > cfg.max_eod:
        failures.append(f"Fairlearn EOD {eod:.4f} exceeds max_eod {cfg.max_eod:.4f}.")
    if dpd > cfg.max_dpd:
        failures.append(f"Fairlearn DPD {dpd:.4f} exceeds max_dpd {cfg.max_dpd:.4f}.")
    if max_psi >= cfg.max_psi:
        failures.append(f"Covariate shift max 10-quantile PSI {max_psi:.4f} >= {cfg.max_psi:.4f}.")

    passed = len(failures) == 0
    return ShadowGateDecision(
        decision="PROMOTE_CHALLENGER" if passed else "BLOCK_PROMOTION",
        passed=passed,
        failures=failures,
    )


def log_shadow_mlflow_run(
    *,
    work_dir: Path,
    seed: int,
    metrics: dict[str, float],
    manifest: dict[str, Any],
) -> tuple[str, str, bool]:
    """Log Champion-vs-Challenger shadow metrics & JSON manifest into isolated SQLite MLflow 3.x."""
    db_path = work_dir / "mlflow.db"
    art_dir = work_dir / "mlartifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    manifest_file = work_dir / "shadow_promotion_manifest.json"
    manifest_file.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    tracking_uri = f"sqlite:///{db_path.as_posix()}"
    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    exp_id = client.create_experiment(
        name=f"sdc_t02_s20_shadow_seed_{seed}",
        artifact_location=art_dir.as_uri(),
    )
    run = client.create_run(
        experiment_id=exp_id,
        tags={
            "champion_model": "LogisticRegression",
            "challenger_model": "LGBMClassifier_SigmoidCalibrated",
            "shadow_decision": str(manifest["in_dist_decision"]),
        },
    )
    run_id = run.info.run_id
    client.log_param(run_id, "seed", str(seed))
    client.log_param(run_id, "conformal_method", "SplitConformalClassifier_lac")
    for key, val in metrics.items():
        client.log_metric(run_id, key, float(val))
    client.log_artifact(run_id, str(manifest_file), artifact_path="shadow_audit")
    client.set_terminated(run_id, "FINISHED")

    fetched = client.get_run(run_id)
    arts = client.list_artifacts(run_id, path="shadow_audit")
    art_ok = any(a.path.endswith("shadow_promotion_manifest.json") for a in arts)
    return run_id, str(fetched.info.status), bool(art_ok)


def run_end_to_end_case_study(
    config: CaseStudyConfig | None = None,
    work_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute the full Station 20 B2B/FinTech lifecycle + offline shadow validation study."""
    cfg = config or CaseStudyConfig()
    train_df, cal_df, test_df, stress_df = generate_fintech_churn_dataset(cfg)

    # 1. Verify entity-disjoint & strict chronological ordering
    s_tr = set(train_df["account_id"].tolist())
    s_ca = set(cal_df["account_id"].tolist())
    s_te = set(test_df["account_id"].tolist())
    s_st = set(stress_df["account_id"].tolist())
    entity_disjoint = (
        len(s_tr & s_ca) == 0
        and len(s_tr & s_te) == 0
        and len(s_ca & s_te) == 0
        and len((s_tr | s_ca | s_te) & s_st) == 0
    )
    temporal_ok = bool(
        train_df["event_date"].max() < cal_df["event_date"].min()
        and cal_df["event_date"].max() < test_df["event_date"].min()
        and test_df["event_date"].max() < stress_df["event_date"].min()
    )

    in_dist_all = pd.concat([train_df, cal_df, test_df], ignore_index=True)
    ds_sha = hashlib.sha256(
        pd.util.hash_pandas_object(in_dist_all, index=False).to_numpy(dtype=np.uint64).tobytes()
    ).hexdigest()

    X_train, y_train = train_df[ALL_MODEL_FEATURES], train_df["churn"].to_numpy(dtype=int)
    X_cal, y_cal = cal_df[ALL_MODEL_FEATURES], cal_df["churn"].to_numpy(dtype=int)
    X_test, y_test = test_df[ALL_MODEL_FEATURES], test_df["churn"].to_numpy(dtype=int)

    # Split calibration window chronologically into probability calibration (50%) and conformalization (50%)
    cal_sorted_idx = np.argsort(cal_df["event_date"].to_numpy())
    mid = len(cal_sorted_idx) // 2
    idx_cal_prob = cal_sorted_idx[:mid]
    idx_cal_conf = cal_sorted_idx[mid:]

    # 2. Leak-free @champion (LogisticRegression) vs. @challenger (LightGBM) fit strictly on train
    champ_pipe = Pipeline(
        [
            ("prep", build_preprocessor()),
            ("clf", LogisticRegression(max_iter=500, random_state=cfg.seed)),
        ]
    )
    champ_pipe.fit(X_train, y_train)
    champ_cal = CalibratedClassifierCV(estimator=FrozenEstimator(champ_pipe), method="sigmoid")
    champ_cal.fit(X_cal.iloc[idx_cal_prob], y_cal[idx_cal_prob])
    probs_champ_test = champ_cal.predict_proba(X_test)[:, 1]

    prep_chall = build_preprocessor()
    X_train_arr = np.asarray(prep_chall.fit_transform(X_train), dtype=np.float64)
    X_cal_arr = np.asarray(prep_chall.transform(X_cal), dtype=np.float64)
    X_test_arr = np.asarray(prep_chall.transform(X_test), dtype=np.float64)
    feat_names = list(prep_chall.get_feature_names_out())

    lgb_raw = lgb.LGBMClassifier(
        n_estimators=120,
        learning_rate=0.05,
        num_leaves=23,
        min_child_samples=20,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=cfg.seed,
        n_jobs=1,
        verbose=-1,
    )
    lgb_raw.fit(X_train_arr, y_train)
    probs_chall_raw_test = lgb_raw.predict_proba(X_test_arr)[:, 1]

    # 3. CalibratedClassifierCV (sigmoid) + MAPIE v1 (SplitConformalClassifier) strictly on cal window
    chall_cal = CalibratedClassifierCV(estimator=FrozenEstimator(lgb_raw), method="sigmoid")
    chall_cal.fit(X_cal_arr[idx_cal_prob], y_cal[idx_cal_prob])
    probs_chall_cal_cal = chall_cal.predict_proba(X_cal_arr)[:, 1]
    probs_chall_cal_test = chall_cal.predict_proba(X_test_arr)[:, 1]

    scc = SplitConformalClassifier(
        estimator=chall_cal,
        confidence_level=cfg.conformal_confidence,
        conformity_score="lac",
        prefit=True,
        random_state=cfg.seed,
    )
    scc.conformalize(X_cal_arr[idx_cal_conf], y_cal[idx_cal_conf])
    _, y_sets = scc.predict_set(X_test_arr)
    ps_bool = y_sets[:, :, 0].astype(bool)
    conf_coverage = float(np.mean(ps_bool[np.arange(len(y_test)), y_test]))
    set_sizes = ps_bool.sum(axis=1)
    conf_avg_size = float(np.mean(set_sizes))
    conf_singleton = float(np.mean(set_sizes == 1))
    conf_ambiguous = float(np.mean(set_sizes >= 2))

    # Cost-optimal threshold tuned strictly on cal window, evaluated on locked test
    opt_thr = select_cost_optimal_threshold(y_cal, probs_chall_cal_cal, cfg.fn_cost, cfg.fp_cost)
    cost_default = compute_business_cost(y_test, probs_chall_cal_test, 0.50, cfg.fn_cost, cfg.fp_cost)
    cost_opt = compute_business_cost(y_test, probs_chall_cal_test, opt_thr, cfg.fn_cost, cfg.fp_cost)

    # 4. Exact shap.TreeExplainer + automated worst-slice error audit
    shap_err, top_shap, slice_rows, worst_slice = audit_treeshap_and_slices(
        lgb_model=lgb_raw,
        X_test_proc=X_test_arr,
        feature_names=feat_names,
        y_test=y_test,
        probs_cal=probs_chall_cal_test,
        threshold=0.50,
        slices=test_df[SLICE_COL].to_numpy(),
    )

    # 5. fairlearn.metrics.MetricFrame subgroup parity gate across protected cohort
    y_pred_test = (probs_chall_cal_test >= 0.50).astype(int)
    groups_test = test_df[PROTECTED_COL].to_numpy()
    mf = MetricFrame(
        metrics={
            "selection_rate": selection_rate,
            "tpr": true_positive_rate,
            "fpr": false_positive_rate,
            "precision": lambda yt, yp: precision_score(yt, yp, zero_division=0),
        },
        y_true=y_test,
        y_pred=y_pred_test,
        sensitive_features=groups_test,
    )
    fair_by_group = {
        str(g): {k: round(float(v), 4) for k, v in row.items()}
        for g, row in mf.by_group.to_dict(orient="index").items()
    }
    dpd = float(demographic_parity_difference(y_test, y_pred_test, sensitive_features=groups_test))
    eod = float(equalized_odds_difference(y_test, y_pred_test, sensitive_features=groups_test))

    # 6. 10-quantile PSI + tie-safe scipy.stats.ks_2samp (in-dist test vs shifted stress)
    in_dist_drift = compute_drift_suite(train_df, test_df, NUMERIC_FEATURES)
    stress_drift = compute_drift_suite(train_df, stress_df, NUMERIC_FEATURES)
    in_dist_max_psi = max(d.psi for d in in_dist_drift)
    stress_max_psi = max(d.psi for d in stress_drift)

    # 7. Paired bootstrap statistical promotion decision + isolated SQLite MLflow 3.x run
    pr_ci, brier_ci, boot_d_pr, boot_d_brier = paired_bootstrap_deltas(
        y_test,
        probs_champ_test,
        probs_chall_cal_test,
        n_bootstrap=cfg.n_bootstrap,
        seed=cfg.seed,
    )

    champ_roc = float(roc_auc_score(y_test, probs_champ_test))
    champ_pr = float(average_precision_score(y_test, probs_champ_test))
    champ_brier = float(brier_score_loss(y_test, probs_champ_test))
    champ_ece = compute_ece(y_test, probs_champ_test)

    chall_raw_roc = float(roc_auc_score(y_test, probs_chall_raw_test))
    chall_raw_pr = float(average_precision_score(y_test, probs_chall_raw_test))
    chall_raw_brier = float(brier_score_loss(y_test, probs_chall_raw_test))
    chall_raw_ece = compute_ece(y_test, probs_chall_raw_test)

    chall_cal_roc = float(roc_auc_score(y_test, probs_chall_cal_test))
    chall_cal_pr = float(average_precision_score(y_test, probs_chall_cal_test))
    chall_cal_brier = float(brier_score_loss(y_test, probs_chall_cal_test))
    chall_cal_ece = compute_ece(y_test, probs_chall_cal_test)

    in_dist_gate = evaluate_shadow_promotion_gate(
        pr_ci=pr_ci,
        brier_ci=brier_ci,
        ece=chall_cal_ece,
        conformal_coverage=conf_coverage,
        eod=eod,
        dpd=dpd,
        max_psi=in_dist_max_psi,
        cfg=cfg,
    )
    stress_gate = evaluate_shadow_promotion_gate(
        pr_ci=pr_ci,
        brier_ci=brier_ci,
        ece=chall_cal_ece,
        conformal_coverage=conf_coverage,
        eod=eod,
        dpd=dpd,
        max_psi=stress_max_psi,
        cfg=cfg,
    )

    mlflow_metrics = {
        "champion_pr_auc": champ_pr,
        "challenger_cal_pr_auc": chall_cal_pr,
        "delta_pr_auc_mean": pr_ci.delta_mean,
        "delta_brier_mean": brier_ci.delta_mean,
        "challenger_cal_ece": chall_cal_ece,
        "conformal_coverage": conf_coverage,
        "fairness_eod": eod,
        "in_dist_max_psi": in_dist_max_psi,
        "stress_max_psi": stress_max_psi,
    }
    manifest = {
        "dataset_sha256": ds_sha,
        "in_dist_decision": in_dist_gate.decision,
        "stress_decision": stress_gate.decision,
        "worst_slice": worst_slice.slice_name,
        "top_shap_features": top_shap,
    }

    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        run_id, run_status, art_ok = log_shadow_mlflow_run(
            work_dir=work_dir,
            seed=cfg.seed,
            metrics=mlflow_metrics,
            manifest=manifest,
        )
    else:
        with tempfile.TemporaryDirectory(prefix="sdc_t02_s20_") as td:
            run_id, run_status, art_ok = log_shadow_mlflow_run(
                work_dir=Path(td),
                seed=cfg.seed,
                metrics=mlflow_metrics,
                manifest=manifest,
            )

    report = CaseStudyReport(
        n_in_dist_rows=len(in_dist_all),
        n_train_rows=len(train_df),
        n_cal_rows=len(cal_df),
        n_test_rows=len(test_df),
        n_stress_rows=len(stress_df),
        dataset_sha256=ds_sha,
        entity_disjoint_verified=entity_disjoint,
        temporal_order_verified=temporal_ok,
        champion_roc_auc=round(champ_roc, 4),
        champion_pr_auc=round(champ_pr, 4),
        champion_brier=round(champ_brier, 4),
        champion_ece=round(champ_ece, 4),
        challenger_raw_roc_auc=round(chall_raw_roc, 4),
        challenger_raw_pr_auc=round(chall_raw_pr, 4),
        challenger_raw_brier=round(chall_raw_brier, 4),
        challenger_raw_ece=round(chall_raw_ece, 4),
        challenger_cal_roc_auc=round(chall_cal_roc, 4),
        challenger_cal_pr_auc=round(chall_cal_pr, 4),
        challenger_cal_brier=round(chall_cal_brier, 4),
        challenger_cal_ece=round(chall_cal_ece, 4),
        cost_optimal_threshold=opt_thr,
        test_cost_default_050=round(cost_default, 2),
        test_cost_optimal_thr=round(cost_opt, 2),
        conformal_target_coverage=cfg.conformal_confidence,
        conformal_empirical_coverage=round(conf_coverage, 4),
        conformal_avg_set_size=round(conf_avg_size, 4),
        conformal_singleton_rate=round(conf_singleton, 4),
        conformal_ambiguous_rate=round(conf_ambiguous, 4),
        shap_max_additivity_error=float(f"{shap_err:.3e}"),
        top_shap_features=top_shap,
        worst_slice_name=worst_slice.slice_name,
        worst_slice_fnr=worst_slice.fnr,
        slice_audit=slice_rows,
        fairness_dpd=round(dpd, 4),
        fairness_eod=round(eod, 4),
        fairness_by_group=fair_by_group,
        in_dist_max_psi=round(in_dist_max_psi, 4),
        stress_max_psi=round(stress_max_psi, 4),
        in_dist_drift=in_dist_drift,
        stress_drift=stress_drift,
        bootstrap_delta_pr_auc=pr_ci,
        bootstrap_delta_brier=brier_ci,
        in_dist_gate=in_dist_gate,
        stress_gate=stress_gate,
        mlflow_run_id=run_id,
        mlflow_run_status=run_status,
        mlflow_artifact_verified=art_ok,
    )
    return {
        "report": report,
        "y_test": y_test,
        "probs_champ_test": probs_champ_test,
        "probs_chall_raw_test": probs_chall_raw_test,
        "probs_chall_cal_test": probs_chall_cal_test,
        "boot_d_pr": boot_d_pr,
        "boot_d_brier": boot_d_brier,
    }


def build_case_study_figure(results: dict[str, Any], dpi: int = 110) -> tuple[Any, Any]:
    """Build 2x2 shadow-audit diagnostic figure: Bootstrap Delta, Reliability, Fairness, and PSI Shift."""
    rep: CaseStudyReport = results["report"]
    y_test = results["y_test"]
    p_champ = results["probs_champ_test"]
    p_raw = results["probs_chall_raw_test"]
    p_cal = results["probs_chall_cal_test"]
    boot_pr = results["boot_d_pr"]
    boot_br = results["boot_d_brier"]

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), dpi=dpi)
    ax_boot, ax_rel, ax_fair, ax_psi = axes.ravel()

    # Panel 1: Champion vs Challenger Paired Bootstrap Delta PR-AUC & Delta Brier
    ax_boot.hist(boot_pr, bins=26, color="#145A46", alpha=0.80, edgecolor="white", label="Delta PR-AUC (+ better)")
    ax_boot.hist(boot_br, bins=26, color="#2563EB", alpha=0.72, edgecolor="white", label="Delta Brier (- better)")
    ax_boot.axvline(0.0, color="#DC2626", linestyle="--", linewidth=1.6, label="No-Lift Boundary (0.0)")
    ax_boot.axvspan(
        rep.bootstrap_delta_pr_auc.ci_low,
        rep.bootstrap_delta_pr_auc.ci_high,
        color="#145A46",
        alpha=0.14,
    )
    ax_boot.set_title(
        f"1. Paired Bootstrap (Challenger - Champion)\n"
        f"Delta PR-AUC: +{rep.bootstrap_delta_pr_auc.delta_mean:.3f} "
        f"[{rep.bootstrap_delta_pr_auc.ci_low:.3f}, {rep.bootstrap_delta_pr_auc.ci_high:.3f}]",
        fontsize=10.0,
        fontweight="bold",
    )
    ax_boot.set_xlabel("Bootstrap Metric Difference (Locked Test)")
    ax_boot.set_ylabel("Resample Frequency")
    ax_boot.legend(frameon=False, fontsize=8.3, loc="upper center")
    ax_boot.grid(axis="y", alpha=0.25, linestyle=":")

    # Panel 2: Reliability / Calibration Curve + Conformal Coverage Annotation
    for label, probs, color, ls in [
        (f"@champion LogReg (ECE={rep.champion_ece:.3f})", p_champ, "#64748B", "--"),
        (f"@challenger Raw LGBM (ECE={rep.challenger_raw_ece:.3f})", p_raw, "#D97706", ":"),
        (f"@challenger Calibrated (ECE={rep.challenger_cal_ece:.3f})", p_cal, "#145A46", "-"),
    ]:
        frac_pos, mean_pred = calibration_curve(y_test, probs, n_bins=8, strategy="quantile")
        ax_rel.plot(mean_pred, frac_pos, marker="o", linewidth=2.0, linestyle=ls, color=color, label=label)
    ax_rel.plot([0, 1], [0, 1], color="#0F172A", linestyle="--", linewidth=1.0, alpha=0.55)
    ax_rel.set_title(
        f"2. Reliability & MAPIE Conformal (Cov={rep.conformal_empirical_coverage:.3f}, "
        f"AvgSet={rep.conformal_avg_set_size:.2f})",
        fontsize=10.0,
        fontweight="bold",
    )
    ax_rel.set_xlabel("Mean Predicted Probability")
    ax_rel.set_ylabel("Empirical Churn Rate")
    ax_rel.legend(frameon=False, fontsize=8.2, loc="upper left")
    ax_rel.grid(alpha=0.25, linestyle=":")

    # Panel 3: Fairlearn MetricFrame Subgroup Parity
    groups = sorted(rep.fairness_by_group.keys())
    x = np.arange(len(groups))
    w = 0.26
    tprs = [rep.fairness_by_group[g]["tpr"] for g in groups]
    fprs = [rep.fairness_by_group[g]["fpr"] for g in groups]
    sels = [rep.fairness_by_group[g]["selection_rate"] for g in groups]
    ax_fair.bar(x - w, tprs, width=w, color="#145A46", label="TPR")
    ax_fair.bar(x, sels, width=w, color="#2563EB", label="Selection Rate")
    ax_fair.bar(x + w, fprs, width=w, color="#D97706", label="FPR")
    ax_fair.set_xticks(x)
    ax_fair.set_xticklabels(groups, fontsize=8.8)
    ax_fair.set_ylim(0.0, 1.05)
    ax_fair.set_title(
        f"3. Fairlearn MetricFrame Parity (EOD={rep.fairness_eod:.3f}, DPD={rep.fairness_dpd:.3f})\n"
        f"Worst Operational Slice: {rep.worst_slice_name} (FNR={rep.worst_slice_fnr:.3f})",
        fontsize=9.8,
        fontweight="bold",
    )
    ax_fair.set_ylabel("Rate")
    ax_fair.legend(frameon=False, fontsize=8.3, loc="upper right")
    ax_fair.grid(axis="y", alpha=0.25, linestyle=":")

    # Panel 4: 10-Quantile PSI Covariate Shift Audit (In-Dist Test vs Shifted Stress)
    feats = [d.feature for d in rep.in_dist_drift]
    y_pos = np.arange(len(feats))
    psi_in = [d.psi for d in rep.in_dist_drift]
    psi_st = [d.psi for d in rep.stress_drift]
    ax_psi.barh(y_pos - 0.18, psi_in, height=0.34, color="#145A46", label="Locked Test (In-Dist)")
    ax_psi.barh(y_pos + 0.18, psi_st, height=0.34, color="#DC2626", alpha=0.88, label="Shifted Stress Cohort")
    ax_psi.axvline(0.10, color="#D97706", linestyle=":", linewidth=1.4, label="Watch (0.10)")
    ax_psi.axvline(0.25, color="#991B1B", linestyle="--", linewidth=1.6, label="Block Gate (0.25)")
    ax_psi.set_yticks(y_pos)
    ax_psi.set_yticklabels(feats, fontsize=8.5)
    ax_psi.set_xlabel("10-Quantile PSI")
    ax_psi.set_title(
        f"4. Shift Stress Audit (Test max PSI={rep.in_dist_max_psi:.3f} vs Stress={rep.stress_max_psi:.3f})",
        fontsize=10.0,
        fontweight="bold",
    )
    ax_psi.legend(frameon=False, fontsize=8.0, loc="lower right")
    ax_psi.grid(axis="x", alpha=0.25, linestyle=":")

    for ax in (ax_boot, ax_rel, ax_fair, ax_psi):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig, axes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Station 20: End-to-End FinTech Case Study & Shadow Validation")
    parser.add_argument("--out", type=Path, default=None, help="Optional PNG output path for 2x2 diagnostic figure")
    parser.add_argument("--dpi", type=int, default=110, help="Output PNG DPI (default: 110)")
    parser.add_argument("--json", action="store_true", help="Emit full CaseStudyReport as JSON")
    args = parser.parse_args(argv)

    res = run_end_to_end_case_study()
    rep: CaseStudyReport = res["report"]

    if args.json:
        print(rep.model_dump_json(indent=2))
    else:
        print(
            f"Data ({rep.n_in_dist_rows:,} in-dist + {rep.n_stress_rows:,} stress | sha={rep.dataset_sha256[:12]}...): "
            f"entity_disjoint={rep.entity_disjoint_verified} | temporal_order={rep.temporal_order_verified}"
        )
        print(
            f"@champion LogReg: PR-AUC={rep.champion_pr_auc:.4f}, Brier={rep.champion_brier:.4f}, ECE={rep.champion_ece:.4f} | "
            f"@challenger Calibrated LGBM: PR-AUC={rep.challenger_cal_pr_auc:.4f}, Brier={rep.challenger_cal_brier:.4f}, ECE={rep.challenger_cal_ece:.4f}"
        )
        print(
            f"Paired Bootstrap (95% CI): Delta PR-AUC={rep.bootstrap_delta_pr_auc.delta_mean:+.4f} "
            f"[{rep.bootstrap_delta_pr_auc.ci_low:+.4f}, {rep.bootstrap_delta_pr_auc.ci_high:+.4f}] | "
            f"Delta Brier={rep.bootstrap_delta_brier.delta_mean:+.4f} "
            f"[{rep.bootstrap_delta_brier.ci_low:+.4f}, {rep.bootstrap_delta_brier.ci_high:+.4f}]"
        )
        print(
            f"MAPIE Conformal (target={rep.conformal_target_coverage:.2f}): "
            f"cov={rep.conformal_empirical_coverage:.4f}, avg_set={rep.conformal_avg_set_size:.3f} | "
            f"TreeSHAP additivity_err={rep.shap_max_additivity_error:.2e} | "
            f"Worst slice={rep.worst_slice_name} (FNR={rep.worst_slice_fnr:.3f})"
        )
        print(
            f"Fairlearn: EOD={rep.fairness_eod:.4f}, DPD={rep.fairness_dpd:.4f} | "
            f"10-Quantile PSI: test={rep.in_dist_max_psi:.4f} vs stress={rep.stress_max_psi:.4f}"
        )
        print(
            f"Shadow Gate: in_dist={rep.in_dist_gate.decision} | stress={rep.stress_gate.decision} | "
            f"MLflow SQLite status={rep.mlflow_run_status} (artifact_verified={rep.mlflow_artifact_verified})"
        )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fig, _ = build_case_study_figure(res, dpi=args.dpi)
        try:
            fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
        finally:
            plt.close(fig)
        print(f"Saved case study shadow-audit figure to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
