#!/usr/bin/env python3
"""Station 03 Lab: Mixed-Type ColumnTransformer, MNAR Indicators, Cross-Fitted TargetEncoder, RobustScaler & Periodic Splines."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import matplotlib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    RobustScaler,
    SplineTransformer,
    StandardScaler,
    TargetEncoder,
)

NUMERIC_COLS: tuple[str, ...] = (
    "tx_amount_sar",
    "credit_limit_sar",
    "account_tenure_days",
    "income_mcar",
    "bureau_score_mar",
    "debt_ratio_mnar",
)
HIGH_CARD_CAT_COLS: tuple[str, ...] = ("merchant_id",)
LOW_CARD_CAT_COLS: tuple[str, ...] = ("channel",)
CYCLICAL_HOUR_COL = "event_hour"
TARGET_COL = "is_high_risk"


class PreprocessingContract(BaseModel):
    """Pydantic v2 contract documenting mixed-type preprocessing choices and safety invariants."""

    model_config = ConfigDict(frozen=True)

    numeric_cols: tuple[str, ...] = Field(min_length=1)
    high_card_cat_cols: tuple[str, ...] = Field(min_length=1)
    low_card_cat_cols: tuple[str, ...] = Field(min_length=1)
    cyclical_hour_col: str = Field(min_length=1)
    add_missing_indicator: bool = True
    scaler_kind: Literal["robust", "standard"] = "robust"
    target_encoding_mode: Literal["cross_fitted_oof", "naive_in_fold"] = "cross_fitted_oof"
    spline_n_knots: int = Field(default=6, ge=4)


class DomainRatioTransformer(BaseEstimator, TransformerMixin):
    """Leak-free, NaN-safe domain feature transformer creating log1p spend & credit utilization ratio."""

    def __init__(self, amount_col: str = "tx_amount_sar", limit_col: str = "credit_limit_sar") -> None:
        self.amount_col = amount_col
        self.limit_col = limit_col

    def fit(self, X: pd.DataFrame, y: Any = None) -> DomainRatioTransformer:
        self.amount_median_ = float(np.nanmedian(X[self.amount_col].to_numpy(dtype=float)))
        self.limit_median_ = float(np.nanmedian(X[self.limit_col].to_numpy(dtype=float)))
        if not np.isfinite(self.amount_median_):
            self.amount_median_ = 0.0
        if not np.isfinite(self.limit_median_) or self.limit_median_ <= 0.0:
            self.limit_median_ = 1000.0
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        amt = pd.to_numeric(X[self.amount_col], errors="coerce").fillna(self.amount_median_).to_numpy(dtype=float)
        lim = pd.to_numeric(X[self.limit_col], errors="coerce").fillna(self.limit_median_).to_numpy(dtype=float)
        amt_clipped = np.clip(amt, 0.0, None)
        lim_safe = np.clip(lim, 1.0, None)
        log_amount = np.log1p(amt_clipped)
        utilization = np.clip(amt_clipped / lim_safe, 0.0, 20.0)
        return np.column_stack([log_amount, utilization])


class NaiveInFoldTargetEncoder(BaseEstimator, TransformerMixin):
    """Intentionally flawed IN-FOLD target encoder (no cross-fitting) used to expose train/val overfitting."""

    def __init__(self, smoothing: float = 0.5) -> None:
        self.smoothing = smoothing

    def fit(self, X: pd.DataFrame | np.ndarray, y: np.ndarray) -> NaiveInFoldTargetEncoder:
        arr = np.asarray(X, dtype=object)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        y_arr = np.asarray(y, dtype=float)
        self.prior_ = float(np.mean(y_arr))
        self.mappings_: list[dict[Any, float]] = []
        for col_idx in range(arr.shape[1]):
            col_vals = arr[:, col_idx]
            mapping: dict[Any, float] = {}
            for cat in pd.unique(col_vals):
                mask = col_vals == cat
                cnt = int(np.sum(mask))
                mean_y = float(np.mean(y_arr[mask]))
                mapping[cat] = (cnt * mean_y + self.smoothing * self.prior_) / (cnt + self.smoothing)
            self.mappings_.append(mapping)
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=object)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        out = np.empty(arr.shape, dtype=float)
        for col_idx, mapping in enumerate(self.mappings_):
            out[:, col_idx] = [mapping.get(v, self.prior_) for v in arr[:, col_idx]]
        return out


class SinCosHourTransformer(BaseEstimator, TransformerMixin):
    """Single-harmonic cyclical sin/cos encoder for 24-hour timestamps."""

    def fit(self, X: Any, y: Any = None) -> SinCosHourTransformer:
        return self

    def transform(self, X: Any) -> np.ndarray:
        hours = np.asarray(X, dtype=float).reshape(-1) % 24.0
        angle = 2.0 * np.pi * hours / 24.0
        return np.column_stack([np.sin(angle), np.cos(angle)])


def generate_messy_fintech_dataset(n_samples: int = 960, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic messy mixed-type tabular dataset with outliers, MCAR/MAR/MNAR, high-card cats, & diurnal hours."""
    rng = np.random.default_rng(seed)

    # Skewed transaction amount + 3% heavy whale outliers
    tx_amount_sar = rng.lognormal(mean=5.4, sigma=0.75, size=n_samples)
    outlier_idx = rng.choice(n_samples, size=max(10, int(0.03 * n_samples)), replace=False)
    tx_amount_sar[outlier_idx] = rng.uniform(45_000.0, 120_000.0, size=len(outlier_idx))

    credit_limit_sar = rng.lognormal(mean=7.6, sigma=0.45, size=n_samples).clip(500.0, 40_000.0)
    account_tenure_days = rng.gamma(shape=2.2, scale=140.0, size=n_samples).clip(5.0, 1800.0)
    income_clean = rng.lognormal(mean=9.1, sigma=0.35, size=n_samples)
    bureau_clean = rng.normal(660.0, 75.0, size=n_samples).clip(350.0, 850.0)
    debt_ratio_clean = rng.beta(2.2, 4.5, size=n_samples)

    # Cyclical hour-of-day with asymmetric midnight surge + sharp afternoon micro-peak
    event_hour = rng.uniform(0.0, 24.0, size=n_samples)
    dist_midnight = np.minimum(event_hour, 24.0 - event_hour)
    diurnal_risk = (
        2.1 * np.exp(-0.5 * (dist_midnight / 2.2) ** 2)
        + 1.15 * np.exp(-0.5 * ((event_hour - 13.5) / 1.4) ** 2)
        - 0.75
    )

    # High-cardinality merchants (90 merchants: 15 genuinely risky, 75 noisy/rare)
    n_merchants = 90
    merchant_ids = [f"MCH_{i:03d}" for i in range(n_merchants)]
    # Power-law / imbalanced frequencies so many merchants are rare
    weights = np.linspace(4.0, 0.4, n_merchants)
    weights = weights / weights.sum()
    merchant_col = rng.choice(merchant_ids, size=n_samples, p=weights)
    merchant_effect_map = {
        m: (0.95 if i < 10 else (-0.45 if i < 20 else 0.0)) for i, m in enumerate(merchant_ids)
    }
    merchant_signal = np.array([merchant_effect_map[m] for m in merchant_col], dtype=float)

    channel_col = rng.choice(["app", "web", "pos", "ivr"], size=n_samples, p=[0.48, 0.28, 0.16, 0.08])
    channel_signal = np.where(channel_col == "web", 0.45, np.where(channel_col == "ivr", 0.55, -0.15))

    utilization = np.clip(tx_amount_sar / credit_limit_sar, 0.0, 10.0)
    logit = (
        -1.35
        + 0.42 * np.log1p(np.minimum(tx_amount_sar, 10_000.0)) * 0.25
        + 0.65 * np.minimum(utilization, 3.0)
        - 0.0012 * account_tenure_days
        - 0.006 * (bureau_clean - 650.0)
        + 2.35 * (debt_ratio_clean - 0.35)
        + diurnal_risk
        + merchant_signal
        + channel_signal
        + rng.normal(0.0, 0.55, size=n_samples)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    y = (rng.random(n_samples) < prob).astype(int)

    # Inject explicit MCAR, MAR, MNAR missingness mechanisms:
    # 1. MCAR: independent 16% coin flip
    income_mcar = income_clean.copy()
    income_mcar[rng.random(n_samples) < 0.16] = np.nan

    # 2. MAR: depends ONLY on observed account_tenure_days (< 180d -> 55% missing, else 4%)
    bureau_score_mar = bureau_clean.copy()
    mar_prob = np.where(account_tenure_days < 180.0, 0.55, 0.04)
    bureau_score_mar[rng.random(n_samples) < mar_prob] = np.nan

    # 3. MNAR: depends directly on the unobserved high-risk value / target!
    debt_ratio_mnar = debt_ratio_clean.copy()
    mnar_prob = np.where((debt_ratio_clean > 0.42) | (y == 1), 0.62, 0.07)
    debt_ratio_mnar[rng.random(n_samples) < mnar_prob] = np.nan

    return pd.DataFrame(
        {
            "tx_amount_sar": np.round(tx_amount_sar, 2),
            "credit_limit_sar": np.round(credit_limit_sar, 2),
            "account_tenure_days": np.round(account_tenure_days, 1),
            "income_mcar": np.round(income_mcar, 2),
            "bureau_score_mar": np.round(bureau_score_mar, 1),
            "debt_ratio_mnar": np.round(debt_ratio_mnar, 4),
            "merchant_id": merchant_col,
            "channel": channel_col,
            CYCLICAL_HOUR_COL: np.round(event_hour, 3),
            TARGET_COL: y,
        }
    )


def make_periodic_hour_spline(n_knots: int = 6, degree: int = 3) -> SplineTransformer:
    """Create a periodic B-spline transformer over [0, 24] hours so hour 0.0 == hour 24.0."""
    knots = np.linspace(0.0, 24.0, n_knots).reshape(-1, 1)
    return SplineTransformer(
        n_knots=n_knots,
        degree=degree,
        knots=knots,
        extrapolation="periodic",
        include_bias=False,
    )


def build_production_preprocessing_pipeline(seed: int = 42) -> Pipeline:
    """Build the full mixed-type ColumnTransformer + LogisticRegression production pipeline."""
    numeric_branch = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", RobustScaler()),
        ]
    )
    ratio_branch = Pipeline(
        [
            ("ratios", DomainRatioTransformer()),
            ("scale", RobustScaler()),
        ]
    )
    high_card_branch = Pipeline(
        [
            (
                "te",
                TargetEncoder(
                    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed),
                    smooth="auto",
                    target_type="binary",
                ),
            ),
            ("scale", StandardScaler()),
        ]
    )
    low_card_branch = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    cyclical_branch = make_periodic_hour_spline(n_knots=6, degree=3)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_branch, list(NUMERIC_COLS)),
            ("ratios", ratio_branch, ["tx_amount_sar", "credit_limit_sar"]),
            ("high_card", high_card_branch, list(HIGH_CARD_CAT_COLS)),
            ("low_card", low_card_branch, list(LOW_CARD_CAT_COLS)),
            ("hour_spline", cyclical_branch, [CYCLICAL_HOUR_COL]),
        ],
        remainder="drop",
    )
    return Pipeline(
        [
            ("prep", preprocessor),
            ("clf", LogisticRegression(max_iter=600, random_state=seed)),
        ]
    )


def benchmark_missingness_mechanisms(df: pd.DataFrame, seed: int = 42) -> dict[str, float]:
    """Diagnose MCAR/MAR/MNAR target correlation and prove add_indicator=True rescues MNAR signal."""
    y = df[TARGET_COL].to_numpy(dtype=int)
    mcar_corr = float(abs(np.corrcoef(df["income_mcar"].isna().astype(float), y)[0, 1]))
    mar_tenure_corr = float(
        abs(np.corrcoef(df["bureau_score_mar"].isna().astype(float), df["account_tenure_days"])[0, 1])
    )
    mnar_corr = float(abs(np.corrcoef(df["debt_ratio_mnar"].isna().astype(float), y)[0, 1]))

    X_mnar = df[["debt_ratio_mnar"]]
    X_tr, X_va, y_tr, y_va = train_test_split(X_mnar, y, test_size=0.30, stratify=y, random_state=seed)

    pipe_no_ind = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median", add_indicator=False)),
            ("scale", RobustScaler()),
            ("clf", LogisticRegression(max_iter=400, random_state=seed)),
        ]
    )
    pipe_with_ind = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", RobustScaler()),
            ("clf", LogisticRegression(max_iter=400, random_state=seed)),
        ]
    )
    pipe_no_ind.fit(X_tr, y_tr)
    pipe_with_ind.fit(X_tr, y_tr)

    auc_no_ind = float(roc_auc_score(y_va, pipe_no_ind.predict_proba(X_va)[:, 1]))
    auc_with_ind = float(roc_auc_score(y_va, pipe_with_ind.predict_proba(X_va)[:, 1]))

    return {
        "mcar_target_abs_corr": mcar_corr,
        "mar_tenure_abs_corr": mar_tenure_corr,
        "mnar_target_abs_corr": mnar_corr,
        "mnar_auc_without_indicator": auc_no_ind,
        "mnar_auc_with_indicator": auc_with_ind,
        "mnar_indicator_gain": float(auc_with_ind - auc_no_ind),
    }


def benchmark_target_encoding_leakage(df: pd.DataFrame, seed: int = 42) -> dict[str, float]:
    """Contrast naive in-fold target encoding against scikit-learn's out-of-fold cross-fitted TargetEncoder."""
    rng = np.random.default_rng(seed + 11)
    # Combine real signal features + a pure-noise high-cardinality column (180 subcodes)
    work = df[["merchant_id", "bureau_score_mar", "debt_ratio_mnar", "account_tenure_days"]].copy()
    work["promo_subcode"] = rng.choice([f"SUB_{i:03d}" for i in range(180)], size=len(work))
    y = df[TARGET_COL].to_numpy(dtype=int)

    X_tr, X_va, y_tr, y_va = train_test_split(work, y, test_size=0.30, stratify=y, random_state=seed)
    cat_cols = ["merchant_id", "promo_subcode"]
    num_cols = ["bureau_score_mar", "debt_ratio_mnar", "account_tenure_days"]

    def _make_pipe(encoder: Any) -> Pipeline:
        ct = ColumnTransformer(
            [
                ("cat", Pipeline([("te", encoder), ("sc", StandardScaler())]), cat_cols),
                (
                    "num",
                    Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", RobustScaler())]),
                    num_cols,
                ),
            ]
        )
        return Pipeline(
            [
                ("prep", ct),
                ("clf", LogisticRegression(max_iter=500, random_state=seed)),
            ]
        )

    naive_pipe = _make_pipe(NaiveInFoldTargetEncoder(smoothing=0.25))
    oof_pipe = _make_pipe(
        TargetEncoder(
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed),
            smooth="auto",
            target_type="binary",
        )
    )

    naive_pipe.fit(X_tr, y_tr)
    oof_pipe.fit(X_tr, y_tr)

    naive_train_auc = float(roc_auc_score(y_tr, naive_pipe.predict_proba(X_tr)[:, 1]))
    naive_val_auc = float(roc_auc_score(y_va, naive_pipe.predict_proba(X_va)[:, 1]))
    oof_train_auc = float(roc_auc_score(y_tr, oof_pipe.predict_proba(X_tr)[:, 1]))
    oof_val_auc = float(roc_auc_score(y_va, oof_pipe.predict_proba(X_va)[:, 1]))

    return {
        "naive_train_auc": naive_train_auc,
        "naive_val_auc": naive_val_auc,
        "naive_overfit_gap": float(naive_train_auc - naive_val_auc),
        "oof_train_auc": oof_train_auc,
        "oof_val_auc": oof_val_auc,
        "oof_overfit_gap": float(oof_train_auc - oof_val_auc),
    }


def benchmark_outlier_scaling(df: pd.DataFrame) -> dict[str, float]:
    """Compare StandardScaler vs RobustScaler resilience under heavy transaction outliers."""
    spend = df[["tx_amount_sar"]].to_numpy(dtype=float)
    normal_mask = spend[:, 0] < 5_000.0

    std_scaled = StandardScaler().fit_transform(spend)[:, 0]
    rob_scaled = RobustScaler().fit_transform(spend)[:, 0]

    # Measure IQR spread of the normal 95%+ population: StandardScaler collapses it near 0!
    std_normal_iqr = float(np.percentile(std_scaled[normal_mask], 75) - np.percentile(std_scaled[normal_mask], 25))
    rob_normal_iqr = float(np.percentile(rob_scaled[normal_mask], 75) - np.percentile(rob_scaled[normal_mask], 25))

    return {
        "standard_normal_iqr": std_normal_iqr,
        "robust_normal_iqr": rob_normal_iqr,
        "iqr_preservation_ratio": float(rob_normal_iqr / max(std_normal_iqr, 1e-9)),
    }


def benchmark_cyclical_encoding(df: pd.DataFrame, seed: int = 42) -> dict[str, Any]:
    """Compare raw linear hour vs sin/cos vs periodic SplineTransformer on diurnal midnight-wraparound risk."""
    X_hour = df[[CYCLICAL_HOUR_COL]]
    y = df[TARGET_COL].to_numpy(dtype=int)
    X_tr, X_va, y_tr, y_va = train_test_split(X_hour, y, test_size=0.30, stratify=y, random_state=seed)

    models = {
        "raw_linear": Pipeline(
            [("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=500, random_state=seed))]
        ),
        "sin_cos": Pipeline(
            [("trig", SinCosHourTransformer()), ("clf", LogisticRegression(max_iter=500, random_state=seed))]
        ),
        "periodic_spline": Pipeline(
            [("spline", make_periodic_hour_spline(n_knots=6, degree=3)), ("clf", LogisticRegression(max_iter=500, random_state=seed))]
        ),
    }

    hour_grid = pd.DataFrame({CYCLICAL_HOUR_COL: np.linspace(0.0, 24.0, 241)})
    curves: dict[str, list[float]] = {}
    aucs: dict[str, float] = {}

    for name, pipe in models.items():
        pipe.fit(X_tr, y_tr)
        aucs[name] = float(roc_auc_score(y_va, pipe.predict_proba(X_va)[:, 1]))
        curves[name] = [float(p) for p in pipe.predict_proba(hour_grid)[:, 1]]

    # Verify periodic wraparound continuity: prediction at hour 0.0 == prediction at hour 24.0
    spline_wrap_diff = abs(curves["periodic_spline"][0] - curves["periodic_spline"][-1])
    linear_wrap_diff = abs(curves["raw_linear"][0] - curves["raw_linear"][-1])

    return {
        "aucs": aucs,
        "hour_grid": hour_grid[CYCLICAL_HOUR_COL].tolist(),
        "curves": curves,
        "spline_wraparound_diff": float(spline_wrap_diff),
        "linear_wraparound_diff": float(linear_wrap_diff),
    }


def run_preprocessing_benchmark(df: pd.DataFrame | None = None, seed: int = 42) -> dict[str, Any]:
    """Run all 4 preprocessing diagnostics plus full production pipeline stress test."""
    data = df if df is not None else generate_messy_fintech_dataset(n_samples=960, seed=seed)
    X = data.drop(columns=[TARGET_COL])
    y = data[TARGET_COL].to_numpy(dtype=int)
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)

    prod_pipe = build_production_preprocessing_pipeline(seed=seed)
    prod_pipe.fit(X_tr, y_tr)
    va_probs = prod_pipe.predict_proba(X_va)[:, 1]

    # Stress-test unseen categories + all-NaN numeric row + extreme outlier
    stress_df = pd.DataFrame(
        [
            {
                "tx_amount_sar": 950.0,
                "credit_limit_sar": 2000.0,
                "account_tenure_days": 90.0,
                "income_mcar": np.nan,
                "bureau_score_mar": np.nan,
                "debt_ratio_mnar": np.nan,
                "merchant_id": "MCH_UNSEEN_ABHA",
                "channel": "unseen_kiosk",
                CYCLICAL_HOUR_COL: 23.8,
            },
            {
                "tx_amount_sar": np.nan,
                "credit_limit_sar": np.nan,
                "account_tenure_days": np.nan,
                "income_mcar": np.nan,
                "bureau_score_mar": np.nan,
                "debt_ratio_mnar": np.nan,
                "merchant_id": "MCH_UNSEEN_TABUK",
                "channel": "web",
                CYCLICAL_HOUR_COL: 0.2,
            },
        ]
    )
    stress_probs = prod_pipe.predict_proba(stress_df)[:, 1]

    return {
        "n_rows": len(data),
        "positive_rate": float(y.mean()),
        "full_pipeline_roc_auc": float(roc_auc_score(y_va, va_probs)),
        "full_pipeline_pr_auc": float(average_precision_score(y_va, va_probs)),
        "stress_probs": [float(p) for p in stress_probs],
        "missingness": benchmark_missingness_mechanisms(data, seed=seed),
        "target_encoding": benchmark_target_encoding_leakage(data, seed=seed),
        "outlier_scaling": benchmark_outlier_scaling(data),
        "cyclical": benchmark_cyclical_encoding(data, seed=seed),
    }


def build_preprocessing_diagnostic_figure(
    results: dict[str, Any],
    dpi: int = 110,
) -> tuple[Any, tuple[Any, Any]]:
    """Build 2-panel plot: (1) Periodic Spline diurnal curves, (2) Naive vs Cross-Fitted TargetEncoder gap."""
    import matplotlib.pyplot as plt

    fig, (ax_cyc, ax_te) = plt.subplots(1, 2, figsize=(12.6, 4.8), dpi=dpi)

    # Panel 1: Periodic Spline vs Sin/Cos vs Raw Linear Hour
    cyc = results["cyclical"]
    hours = np.asarray(cyc["hour_grid"])
    ax_cyc.plot(hours, cyc["curves"]["raw_linear"], linestyle="--", color="#dc2626", linewidth=2.0, label=f"Raw Linear (AUC={cyc['aucs']['raw_linear']:.2f})")
    ax_cyc.plot(hours, cyc["curves"]["sin_cos"], linestyle="-.", color="#f59e0b", linewidth=2.0, label=f"Sin/Cos 1-Harmonic (AUC={cyc['aucs']['sin_cos']:.2f})")
    ax_cyc.plot(hours, cyc["curves"]["periodic_spline"], color="#2563eb", linewidth=2.4, label=f"Periodic Spline (AUC={cyc['aucs']['periodic_spline']:.2f})")
    ax_cyc.set_xlim(0.0, 24.0)
    ax_cyc.set_xticks([0, 4, 8, 12, 16, 20, 24])
    ax_cyc.set_xlabel("Hour of Day (00:00 wraps to 24:00)")
    ax_cyc.set_ylabel("Predicted Risk Probability")
    ax_cyc.set_title("Periodic SplineTransformer vs. Raw Hour & Sin/Cos", fontweight="bold")
    ax_cyc.legend(loc="upper center", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.4)
    ax_cyc.spines["top"].set_visible(False)
    ax_cyc.spines["right"].set_visible(False)

    # Panel 2: Naive In-Fold vs Cross-Fitted TargetEncoder Generalization Gap
    te = results["target_encoding"]
    miss = results["missingness"]
    groups = ["Naive In-Fold\nTargetEncoder", "Cross-Fitted OOF\nTargetEncoder", "MNAR Imputer\n(Indicator Off/On)"]
    bar1 = [te["naive_train_auc"], te["oof_train_auc"], miss["mnar_auc_without_indicator"]]
    bar2 = [te["naive_val_auc"], te["oof_val_auc"], miss["mnar_auc_with_indicator"]]

    x = np.arange(len(groups))
    w = 0.34
    b1 = ax_te.bar(x - w / 2, bar1, w, color=["#dc2626", "#2563eb", "#94a3b8"], alpha=0.88, label="Train AUC / Indicator Off")
    b2 = ax_te.bar(x + w / 2, bar2, w, color=["#fca5a5", "#16a34a", "#0f766e"], alpha=0.92, label="Val AUC / Indicator On")

    ax_te.set_xticks(x)
    ax_te.set_xticklabels(groups, fontsize=9.0)
    ax_te.set_ylim(0.45, 1.08)
    ax_te.set_ylabel("ROC-AUC")
    ax_te.set_title("Cross-Fitted TargetEncoder Gap & MNAR Rescue", fontweight="bold")
    ax_te.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.2)
    ax_te.spines["top"].set_visible(False)
    ax_te.spines["right"].set_visible(False)

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax_te.text(bar.get_x() + bar.get_width() / 2.0, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=8.4)

    fig.tight_layout()
    return fig, (ax_cyc, ax_te)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Station 03: Mixed-Type Preprocessing & Feature Engineering Lab.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument("--out", type=Path, default=None, help="Optional PNG output path.")
    parser.add_argument("--dpi", type=int, default=110, help="DPI for exported figure.")
    args = parser.parse_args(argv)

    contract = PreprocessingContract(
        numeric_cols=NUMERIC_COLS,
        high_card_cat_cols=HIGH_CARD_CAT_COLS,
        low_card_cat_cols=LOW_CARD_CAT_COLS,
        cyclical_hour_col=CYCLICAL_HOUR_COL,
    )
    results = run_preprocessing_benchmark(seed=args.seed)
    miss = results["missingness"]
    te = results["target_encoding"]
    sc = results["outlier_scaling"]
    cyc = results["cyclical"]

    print(f"PreprocessingContract validated: scaler={contract.scaler_kind}, te={contract.target_encoding_mode}")
    print(f"Full Production ColumnTransformer Pipeline -> ROC-AUC={results['full_pipeline_roc_auc']:.4f}, PR-AUC={results['full_pipeline_pr_auc']:.4f}")
    print(f"Unseen/All-NaN Stress Test Probs           -> {[round(p, 4) for p in results['stress_probs']]}")
    print(
        f"MNAR Indicator Rescue                      -> Off={miss['mnar_auc_without_indicator']:.4f} "
        f"vs On={miss['mnar_auc_with_indicator']:.4f} (gain=+{miss['mnar_indicator_gain']:.4f})"
    )
    print(
        f"TargetEncoder Gap (Train vs Val)           -> Naive: {te['naive_train_auc']:.4f}/{te['naive_val_auc']:.4f} "
        f"(gap={te['naive_overfit_gap']:.4f}) | Cross-Fitted: {te['oof_train_auc']:.4f}/{te['oof_val_auc']:.4f} "
        f"(gap={te['oof_overfit_gap']:.4f})"
    )
    print(
        f"Outlier Scaling IQR Preservation           -> Standard={sc['standard_normal_iqr']:.4f}, "
        f"Robust={sc['robust_normal_iqr']:.4f} ({sc['iqr_preservation_ratio']:.1f}x better)"
    )
    print(
        f"Cyclical Hour AUC                          -> Linear={cyc['aucs']['raw_linear']:.4f}, "
        f"Sin/Cos={cyc['aucs']['sin_cos']:.4f}, Periodic Spline={cyc['aucs']['periodic_spline']:.4f}"
    )

    if args.out is not None:
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, _axes = build_preprocessing_diagnostic_figure(results, dpi=args.dpi)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved diagnostic plot to {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
