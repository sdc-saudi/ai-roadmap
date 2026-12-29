"""Leakage-free ColumnTransformer + Pipeline benchmarking Dummy, LogisticRegression, and HistGradientBoosting."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, SplineTransformer, TargetEncoder

from .contracts import CostMatrixConfig, PredictionPointContract
from .dataset import (
    CYCLICAL_HOUR_COL,
    HIGH_CARD_CAT_FEATURES,
    LOW_CARD_CAT_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COL,
    generate_temporal_entity_dataset,
)
from .splitter import (
    PurgedEmbargoedTimeSeriesSplit,
    assert_leakage_free_split,
    build_locked_entity_temporal_split,
    build_stratified_group_cv,
)


def build_leakage_free_preprocessor(seed: int = 42) -> ColumnTransformer:
    """Build production ColumnTransformer with MNAR missing indicators, cross-fitted TargetEncoder,
    RobustScaler, OneHotEncoder(handle_unknown='ignore'), and periodic SplineTransformer.
    """
    hour_knots = np.linspace(0.0, 24.0, 6).reshape(-1, 1)

    numeric_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", RobustScaler()),
        ]
    )
    high_card_pipe = Pipeline(
        [
            (
                "target_enc",
                TargetEncoder(
                    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed),
                    smooth="auto",
                    target_type="binary",
                ),
            ),
            ("scaler", RobustScaler()),
        ]
    )
    low_card_pipe = Pipeline(
        [
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    cyclical_pipe = Pipeline(
        [
            (
                "periodic_spline",
                SplineTransformer(
                    n_knots=6,
                    degree=3,
                    knots=hour_knots,
                    extrapolation="periodic",
                    include_bias=False,
                ),
            )
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipe, list(NUMERIC_FEATURES)),
            ("high_card", high_card_pipe, list(HIGH_CARD_CAT_FEATURES)),
            ("low_card", low_card_pipe, list(LOW_CARD_CAT_FEATURES)),
            ("cyclical_hour", cyclical_pipe, [CYCLICAL_HOUR_COL]),
        ],
        remainder="drop",
        n_jobs=1,
    )


def build_model_pipelines(seed: int = 42) -> dict[str, Pipeline]:
    """Return DummyClassifier baseline + regularized LogisticRegression + HistGradientBoosting pipelines."""
    return {
        "dummy_most_frequent": Pipeline(
            [
                ("prep", build_leakage_free_preprocessor(seed=seed)),
                ("clf", DummyClassifier(strategy="most_frequent")),
            ]
        ),
        "logistic_regression": Pipeline(
            [
                ("prep", build_leakage_free_preprocessor(seed=seed)),
                ("clf", LogisticRegression(solver="lbfgs", max_iter=600, random_state=seed)),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                ("prep", build_leakage_free_preprocessor(seed=seed)),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_depth=4,
                        learning_rate=0.05,
                        max_iter=120,
                        min_samples_leaf=18,
                        l2_regularization=1.0,
                        random_state=seed,
                    ),
                ),
            ]
        ),
    }


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    cost_config: CostMatrixConfig,
) -> dict[str, Any]:
    """Evaluate classification probabilities with ranking, calibration, MCC, and business cost metrics."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.clip(np.asarray(y_prob, dtype=float), 1e-12, 1.0 - 1e-12)
    preds = (yp >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(yt, preds)),
        "f1": float(f1_score(yt, preds, zero_division=0)),
        "mcc": float(matthews_corrcoef(yt, preds)),
        "pr_auc": float(average_precision_score(yt, yp)),
        "roc_auc": float(roc_auc_score(yt, yp)),
        "log_loss": float(log_loss(yt, yp, labels=[0, 1])),
        "brier_score": float(brier_score_loss(yt, yp)),
        "cost": cost_config.evaluate_cost(yt, preds),
    }


def tune_threshold_on_validation(
    y_val: np.ndarray,
    val_prob: np.ndarray,
    cost_config: CostMatrixConfig,
) -> float:
    """Select optimal decision threshold tau* strictly on the validation split minimizing expected business cost."""
    grid = np.linspace(0.02, 0.90, cost_config.n_threshold_grid)
    best_tau = 0.50
    best_cost = float("inf")
    for tau in grid:
        c = float(cost_config.evaluate_cost(y_val, (val_prob >= tau).astype(int))["total_cost_sar"])
        if c < best_cost:
            best_cost = c
            best_tau = float(tau)
    return best_tau


def verify_zero_target_encoding_leakage(
    df: pd.DataFrame,
    contract: PredictionPointContract,
    seed: int = 42,
) -> dict[str, Any]:
    """Prove that test labels CANNOT affect training target-encoding transforms (zero leakage)."""
    split = build_locked_entity_temporal_split(
        df,
        label_horizon_days=contract.label_horizon_days,
        embargo_days=contract.embargo_days,
        seed=seed,
    )
    X_all = contract.extract_safe_features(df)
    y_all = df[contract.target_col].to_numpy(dtype=int)

    X_train = X_all.iloc[split.train_idx]
    y_train = y_all[split.train_idx]
    X_test = X_all.iloc[split.test_idx]

    # Fit preprocessor A on train split with original full dataset untouched
    prep_a = build_leakage_free_preprocessor(seed=seed)
    X_train_enc_a = prep_a.fit_transform(X_train, y_train)
    X_test_enc_a = prep_a.transform(X_test)

    # Flip EVERY test label in a copied DataFrame, then re-fit preprocessor B strictly on train split
    df_flipped = df.copy()
    df_flipped.iloc[split.test_idx, df_flipped.columns.get_loc(contract.target_col)] = 1 - y_all[split.test_idx]
    X_train_b = contract.extract_safe_features(df_flipped).iloc[split.train_idx]
    y_train_b = df_flipped[contract.target_col].to_numpy(dtype=int)[split.train_idx]
    X_test_b = contract.extract_safe_features(df_flipped).iloc[split.test_idx]

    prep_b = build_leakage_free_preprocessor(seed=seed)
    X_train_enc_b = prep_b.fit_transform(X_train_b, y_train_b)
    X_test_enc_b = prep_b.transform(X_test_b)

    # Cross-fitted fit_transform on train differs from naive full-train mean (proving out-of-fold cross-fitting!)
    te_fitted = prep_a.named_transformers_["high_card"].named_steps["target_enc"]
    te_oof_train = prep_a.named_transformers_["high_card"].fit_transform(X_train[list(HIGH_CARD_CAT_FEATURES)], y_train)
    te_infold_apply = prep_a.named_transformers_["high_card"].transform(X_train[list(HIGH_CARD_CAT_FEATURES)])
    oof_differs_from_infold = not np.allclose(te_oof_train, te_infold_apply)

    return {
        "train_transform_identical_under_test_label_flip": bool(np.array_equal(X_train_enc_a, X_train_enc_b)),
        "test_transform_identical_under_test_label_flip": bool(np.array_equal(X_test_enc_a, X_test_enc_b)),
        "cross_fitted_oof_active": bool(oof_differs_from_infold),
        "n_encoded_categories": int(len(te_fitted.encodings_[0])),
    }


def run_capstone_benchmark(
    seed: int = 42,
    contract: PredictionPointContract | None = None,
    cost_config: CostMatrixConfig | None = None,
) -> dict[str, Any]:
    """Execute end-to-end leakage-safe capstone workflow and return complete audit + locked test metrics."""
    active_contract = contract or PredictionPointContract()
    active_cost = cost_config or CostMatrixConfig()
    df = generate_temporal_entity_dataset(n_entities=150, periods_per_entity=8, seed=seed)

    # 1. Enforce PredictionPointContract (selects only pre-prediction features, excludes post-event traps)
    X_safe = active_contract.extract_safe_features(df)
    y = df[active_contract.target_col].to_numpy(dtype=int)

    # 2. Build locked Train / Validation / Future+Unseen-Entity Test split
    split = build_locked_entity_temporal_split(
        df,
        entity_col=active_contract.entity_col,
        time_col=active_contract.time_col,
        target_col=active_contract.target_col,
        label_horizon_days=active_contract.label_horizon_days,
        embargo_days=active_contract.embargo_days,
        seed=seed,
    )

    X_train, y_train = X_safe.iloc[split.train_idx], y[split.train_idx]
    X_val, y_val = X_safe.iloc[split.val_idx], y[split.val_idx]
    X_test, y_test = X_safe.iloc[split.test_idx], y[split.test_idx]

    # 3. Audit StratifiedGroupKFold and PurgedEmbargoedTimeSeriesSplit on development pool
    dev_idx = np.concatenate([split.train_idx, split.val_idx])
    dev_df = df.iloc[dev_idx].reset_index(drop=True)
    sgkf = build_stratified_group_cv(n_splits=5, seed=seed)
    sgkf_audits = [
        assert_leakage_free_split(
            dev_df,
            tr,
            va,
            require_entity_disjoint=True,
            require_strict_temporal=False,
        )
        for tr, va in sgkf.split(dev_df, dev_df[TARGET_COL], dev_df[active_contract.entity_col])
    ]

    purged_cv = PurgedEmbargoedTimeSeriesSplit(
        n_splits=3,
        label_horizon_days=active_contract.label_horizon_days,
        embargo_days=active_contract.embargo_days,
        min_train_rows=40,
        enforce_entity_disjoint=True,
    )
    purged_audits = [
        assert_leakage_free_split(
            df,
            tr,
            va,
            label_horizon_days=active_contract.label_horizon_days,
            embargo_days=active_contract.embargo_days,
            require_entity_disjoint=True,
            require_strict_temporal=True,
        )
        for tr, va in purged_cv.split(df)
    ]

    # 4. Fit pipelines on Train only, tune threshold on Validation only, evaluate on Locked Test
    pipelines = build_model_pipelines(seed=seed)
    locked_test_results: dict[str, dict[str, Any]] = {}
    tuned_thresholds: dict[str, float] = {}

    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        val_prob = pipe.predict_proba(X_val)[:, 1]
        test_prob = pipe.predict_proba(X_test)[:, 1]
        tau_star = 0.50 if name == "dummy_most_frequent" else tune_threshold_on_validation(y_val, val_prob, active_cost)
        tuned_thresholds[name] = tau_star
        locked_test_results[name] = evaluate_predictions(y_test, test_prob, threshold=tau_star, cost_config=active_cost)

    te_proof = verify_zero_target_encoding_leakage(df, active_contract, seed=seed)

    return {
        "n_rows": len(df),
        "n_entities": int(df[active_contract.entity_col].nunique()),
        "split_sizes": {"train": len(y_train), "val": len(y_val), "test": len(y_test)},
        "positive_rates": {
            "train": float(np.mean(y_train)),
            "val": float(np.mean(y_val)),
            "test": float(np.mean(y_test)),
        },
        "train_val_audit": split.train_val_audit,
        "train_val_vs_test_audit": split.train_val_vs_test_audit,
        "sgkf_folds_audited": len(sgkf_audits),
        "purged_cv_folds_audited": len(purged_audits),
        "tuned_thresholds": tuned_thresholds,
        "locked_test_results": locked_test_results,
        "target_encoding_leakage_proof": te_proof,
    }
