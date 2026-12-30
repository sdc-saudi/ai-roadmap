"""Identical StratifiedGroupKFold comparison of 3 real model families (Logistic, RandomForest, Optuna-tuned LightGBM)."""

from __future__ import annotations

import hashlib
import time
import warnings
from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .dataset import CATEGORICAL_FEATURES, NUMERIC_FEATURES

warnings.filterwarnings("ignore", message="IProgress not found")
import optuna  # noqa: E402

optuna.logging.set_verbosity(optuna.logging.WARNING)


class HPOConfig(BaseModel):
    """Validated cross-validation and Optuna tuning budget for the 3-model benchmark."""

    n_splits: int = Field(default=4, ge=3, le=8)
    n_optuna_trials: int = Field(default=14, ge=6, le=60)
    seed: int = Field(default=42, ge=0)


@dataclass
class BenchmarkModelSuiteResult:
    """Outputs of the apples-to-apples 3-model CV benchmark and Optuna LightGBM HPO."""

    fold_signature: str
    identical_folds_verified: bool
    leaderboard: list[dict[str, Any]]
    optuna_best_params: dict[str, Any]
    optuna_best_cv_pr_auc: float
    optuna_n_trials: int
    optuna_n_pruned: int
    fitted_lgbm_pipeline: Pipeline
    fitted_rf_pipeline: Pipeline
    fitted_logistic_pipeline: Pipeline
    oof_probs_by_model: dict[str, np.ndarray]


def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """Build strictly leak-free mixed-type ColumnTransformer (imputation + optional scaling + OHE)."""
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), list(NUMERIC_FEATURES)),
            ("cat", cat_pipe, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
    )


def build_logistic_pipeline(seed: int = 42) -> Pipeline:
    """Regularized LogisticRegression baseline inside a leak-free Pipeline."""
    return Pipeline(
        [
            ("prep", build_preprocessor(scale_numeric=True)),
            ("model", LogisticRegression(max_iter=500, random_state=seed)),
        ]
    )


def build_random_forest_pipeline(seed: int = 42) -> Pipeline:
    """RandomForestClassifier (n_jobs=1) inside a leak-free Pipeline."""
    return Pipeline(
        [
            ("prep", build_preprocessor(scale_numeric=False)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=120,
                    max_depth=7,
                    min_samples_leaf=8,
                    random_state=seed,
                    n_jobs=1,
                ),
            ),
        ]
    )


def build_lgbm_pipeline(seed: int = 42, **lgbm_kwargs: Any) -> Pipeline:
    """LightGBM classifier (n_jobs=1, verbose=-1) inside a leak-free Pipeline."""
    params: dict[str, Any] = {
        "n_estimators": 90,
        "learning_rate": 0.05,
        "num_leaves": 15,
        "min_child_samples": 20,
        "reg_lambda": 2.0,
        "colsample_bytree": 0.9,
        "random_state": seed,
        "n_jobs": 1,
        "verbose": -1,
    }
    params.update(lgbm_kwargs)
    return Pipeline(
        [
            ("prep", build_preprocessor(scale_numeric=False)),
            ("model", lgb.LGBMClassifier(**params)),
        ]
    )


def _compute_fold_signature(folds: list[tuple[np.ndarray, np.ndarray]]) -> str:
    h = hashlib.sha256()
    for tr_idx, va_idx in folds:
        h.update(tr_idx.tobytes())
        h.update(va_idx.tobytes())
    return h.hexdigest()[:16]


def _evaluate_oof_on_folds(
    X: pd.DataFrame,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    builder: Any,
) -> tuple[np.ndarray, float]:
    oof = np.zeros(len(y), dtype=np.float64)
    t0 = time.perf_counter()
    for tr_idx, va_idx in folds:
        pipe = builder()
        pipe.fit(X.iloc[tr_idx], y[tr_idx])
        oof[va_idx] = pipe.predict_proba(X.iloc[va_idx])[:, 1]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return oof, elapsed_ms


def run_three_model_benchmark_with_optuna(
    X_train_val: pd.DataFrame,
    y_train_val: np.ndarray,
    groups_train_val: np.ndarray,
    config: HPOConfig | None = None,
) -> BenchmarkModelSuiteResult:
    """Compare Logistic, RandomForest, and Optuna TPE+MedianPruner tuned LightGBM on identical StratifiedGroupKFold splits."""
    cfg = config or HPOConfig()
    sgkf = StratifiedGroupKFold(n_splits=cfg.n_splits, shuffle=True, random_state=cfg.seed)
    folds = list(sgkf.split(X_train_val, y_train_val, groups=groups_train_val))
    fold_sig = _compute_fold_signature(folds)

    # Verify every fold is strictly entity-disjoint
    for tr_idx, va_idx in folds:
        assert len(set(groups_train_val[tr_idx]).intersection(set(groups_train_val[va_idx]))) == 0

    # 1. LogisticRegression on exact folds
    oof_log, ms_log = _evaluate_oof_on_folds(
        X_train_val, y_train_val, folds, lambda: build_logistic_pipeline(seed=cfg.seed)
    )

    # 2. RandomForestClassifier on exact folds
    oof_rf, ms_rf = _evaluate_oof_on_folds(
        X_train_val, y_train_val, folds, lambda: build_random_forest_pipeline(seed=cfg.seed)
    )

    # 3. LightGBM tuned via Optuna (TPESampler + MedianPruner) on the EXACT SAME folds
    t0_hpo = time.perf_counter()
    sampler = optuna.samplers.TPESampler(seed=cfg.seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=1)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)

    def _objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 140),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.14, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 7, 31),
            "min_child_samples": trial.suggest_int("min_child_samples", 12, 40),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 10.0, log=True),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.70, 1.0),
        }
        fold_aps: list[float] = []
        for step, (tr_idx, va_idx) in enumerate(folds):
            pipe = build_lgbm_pipeline(seed=cfg.seed, **params)
            pipe.fit(X_train_val.iloc[tr_idx], y_train_val[tr_idx])
            probs_va = pipe.predict_proba(X_train_val.iloc[va_idx])[:, 1]
            fold_aps.append(float(average_precision_score(y_train_val[va_idx], probs_va)))
            trial.report(float(np.mean(fold_aps)), step=step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(fold_aps))

    study.optimize(_objective, n_trials=cfg.n_optuna_trials, show_progress_bar=False)
    best_params = dict(study.best_params)
    n_pruned = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.PRUNED)

    oof_lgbm, _ = _evaluate_oof_on_folds(
        X_train_val, y_train_val, folds, lambda: build_lgbm_pipeline(seed=cfg.seed, **best_params)
    )
    ms_lgbm = (time.perf_counter() - t0_hpo) * 1000.0

    oof_map = {
        "LogisticRegression": oof_log,
        "RandomForest": oof_rf,
        "LightGBM_Optuna": oof_lgbm,
    }
    ms_map = {
        "LogisticRegression": ms_log,
        "RandomForest": ms_rf,
        "LightGBM_Optuna": ms_lgbm,
    }

    leaderboard: list[dict[str, Any]] = []
    for name, oof in oof_map.items():
        leaderboard.append(
            {
                "model_name": name,
                "oof_pr_auc": float(average_precision_score(y_train_val, oof)),
                "oof_roc_auc": float(roc_auc_score(y_train_val, oof)),
                "oof_brier": float(brier_score_loss(y_train_val, oof)),
                "cv_time_ms": round(float(ms_map[name]), 1),
                "fold_signature": fold_sig,
            }
        )
    leaderboard.sort(key=lambda row: row["oof_pr_auc"], reverse=True)

    fitted_log = build_logistic_pipeline(seed=cfg.seed).fit(X_train_val, y_train_val)
    fitted_rf = build_random_forest_pipeline(seed=cfg.seed).fit(X_train_val, y_train_val)
    fitted_lgbm = build_lgbm_pipeline(seed=cfg.seed, **best_params).fit(X_train_val, y_train_val)

    return BenchmarkModelSuiteResult(
        fold_signature=fold_sig,
        identical_folds_verified=len({row["fold_signature"] for row in leaderboard}) == 1,
        leaderboard=leaderboard,
        optuna_best_params=best_params,
        optuna_best_cv_pr_auc=float(study.best_value),
        optuna_n_trials=len(study.trials),
        optuna_n_pruned=n_pruned,
        fitted_lgbm_pipeline=fitted_lgbm,
        fitted_rf_pipeline=fitted_rf,
        fitted_logistic_pipeline=fitted_log,
        oof_probs_by_model=oof_map,
    )
