"""Probability calibration (Platt sigmoid vs Isotonic) and leak-free TunedThresholdClassifierCV optimization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, brier_score_loss, make_scorer, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, TunedThresholdClassifierCV
from sklearn.pipeline import Pipeline


@dataclass
class CalibrationThresholdResult:
    """Calibrated probability metrics and cost-optimal threshold evaluation on locked test."""

    selected_method: str
    cv_brier_sigmoid: float
    cv_brier_isotonic: float
    cv_ece_sigmoid: float
    cv_ece_isotonic: float
    uncalibrated_test_brier: float
    uncalibrated_test_ece: float
    calibrated_test_brier: float
    calibrated_test_ece: float
    calibrated_test_pr_auc: float
    calibrated_test_roc_auc: float
    cost_fp: float
    cost_fn: float
    tuned_threshold: float
    bayes_threshold: float
    default_050_test_cost: float
    tuned_test_cost: float
    cost_reduction_pct: float
    calibrated_test_probs: np.ndarray
    tuned_test_preds: np.ndarray


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute uniform-bin Expected Calibration Error (ECE)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    n = len(yt)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        mask = (yp >= edges[b]) & (yp <= edges[b + 1]) if b == n_bins - 1 else (yp >= edges[b]) & (yp < edges[b + 1])
        n_m = int(np.sum(mask))
        if n_m == 0:
            continue
        ece += (n_m / n) * abs(float(np.mean(yt[mask])) - float(np.mean(yp[mask])))
    return float(ece)


def expected_business_cost(
    y_true: np.ndarray, y_pred: np.ndarray, cost_fp: float = 1.0, cost_fn: float = 20.0
) -> float:
    """Average asymmetric business cost per row."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    return float((fp * cost_fp + fn * cost_fn) / len(yt))


def _oof_calibrated_probs(
    base_estimator: Pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    method: str,
    n_splits: int = 4,
    seed: int = 42,
) -> np.ndarray:
    """Evaluate calibration method strictly out-of-fold on train_val using entity-disjoint folds."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype=np.float64)
    for tr_idx, va_idx in sgkf.split(X, y, groups=groups):
        inner_cv = list(
            StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed).split(
                X.iloc[tr_idx], y[tr_idx], groups=groups[tr_idx]
            )
        )
        cal = CalibratedClassifierCV(estimator=clone(base_estimator), method=method, cv=inner_cv)
        cal.fit(X.iloc[tr_idx], y[tr_idx])
        oof[va_idx] = cal.predict_proba(X.iloc[va_idx])[:, 1]
    return oof


def run_calibration_and_threshold_pipeline(
    base_estimator: Pipeline,
    X_train_val: pd.DataFrame,
    y_train_val: np.ndarray,
    groups_train_val: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    cost_fp: float = 1.0,
    cost_fn: float = 20.0,
    n_splits: int = 4,
    seed: int = 42,
) -> CalibrationThresholdResult:
    """Compare sigmoid vs isotonic calibration on train_val OOF, tune cost threshold via TunedThresholdClassifierCV on train_val, evaluate once on locked test."""
    # 1. Compare Platt sigmoid vs Isotonic strictly on train_val OOF (never touching X_test!)
    oof_sig = _oof_calibrated_probs(
        base_estimator, X_train_val, y_train_val, groups_train_val, method="sigmoid", n_splits=n_splits, seed=seed
    )
    oof_iso = _oof_calibrated_probs(
        base_estimator, X_train_val, y_train_val, groups_train_val, method="isotonic", n_splits=n_splits, seed=seed
    )
    cv_brier_sig = float(brier_score_loss(y_train_val, oof_sig))
    cv_brier_iso = float(brier_score_loss(y_train_val, oof_iso))
    cv_ece_sig = expected_calibration_error(y_train_val, oof_sig)
    cv_ece_iso = expected_calibration_error(y_train_val, oof_iso)

    selected_method = "sigmoid" if cv_brier_sig <= cv_brier_iso else "isotonic"

    # 2. Fit final calibrator on train_val using entity-disjoint StratifiedGroupKFold
    cal_folds = list(
        StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(
            X_train_val, y_train_val, groups=groups_train_val
        )
    )
    final_cal = CalibratedClassifierCV(
        estimator=clone(base_estimator),
        method=selected_method,
        cv=cal_folds,
    ).fit(X_train_val, y_train_val)

    # 3. Tune asymmetric business-cost threshold strictly via TunedThresholdClassifierCV on train_val!
    def _neg_cost(yt: np.ndarray, yp: np.ndarray) -> float:
        return -expected_business_cost(yt, yp, cost_fp=cost_fp, cost_fn=cost_fn)

    cost_scorer = make_scorer(_neg_cost, greater_is_better=True)
    tuned_clf = TunedThresholdClassifierCV(
        estimator=CalibratedClassifierCV(
            estimator=clone(base_estimator),
            method=selected_method,
            cv=3,
        ),
        scoring=cost_scorer,
        cv=cal_folds,
        thresholds=np.linspace(0.02, 0.45, 44),
        n_jobs=1,
    ).fit(X_train_val, y_train_val)

    # 4. Single final evaluation on locked X_test / y_test
    uncal_model = clone(base_estimator).fit(X_train_val, y_train_val)
    p_uncal_test = uncal_model.predict_proba(X_test)[:, 1]
    p_cal_test = final_cal.predict_proba(X_test)[:, 1]

    tuned_threshold = float(tuned_clf.best_threshold_)
    bayes_threshold = float(cost_fp / (cost_fp + cost_fn))

    preds_default = (p_cal_test >= 0.50).astype(np.int64)
    preds_tuned = tuned_clf.predict(X_test).astype(np.int64)

    default_cost = expected_business_cost(y_test, preds_default, cost_fp=cost_fp, cost_fn=cost_fn)
    tuned_cost = expected_business_cost(y_test, preds_tuned, cost_fp=cost_fp, cost_fn=cost_fn)
    reduction_pct = float(100.0 * (default_cost - tuned_cost) / max(default_cost, 1e-9))

    return CalibrationThresholdResult(
        selected_method=selected_method,
        cv_brier_sigmoid=cv_brier_sig,
        cv_brier_isotonic=cv_brier_iso,
        cv_ece_sigmoid=cv_ece_sig,
        cv_ece_isotonic=cv_ece_iso,
        uncalibrated_test_brier=float(brier_score_loss(y_test, p_uncal_test)),
        uncalibrated_test_ece=expected_calibration_error(y_test, p_uncal_test),
        calibrated_test_brier=float(brier_score_loss(y_test, p_cal_test)),
        calibrated_test_ece=expected_calibration_error(y_test, p_cal_test),
        calibrated_test_pr_auc=float(average_precision_score(y_test, p_cal_test)),
        calibrated_test_roc_auc=float(roc_auc_score(y_test, p_cal_test)),
        cost_fp=cost_fp,
        cost_fn=cost_fn,
        tuned_threshold=tuned_threshold,
        bayes_threshold=bayes_threshold,
        default_050_test_cost=default_cost,
        tuned_test_cost=tuned_cost,
        cost_reduction_pct=reduction_pct,
        calibrated_test_probs=p_cal_test,
        tuned_test_preds=preds_tuned,
    )
