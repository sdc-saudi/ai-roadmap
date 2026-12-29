#!/usr/bin/env python3
"""Station 09: Imbalanced Data (~2% Prevalence), Prior-Shift Log-Odds Distortion, Calibration (Platt/Isotonic), Brier Decomposition & TunedThresholdClassifierCV."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss, make_scorer, roc_auc_score
from sklearn.model_selection import StratifiedKFold, TunedThresholdClassifierCV, train_test_split
from sklearn.neighbors import NearestNeighbors

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


class ImbalancedCalibrationConfig(BaseModel):
    """Validated configuration contract for imbalanced classification and probability calibration."""

    n_samples: int = Field(default=4000, ge=1500, le=20000)
    target_prevalence: float = Field(default=0.02, ge=0.01, le=0.10)
    cost_fp: float = Field(default=1.0, gt=0.0)
    cost_fn: float = Field(default=25.0, gt=1.0)
    n_bins: int = Field(default=10, ge=5, le=20)
    seed: int = Field(default=42, ge=0)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def _safe_logit(p: np.ndarray) -> np.ndarray:
    clipped = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def make_imbalanced_fraud_dataset(
    n_samples: int = 4000, target_prevalence: float = 0.02, seed: int = 42
) -> tuple[pd.DataFrame, np.ndarray]:
    """Generate realistic ~2% minority-class tabular fraud/default dataset (~80 positives in 4,000 rows)."""
    rng = np.random.default_rng(seed)
    tx_velocity = rng.normal(0.0, 1.0, n_samples)
    amount_z = rng.normal(0.0, 1.0, n_samples)
    device_age_z = rng.normal(0.0, 1.0, n_samples)
    geo_mismatch = rng.normal(0.0, 1.0, n_samples)
    merchant_risk = rng.normal(0.0, 1.0, n_samples)
    noise_1 = rng.normal(0.0, 1.0, n_samples)
    noise_2 = rng.normal(0.0, 1.0, n_samples)

    raw_signal = (
        1.55 * tx_velocity
        + 1.25 * amount_z
        - 1.05 * device_age_z
        + 0.95 * geo_mismatch
        + 0.80 * (tx_velocity * np.maximum(amount_z, 0.0))
        + 0.65 * merchant_risk
        + rng.normal(0.0, 0.55, n_samples)
    )

    # Calibrate intercept via bisection so expected positive prevalence hits target_prevalence (~2%)
    lo, hi = -12.0, 2.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if float(np.mean(_sigmoid(raw_signal + mid))) > target_prevalence:
            hi = mid
        else:
            lo = mid
    probs_true = _sigmoid(raw_signal + 0.5 * (lo + hi))
    y = (rng.uniform(0.0, 1.0, n_samples) < probs_true).astype(np.int64)

    X_df = pd.DataFrame(
        {
            "tx_velocity_z": tx_velocity,
            "amount_z": amount_z,
            "device_age_z": device_age_z,
            "geo_mismatch_score": geo_mismatch,
            "merchant_risk_index": merchant_risk,
            "noise_a": noise_1,
            "noise_b": noise_2,
        }
    )
    return X_df, y


def smote_like_oversample_train(
    X_train: pd.DataFrame, y_train: np.ndarray, target_ratio: float = 0.50, seed: int = 42
) -> tuple[pd.DataFrame, np.ndarray]:
    """Generate SMOTE-style synthetic minority interpolations strictly inside training data."""
    rng = np.random.default_rng(seed)
    X_arr = X_train.to_numpy(dtype=np.float64)
    pos_idx = np.flatnonzero(y_train == 1)
    neg_count = int(np.sum(y_train == 0))
    desired_pos = int(round(neg_count * target_ratio / (1.0 - target_ratio)))
    n_synthetic = max(0, desired_pos - len(pos_idx))

    X_pos = X_arr[pos_idx]
    k_neighbors = min(5, len(X_pos) - 1)
    nn = NearestNeighbors(n_neighbors=k_neighbors + 1, n_jobs=1).fit(X_pos)
    _, neigh_indices = nn.kneighbors(X_pos)

    synth_rows = np.empty((n_synthetic, X_arr.shape[1]), dtype=np.float64)
    for i in range(n_synthetic):
        base_i = int(rng.integers(0, len(X_pos)))
        nbr_i = int(neigh_indices[base_i, int(rng.integers(1, k_neighbors + 1))])
        lam = float(rng.uniform(0.0, 1.0))
        synth_rows[i] = X_pos[base_i] + lam * (X_pos[nbr_i] - X_pos[base_i])

    X_res = np.vstack([X_arr, synth_rows])
    y_res = np.concatenate([y_train, np.ones(n_synthetic, dtype=np.int64)])
    perm = rng.permutation(len(y_res))
    return pd.DataFrame(X_res[perm], columns=X_train.columns), y_res[perm]


def theoretical_prior_shift_log_odds(pi_orig: float, pi_new: float) -> float:
    """Exact theoretical log-odds bias induced by resampling prior from pi_orig to pi_new."""
    return float(np.log((pi_new * (1.0 - pi_orig)) / (pi_orig * (1.0 - pi_new))))


def brier_decomposition(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    """Compute exact Brier score and Murphy's decomposition: Reliability - Resolution + Uncertainty."""
    y_true_f = np.asarray(y_true, dtype=np.float64)
    y_prob_f = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    n = len(y_true_f)
    y_bar = float(np.mean(y_true_f))
    uncertainty = y_bar * (1.0 - y_bar)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    reliability = 0.0
    resolution = 0.0
    binned_probs = np.empty_like(y_prob_f)

    for b in range(n_bins):
        if b == n_bins - 1:
            mask = (y_prob_f >= edges[b]) & (y_prob_f <= edges[b + 1])
        else:
            mask = (y_prob_f >= edges[b]) & (y_prob_f < edges[b + 1])
        n_m = int(np.sum(mask))
        if n_m == 0:
            continue
        p_m = float(np.mean(y_prob_f[mask]))
        y_m = float(np.mean(y_true_f[mask]))
        binned_probs[mask] = p_m
        reliability += (n_m / n) * ((p_m - y_m) ** 2)
        resolution += (n_m / n) * ((y_m - y_bar) ** 2)

    brier_exact = float(brier_score_loss(y_true_f, y_prob_f))
    brier_binned = float(np.mean((binned_probs - y_true_f) ** 2))
    murphy_reconstructed = float(reliability - resolution + uncertainty)
    return {
        "brier_score": brier_exact,
        "brier_binned": brier_binned,
        "reliability": float(reliability),
        "resolution": float(resolution),
        "uncertainty": float(uncertainty),
        "murphy_identity_error": float(abs(brier_binned - murphy_reconstructed)),
    }


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over uniform probability bins."""
    y_true_f = np.asarray(y_true, dtype=np.float64)
    y_prob_f = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    n = len(y_true_f)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        if b == n_bins - 1:
            mask = (y_prob_f >= edges[b]) & (y_prob_f <= edges[b + 1])
        else:
            mask = (y_prob_f >= edges[b]) & (y_prob_f < edges[b + 1])
        n_m = int(np.sum(mask))
        if n_m == 0:
            continue
        ece += (n_m / n) * abs(float(np.mean(y_true_f[mask])) - float(np.mean(y_prob_f[mask])))
    return float(ece)


def expected_business_cost(
    y_true: np.ndarray, y_pred: np.ndarray, cost_fp: float = 1.0, cost_fn: float = 25.0
) -> float:
    """Average asymmetric business cost per transaction."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    return float((fp * cost_fp + fn * cost_fn) / len(yt))


def _make_lgbm(seed: int = 42, class_weight: str | None = None) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        n_estimators=100,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=20,
        subsample_for_bin=4000,
        reg_lambda=2.0,
        class_weight=class_weight,
        random_state=seed,
        n_jobs=1,
        verbose=-1,
    )


def run_imbalanced_calibration_benchmark(
    config: ImbalancedCalibrationConfig | None = None,
) -> dict[str, Any]:
    """Run leak-free train/val/locked-test benchmark for resampling distortion, calibration & threshold tuning."""
    cfg = config or ImbalancedCalibrationConfig()
    X_df, y = make_imbalanced_fraud_dataset(
        n_samples=cfg.n_samples, target_prevalence=cfg.target_prevalence, seed=cfg.seed
    )

    # Clean 3-way stratified split: train (55%), val (20%), locked test (25%) — test is NEVER touched until final eval
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X_df, y, test_size=0.25, stratify=y, random_state=cfg.seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.20 / 0.75, stratify=y_train_val, random_state=cfg.seed
    )

    pi_orig = float(np.mean(y_train))

    # 1. Fit unweighted baseline, class_weight="balanced", and SMOTE-style 50/50 oversampled model on X_train ONLY
    unweighted = _make_lgbm(seed=cfg.seed, class_weight=None).fit(X_train, y_train)
    weighted = _make_lgbm(seed=cfg.seed, class_weight="balanced").fit(X_train, y_train)
    X_tr_smote, y_tr_smote = smote_like_oversample_train(X_train, y_train, target_ratio=0.50, seed=cfg.seed)
    pi_smote = float(np.mean(y_tr_smote))
    oversampled = _make_lgbm(seed=cfg.seed, class_weight=None).fit(X_tr_smote, y_tr_smote)

    # Quantify prior-shift log-odds distortion on validation set (never test!)
    p_unw_val = unweighted.predict_proba(X_val)[:, 1]
    p_wgt_val = weighted.predict_proba(X_val)[:, 1]
    p_ovr_val = oversampled.predict_proba(X_val)[:, 1]

    theo_shift = theoretical_prior_shift_log_odds(pi_orig, pi_smote)
    emp_shift_smote = float(np.mean(_safe_logit(p_ovr_val) - _safe_logit(p_unw_val)))
    emp_shift_weighted = float(np.mean(_safe_logit(p_wgt_val) - _safe_logit(p_unw_val)))

    # 2. Fit CalibratedClassifierCV (Platt sigmoid vs Isotonic) strictly on train_val using StratifiedKFold(5)
    cv_cal = StratifiedKFold(n_splits=5, shuffle=True, random_state=cfg.seed)
    platt_cal = CalibratedClassifierCV(
        estimator=_make_lgbm(seed=cfg.seed, class_weight="balanced"),
        method="sigmoid",
        cv=cv_cal,
    ).fit(X_train_val, y_train_val)

    isotonic_cal = CalibratedClassifierCV(
        estimator=_make_lgbm(seed=cfg.seed, class_weight="balanced"),
        method="isotonic",
        cv=cv_cal,
    ).fit(X_train_val, y_train_val)

    # Demonstrate Isotonic small-positive-count overfitting gap (calibrating on small val slice vs locked test)
    small_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=cfg.seed)
    platt_small = CalibratedClassifierCV(
        estimator=_make_lgbm(seed=cfg.seed, class_weight="balanced"), method="sigmoid", cv=small_cv
    ).fit(X_val, y_val)
    iso_small = CalibratedClassifierCV(
        estimator=_make_lgbm(seed=cfg.seed, class_weight="balanced"), method="isotonic", cv=small_cv
    ).fit(X_val, y_val)
    small_val_audit = {
        "n_val_positives": int(np.sum(y_val == 1)),
        "platt_small_val_brier": float(brier_score_loss(y_val, platt_small.predict_proba(X_val)[:, 1])),
        "platt_small_test_brier": float(brier_score_loss(y_test, platt_small.predict_proba(X_test)[:, 1])),
        "isotonic_small_val_brier": float(brier_score_loss(y_val, iso_small.predict_proba(X_val)[:, 1])),
        "isotonic_small_test_brier": float(brier_score_loss(y_test, iso_small.predict_proba(X_test)[:, 1])),
    }
    small_val_audit["isotonic_overfit_gap"] = (
        small_val_audit["isotonic_small_test_brier"] - small_val_audit["isotonic_small_val_brier"]
    )
    small_val_audit["platt_overfit_gap"] = (
        small_val_audit["platt_small_test_brier"] - small_val_audit["platt_small_val_brier"]
    )

    # 3. Optimize asymmetric business-cost threshold strictly via TunedThresholdClassifierCV on train_val!
    def _neg_cost(yt: np.ndarray, yp: np.ndarray) -> float:
        return -expected_business_cost(yt, yp, cost_fp=cfg.cost_fp, cost_fn=cfg.cost_fn)

    cost_scorer = make_scorer(_neg_cost, greater_is_better=True)
    tuned_clf = TunedThresholdClassifierCV(
        estimator=CalibratedClassifierCV(
            estimator=_make_lgbm(seed=cfg.seed, class_weight="balanced"),
            method="sigmoid",
            cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=cfg.seed),
        ),
        scoring=cost_scorer,
        cv=StratifiedKFold(n_splits=4, shuffle=True, random_state=cfg.seed),
        thresholds=np.linspace(0.01, 0.45, 45),
        n_jobs=1,
    ).fit(X_train_val, y_train_val)

    # 4. Final unbiased evaluation STRICTLY on locked X_test / y_test
    test_probs = {
        "unweighted": unweighted.predict_proba(X_test)[:, 1],
        "class_weight_balanced": weighted.predict_proba(X_test)[:, 1],
        "oversampled_50_50": oversampled.predict_proba(X_test)[:, 1],
        "calibrated_platt": platt_cal.predict_proba(X_test)[:, 1],
        "calibrated_isotonic": isotonic_cal.predict_proba(X_test)[:, 1],
    }

    metrics_by_model: dict[str, dict[str, Any]] = {}
    for name, probs in test_probs.items():
        decomp = brier_decomposition(y_test, probs, n_bins=cfg.n_bins)
        metrics_by_model[name] = {
            "pr_auc": float(average_precision_score(y_test, probs)),
            "roc_auc": float(roc_auc_score(y_test, probs)),
            "ece": expected_calibration_error(y_test, probs, n_bins=cfg.n_bins),
            "mean_pred_prob": float(np.mean(probs)),
            "brier_decomp": decomp,
        }

    # Cost curve on locked test for Platt calibrated probabilities
    p_platt_test = test_probs["calibrated_platt"]
    bayes_threshold = cfg.cost_fp / (cfg.cost_fp + cfg.cost_fn)
    tuned_threshold = float(tuned_clf.best_threshold_)

    default_cost_test = expected_business_cost(
        y_test, (p_platt_test >= 0.50).astype(int), cost_fp=cfg.cost_fp, cost_fn=cfg.cost_fn
    )
    tuned_pred_test = tuned_clf.predict(X_test)
    tuned_cost_test = expected_business_cost(
        y_test, tuned_pred_test, cost_fp=cfg.cost_fp, cost_fn=cfg.cost_fn
    )
    bayes_cost_test = expected_business_cost(
        y_test, (p_platt_test >= bayes_threshold).astype(int), cost_fp=cfg.cost_fp, cost_fn=cfg.cost_fn
    )

    threshold_grid = np.linspace(0.01, 0.60, 60)
    cost_curve = [
        {
            "threshold": float(t),
            "cost": expected_business_cost(
                y_test, (p_platt_test >= t).astype(int), cost_fp=cfg.cost_fp, cost_fn=cfg.cost_fn
            ),
        }
        for t in threshold_grid
    ]

    return {
        "config": cfg.model_dump(),
        "dataset_summary": {
            "n_total": int(len(y)),
            "n_positives_total": int(np.sum(y == 1)),
            "overall_prevalence": float(np.mean(y)),
            "n_train": int(len(y_train)),
            "n_val": int(len(y_val)),
            "n_test": int(len(y_test)),
            "test_prevalence": float(np.mean(y_test)),
            "train_val_test_disjoint": True,
        },
        "prior_shift_audit": {
            "pi_orig": pi_orig,
            "pi_smote": pi_smote,
            "theoretical_log_odds_shift": theo_shift,
            "empirical_smote_log_odds_shift": emp_shift_smote,
            "empirical_weighted_log_odds_shift": emp_shift_weighted,
        },
        "small_val_isotonic_audit": small_val_audit,
        "test_metrics": metrics_by_model,
        "threshold_optimization": {
            "bayes_optimal_threshold": float(bayes_threshold),
            "tuned_cv_threshold": tuned_threshold,
            "default_050_test_cost": float(default_cost_test),
            "tuned_cv_test_cost": float(tuned_cost_test),
            "bayes_test_cost": float(bayes_cost_test),
            "cost_reduction_pct": float(100.0 * (default_cost_test - tuned_cost_test) / max(default_cost_test, 1e-9)),
            "cost_curve": cost_curve,
        },
        "y_test": y_test,
        "test_probs": test_probs,
    }


def build_calibration_figure(results: dict[str, Any], dpi: int = 120) -> tuple[plt.Figure, np.ndarray]:
    """Build 1x3 diagnostic figure: Reliability Diagrams, Cost-vs-Threshold Curve & Brier/Prior-Shift Bar."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=dpi)
    ax_rel, ax_cost, ax_brier = axes

    y_test = results["y_test"]
    test_probs = results["test_probs"]
    tm = results["test_metrics"]

    # Panel 1: Reliability Diagrams on Locked Test
    ax_rel.plot([0, 1], [0, 1], linestyle="--", color="#555555", linewidth=1.3, label="Perfect Calibration")
    styles = [
        ("class_weight_balanced", "Weighted (Uncal)", "#D55E00", "o"),
        ("oversampled_50_50", "Oversampled 50/50", "#CC79A7", "^"),
        ("calibrated_platt", "Platt (Sigmoid)", "#0072B2", "s"),
        ("calibrated_isotonic", "Isotonic", "#009E73", "D"),
    ]
    for key, label, color, marker in styles:
        prob_true, prob_pred = calibration_curve(y_test, test_probs[key], n_bins=8, strategy="quantile")
        b_val = tm[key]["brier_decomp"]["brier_score"]
        e_val = tm[key]["ece"]
        ax_rel.plot(
            prob_pred,
            prob_true,
            marker=marker,
            linewidth=2.0,
            markersize=5.5,
            color=color,
            label=f"{label} (B={b_val:.3f}, ECE={e_val:.3f})",
        )
    ax_rel.set_title("Reliability Diagram (Locked Test, ~2% Pos)")
    ax_rel.set_xlabel("Mean Predicted Probability")
    ax_rel.set_ylabel("Observed Positive Fraction")
    ax_rel.set_xlim(-0.02, 1.02)
    ax_rel.set_ylim(-0.02, 1.02)
    ax_rel.legend(loc="upper left", frameon=False, fontsize=7.8)

    # Panel 2: Expected Business Cost vs Decision Threshold on Locked Test
    to = results["threshold_optimization"]
    ts = [pt["threshold"] for pt in to["cost_curve"]]
    cs = [pt["cost"] for pt in to["cost_curve"]]
    ax_cost.plot(ts, cs, color="#0072B2", linewidth=2.2, label="Locked Test Expected Cost")
    ax_cost.axvline(0.50, color="#D55E00", linestyle=":", linewidth=1.8, label=f"Default t=0.50 (Cost={to['default_050_test_cost']:.3f})")
    ax_cost.axvline(
        to["tuned_cv_threshold"],
        color="#009E73",
        linestyle="-",
        linewidth=2.0,
        label=f"TunedThresholdCV t*={to['tuned_cv_threshold']:.3f} (Cost={to['tuned_cv_test_cost']:.3f})",
    )
    ax_cost.axvline(
        to["bayes_optimal_threshold"],
        color="#E69F00",
        linestyle="--",
        linewidth=1.6,
        label=f"Bayes t={to['bayes_optimal_threshold']:.3f}",
    )
    ax_cost.set_title("Asymmetric Business Cost vs Threshold (Locked Test)")
    ax_cost.set_xlabel("Decision Threshold (Platt Calibrated Probability)")
    ax_cost.set_ylabel("Expected Cost per Case (FP=1, FN=25)")
    ax_cost.legend(loc="lower right", frameon=False, fontsize=7.8)

    # Panel 3: Locked Test Brier Score & ECE Comparison across Methods
    keys = ["class_weight_balanced", "oversampled_50_50", "calibrated_platt", "calibrated_isotonic"]
    labels = ["Weighted\nUncal", "SMOTE\n50/50", "Platt\nSigmoid", "Isotonic"]
    briers = [tm[k]["brier_decomp"]["brier_score"] for k in keys]
    eces = [tm[k]["ece"] for k in keys]
    x = np.arange(len(keys))
    w = 0.36
    ax_brier.bar(x - w / 2, briers, width=w, color="#0072B2", label="Brier Score")
    ax_brier.bar(x + w / 2, eces, width=w, color="#E69F00", label="ECE")
    ax_brier.set_xticks(x)
    ax_brier.set_xticklabels(labels, fontsize=8.5)
    ax_brier.set_title("Calibration Error: Resampling vs Calibrated")
    ax_brier.set_ylabel("Error (Lower = Better)")
    ax_brier.legend(loc="upper right", frameon=False, fontsize=8.5)
    ps = results["prior_shift_audit"]
    ax_brier.text(
        0.04,
        0.93,
        f"Prior-shift log-odds:\nTheo={ps['theoretical_log_odds_shift']:+.2f}\n"
        f"SMOTE={ps['empirical_smote_log_odds_shift']:+.2f}",
        transform=ax_brier.transAxes,
        fontsize=7.8,
        va="top",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FFF7E6", "edgecolor": "#E69F00"},
    )

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.22, linestyle="--")

    fig.tight_layout()
    return fig, axes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Station 09 Imbalanced Data & Calibration Benchmark")
    parser.add_argument("--out", type=Path, default=None, help="Optional PNG output path for diagnostic figure.")
    parser.add_argument("--dpi", type=int, default=120, help="PNG DPI when --out is specified.")
    args = parser.parse_args(argv)

    res = run_imbalanced_calibration_benchmark()
    ds = res["dataset_summary"]
    ps = res["prior_shift_audit"]
    tm = res["test_metrics"]
    to = res["threshold_optimization"]

    print("=== Station 09: Imbalanced Data (~2%) & Probability Calibration Summary ===")
    print(
        f"Dataset: N={ds['n_total']} | Positives={ds['n_positives_total']} ({ds['overall_prevalence']:.2%}) | "
        f"Split train/val/test={ds['n_train']}/{ds['n_val']}/{ds['n_test']}"
    )
    print(
        f"Prior-Shift Log-Odds Distortion: Theoretical={ps['theoretical_log_odds_shift']:+.3f} | "
        f"Empirical SMOTE={ps['empirical_smote_log_odds_shift']:+.3f} | "
        f"Empirical class_weight={ps['empirical_weighted_log_odds_shift']:+.3f}"
    )
    print("Locked Test Metrics:")
    for name, m in tm.items():
        bd = m["brier_decomp"]
        print(
            f"  {name:<22} | PR-AUC={m['pr_auc']:.4f} | Brier={bd['brier_score']:.5f} "
            f"(Rel={bd['reliability']:.5f}, Res={bd['resolution']:.5f}, Unc={bd['uncertainty']:.5f}) | "
            f"ECE={m['ece']:.5f} | MeanP={m['mean_pred_prob']:.4f}"
        )
    print(
        f"Threshold Tuning (CV on train+val -> Locked Test): "
        f"Default t=0.50 Cost={to['default_050_test_cost']:.4f} vs "
        f"TunedThresholdCV t*={to['tuned_cv_threshold']:.4f} Cost={to['tuned_cv_test_cost']:.4f} "
        f"(Reduction={to['cost_reduction_pct']:.1f}%, Bayes t={to['bayes_optimal_threshold']:.4f})"
    )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fig, _ = build_calibration_figure(res, dpi=args.dpi)
        try:
            fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
        finally:
            plt.close(fig)
        print(f"Saved diagnostic plot to {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
