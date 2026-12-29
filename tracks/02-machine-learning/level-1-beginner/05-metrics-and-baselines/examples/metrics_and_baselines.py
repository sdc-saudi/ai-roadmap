#!/usr/bin/env python3
"""Station 05 Lab: Imbalanced Classification & Regression Metrics, Dummy Baselines,
and Validation-Tuned Business Cost-Matrix Threshold Optimization on a Locked Test Split.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    mean_absolute_error,
    precision_recall_curve,
    r2_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLS: tuple[str, ...] = (
    "tx_amount_log",
    "velocity_1h",
    "geo_distance_km",
    "device_novelty",
    "merchant_risk_idx",
    "account_age_log",
    "night_activity_score",
    "failed_pin_24h",
)
TARGET_COL = "is_fraud"


class CostMatrixContract(BaseModel):
    """Pydantic v2 contract defining asymmetric business costs for FP and FN errors."""

    model_config = ConfigDict(frozen=True)

    fp_cost_sar: float = Field(gt=0.0, description="Direct cost of a false alarm (manual review / customer friction).")
    fn_cost_sar: float = Field(gt=0.0, description="Direct loss of a missed fraud / critical failure.")
    n_threshold_grid: int = Field(default=181, ge=21, le=2001)

    def bayes_optimal_threshold(self) -> float:
        """Theoretical Bayes decision threshold tau* = C_FP / (C_FP + C_FN) for calibrated probabilities."""
        return float(self.fp_cost_sar / (self.fp_cost_sar + self.fn_cost_sar))

    def expected_cost(self, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
        """Compute total and per-sample expected business cost: E[Cost(tau)] = C_FP * FP + C_FN * FN."""
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        total_cost = float(self.fp_cost_sar * fp + self.fn_cost_sar * fn)
        n = max(int(len(y_true)), 1)
        return {
            "tp": int(tp),
            "fp": int(fp),
            "tn": int(tn),
            "fn": int(fn),
            "total_cost_sar": total_cost,
            "mean_cost_per_tx_sar": total_cost / n,
        }


def wmape_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted Mean Absolute Percentage Error (stable even when individual y_true values are near 0)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    denom = float(np.sum(np.abs(yt)))
    if denom <= 1e-12:
        raise ValueError("Denominator sum(|y_true|) must be strictly positive for wMAPE.")
    return float(np.sum(np.abs(yt - yp)) / denom)


def generate_imbalanced_fraud_dataset(n_samples: int = 1200, seed: int = 42) -> pd.DataFrame:
    """Generate realistic ~5% positive imbalanced fraud dataset with non-linear + linear signal."""
    rng = np.random.default_rng(seed)

    tx_amount_log = rng.normal(4.2, 1.1, size=n_samples)
    velocity_1h = rng.poisson(1.6, size=n_samples).astype(float)
    geo_distance_km = rng.exponential(scale=45.0, size=n_samples)
    device_novelty = rng.beta(1.5, 5.0, size=n_samples)
    merchant_risk_idx = rng.beta(2.0, 5.0, size=n_samples)
    account_age_log = rng.normal(5.2, 1.0, size=n_samples)
    night_activity_score = rng.beta(2.0, 4.0, size=n_samples)
    failed_pin_24h = rng.binomial(3, 0.08, size=n_samples).astype(float)

    # Non-linear interaction (high velocity + novel device + high amount) + linear risk drivers
    interaction = 1.9 * ((velocity_1h >= 3) & (device_novelty > 0.35)).astype(float)
    geo_spike = 1.4 * (geo_distance_km > 110.0).astype(float)

    raw_logit = (
        1.15 * (tx_amount_log - 4.2)
        + 0.72 * velocity_1h
        + 0.012 * geo_distance_km
        + 3.1 * device_novelty
        + 2.2 * merchant_risk_idx
        - 0.85 * (account_age_log - 5.2)
        + 1.3 * night_activity_score
        + 1.1 * failed_pin_24h
        + interaction
        + geo_spike
        + rng.normal(0.0, 0.65, size=n_samples)
    )
    # Calibrate intercept strictly inside DGP so empirical prevalence sits right around ~5%
    target_prevalence = 0.05
    shift = float(np.quantile(raw_logit, 1.0 - target_prevalence))
    probs = 1.0 / (1.0 + np.exp(-np.clip(raw_logit - shift - 1.15, -30.0, 30.0)))
    # Adjust shift via simple bisection so expected positive rate is ~5.0%
    lo, hi = -15.0, 15.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        p_mid = 1.0 / (1.0 + np.exp(-np.clip(raw_logit - mid, -30.0, 30.0)))
        if float(np.mean(p_mid)) > target_prevalence:
            lo = mid
        else:
            hi = mid
    probs = 1.0 / (1.0 + np.exp(-np.clip(raw_logit - 0.5 * (lo + hi), -30.0, 30.0)))
    y = (rng.random(n_samples) < probs).astype(int)

    return pd.DataFrame(
        {
            "tx_amount_log": tx_amount_log,
            "velocity_1h": velocity_1h,
            "geo_distance_km": geo_distance_km,
            "device_novelty": device_novelty,
            "merchant_risk_idx": merchant_risk_idx,
            "account_age_log": account_age_log,
            "night_activity_score": night_activity_score,
            "failed_pin_24h": failed_pin_24h,
            TARGET_COL: y,
        }
    )


def evaluate_binary_probabilities(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    cost_contract: CostMatrixContract | None = None,
) -> dict[str, Any]:
    """Compute comprehensive binary classification & probability-calibration metrics."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.clip(np.asarray(y_prob, dtype=float), 1e-12, 1.0 - 1e-12)
    preds = (yp >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(yt, preds, labels=[0, 1]).ravel()

    out: dict[str, Any] = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(yt, preds)),
        "f1": float(f1_score(yt, preds, zero_division=0)),
        "mcc": float(matthews_corrcoef(yt, preds)),
        "pr_auc": float(average_precision_score(yt, yp)),
        "roc_auc": float(roc_auc_score(yt, yp)),
        "log_loss": float(log_loss(yt, yp, labels=[0, 1])),
        "brier_score": float(brier_score_loss(yt, yp)),
        "confusion_matrix": {"tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)},
    }
    if cost_contract is not None:
        out["cost"] = cost_contract.expected_cost(yt, preds)
    return out


def optimize_cost_threshold_on_validation(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    cost_contract: CostMatrixContract,
) -> dict[str, Any]:
    """Sweep thresholds strictly on the validation split to minimize E[Cost(tau)]."""
    thresholds = np.linspace(0.01, 0.95, cost_contract.n_threshold_grid)
    val_costs = np.zeros(len(thresholds), dtype=float)
    for idx, tau in enumerate(thresholds):
        preds = (val_probs >= tau).astype(int)
        val_costs[idx] = float(cost_contract.expected_cost(y_val, preds)["total_cost_sar"])

    best_idx = int(np.argmin(val_costs))
    best_tau = float(thresholds[best_idx])
    return {
        "thresholds": thresholds,
        "val_total_costs": val_costs,
        "best_threshold": best_tau,
        "best_val_cost_sar": float(val_costs[best_idx]),
        "default_05_val_cost_sar": float(
            cost_contract.expected_cost(y_val, (val_probs >= 0.5).astype(int))["total_cost_sar"]
        ),
    }


def benchmark_regression_baselines(n_samples: int = 500, seed: int = 42) -> dict[str, Any]:
    """Compare DummyRegressor(median/mean) vs Ridge Pipeline on a skewed demand dataset with near-zero values."""
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(n_samples, 4))
    # Skewed positive demand with occasional near-zero days (where MAPE explodes but wMAPE stays stable)
    latent = 42.0 + 18.0 * X[:, 0] - 11.5 * X[:, 1] + 9.0 * X[:, 2] + 5.5 * X[:, 3]
    y = np.maximum(0.05, latent + rng.normal(0.0, 4.5, size=n_samples))
    # Inject a few mild high-demand peaks
    peak_idx = rng.choice(n_samples, size=12, replace=False)
    y[peak_idx] += rng.uniform(35.0, 70.0, size=12)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=seed)

    estimators: dict[str, Any] = {
        "dummy_median": DummyRegressor(strategy="median"),
        "dummy_mean": DummyRegressor(strategy="mean"),
        "ridge_pipeline": Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0))]),
    }

    report: dict[str, dict[str, float]] = {}
    for name, est in estimators.items():
        est.fit(X_train, y_train)
        preds = est.predict(X_test)
        report[name] = {
            "mae": float(mean_absolute_error(y_test, preds)),
            "rmse": float(root_mean_squared_error(y_test, preds)),
            "wmape": wmape_score(y_test, preds),
            "r2": float(r2_score(y_test, preds)),
        }
    return report


def run_metrics_and_baselines_benchmark(
    seed: int = 42,
    cost_contract: CostMatrixContract | None = None,
) -> dict[str, Any]:
    """Run full Station 05 benchmark: 3-way split, Dummy vs trained models, validation-tuned cost threshold."""
    contract = cost_contract or CostMatrixContract(fp_cost_sar=15.0, fn_cost_sar=300.0)
    df = generate_imbalanced_fraud_dataset(n_samples=1200, seed=seed)
    X = df[list(FEATURE_COLS)]
    y = df[TARGET_COL].to_numpy(dtype=int)

    # Strict 60 / 20 / 20 Train / Validation / Locked Test split (stratified)
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, stratify=y_train_val, random_state=seed
    )

    models: dict[str, Any] = {
        "dummy_most_frequent": DummyClassifier(strategy="most_frequent"),
        "dummy_stratified": DummyClassifier(strategy="stratified", random_state=seed),
        "logistic_pipeline": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(solver="lbfgs", max_iter=500, random_state=seed)),
            ]
        ),
        "hgb_pipeline": Pipeline(
            [
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_depth=4,
                        learning_rate=0.06,
                        max_iter=120,
                        min_samples_leaf=15,
                        random_state=seed,
                    ),
                )
            ]
        ),
    }

    test_metrics_default: dict[str, dict[str, Any]] = {}
    val_probs_by_model: dict[str, np.ndarray] = {}
    test_probs_by_model: dict[str, np.ndarray] = {}
    curves: dict[str, dict[str, np.ndarray]] = {}

    for name, est in models.items():
        est.fit(X_train, y_train)
        val_p = est.predict_proba(X_val)[:, 1]
        test_p = est.predict_proba(X_test)[:, 1]
        val_probs_by_model[name] = val_p
        test_probs_by_model[name] = test_p
        test_metrics_default[name] = evaluate_binary_probabilities(
            y_test, test_p, threshold=0.5, cost_contract=contract
        )
        prec, rec, _ = precision_recall_curve(y_test, test_p)
        fpr, tpr, _ = roc_curve(y_test, test_p)
        curves[name] = {"precision": prec, "recall": rec, "fpr": fpr, "tpr": tpr}

    # Tune decision threshold STRICTLY on validation split for both trained models, evaluate on locked Test split
    cost_tuning: dict[str, dict[str, Any]] = {}
    for model_name in ("logistic_pipeline", "hgb_pipeline"):
        val_sweep = optimize_cost_threshold_on_validation(y_val, val_probs_by_model[model_name], contract)
        tau_star = val_sweep["best_threshold"]
        test_at_tau_star = evaluate_binary_probabilities(
            y_test, test_probs_by_model[model_name], threshold=tau_star, cost_contract=contract
        )
        # Also compute test cost curve strictly for post-hoc visualization (NOT used for selection!)
        test_costs_curve = np.array(
            [
                float(contract.expected_cost(y_test, (test_probs_by_model[model_name] >= t).astype(int))["total_cost_sar"])
                for t in val_sweep["thresholds"]
            ],
            dtype=float,
        )
        dummy_test_cost = float(test_metrics_default["dummy_most_frequent"]["cost"]["total_cost_sar"])
        default_05_test_cost = float(test_metrics_default[model_name]["cost"]["total_cost_sar"])
        tuned_test_cost = float(test_at_tau_star["cost"]["total_cost_sar"])
        cost_tuning[model_name] = {
            "val_sweep": val_sweep,
            "tau_star": tau_star,
            "test_at_tau_star": test_at_tau_star,
            "test_costs_curve": test_costs_curve,
            "savings_vs_dummy_sar": dummy_test_cost - tuned_test_cost,
            "savings_vs_default_05_sar": default_05_test_cost - tuned_test_cost,
        }

    return {
        "n_samples": len(df),
        "split_sizes": {"train": len(y_train), "val": len(y_val), "test": len(y_test)},
        "positive_rates": {
            "overall": float(np.mean(y)),
            "train": float(np.mean(y_train)),
            "val": float(np.mean(y_val)),
            "test": float(np.mean(y_test)),
        },
        "cost_contract": contract,
        "test_metrics_default": test_metrics_default,
        "cost_tuning": cost_tuning,
        "curves": curves,
        "regression_baselines": benchmark_regression_baselines(seed=seed),
    }


def build_metrics_baselines_figure(
    results: dict[str, Any], dpi: int = 110
) -> tuple[Any, tuple[Any, Any, Any]]:
    """Create 3-panel diagnostic figure: PR Curves, ROC Curves, and Cost-Matrix Expected Cost vs Threshold."""
    import matplotlib.pyplot as plt

    curves = results["curves"]
    metrics = results["test_metrics_default"]
    pos_rate = results["positive_rates"]["test"]
    tuning = results["cost_tuning"]["logistic_pipeline"]
    val_sweep = tuning["val_sweep"]
    tau_star = tuning["tau_star"]
    dummy_cost = metrics["dummy_most_frequent"]["cost"]["total_cost_sar"]

    fig, (ax_pr, ax_roc, ax_cost) = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=dpi)

    styles = {
        "dummy_most_frequent": ("Dummy (most_frequent)", "#94A3B8", "--"),
        "logistic_pipeline": ("LogisticRegression Pipeline", "#1D4ED8", "-"),
        "hgb_pipeline": ("HistGradientBoosting", "#0F766E", "-"),
    }

    # Panel 1: Precision-Recall Curve (truth-teller for ~5% imbalance)
    for key, (label, color, ls) in styles.items():
        ax_pr.plot(
            curves[key]["recall"],
            curves[key]["precision"],
            color=color,
            linestyle=ls,
            linewidth=2.0,
            label=f"{label} (AP={metrics[key]['pr_auc']:.3f})",
        )
    ax_pr.axhline(pos_rate, color="#DC2626", linestyle=":", linewidth=1.2, label=f"No-Skill Prevalence ({pos_rate:.2%})")
    ax_pr.set_title("PR Curve (Imbalanced ~5% Positives)", fontsize=10.5, fontweight="bold")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_xlim(0.0, 1.02)
    ax_pr.set_ylim(0.0, 1.05)
    ax_pr.legend(loc="lower left", fontsize=7.8, frameon=True)
    ax_pr.grid(alpha=0.25, linestyle="--")
    ax_pr.spines["top"].set_visible(False)
    ax_pr.spines["right"].set_visible(False)

    # Panel 2: ROC Curve (comparison)
    for key, (label, color, ls) in styles.items():
        ax_roc.plot(
            curves[key]["fpr"],
            curves[key]["tpr"],
            color=color,
            linestyle=ls,
            linewidth=2.0,
            label=f"{label} (AUC={metrics[key]['roc_auc']:.3f})",
        )
    ax_roc.plot([0, 1], [0, 1], color="#DC2626", linestyle=":", linewidth=1.1, label="Random Chance (0.500)")
    ax_roc.set_title("ROC Curve Comparison", fontsize=10.5, fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate (FPR)")
    ax_roc.set_ylabel("True Positive Rate (TPR)")
    ax_roc.set_xlim(0.0, 1.02)
    ax_roc.set_ylim(0.0, 1.05)
    ax_roc.legend(loc="lower right", fontsize=7.8, frameon=True)
    ax_roc.grid(alpha=0.25, linestyle="--")
    ax_roc.spines["top"].set_visible(False)
    ax_roc.spines["right"].set_visible(False)

    # Panel 3: Business Cost-Matrix Expected Cost vs Decision Threshold tau
    taus = val_sweep["thresholds"]
    ax_cost.plot(taus, val_sweep["val_total_costs"], color="#1D4ED8", linewidth=2.0, label="Validation Cost E[Cost(tau)]")
    ax_cost.plot(taus, tuning["test_costs_curve"], color="#0F766E", linewidth=2.0, linestyle="-.", label="Locked Test Cost")
    ax_cost.axhline(dummy_cost, color="#DC2626", linestyle="--", linewidth=1.4, label=f"Dummy Baseline ({dummy_cost:,.0f} SAR)")
    ax_cost.axvline(tau_star, color="#D97706", linestyle=":", linewidth=1.8, label=f"Val-Tuned tau*={tau_star:.2f}")
    ax_cost.axvline(0.50, color="#64748B", linestyle=":", linewidth=1.2, label="Naive tau=0.50")
    ax_cost.set_title("Cost-Matrix Expected Cost vs Threshold tau", fontsize=10.5, fontweight="bold")
    ax_cost.set_xlabel("Decision Threshold (tau)")
    ax_cost.set_ylabel("Total Expected Cost (SAR)")
    ax_cost.legend(loc="upper left", fontsize=7.6, frameon=True)
    ax_cost.grid(alpha=0.25, linestyle="--")
    ax_cost.spines["top"].set_visible(False)
    ax_cost.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig, (ax_pr, ax_roc, ax_cost)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Station 05: Metrics, Baselines & Cost-Matrix Threshold Optimization")
    parser.add_argument("--out", type=Path, default=None, help="Optional PNG output path for diagnostic figure.")
    parser.add_argument("--dpi", type=int, default=110, help="DPI for exported PNG figure.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    args = parser.parse_args(argv)

    results = run_metrics_and_baselines_benchmark(seed=args.seed)
    rates = results["positive_rates"]
    print(
        f"Dataset: n={results['n_samples']} | splits={results['split_sizes']} | "
        f"positive_rate overall={rates['overall']:.2%} (test={rates['test']:.2%})"
    )
    print("\nLocked Test Metrics (default threshold=0.50):")
    for name, m in results["test_metrics_default"].items():
        print(
            f"  {name:20s} | Acc={m['accuracy']:.4f} | PR-AUC={m['pr_auc']:.4f} | "
            f"ROC-AUC={m['roc_auc']:.4f} | MCC={m['mcc']:.4f} | LogLoss={m['log_loss']:.4f} | "
            f"Brier={m['brier_score']:.4f} | Cost={m['cost']['total_cost_sar']:,.0f} SAR"
        )

    print("\nValidation-Tuned Cost-Matrix Threshold Evaluated on Locked Test Split:")
    for model_name, ct in results["cost_tuning"].items():
        tm = ct["test_at_tau_star"]
        print(
            f"  {model_name:20s} | val tau*={ct['tau_star']:.3f} | Test MCC={tm['mcc']:.4f} | "
            f"Test Cost={tm['cost']['total_cost_sar']:,.0f} SAR | "
            f"Savings vs Dummy={ct['savings_vs_dummy_sar']:,.0f} SAR | "
            f"Savings vs tau=0.50={ct['savings_vs_default_05_sar']:,.0f} SAR"
        )

    print("\nRegression Baselines vs Ridge Pipeline:")
    for name, rm in results["regression_baselines"].items():
        print(
            f"  {name:16s} | MAE={rm['mae']:.3f} | RMSE={rm['rmse']:.3f} | "
            f"wMAPE={rm['wmape']:.4f} | R2={rm['r2']:.4f}"
        )

    if args.out is not None:
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        args.out.parent.mkdir(parents=True, exist_ok=True)
        fig, _ = build_metrics_baselines_figure(results, dpi=args.dpi)
        try:
            fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
        finally:
            plt.close(fig)
        print(f"\nSaved diagnostic figure to {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
