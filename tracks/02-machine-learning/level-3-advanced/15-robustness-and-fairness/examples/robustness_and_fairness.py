#!/usr/bin/env python3
"""Station 15 Example: Algorithmic Fairness (Fairlearn MetricFrame & ThresholdOptimizer) + Robustness Stress Suite.

Eliminates hardcoded scorers and in-sample threshold leakage via a strict `train / cal / test` split on a
3,000-row multi-group credit/eligibility dataset with unequal base rates & proxy correlations:
1. Trains real `LGBMClassifier(n_jobs=1, verbose=-1)` and regularized `LogisticRegression` on `train` (without sensitive column).
2. Audits disaggregated metrics using `fairlearn.metrics.MetricFrame`, `demographic_parity_difference`, and
   `equalized_odds_difference`, demonstrating the Kleinberg-Chouldechova calibration vs equalized-odds impossibility trade-off.
3. Fits `fairlearn.postprocessing.ThresholdOptimizer(constraints='equalized_odds', prefit=True)` strictly on `cal`
   and evaluates fairness & accuracy impact strictly on locked `test`.
4. Runs a Robustness Stress Suite (Gaussian feature noise, covariate shift, and 15%/30% missingness spikes) comparing models.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    equalized_odds_difference,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)
from fairlearn.postprocessing import ThresholdOptimizer
from pydantic import BaseModel, Field
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = [
    "income_z",
    "credit_history_z",
    "debt_ratio_z",
    "utilization_z",
    "neighborhood_proxy",
    "device_proxy",
]


class FairnessRobustnessConfig(BaseModel):
    """Validated configuration for Station 15 Fairness & Robustness benchmark."""

    n_samples: int = Field(default=3000, ge=1000, le=12000)
    train_frac: float = Field(default=0.50, gt=0.30, lt=0.70)
    cal_frac: float = Field(default=0.25, gt=0.15, lt=0.40)
    noise_levels: tuple[float, ...] = Field(default=(0.0, 0.15, 0.30, 0.50))
    missing_rates: tuple[float, ...] = Field(default=(0.0, 0.15, 0.30))
    seed: int = Field(default=42, ge=0)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -25.0, 25.0)))


def generate_credit_eligibility_dataset(config: FairnessRobustnessConfig) -> pd.DataFrame:
    """Generate 3,000-row multi-group credit dataset with unequal base rates & strong proxy leakage."""
    rng = np.random.default_rng(config.seed)
    n = config.n_samples
    groups = rng.choice(["Group_A", "Group_B"], size=n, p=[0.58, 0.42])
    is_b = (groups == "Group_B").astype(float)

    # Underlying creditworthiness factors (Group_B has modestly lower observed base rate -> triggers impossibility theorem)
    income_z = rng.normal(0.0, 1.0, size=n) - 0.30 * is_b
    credit_hist_z = rng.normal(0.0, 1.0, size=n) - 0.25 * is_b
    debt_ratio_z = rng.normal(0.0, 1.0, size=n) + 0.18 * is_b
    utilization_z = rng.normal(0.0, 1.0, size=n) + 0.15 * is_b

    # Proxy features heavily correlated with protected group & systematically shifted downward for Group_B
    neighborhood_proxy = 0.70 * income_z + 0.45 * credit_hist_z - 1.35 * is_b + rng.normal(0.0, 0.45, size=n)
    device_proxy = 0.45 * income_z - 0.95 * is_b + rng.normal(0.0, 0.55, size=n)

    # Ground-truth eligibility depends primarily on true credit fundamentals + slight proxy correlation
    logit_y = (
        1.15 * income_z
        + 1.05 * credit_hist_z
        - 0.75 * debt_ratio_z
        - 0.55 * utilization_z
        + 0.40 * neighborhood_proxy
        + 0.35
    )
    prob_y = _sigmoid(logit_y)
    y = (rng.random(n) < prob_y).astype(int)

    return pd.DataFrame(
        {
            "income_z": income_z,
            "credit_history_z": credit_hist_z,
            "debt_ratio_z": debt_ratio_z,
            "utilization_z": utilization_z,
            "neighborhood_proxy": neighborhood_proxy,
            "device_proxy": device_proxy,
            "group": groups,
            "approved": y,
            "row_id": np.arange(n),
        }
    )


def split_train_cal_test(
    df: pd.DataFrame, config: FairnessRobustnessConfig
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Strict 3-way stratified split (train / cal / locked test) by (group, approved)."""
    strat_key = df["group"].astype(str) + "_" + df["approved"].astype(str)
    holdout_frac = 1.0 - config.train_frac
    train_df, rest_df = train_test_split(
        df, test_size=holdout_frac, stratify=strat_key, random_state=config.seed
    )
    rest_strat = rest_df["group"].astype(str) + "_" + rest_df["approved"].astype(str)
    test_rel = 1.0 - (config.cal_frac / holdout_frac)
    cal_df, test_df = train_test_split(
        rest_df, test_size=test_rel, stratify=rest_strat, random_state=config.seed + 1
    )
    return (
        train_df.reset_index(drop=True),
        cal_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def audit_fairness_with_fairlearn(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    probs: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute disaggregated Fairlearn MetricFrame + DPD + EOD + per-group PPV & calibration gap."""
    mf = MetricFrame(
        metrics={
            "accuracy": accuracy_score,
            "selection_rate": selection_rate,
            "tpr": true_positive_rate,
            "fpr": false_positive_rate,
            "ppv": lambda yt, yp: precision_score(yt, yp, zero_division=0),
        },
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=groups,
    )
    by_group = {
        str(g): {k: round(float(v), 4) for k, v in row.items()}
        for g, row in mf.by_group.to_dict(orient="index").items()
    }
    dpd = float(demographic_parity_difference(y_true, y_pred, sensitive_features=groups))
    eod = float(equalized_odds_difference(y_true, y_pred, sensitive_features=groups))

    ppv_vals = [m["ppv"] for m in by_group.values()]
    ppv_gap = float(max(ppv_vals) - min(ppv_vals))

    cal_info: dict[str, float] = {}
    if probs is not None:
        for g in sorted(set(groups.tolist())):
            mask = groups == g
            cal_info[str(g)] = round(float(abs(np.mean(probs[mask]) - np.mean(y_true[mask]))), 4)

    return {
        "overall_accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "overall_balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "demographic_parity_diff": round(dpd, 4),
        "equalized_odds_diff": round(eod, 4),
        "ppv_gap": round(ppv_gap, 4),
        "by_group": by_group,
        "group_mean_cal_error": cal_info,
    }


def evaluate_robustness_stress_suite(
    models: dict[str, Any],
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    g_test: np.ndarray,
    config: FairnessRobustnessConfig,
) -> dict[str, Any]:
    """Evaluate Gaussian feature noise, covariate shift, and 15%/30% missingness spikes on locked test."""
    rng = np.random.default_rng(config.seed + 505)
    X_base = X_test.copy()
    col_stds = X_base.std(axis=0).to_numpy(dtype=float)

    stress_results: dict[str, dict[str, Any]] = {}
    for m_name, model in models.items():
        base_probs = model.predict_proba(X_base)[:, 1]
        base_preds = (base_probs >= 0.5).astype(int)
        base_pr_auc = float(average_precision_score(y_test, base_probs))
        base_acc = float(accuracy_score(y_test, base_preds))

        # 1. Gaussian noise sweep
        noise_records: list[dict[str, float]] = []
        for sigma in config.noise_levels:
            if sigma == 0.0:
                X_noisy = X_base
            else:
                noise = rng.normal(0.0, sigma, size=X_base.shape) * col_stds[None, :]
                X_noisy = pd.DataFrame(X_base.to_numpy(dtype=float) + noise, columns=FEATURE_COLS)
            p_n = model.predict_proba(X_noisy)[:, 1]
            pred_n = (p_n >= 0.5).astype(int)
            noise_records.append(
                {
                    "noise_std": float(sigma),
                    "accuracy": round(float(accuracy_score(y_test, pred_n)), 4),
                    "pr_auc": round(float(average_precision_score(y_test, p_n)), 4),
                    "flip_rate": round(float(np.mean(pred_n != base_preds)), 4),
                }
            )

        # 2. Covariate shift (+0.75 std mean shift + 1.35x dispersion on key numeric columns)
        X_shift = X_base.copy()
        X_shift["debt_ratio_z"] = X_shift["debt_ratio_z"] * 1.35 + 0.75
        X_shift["utilization_z"] = X_shift["utilization_z"] * 1.35 + 0.70
        X_shift["income_z"] = X_shift["income_z"] * 1.25 - 0.55
        p_sh = model.predict_proba(X_shift)[:, 1]
        pred_sh = (p_sh >= 0.5).astype(int)
        shift_metrics = {
            "accuracy": round(float(accuracy_score(y_test, pred_sh)), 4),
            "pr_auc": round(float(average_precision_score(y_test, p_sh)), 4),
            "flip_rate": round(float(np.mean(pred_sh != base_preds)), 4),
            "eod_under_shift": round(float(equalized_odds_difference(y_test, pred_sh, sensitive_features=g_test)), 4),
        }

        # 3. Missingness spikes (0%, 15%, 30% NaN injection)
        missing_records: list[dict[str, float]] = []
        for rate in config.missing_rates:
            if rate == 0.0:
                X_miss = X_base
            else:
                arr = X_base.to_numpy(dtype=float).copy()
                mask = rng.random(arr.shape) < rate
                arr[mask] = np.nan
                X_miss = pd.DataFrame(arr, columns=FEATURE_COLS)
            p_m = model.predict_proba(X_miss)[:, 1]
            pred_m = (p_m >= 0.5).astype(int)
            missing_records.append(
                {
                    "missing_rate": float(rate),
                    "accuracy": round(float(accuracy_score(y_test, pred_m)), 4),
                    "pr_auc": round(float(average_precision_score(y_test, p_m)), 4),
                    "flip_rate": round(float(np.mean(pred_m != base_preds)), 4),
                }
            )

        stress_results[m_name] = {
            "base_accuracy": round(base_acc, 4),
            "base_pr_auc": round(base_pr_auc, 4),
            "noise_sweep": noise_records,
            "covariate_shift": shift_metrics,
            "missingness_sweep": missing_records,
        }

    return stress_results


def run_fairness_robustness_benchmark(config: FairnessRobustnessConfig | None = None) -> dict[str, Any]:
    """Run the complete Station 15 Fairlearn + Robustness benchmark with zero cal-to-test leakage."""
    cfg = config or FairnessRobustnessConfig()
    df = generate_credit_eligibility_dataset(cfg)
    train_df, cal_df, test_df = split_train_cal_test(df, cfg)

    tr_ids = set(train_df["row_id"].tolist())
    ca_ids = set(cal_df["row_id"].tolist())
    te_ids = set(test_df["row_id"].tolist())
    zero_leakage = len(tr_ids & ca_ids) == 0 and len(tr_ids & te_ids) == 0 and len(ca_ids & te_ids) == 0

    X_train, y_train = train_df[FEATURE_COLS], train_df["approved"].to_numpy(dtype=int)
    X_cal, y_cal, g_cal = cal_df[FEATURE_COLS], cal_df["approved"].to_numpy(dtype=int), cal_df["group"].to_numpy()
    X_test, y_test, g_test = test_df[FEATURE_COLS], test_df["approved"].to_numpy(dtype=int), test_df["group"].to_numpy()

    # 1. Real LightGBM Classifier (n_jobs=1, verbose=-1, trained strictly on train without sensitive column)
    lgbm_clf = lgb.LGBMClassifier(
        n_estimators=150,
        learning_rate=0.05,
        num_leaves=23,
        min_child_samples=25,
        subsample=0.85,
        colsample_bytree=0.90,
        random_state=cfg.seed,
        n_jobs=1,
        verbose=-1,
    ).fit(X_train, y_train)

    # 2. Regularized LogisticRegression pipeline (train-fitted median imputer + scaler for robustness comparison)
    logreg_clf = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=cfg.seed)),
        ]
    ).fit(X_train, y_train)

    # Raw (unmitigated) test evaluation
    lgbm_probs_test = lgbm_clf.predict_proba(X_test)[:, 1]
    lgbm_raw_preds_test = (lgbm_probs_test >= 0.5).astype(int)
    lgbm_raw_audit = audit_fairness_with_fairlearn(y_test, lgbm_raw_preds_test, g_test, probs=lgbm_probs_test)
    lgbm_raw_audit["pr_auc"] = round(float(average_precision_score(y_test, lgbm_probs_test)), 4)

    lr_probs_test = logreg_clf.predict_proba(X_test)[:, 1]
    lr_raw_preds_test = (lr_probs_test >= 0.5).astype(int)
    lr_raw_audit = audit_fairness_with_fairlearn(y_test, lr_raw_preds_test, g_test, probs=lr_probs_test)
    lr_raw_audit["pr_auc"] = round(float(average_precision_score(y_test, lr_probs_test)), 4)

    # 3. Fairlearn ThresholdOptimizer fit STRICTLY on `cal` fold (prefit=True), evaluated on locked `test`!
    postproc = ThresholdOptimizer(
        estimator=lgbm_clf,
        constraints="equalized_odds",
        objective="balanced_accuracy_score",
        prefit=True,
        predict_method="predict_proba",
    )
    postproc.fit(X_cal, y_cal, sensitive_features=g_cal)
    lgbm_mit_preds_test = np.asarray(
        postproc.predict(X_test, sensitive_features=g_test, random_state=cfg.seed), dtype=int
    )
    lgbm_mit_audit = audit_fairness_with_fairlearn(y_test, lgbm_mit_preds_test, g_test, probs=None)

    # Empirical base rates by group (to ground Kleinberg-Chouldechova impossibility theorem)
    base_rates = {
        str(g): round(float(np.mean(y_test[g_test == g])), 4) for g in sorted(set(g_test.tolist()))
    }

    # 4. Robustness Stress Suite on locked test
    stress = evaluate_robustness_stress_suite(
        models={"LGBMClassifier": lgbm_clf, "LogisticRegression": logreg_clf},
        X_test=X_test,
        y_test=y_test,
        g_test=g_test,
        config=cfg,
    )

    return {
        "config": cfg.model_dump(),
        "split_audit": {
            "n_train": len(train_df),
            "n_cal": len(cal_df),
            "n_test": len(test_df),
            "total_rows": len(df),
            "zero_leakage": zero_leakage,
            "test_group_base_rates": base_rates,
        },
        "fairness": {
            "lgbm_unmitigated": lgbm_raw_audit,
            "lgbm_threshold_optimizer": lgbm_mit_audit,
            "logreg_unmitigated": lr_raw_audit,
        },
        "robustness": stress,
    }


def build_fairness_robustness_figure(
    benchmark: dict[str, Any], dpi: int = 110
) -> tuple[plt.Figure, tuple[plt.Axes, plt.Axes, plt.Axes]]:
    """Build 3-panel diagnostic figure: Fairlearn MetricFrame before/after, Noise stress, and Missingness/Shift."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=dpi)
    ax_fair, ax_noise, ax_shift = axes

    raw = benchmark["fairness"]["lgbm_unmitigated"]
    mit = benchmark["fairness"]["lgbm_threshold_optimizer"]
    rob = benchmark["robustness"]

    # Panel 1: Fairlearn MetricFrame Before vs After ThresholdOptimizer (locked test)
    metrics_keys = ["selection_rate", "tpr", "fpr"]
    metric_labels = ["Selection Rate", "TPR (Equal Opp)", "FPR"]
    x = np.arange(len(metrics_keys))
    w = 0.20

    raw_a = [raw["by_group"]["Group_A"][k] for k in metrics_keys]
    raw_b = [raw["by_group"]["Group_B"][k] for k in metrics_keys]
    mit_a = [mit["by_group"]["Group_A"][k] for k in metrics_keys]
    mit_b = [mit["by_group"]["Group_B"][k] for k in metrics_keys]

    ax_fair.bar(x - 1.5 * w, raw_a, width=w, label="Raw Group_A", color="#2563eb", alpha=0.85)
    ax_fair.bar(x - 0.5 * w, raw_b, width=w, label="Raw Group_B", color="#93c5fd", alpha=0.95)
    ax_fair.bar(x + 0.5 * w, mit_a, width=w, label="Mitigated Group_A", color="#059669", alpha=0.90)
    ax_fair.bar(x + 1.5 * w, mit_b, width=w, label="Mitigated Group_B", color="#6ee7b7", alpha=0.95)
    ax_fair.set_title(
        f"MetricFrame Before vs After (EOD: {raw['equalized_odds_diff']:.3f} -> {mit['equalized_odds_diff']:.3f})"
    )
    ax_fair.set_xticks(x)
    ax_fair.set_xticklabels(metric_labels, fontsize=8.5)
    ax_fair.set_ylabel("Locked Test Rate")
    ax_fair.set_ylim(0.0, 1.05)
    ax_fair.legend(loc="upper right", fontsize=7.5, ncol=2, frameon=True)
    ax_fair.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel 2: Gaussian Feature Noise Perturbation Stress (Accuracy & Flip Rate)
    colors = {"LGBMClassifier": "#2563eb", "LogisticRegression": "#dc2626"}
    for m_name, m_res in rob.items():
        sigmas = [r["noise_std"] for r in m_res["noise_sweep"]]
        accs = [r["accuracy"] for r in m_res["noise_sweep"]]
        flips = [r["flip_rate"] for r in m_res["noise_sweep"]]
        ax_noise.plot(sigmas, accs, marker="o", linewidth=2.0, color=colors[m_name], label=f"{m_name} Acc")
        ax_noise.plot(
            sigmas, flips, marker="s", linestyle="--", linewidth=1.7, color=colors[m_name], label=f"{m_name} Flip Rate"
        )
    ax_noise.set_title("Gaussian Noise Stress (Accuracy vs Flip Rate)")
    ax_noise.set_xlabel("Perturbation Noise Std (x Feature Std)")
    ax_noise.set_ylabel("Rate / Accuracy")
    ax_noise.set_ylim(0.0, 1.02)
    ax_noise.legend(loc="center right", fontsize=7.6, frameon=True)
    ax_noise.grid(alpha=0.25, linestyle="--")

    # Panel 3: Missingness (0%, 15%, 30%) & Covariate Shift PR-AUC Degradation
    scenarios = ["Clean (0%)", "15% Missing", "30% Missing", "Covariate Shift"]
    sx = np.arange(len(scenarios))
    sw = 0.34
    for offset, (m_name, col) in zip(
        [-sw / 2, sw / 2],
        [("LGBMClassifier", "#2563eb"), ("LogisticRegression", "#dc2626")],
        strict=True,
    ):
        m_res = rob[m_name]
        miss_pr = [r["pr_auc"] for r in m_res["missingness_sweep"]]
        vals = [*miss_pr, m_res["covariate_shift"]["pr_auc"]]
        ax_shift.bar(sx + offset, vals, width=sw, label=m_name, color=col, alpha=0.88)
    ax_shift.set_title("Missingness & Covariate Shift Stress (PR-AUC)")
    ax_shift.set_xticks(sx)
    ax_shift.set_xticklabels(scenarios, rotation=12, fontsize=8.3)
    ax_shift.set_ylabel("Locked Test PR-AUC")
    ax_shift.set_ylim(0.50, 1.02)
    ax_shift.legend(loc="lower left", fontsize=8.2, frameon=True)
    ax_shift.grid(axis="y", alpha=0.25, linestyle="--")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig, (ax_fair, ax_noise, ax_shift)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Station 15 Fairlearn & Robustness Stress Suite")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to export diagnostic PNG figure")
    parser.add_argument("--dpi", type=int, default=110, help="DPI for exported PNG figure")
    args = parser.parse_args(argv)

    bench = run_fairness_robustness_benchmark()
    sa = bench["split_audit"]
    raw = bench["fairness"]["lgbm_unmitigated"]
    mit = bench["fairness"]["lgbm_threshold_optimizer"]
    lr = bench["fairness"]["logreg_unmitigated"]

    print(
        f"Split audit: train={sa['n_train']}, cal={sa['n_cal']}, test={sa['n_test']} "
        f"(zero_leakage={sa['zero_leakage']}) | Base rates={sa['test_group_base_rates']}"
    )
    print(
        f"LGBM Raw (test)       : Acc={raw['overall_accuracy']:.4f}, PR-AUC={raw['pr_auc']:.4f}, "
        f"DPD={raw['demographic_parity_diff']:.4f}, EOD={raw['equalized_odds_diff']:.4f}, PPV_gap={raw['ppv_gap']:.4f}"
    )
    print(
        f"LGBM + ThresholdOpt   : Acc={mit['overall_accuracy']:.4f}, BalAcc={mit['overall_balanced_accuracy']:.4f}, "
        f"DPD={mit['demographic_parity_diff']:.4f}, EOD={mit['equalized_odds_diff']:.4f}, PPV_gap={mit['ppv_gap']:.4f}"
    )
    print(
        f"LogReg Raw (test)     : Acc={lr['overall_accuracy']:.4f}, PR-AUC={lr['pr_auc']:.4f}, "
        f"DPD={lr['demographic_parity_diff']:.4f}, EOD={lr['equalized_odds_diff']:.4f}"
    )
    for m_name, r in bench["robustness"].items():
        m30 = r["missingness_sweep"][-1]
        n_hi = r["noise_sweep"][-1]
        sh = r["covariate_shift"]
        print(
            f"Stress {m_name:<18}: Noise(0.5) flip={n_hi['flip_rate']:.3f} acc={n_hi['accuracy']:.4f} | "
            f"30%NaN PR-AUC={m30['pr_auc']:.4f} | Shift PR-AUC={sh['pr_auc']:.4f}"
        )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fig, _ = build_fairness_robustness_figure(bench, dpi=args.dpi)
        try:
            fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
        finally:
            plt.close(fig)
        print(f"Saved diagnostic figure to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
