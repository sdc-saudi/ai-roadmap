#!/usr/bin/env python3
"""Station 10: Real LightGBM + Exact TreeSHAP, Permutation Collinearity Dilution Trap, PDP/ICE & Subgroup Error Slicing."""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.metrics import brier_score_loss, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore", message="IProgress not found")
warnings.filterwarnings("ignore", message="LightGBM binary classifier with TreeExplainer")
import shap  # noqa: E402

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


class ExplainabilityConfig(BaseModel):
    """Validated configuration contract for explainability and subgroup error analysis."""

    n_samples: int = Field(default=1800, ge=600, le=10000)
    collinearity_noise: float = Field(default=0.22, gt=0.01, lt=0.50)
    n_perm_repeats: int = Field(default=10, ge=5, le=30)
    seed: int = Field(default=42, ge=0)


class SliceErrorDiagnostic(BaseModel):
    """Structured subgroup error diagnostic for a cohort or feature quantile slice."""

    slice_group: str
    slice_name: str
    count: int
    positive_rate: float
    precision: float
    recall: float
    fn_rate: float
    brier_score: float


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def make_explainability_dataset(
    n_samples: int = 1800, collinearity_noise: float = 0.22, seed: int = 42
) -> tuple[pd.DataFrame, np.ndarray, pd.Series]:
    """Generate 1,800-row tabular credit risk dataset with r > 0.92 collinearity, ICE heterogeneity & thin-file slice."""
    rng = np.random.default_rng(seed)

    segments = rng.choice(["enterprise", "midmarket", "new_thin_file"], size=n_samples, p=[0.42, 0.38, 0.20])
    late_payments = rng.normal(0.0, 1.0, n_samples)
    # Strongly correlated pair (r > 0.92) that jointly drives true credit default risk
    credit_util = rng.normal(0.0, 1.0, n_samples)
    revolving_bal = credit_util + rng.normal(0.0, collinearity_noise, n_samples)
    # Feature with strong HETEROGENEOUS effect (interacts with late_payments -> opposite ICE slopes!)
    account_tenure = rng.normal(0.0, 1.0, n_samples)
    income_stability = rng.normal(0.0, 1.0, n_samples)
    pure_noise = rng.normal(0.0, 1.0, n_samples)

    # Heterogeneous interaction: for high late_payments, longer tenure increases risk (chronic delinquency),
    # whereas for low late_payments, longer tenure strongly reduces risk (loyal low-risk customer)!
    heterogeneous_term = np.where(late_payments > 0.25, +1.15 * account_tenure, -1.15 * account_tenure)

    # Unmodeled thin-file cohort hazard (segment is NOT passed to the model -> exposes blind-spot FNR spike!)
    thin_file_hidden_risk = np.where(
        (segments == "new_thin_file") & (credit_util > -0.3), 2.15, 0.0
    )

    logits = (
        1.45 * late_payments
        + 1.05 * credit_util
        + 0.95 * revolving_bal
        + heterogeneous_term
        - 0.70 * income_stability
        + thin_file_hidden_risk
        - 0.65
        + rng.normal(0.0, 0.45, n_samples)
    )
    y = (rng.uniform(0.0, 1.0, n_samples) < _sigmoid(logits)).astype(np.int64)

    X_df = pd.DataFrame(
        {
            "late_payment_index": late_payments,
            "credit_utilization_ratio": credit_util,
            "revolving_balance_ratio": revolving_bal,
            "account_tenure_months": account_tenure,
            "income_stability_score": income_stability,
            "pure_noise_feature": pure_noise,
        }
    )
    return X_df, y, pd.Series(segments, name="segment")


def compute_exact_treeshap(
    model: lgb.LGBMClassifier, X_test: pd.DataFrame
) -> dict[str, Any]:
    """Compute exact TreeSHAP via shap.TreeExplainer and verify additivity & LightGBM pred_contrib parity."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="LightGBM binary classifier with TreeExplainer")
        explainer = shap.TreeExplainer(model)
        raw_shap = explainer.shap_values(X_test)
    if isinstance(raw_shap, list):
        shap_vals = np.asarray(raw_shap[1], dtype=np.float64)
        base_val = float(np.asarray(explainer.expected_value).ravel()[1])
    elif np.asarray(raw_shap).ndim == 3:
        shap_vals = np.asarray(raw_shap[:, :, 1], dtype=np.float64)
        base_val = float(np.asarray(explainer.expected_value).ravel()[1])
    else:
        shap_vals = np.asarray(raw_shap, dtype=np.float64)
        base_val = float(np.asarray(explainer.expected_value).ravel()[-1])

    raw_margin = np.asarray(model.predict(X_test, raw_score=True), dtype=np.float64)
    reconstructed_margin = base_val + np.sum(shap_vals, axis=1)
    max_additivity_err = float(np.max(np.abs(reconstructed_margin - raw_margin)))

    # Cross-check against LightGBM native pred_contrib=True
    lgb_contrib = np.asarray(model.predict(X_test, pred_contrib=True), dtype=np.float64)
    max_pred_contrib_diff = float(np.max(np.abs(shap_vals - lgb_contrib[:, :-1])))

    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    global_ranking = [
        {"feature": col, "mean_abs_shap": float(val)}
        for col, val in sorted(zip(X_test.columns, mean_abs, strict=True), key=lambda kv: kv[1], reverse=True)
    ]

    # Pick highest-predicted-risk test row for local waterfall explanation
    top_idx = int(np.argmax(raw_margin))
    local_case = {
        "row_index": top_idx,
        "base_value": base_val,
        "raw_margin": float(raw_margin[top_idx]),
        "predicted_prob": float(_sigmoid(np.array([raw_margin[top_idx]]))[0]),
        "contributions": {col: float(shap_vals[top_idx, j]) for j, col in enumerate(X_test.columns)},
        "sum_check_error": float(abs((base_val + float(np.sum(shap_vals[top_idx]))) - float(raw_margin[top_idx]))),
    }

    return {
        "base_value": base_val,
        "shap_values": shap_vals,
        "max_additivity_error": max_additivity_err,
        "max_pred_contrib_diff": max_pred_contrib_diff,
        "global_ranking": global_ranking,
        "local_case": local_case,
    }


def compute_permutation_and_collinearity_audit(
    model: lgb.LGBMClassifier,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    collinear_pair: tuple[str, str],
    n_repeats: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare single-feature permutation_importance vs grouped collinear permutation to expose dilution."""
    perm = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=n_repeats,
        random_state=seed,
        n_jobs=1,
    )
    single_map = {
        col: {"mean": float(perm.importances_mean[i]), "std": float(perm.importances_std[i])}
        for i, col in enumerate(X_test.columns)
    }

    # Grouped permutation: shuffle BOTH collinear columns jointly (preserving or breaking joint signal)
    rng = np.random.default_rng(seed)
    base_auc = float(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
    grouped_drops: list[float] = []
    f_a, f_b = collinear_pair
    for _ in range(n_repeats):
        X_perm = X_test.copy()
        idx_perm = rng.permutation(len(X_test))
        X_perm[f_a] = X_test[f_a].to_numpy()[idx_perm]
        X_perm[f_b] = X_test[f_b].to_numpy()[idx_perm]
        auc_perm = float(roc_auc_score(y_test, model.predict_proba(X_perm)[:, 1]))
        grouped_drops.append(base_auc - auc_perm)

    grouped_mean = float(np.mean(grouped_drops))
    grouped_std = float(np.std(grouped_drops))
    single_sum = single_map[f_a]["mean"] + single_map[f_b]["mean"]
    max_single = max(single_map[f_a]["mean"], single_map[f_b]["mean"])
    pearson_r = float(X_test[f_a].corr(X_test[f_b]))

    return {
        "base_test_roc_auc": base_auc,
        "collinear_pair": list(collinear_pair),
        "collinear_pearson_r": pearson_r,
        "single_feature_importance": single_map,
        "single_collinear_sum": float(single_sum),
        "single_collinear_max": float(max_single),
        "grouped_collinear_importance_mean": grouped_mean,
        "grouped_collinear_importance_std": grouped_std,
        "dilution_ratio": float(grouped_mean / max(single_sum, 1e-6)),
    }


def compute_pdp_and_ice_heterogeneity(
    model: lgb.LGBMClassifier, X_test: pd.DataFrame, feature_name: str = "account_tenure_months"
) -> dict[str, Any]:
    """Compute sklearn partial_dependence (PDP + ICE) and measure heterogeneous individual slopes."""
    pd_res = partial_dependence(
        model,
        X_test,
        features=[feature_name],
        kind="both",
        grid_resolution=25,
    )
    grid = np.asarray(pd_res["grid_values"][0], dtype=np.float64)
    pdp_avg = np.asarray(pd_res["average"][0], dtype=np.float64)
    ice_curves = np.asarray(pd_res["individual"][0], dtype=np.float64)

    # Measure individual end-to-end ICE deltas (right end - left end) to quantify opposing slopes hidden by PDP
    ice_deltas = ice_curves[:, -1] - ice_curves[:, 0]
    pdp_delta = float(pdp_avg[-1] - pdp_avg[0])

    return {
        "feature_name": feature_name,
        "grid": grid,
        "pdp_average": pdp_avg,
        "ice_curves": ice_curves,
        "pdp_net_delta": pdp_delta,
        "ice_delta_std": float(np.std(ice_deltas)),
        "ice_positive_slope_frac": float(np.mean(ice_deltas > 0.05)),
        "ice_negative_slope_frac": float(np.mean(ice_deltas < -0.05)),
    }


def run_subgroup_error_slicing(
    y_test: np.ndarray,
    probs_test: np.ndarray,
    segments_test: pd.Series,
    X_test: pd.DataFrame,
    threshold: float = 0.50,
) -> dict[str, Any]:
    """Automated subgroup error slicer across business cohorts and utilization quartiles."""
    preds = (probs_test >= threshold).astype(np.int64)
    diagnostics: list[SliceErrorDiagnostic] = []

    def _eval_slice(group_name: str, slice_label: str, mask: np.ndarray) -> None:
        yt = y_test[mask]
        yp = preds[mask]
        pr = probs_test[mask]
        if len(yt) == 0:
            return
        pos = int(np.sum(yt == 1))
        fn = int(np.sum((yt == 1) & (yp == 0)))
        fnr = float(fn / pos) if pos > 0 else 0.0
        prec = float(precision_score(yt, yp, zero_division=0))
        rec = float(recall_score(yt, yp, zero_division=0))
        brier = float(brier_score_loss(yt, pr))
        diagnostics.append(
            SliceErrorDiagnostic(
                slice_group=group_name,
                slice_name=str(slice_label),
                count=int(len(yt)),
                positive_rate=float(np.mean(yt)),
                precision=prec,
                recall=rec,
                fn_rate=fnr,
                brier_score=brier,
            )
        )

    for seg in sorted(segments_test.unique()):
        _eval_slice("segment", seg, (segments_test == seg).to_numpy())

    util_bins = pd.qcut(X_test["credit_utilization_ratio"], q=4, labels=["Q1_low", "Q2_mid", "Q3_high", "Q4_top"])
    for q_label in ["Q1_low", "Q2_mid", "Q3_high", "Q4_top"]:
        _eval_slice("utilization_quartile", q_label, (util_bins == q_label).to_numpy())

    cohort_slices = [d for d in diagnostics if d.slice_group == "segment"]
    worst_cohort = max(cohort_slices, key=lambda d: d.fn_rate)
    best_cohort = min(cohort_slices, key=lambda d: d.fn_rate)

    return {
        "slices": [d.model_dump() for d in diagnostics],
        "worst_cohort": worst_cohort.model_dump(),
        "best_cohort": best_cohort.model_dump(),
        "fnr_gap_worst_vs_best": float(worst_cohort.fn_rate - best_cohort.fn_rate),
    }


def run_explainability_suite(config: ExplainabilityConfig | None = None) -> dict[str, Any]:
    """Run full Station 10 LightGBM + Exact TreeSHAP + Permutation Dilution + PDP/ICE + Error Slicing suite."""
    cfg = config or ExplainabilityConfig()
    X_df, y, segments = make_explainability_dataset(
        n_samples=cfg.n_samples, collinearity_noise=cfg.collinearity_noise, seed=cfg.seed
    )
    X_train, X_test, y_train, y_test, seg_train, seg_test = train_test_split(
        X_df, y, segments, test_size=0.25, stratify=y, random_state=cfg.seed
    )

    model = lgb.LGBMClassifier(
        n_estimators=120,
        learning_rate=0.06,
        num_leaves=15,
        min_child_samples=20,
        reg_lambda=1.5,
        random_state=cfg.seed,
        n_jobs=1,
        verbose=-1,
    ).fit(X_train, y_train)

    probs_test = model.predict_proba(X_test)[:, 1]
    treeshap = compute_exact_treeshap(model, X_test)
    perm_audit = compute_permutation_and_collinearity_audit(
        model,
        X_test,
        y_test,
        collinear_pair=("credit_utilization_ratio", "revolving_balance_ratio"),
        n_repeats=cfg.n_perm_repeats,
        seed=cfg.seed,
    )
    pdp_ice = compute_pdp_and_ice_heterogeneity(model, X_test, feature_name="account_tenure_months")
    slicing = run_subgroup_error_slicing(y_test, probs_test, seg_test.reset_index(drop=True), X_test.reset_index(drop=True))

    return {
        "config": cfg.model_dump(),
        "test_roc_auc": float(roc_auc_score(y_test, probs_test)),
        "test_brier": float(brier_score_loss(y_test, probs_test)),
        "treeshap": treeshap,
        "permutation_audit": perm_audit,
        "pdp_ice": pdp_ice,
        "error_slicing": slicing,
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
    }


def build_explainability_figure(results: dict[str, Any], dpi: int = 120) -> tuple[plt.Figure, np.ndarray]:
    """Build 2x2 diagnostic figure: TreeSHAP vs Permutation Dilution, Local Attribution, PDP/ICE & Subgroup Error Slices."""
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.8), dpi=dpi)
    ax_global, ax_local, ax_pdp, ax_slice = axes.ravel()

    # Panel 1: Global TreeSHAP vs Single & Grouped Permutation Importance (Collinearity Dilution)
    perm = results["permutation_audit"]
    single = perm["single_feature_importance"]
    ts_map = {r["feature"]: r["mean_abs_shap"] for r in results["treeshap"]["global_ranking"]}
    feats = [r["feature"] for r in results["treeshap"]["global_ranking"]]
    y_pos = np.arange(len(feats))
    shap_vals = [ts_map[f] for f in feats]
    perm_vals = [single[f]["mean"] for f in feats]
    # Normalize to share (%) so both scales sit cleanly side by side
    shap_pct = 100.0 * np.asarray(shap_vals) / max(sum(shap_vals), 1e-9)
    perm_pct = 100.0 * np.maximum(np.asarray(perm_vals), 0.0) / max(sum(max(v, 0.0) for v in perm_vals), 1e-9)

    ax_global.barh(y_pos - 0.18, shap_pct, height=0.35, color="#0072B2", label="TreeSHAP Share (%)")
    ax_global.barh(y_pos + 0.18, perm_pct, height=0.35, color="#E69F00", label="Single Perm Share (%)")
    ax_global.set_yticks(y_pos)
    ax_global.set_yticklabels(feats, fontsize=8.5)
    ax_global.invert_yaxis()
    ax_global.set_xlabel("Relative Attribution Share (%)")
    ax_global.set_title(
        f"TreeSHAP vs Permutation Dilution (r={perm['collinear_pearson_r']:.2f}, "
        f"Grouped={perm['grouped_collinear_importance_mean']:.3f} vs Sum={perm['single_collinear_sum']:.3f})"
    )
    ax_global.legend(loc="lower right", frameon=False, fontsize=8.3)

    # Panel 2: Local TreeSHAP Waterfall / Contribution Bar for Top-Risk Case
    lc = results["treeshap"]["local_case"]
    contrib_items = sorted(lc["contributions"].items(), key=lambda kv: abs(kv[1]), reverse=True)
    c_names = [k for k, _ in contrib_items]
    c_vals = [v for _, v in contrib_items]
    c_colors = ["#D55E00" if v >= 0 else "#009E73" for v in c_vals]
    ax_local.barh(np.arange(len(c_names)), c_vals, color=c_colors, alpha=0.88)
    ax_local.axvline(0.0, color="#333333", linewidth=1.0)
    ax_local.set_yticks(np.arange(len(c_names)))
    ax_local.set_yticklabels(c_names, fontsize=8.5)
    ax_local.invert_yaxis()
    ax_local.set_xlabel("SHAP Contribution (Log-Odds Margin)")
    ax_local.set_title(
        f"Local TreeSHAP (Row {lc['row_index']}): base={lc['base_value']:+.2f} -> f(x)={lc['raw_margin']:+.2f} "
        f"(p={lc['predicted_prob']:.2%})"
    )

    # Panel 3: PDP + Individual ICE Curves (Heterogeneous Effects)
    pi = results["pdp_ice"]
    grid = pi["grid"]
    ice = pi["ice_curves"]
    # Plot 35 deterministic ICE trajectories to show opposing slopes cleanly
    step = max(1, len(ice) // 35)
    for row_ice in ice[::step][:35]:
        ax_pdp.plot(grid, row_ice, color="#56B4E9", alpha=0.28, linewidth=1.0)
    ax_pdp.plot(grid, pi["pdp_average"], color="#D55E00", linewidth=2.8, label="Average PDP (Hides Split!)")
    ax_pdp.set_title(
        f"PDP vs ICE on {pi['feature_name']} (ICE +slope={pi['ice_positive_slope_frac']:.0%}, "
        f"-slope={pi['ice_negative_slope_frac']:.0%})"
    )
    ax_pdp.set_xlabel(pi["feature_name"])
    ax_pdp.set_ylabel("Predicted Default Probability")
    ax_pdp.legend(loc="upper right", frameon=False, fontsize=8.5)

    # Panel 4: Subgroup Error-Slice FNR & Brier Comparison
    cohort_slices = [s for s in results["error_slicing"]["slices"] if s["slice_group"] == "segment"]
    s_names = [s["slice_name"] for s in cohort_slices]
    fnrs = [s["fn_rate"] for s in cohort_slices]
    briers = [s["brier_score"] for s in cohort_slices]
    x_s = np.arange(len(s_names))
    worst_name = results["error_slicing"]["worst_cohort"]["slice_name"]
    fnr_colors = ["#D55E00" if name == worst_name else "#0072B2" for name in s_names]
    ax_slice.bar(x_s - 0.18, fnrs, width=0.35, color=fnr_colors, label="False Negative Rate (FNR)")
    ax_slice.bar(x_s + 0.18, briers, width=0.35, color="#CC79A7", label="Slice Brier Score")
    ax_slice.set_xticks(x_s)
    ax_slice.set_xticklabels(s_names, fontsize=9.0)
    ax_slice.set_ylabel("Error Metric (Lower = Better)")
    ax_slice.set_title(
        f"Subgroup Error Slicing (Worst Slice: {worst_name}, FNR={results['error_slicing']['worst_cohort']['fn_rate']:.2%})"
    )
    ax_slice.legend(loc="upper left", frameon=False, fontsize=8.5)

    for ax in (ax_global, ax_local, ax_pdp, ax_slice):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.22, linestyle="--")

    fig.tight_layout()
    return fig, axes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Station 10 Explainability & Subgroup Error Analysis")
    parser.add_argument("--out", type=Path, default=None, help="Optional PNG output path for diagnostic figure.")
    parser.add_argument("--dpi", type=int, default=120, help="PNG DPI when --out is specified.")
    args = parser.parse_args(argv)

    res = run_explainability_suite()
    ts = res["treeshap"]
    pa = res["permutation_audit"]
    pi = res["pdp_ice"]
    es = res["error_slicing"]

    print("=== Station 10: LightGBM + Exact TreeSHAP + Collinearity Audit + PDP/ICE + Error Slicing ===")
    print(f"Held-out Test ROC-AUC={res['test_roc_auc']:.4f} | Test Brier={res['test_brier']:.5f}")
    print(
        f"Exact TreeSHAP Additivity Max Error={ts['max_additivity_error']:.2e} | "
        f"vs LightGBM pred_contrib Max Diff={ts['max_pred_contrib_diff']:.2e}"
    )
    print(
        f"Collinearity Dilution Trap ({pa['collinear_pair'][0]} vs {pa['collinear_pair'][1]}, r={pa['collinear_pearson_r']:.3f}): "
        f"Single Sum={pa['single_collinear_sum']:.4f} vs Grouped Drop={pa['grouped_collinear_importance_mean']:.4f} "
        f"(Ratio={pa['dilution_ratio']:.2f}x)"
    )
    print(
        f"PDP/ICE Heterogeneity ({pi['feature_name']}): PDP Net Delta={pi['pdp_net_delta']:+.4f} | "
        f"ICE +Slope={pi['ice_positive_slope_frac']:.1%}, -Slope={pi['ice_negative_slope_frac']:.1%}, Std={pi['ice_delta_std']:.4f}"
    )
    print(
        f"Worst Cohort Slice: {es['worst_cohort']['slice_name']} "
        f"(FNR={es['worst_cohort']['fn_rate']:.2%}, Brier={es['worst_cohort']['brier_score']:.4f}) "
        f"vs Best: {es['best_cohort']['slice_name']} (FNR={es['best_cohort']['fn_rate']:.2%})"
    )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fig, _ = build_explainability_figure(res, dpi=args.dpi)
        try:
            fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
        finally:
            plt.close(fig)
        print(f"Saved diagnostic plot to {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
