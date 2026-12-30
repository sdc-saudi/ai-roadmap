#!/usr/bin/env python3
"""Track 02 / Station 10b: Uncertainty Quantification & Conformal Prediction.

Demonstrates finite-sample distribution-free uncertainty guarantees on CPU using:
1. Split Conformal Regression vs. Conformalized Quantile Regression (CQR) via MAPIE v1 + LightGBM
   with exact mathematical verification of the finite-sample conformal quantile order statistic.
2. Split Conformal Classification (LAC vs. APS) via MAPIE v1 on multiclass tabular data showing
   singleton sets on confident samples and multi-label abstention sets near ambiguous boundaries.
3. Group-Conditional (Mondrian) Conformal Diagnostics proving marginal coverage can under-cover a
   high-noise minority subgroup and showing Mondrian group-calibrated quantiles restore coverage.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from mapie.classification import SplitConformalClassifier
from mapie.regression import ConformalizedQuantileRegressor, SplitConformalRegressor
from pydantic import BaseModel, ConfigDict, Field
from sklearn.model_selection import train_test_split

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


class ConformalLabConfig(BaseModel):
    """Validated configuration contract for the Conformal Prediction lab."""

    model_config = ConfigDict(extra="forbid")

    n_reg: int = Field(default=3800, ge=800, le=20000)
    n_clf: int = Field(default=3600, ge=800, le=20000)
    alpha: float = Field(default=0.10, ge=0.02, le=0.35)
    n_classes: int = Field(default=4, ge=3, le=8)
    seed: int = Field(default=42, ge=0)


def exact_conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Compute exact finite-sample conformal quantile ceil((n + 1)(1 - alpha)) / n."""
    arr = np.asarray(scores, dtype=float)
    n = arr.shape[0]
    if n < 1:
        raise ValueError("Calibration score array must be non-empty.")
    q_level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
    return float(np.quantile(arr, q_level, method="inverted_cdf"))


def generate_heteroscedastic_regression_data(
    n_samples: int = 3000, seed: int = 42
) -> dict[str, Any]:
    """Generate heteroscedastic tabular regression data with a volatile minority subgroup."""
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(-2.5, 2.5, size=n_samples)
    x1 = rng.normal(0.0, 1.0, size=n_samples)
    x2 = rng.uniform(-2.0, 2.0, size=n_samples)
    x3 = rng.normal(0.0, 1.0, size=n_samples)
    x4 = rng.normal(0.0, 1.0, size=n_samples)
    x5 = rng.uniform(0.0, 1.0, size=n_samples)

    # Subgroup 0: core low-noise segment (75%); Subgroup 1: volatile minority segment (25%)
    group = (rng.random(n_samples) < 0.25).astype(int)
    signal = 12.0 + 3.5 * x0 - 1.8 * x1 + 2.2 * np.sin(1.4 * x2) + 0.9 * x3

    # Strong feature-driven + subgroup-driven heteroscedasticity
    base_sigma = 0.20 + 0.12 * np.exp(1.25 * np.abs(x0)) + 0.15 * x5
    true_sigma = np.where(group == 1, base_sigma * 2.6 + 1.8, base_sigma)
    y = signal + rng.normal(0.0, true_sigma)

    df = pd.DataFrame(
        {
            "x0": x0,
            "x1": x1,
            "x2": x2,
            "x3": x3,
            "x4": x4,
            "x5": x5,
            "group": group.astype(float),
        }
    )
    feature_cols = ["x0", "x1", "x2", "x3", "x4", "x5", "group"]

    indices = np.arange(n_samples)
    idx_train, idx_rem = train_test_split(
        indices, test_size=0.50, stratify=group, random_state=seed
    )
    idx_cal, idx_test = train_test_split(
        idx_rem, test_size=0.50, stratify=group[idx_rem], random_state=seed + 1
    )

    overlap_tc = len(set(idx_train).intersection(set(idx_cal)))
    overlap_tt = len(set(idx_train).intersection(set(idx_test)))
    overlap_ct = len(set(idx_cal).intersection(set(idx_test)))

    return {
        "df": df,
        "feature_cols": feature_cols,
        "y": y,
        "group": group,
        "true_sigma": true_sigma,
        "idx_train": idx_train,
        "idx_cal": idx_cal,
        "idx_test": idx_test,
        "zero_leakage_verified": (overlap_tc == 0 and overlap_tt == 0 and overlap_ct == 0),
    }


def generate_multiclass_conformal_data(
    n_samples: int = 3000, n_classes: int = 4, seed: int = 42
) -> dict[str, Any]:
    """Generate multiclass tabular data with both confident core clusters and ambiguous boundaries."""
    rng = np.random.default_rng(seed + 100)
    angles = np.linspace(0.0, 2.0 * np.pi, n_classes, endpoint=False)
    centers = np.column_stack([2.6 * np.cos(angles), 2.6 * np.sin(angles)])

    y = rng.integers(0, n_classes, size=n_samples)
    # 62% confident core samples near class centers; 38% ambiguous boundary samples near the origin
    is_ambiguous = (rng.random(n_samples) < 0.38).astype(int)

    x_core = centers[y] + rng.normal(0.0, 0.55, size=(n_samples, 2))
    x_ambig = 0.42 * centers[y] + rng.normal(0.0, 1.05, size=(n_samples, 2))
    xy = np.where(is_ambiguous[:, None] == 1, x_ambig, x_core)

    x2 = 0.7 * xy[:, 0] - 0.5 * xy[:, 1] + rng.normal(0.0, 0.6, size=n_samples)
    x3 = np.hypot(xy[:, 0], xy[:, 1]) + rng.normal(0.0, 0.25, size=n_samples)
    x4 = rng.normal(0.0, 1.0, size=n_samples)

    X = pd.DataFrame(
        {
            "f0": xy[:, 0],
            "f1": xy[:, 1],
            "f2": x2,
            "f3": x3,
            "f4": x4,
        }
    )

    indices = np.arange(n_samples)
    strat_key = y * 2 + is_ambiguous
    idx_train, idx_rem = train_test_split(
        indices, test_size=0.50, stratify=strat_key, random_state=seed + 2
    )
    idx_cal, idx_test = train_test_split(
        idx_rem, test_size=0.50, stratify=strat_key[idx_rem], random_state=seed + 3
    )

    return {
        "X": X,
        "y": y,
        "is_ambiguous": is_ambiguous,
        "idx_train": idx_train,
        "idx_cal": idx_cal,
        "idx_test": idx_test,
        "zero_leakage_verified": (
            len(set(idx_train) & set(idx_cal)) == 0
            and len(set(idx_train) & set(idx_test)) == 0
            and len(set(idx_cal) & set(idx_test)) == 0
        ),
    }


def run_conformal_prediction_benchmark(
    config: ConformalLabConfig | None = None,
) -> dict[str, Any]:
    """Run Split Conformal vs CQR regression, LAC/APS classification, and Mondrian diagnostics."""
    cfg = config or ConformalLabConfig()
    confidence = 1.0 - cfg.alpha

    # ------------------------------------------------------------------
    # Part 1: Heteroscedastic Regression — Split Conformal vs. CQR
    # ------------------------------------------------------------------
    reg_data = generate_heteroscedastic_regression_data(n_samples=cfg.n_reg, seed=cfg.seed)
    X_reg = reg_data["df"].to_numpy(dtype=float)
    y_reg = reg_data["y"]
    group_reg = reg_data["group"]
    sigma_reg = reg_data["true_sigma"]
    tr_r, cal_r, te_r = reg_data["idx_train"], reg_data["idx_cal"], reg_data["idx_test"]

    X_tr_r, y_tr_r = X_reg[tr_r], y_reg[tr_r]
    X_cal_r, y_cal_r = X_reg[cal_r], y_reg[cal_r]
    X_te_r, y_te_r = X_reg[te_r], y_reg[te_r]
    g_cal, g_te = group_reg[cal_r], group_reg[te_r]
    sigma_te = sigma_reg[te_r]

    base_reg = lgb.LGBMRegressor(
        n_estimators=110,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=25,
        random_state=cfg.seed,
        n_jobs=1,
        verbose=-1,
    )
    base_reg.fit(X_tr_r, y_tr_r)

    # MAPIE v1 SplitConformalRegressor
    scr = SplitConformalRegressor(estimator=base_reg, confidence_level=confidence, prefit=True)
    scr.conformalize(X_cal_r, y_cal_r)
    y_pred_scr, y_pis_scr = scr.predict_interval(X_te_r)
    scr_lo, scr_hi = y_pis_scr[:, 0, 0], y_pis_scr[:, 1, 0]

    # Exact mathematical verification of finite-sample conformal quantile
    cal_residuals = np.abs(y_cal_r - base_reg.predict(X_cal_r))
    q_exact = exact_conformal_quantile(cal_residuals, cfg.alpha)
    exact_lo = y_pred_scr - q_exact
    exact_hi = y_pred_scr + q_exact
    exact_vs_mapie_max_diff = float(
        max(np.max(np.abs(scr_lo - exact_lo)), np.max(np.abs(scr_hi - exact_hi)))
    )

    # MAPIE v1 ConformalizedQuantileRegressor with LightGBM quantile models
    cqr = ConformalizedQuantileRegressor(
        estimator=lgb.LGBMRegressor(
            objective="quantile",
            alpha=0.5,
            n_estimators=120,
            learning_rate=0.05,
            num_leaves=23,
            max_depth=6,
            min_child_samples=25,
            random_state=cfg.seed,
            n_jobs=1,
            verbose=-1,
        ),
        confidence_level=confidence,
        prefit=False,
    )
    cqr.fit(X_tr_r, y_tr_r)
    cqr.conformalize(X_cal_r, y_cal_r)
    y_pred_cqr, y_pis_cqr = cqr.predict_interval(X_te_r)
    cqr_lo, cqr_hi = y_pis_cqr[:, 0, 0], y_pis_cqr[:, 1, 0]

    scr_widths = scr_hi - scr_lo
    cqr_widths = cqr_hi - cqr_lo
    low_noise_mask = sigma_te <= np.median(sigma_te)
    high_noise_mask = ~low_noise_mask

    scr_covered = (y_te_r >= scr_lo) & (y_te_r <= scr_hi)
    cqr_covered = (y_te_r >= cqr_lo) & (y_te_r <= cqr_hi)

    # ------------------------------------------------------------------
    # Part 2: Group-Conditional (Mondrian) Conformal Diagnostics
    # ------------------------------------------------------------------
    mondrian_quantiles: dict[int, float] = {}
    mondrian_lo = np.empty_like(y_pred_scr)
    mondrian_hi = np.empty_like(y_pred_scr)
    for g_val in (0, 1):
        q_g = exact_conformal_quantile(cal_residuals[g_cal == g_val], cfg.alpha)
        mondrian_quantiles[g_val] = q_g
        mask_g = g_te == g_val
        mondrian_lo[mask_g] = y_pred_scr[mask_g] - q_g
        mondrian_hi[mask_g] = y_pred_scr[mask_g] + q_g
    mondrian_covered = (y_te_r >= mondrian_lo) & (y_te_r <= mondrian_hi)
    mondrian_widths = mondrian_hi - mondrian_lo

    # ------------------------------------------------------------------
    # Part 3: Multiclass Conformal Classification — LAC vs. APS
    # ------------------------------------------------------------------
    clf_data = generate_multiclass_conformal_data(
        n_samples=cfg.n_clf, n_classes=cfg.n_classes, seed=cfg.seed
    )
    X_clf = clf_data["X"].to_numpy(dtype=float)
    y_clf = clf_data["y"]
    ambig_clf = clf_data["is_ambiguous"]
    tr_c, cal_c, te_c = clf_data["idx_train"], clf_data["idx_cal"], clf_data["idx_test"]

    X_tr_c, y_tr_c = X_clf[tr_c], y_clf[tr_c]
    X_cal_c, y_cal_c = X_clf[cal_c], y_clf[cal_c]
    X_te_c, y_te_c = X_clf[te_c], y_clf[te_c]
    ambig_te = ambig_clf[te_c]

    base_clf = lgb.LGBMClassifier(
        n_estimators=90,
        learning_rate=0.05,
        num_leaves=23,
        min_child_samples=20,
        random_state=cfg.seed,
        n_jobs=1,
        verbose=-1,
    )
    base_clf.fit(X_tr_c, y_tr_c)

    clf_metrics: dict[str, dict[str, Any]] = {}
    clf_set_sizes: dict[str, np.ndarray] = {}
    for score_name in ("lac", "aps"):
        scc = SplitConformalClassifier(
            estimator=base_clf,
            confidence_level=confidence,
            conformity_score=score_name,
            prefit=True,
            random_state=cfg.seed,
        )
        scc.conformalize(X_cal_c, y_cal_c)
        _, y_ps = scc.predict_set(X_te_c)
        ps_bool = y_ps[:, :, 0].astype(bool)
        cov = float(np.mean(ps_bool[np.arange(len(y_te_c)), y_te_c]))
        sizes = ps_bool.sum(axis=1)
        clf_set_sizes[score_name] = sizes

        conf_mask = ambig_te == 0
        amb_mask = ambig_te == 1
        clf_metrics[score_name] = {
            "coverage": round(cov, 4),
            "avg_set_size": round(float(np.mean(sizes)), 4),
            "singleton_rate": round(float(np.mean(sizes == 1)), 4),
            "multi_label_rate": round(float(np.mean(sizes >= 2)), 4),
            "empty_set_rate": round(float(np.mean(sizes == 0)), 4),
            "confident_singleton_rate": round(float(np.mean(sizes[conf_mask] == 1)), 4),
            "confident_avg_size": round(float(np.mean(sizes[conf_mask])), 4),
            "ambiguous_avg_size": round(float(np.mean(sizes[amb_mask])), 4),
            "ambiguous_multi_rate": round(float(np.mean(sizes[amb_mask] >= 2)), 4),
        }

    return {
        "config": cfg.model_dump(),
        "target_coverage": round(confidence, 4),
        "theoretical_upper_bound": round(confidence + 1.0 / (len(cal_r) + 1), 5),
        "split_audit": {
            "reg_n_train": int(len(tr_r)),
            "reg_n_cal": int(len(cal_r)),
            "reg_n_test": int(len(te_r)),
            "reg_zero_leakage": bool(reg_data["zero_leakage_verified"]),
            "clf_n_train": int(len(tr_c)),
            "clf_n_cal": int(len(cal_c)),
            "clf_n_test": int(len(te_c)),
            "clf_zero_leakage": bool(clf_data["zero_leakage_verified"]),
        },
        "regression": {
            "exact_quantile_q": round(q_exact, 4),
            "exact_vs_mapie_max_diff": exact_vs_mapie_max_diff,
            "split_conformal": {
                "coverage": round(float(np.mean(scr_covered)), 4),
                "mean_width": round(float(np.mean(scr_widths)), 4),
                "low_noise_width": round(float(np.mean(scr_widths[low_noise_mask])), 4),
                "high_noise_width": round(float(np.mean(scr_widths[high_noise_mask])), 4),
                "low_noise_coverage": round(float(np.mean(scr_covered[low_noise_mask])), 4),
                "high_noise_coverage": round(float(np.mean(scr_covered[high_noise_mask])), 4),
            },
            "cqr": {
                "coverage": round(float(np.mean(cqr_covered)), 4),
                "mean_width": round(float(np.mean(cqr_widths)), 4),
                "low_noise_width": round(float(np.mean(cqr_widths[low_noise_mask])), 4),
                "high_noise_width": round(float(np.mean(cqr_widths[high_noise_mask])), 4),
                "low_noise_coverage": round(float(np.mean(cqr_covered[low_noise_mask])), 4),
                "high_noise_coverage": round(float(np.mean(cqr_covered[high_noise_mask])), 4),
            },
        },
        "mondrian": {
            "group_quantiles": {str(k): round(v, 4) for k, v in mondrian_quantiles.items()},
            "marginal_group_0_cov": round(float(np.mean(scr_covered[g_te == 0])), 4),
            "marginal_group_1_cov": round(float(np.mean(scr_covered[g_te == 1])), 4),
            "mondrian_group_0_cov": round(float(np.mean(mondrian_covered[g_te == 0])), 4),
            "mondrian_group_1_cov": round(float(np.mean(mondrian_covered[g_te == 1])), 4),
            "mondrian_overall_cov": round(float(np.mean(mondrian_covered)), 4),
            "mondrian_group_0_width": round(float(np.mean(mondrian_widths[g_te == 0])), 4),
            "mondrian_group_1_width": round(float(np.mean(mondrian_widths[g_te == 1])), 4),
        },
        "classification": clf_metrics,
        "plot_arrays": {
            "sigma_te": sigma_te,
            "y_te_r": y_te_r,
            "y_pred_scr": y_pred_scr,
            "scr_lo": scr_lo,
            "scr_hi": scr_hi,
            "cqr_lo": cqr_lo,
            "cqr_hi": cqr_hi,
            "scr_widths": scr_widths,
            "cqr_widths": cqr_widths,
            "aps_sizes": clf_set_sizes["aps"],
            "lac_sizes": clf_set_sizes["lac"],
            "n_classes": cfg.n_classes,
        },
    }


def build_conformal_figure(results: dict[str, Any], dpi: int = 110) -> tuple[Any, Any]:
    """Build 3-panel Conformal Prediction diagnostic figure (Split vs CQR, APS/LAC sets, Mondrian)."""
    pa = results["plot_arrays"]
    reg = results["regression"]
    mon = results["mondrian"]
    target_cov = results["target_coverage"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=dpi)
    ax_band, ax_sets, ax_mon = axes

    # Panel 1: Adaptive Interval Width vs True Local Noise (Split vs CQR)
    order = np.argsort(pa["sigma_te"])
    sig_sorted = pa["sigma_te"][order]
    scr_w_sorted = pa["scr_widths"][order]
    cqr_w_sorted = pa["cqr_widths"][order]
    cqr_smooth = pd.Series(cqr_w_sorted).rolling(35, min_periods=5, center=True).mean().to_numpy()

    ax_band.scatter(
        sig_sorted, cqr_w_sorted, s=10, alpha=0.28, color="#145A46", label="CQR point width"
    )
    ax_band.plot(
        sig_sorted, cqr_smooth, color="#0B2E26", linewidth=2.3, label=f"CQR trend (mean={reg['cqr']['mean_width']:.2f})"
    )
    ax_band.plot(
        sig_sorted,
        scr_w_sorted,
        color="#D97706",
        linestyle="--",
        linewidth=2.2,
        label=f"Split Conformal (const={reg['split_conformal']['mean_width']:.2f})",
    )
    ax_band.set_title("1. Heteroscedastic Band Width: Split vs CQR", fontsize=10.5, fontweight="bold")
    ax_band.set_xlabel("True Local Noise Scale sigma(x, g)")
    ax_band.set_ylabel("90% Prediction Interval Width")
    ax_band.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax_band.grid(alpha=0.25, linestyle=":")

    # Panel 2: Classification Prediction Set-Size Histogram (LAC vs APS)
    max_k = int(pa["n_classes"])
    bins = np.arange(0, max_k + 1)
    x_pos = np.arange(len(bins))
    lac_freq = [float(np.mean(pa["lac_sizes"] == k)) for k in bins]
    aps_freq = [float(np.mean(pa["aps_sizes"] == k)) for k in bins]
    w_bar = 0.36

    ax_sets.bar(x_pos - w_bar / 2, lac_freq, width=w_bar, color="#2563EB", label="LAC (Tighter Sets)")
    ax_sets.bar(x_pos + w_bar / 2, aps_freq, width=w_bar, color="#145A46", label="APS (Adaptive Sets)")
    ax_sets.set_xticks(x_pos)
    ax_sets.set_xticklabels([f"|C|={k}" for k in bins])
    ax_sets.set_ylim(0.0, 1.0)
    ax_sets.set_title("2. Multiclass Conformal Set-Size Distribution", fontsize=10.5, fontweight="bold")
    ax_sets.set_xlabel("Prediction Set Cardinality |C(x)|")
    ax_sets.set_ylabel("Fraction of Test Samples")
    ax_sets.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax_sets.grid(axis="y", alpha=0.25, linestyle=":")

    # Panel 3: Mondrian Subgroup Coverage Restoration
    groups = ["Core Low-Noise\n(Group 0, 75%)", "Volatile Minority\n(Group 1, 25%)"]
    x_g = np.arange(len(groups))
    marg_vals = [mon["marginal_group_0_cov"], mon["marginal_group_1_cov"]]
    mond_vals = [mon["mondrian_group_0_cov"], mon["mondrian_group_1_cov"]]

    b1 = ax_mon.bar(x_g - w_bar / 2, marg_vals, width=w_bar, color="#DC2626", alpha=0.85, label="Marginal Split CP")
    b2 = ax_mon.bar(x_g + w_bar / 2, mond_vals, width=w_bar, color="#145A46", alpha=0.92, label="Mondrian Group CP")
    ax_mon.axhline(target_cov, color="#111827", linestyle="--", linewidth=1.6, label=f"Target 1-alpha={target_cov:.2f}")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_mon.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2%}", ha="center", va="bottom", fontsize=8.5)
    ax_mon.set_xticks(x_g)
    ax_mon.set_xticklabels(groups)
    ax_mon.set_ylim(0.50, 1.06)
    ax_mon.set_title("3. Subgroup Coverage: Marginal vs Mondrian", fontsize=10.5, fontweight="bold")
    ax_mon.set_ylabel("Empirical Test Coverage")
    ax_mon.legend(frameon=False, fontsize=8.5, loc="lower left")
    ax_mon.grid(axis="y", alpha=0.25, linestyle=":")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig, axes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Conformal Prediction (Split, CQR, LAC/APS, Mondrian) Lab")
    parser.add_argument("--out", type=Path, default=None, help="Optional PNG output path for diagnostic figure")
    parser.add_argument("--dpi", type=int, default=110, help="Output PNG DPI (default: 110)")
    args = parser.parse_args(argv)

    results = run_conformal_prediction_benchmark()
    reg = results["regression"]
    mon = results["mondrian"]
    clf = results["classification"]

    print(
        f"Target coverage 1-alpha={results['target_coverage']:.2f} "
        f"(upper bound={results['theoretical_upper_bound']:.4f}, "
        f"exact vs MAPIE diff={reg['exact_vs_mapie_max_diff']:.2e})"
    )
    print(
        f"Split Conformal Reg -> cov={reg['split_conformal']['coverage']:.3f} | "
        f"mean_w={reg['split_conformal']['mean_width']:.2f} "
        f"(low={reg['split_conformal']['low_noise_width']:.2f}, high={reg['split_conformal']['high_noise_width']:.2f})"
    )
    print(
        f"CQR (LightGBM)      -> cov={reg['cqr']['coverage']:.3f} | "
        f"mean_w={reg['cqr']['mean_width']:.2f} "
        f"(low={reg['cqr']['low_noise_width']:.2f}, high={reg['cqr']['high_noise_width']:.2f})"
    )
    print(
        f"Mondrian Subgroup   -> Marginal G0={mon['marginal_group_0_cov']:.3f}, G1={mon['marginal_group_1_cov']:.3f} | "
        f"Mondrian G0={mon['mondrian_group_0_cov']:.3f}, G1={mon['mondrian_group_1_cov']:.3f}"
    )
    for name in ("lac", "aps"):
        cm = clf[name]
        print(
            f"Classification {name.upper():<3} -> cov={cm['coverage']:.3f} | avg_size={cm['avg_set_size']:.2f} | "
            f"conf_singleton={cm['confident_singleton_rate']:.2%} | ambig_size={cm['ambiguous_avg_size']:.2f}"
        )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fig, _ = build_conformal_figure(results, dpi=args.dpi)
        try:
            fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
        finally:
            plt.close(fig)
        print(f"Saved conformal diagnostics figure to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
