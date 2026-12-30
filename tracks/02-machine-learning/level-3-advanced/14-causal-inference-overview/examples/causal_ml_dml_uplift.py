#!/usr/bin/env python3
"""Station 14 Example: Causal Machine Learning — AIPW, Cross-Fitted DML, CATE/Uplift & Refutation Checks.

Demonstrates production Causal ML on a multi-dimensional confounded observational dataset (~2,400 rows,
6 covariates, nonlinear confounding, known heterogeneous treatment effect tau(X)):
1. Propensity-score positivity & overlap diagnostics (clipping, Kish ESS, IPW balance) + Doubly Robust (AIPW) ATE with bootstrap 95% CI.
2. Double / Debiased Machine Learning (DML) via out-of-fold cross-fitted LightGBM nuisance models vs biased naive & in-sample residualization.
3. Heterogeneous CATE / Uplift modeling (T-Learner, X-Learner, R-Learner / DML-CATE) evaluated out-of-sample by PEHE and Qini AUUC.
4. DoWhy/EconML-style refutation checks: Placebo-Treatment permutation + Random-Common-Cause confounder stability.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.model_selection import StratifiedKFold, train_test_split

COVARIATE_COLS = [
    "engagement_z",
    "tenure_z",
    "prior_spend_z",
    "support_tickets_z",
    "mobile_ratio",
    "price_sensitivity_z",
]


class CausalMLLabConfig(BaseModel):
    """Validated configuration for Station 14 Causal ML & Uplift benchmark."""

    n_samples: int = Field(default=2400, ge=800, le=10000)
    n_folds: int = Field(default=5, ge=3, le=10)
    n_bootstrap: int = Field(default=250, ge=50, le=2000)
    propensity_clip: float = Field(default=0.05, gt=0.005, lt=0.25)
    test_size: float = Field(default=0.30, gt=0.15, lt=0.50)
    seed: int = Field(default=42, ge=0)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -25.0, 25.0)))


def generate_causal_ml_dataset(config: CausalMLLabConfig) -> pd.DataFrame:
    """Generate 2,400-row observational dataset with 6 covariates, nonlinear confounding & heterogeneous CATE."""
    rng = np.random.default_rng(config.seed)
    n = config.n_samples

    engagement = rng.normal(0.0, 1.0, size=n)
    tenure = rng.normal(0.0, 1.0, size=n)
    prior_spend = 0.45 * engagement + rng.normal(0.0, 0.9, size=n)
    support_tickets = -0.30 * engagement + rng.normal(0.0, 1.0, size=n)
    mobile_ratio = np.clip(0.55 + 0.18 * rng.normal(0.0, 1.0, size=n), 0.05, 0.95)
    price_sens = rng.normal(0.0, 1.0, size=n)

    # Nonlinear selection mechanism -> strong confounding while maintaining positivity overlap
    logit_t = (
        0.90 * engagement
        + 0.55 * prior_spend
        - 0.40 * support_tickets
        + 0.30 * engagement * prior_spend
        - 0.25
    )
    true_propensity = np.clip(_sigmoid(logit_t), 0.08, 0.92)
    treatment = (rng.random(n) < true_propensity).astype(int)

    # Nonlinear baseline outcome mu_0(X) driven heavily by the same confounders
    mu0 = (
        32.0
        + 9.5 * engagement
        + 4.8 * prior_spend
        + 2.2 * np.square(engagement)
        - 2.8 * support_tickets
        + 2.4 * np.sin(tenure)
        + 3.0 * mobile_ratio
    )

    # Ground-truth heterogeneous treatment effect tau(X) (persuadables vs low/negative-lift segments)
    true_cate = 3.2 + 3.6 * price_sens + 2.4 * np.maximum(engagement, 0.0) - 2.1 * tenure
    outcome = mu0 + treatment * true_cate + rng.normal(0.0, 2.4, size=n)

    return pd.DataFrame(
        {
            "engagement_z": engagement,
            "tenure_z": tenure,
            "prior_spend_z": prior_spend,
            "support_tickets_z": support_tickets,
            "mobile_ratio": mobile_ratio,
            "price_sensitivity_z": price_sens,
            "treatment": treatment,
            "outcome": outcome,
            "true_propensity": true_propensity,
            "true_cate": true_cate,
        }
    )


def _make_lgb_reg(seed: int) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        n_estimators=120,
        learning_rate=0.05,
        num_leaves=23,
        min_child_samples=25,
        subsample=0.85,
        colsample_bytree=0.90,
        random_state=seed,
        n_jobs=1,
        verbose=-1,
    )


def _make_lgb_clf(seed: int) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        n_estimators=120,
        learning_rate=0.05,
        num_leaves=23,
        min_child_samples=25,
        subsample=0.85,
        colsample_bytree=0.90,
        random_state=seed,
        n_jobs=1,
        verbose=-1,
    )


def compute_positivity_and_balance(
    X: np.ndarray, t: np.ndarray, e_hat: np.ndarray, clip: float
) -> dict[str, float]:
    """Audit propensity overlap, clipping share, Kish ESS, and standardized mean difference balance."""
    clipped_frac = float(np.mean((e_hat < clip) | (e_hat > 1.0 - clip)))
    e_c = np.clip(e_hat, clip, 1.0 - clip)

    t_mask = t == 1
    c_mask = t == 0
    w_t = 1.0 / e_c[t_mask]
    w_c = 1.0 / (1.0 - e_c[c_mask])

    ess_t = float((np.sum(w_t) ** 2) / np.sum(w_t**2))
    ess_c = float((np.sum(w_c) ** 2) / np.sum(w_c**2))

    # Max absolute Standardized Mean Difference (SMD) across covariates before vs after IPW
    raw_smds: list[float] = []
    ipw_smds: list[float] = []
    for j in range(X.shape[1]):
        xj = X[:, j]
        pooled_sd = max(float(np.sqrt(0.5 * (np.var(xj[t_mask]) + np.var(xj[c_mask])))), 1e-6)
        raw_smds.append(abs(float(np.mean(xj[t_mask]) - np.mean(xj[c_mask]))) / pooled_sd)
        mean_t_w = float(np.average(xj[t_mask], weights=w_t))
        mean_c_w = float(np.average(xj[c_mask], weights=w_c))
        ipw_smds.append(abs(mean_t_w - mean_c_w) / pooled_sd)

    return {
        "min_propensity": round(float(np.min(e_hat)), 4),
        "max_propensity": round(float(np.max(e_hat)), 4),
        "clipped_fraction": round(clipped_frac, 4),
        "treated_ess": round(ess_t, 1),
        "control_ess": round(ess_c, 1),
        "treated_ess_ratio": round(ess_t / max(1, int(np.sum(t_mask))), 4),
        "control_ess_ratio": round(ess_c / max(1, int(np.sum(c_mask))), 4),
        "max_raw_smd": round(max(raw_smds), 4),
        "max_ipw_smd": round(max(ipw_smds), 4),
    }


def estimate_crossfitted_aipw_and_dml(
    X: np.ndarray,
    t: np.ndarray,
    y: np.ndarray,
    n_folds: int,
    propensity_clip: float,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    """Run K-fold cross-fitted Doubly Robust (AIPW) and Robinson Partialling-Out DML."""
    n = len(y)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    e_oof = np.zeros(n, dtype=float)
    g_oof = np.zeros(n, dtype=float)
    mu0_oof = np.zeros(n, dtype=float)
    mu1_oof = np.zeros(n, dtype=float)

    for k, (tr_idx, va_idx) in enumerate(skf.split(X, t)):
        X_tr, t_tr, y_tr = X[tr_idx], t[tr_idx], y[tr_idx]
        X_va = X[va_idx]

        # Nuisance m(X) = P(T=1|X)
        m_clf = _make_lgb_clf(seed + 10 + k).fit(X_tr, t_tr)
        e_oof[va_idx] = m_clf.predict_proba(X_va)[:, 1]

        # Nuisance g(X) = E[Y|X] for Robinson DML
        g_reg = _make_lgb_reg(seed + 30 + k).fit(X_tr, y_tr)
        g_oof[va_idx] = g_reg.predict(X_va)

        # Nuisances mu0(X), mu1(X) for AIPW
        mu0_reg = _make_lgb_reg(seed + 50 + k).fit(X_tr[t_tr == 0], y_tr[t_tr == 0])
        mu1_reg = _make_lgb_reg(seed + 70 + k).fit(X_tr[t_tr == 1], y_tr[t_tr == 1])
        mu0_oof[va_idx] = mu0_reg.predict(X_va)
        mu1_oof[va_idx] = mu1_reg.predict(X_va)

    e_clipped = np.clip(e_oof, propensity_clip, 1.0 - propensity_clip)

    # 1. Doubly Robust (AIPW) influence scores + bootstrap 95% CI
    psi_aipw = (
        (mu1_oof - mu0_oof)
        + (t * (y - mu1_oof)) / e_clipped
        - ((1.0 - t) * (y - mu0_oof)) / (1.0 - e_clipped)
    )
    aipw_ate = float(np.mean(psi_aipw))
    rng = np.random.default_rng(seed + 999)
    boot_means = np.array(
        [float(np.mean(psi_aipw[rng.integers(0, n, size=n)])) for _ in range(n_bootstrap)],
        dtype=float,
    )
    aipw_ci = (float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5)))

    # 2. Cross-Fitted Double / Debiased Machine Learning (Robinson partialling-out)
    y_res = y - g_oof
    t_res = t - e_clipped
    denom = float(np.sum(t_res**2))
    dml_ate = float(np.sum(t_res * y_res) / denom)
    # Neyman-orthogonal heteroscedasticity-robust variance
    psi_dml = t_res * (y_res - dml_ate * t_res)
    dml_se = float(np.sqrt(np.sum(psi_dml**2)) / denom)
    dml_ci = (dml_ate - 1.96 * dml_se, dml_ate + 1.96 * dml_se)

    # 3. In-sample (non-cross-fitted) DML contrast to demonstrate overfitting bias without cross-fitting
    g_in = _make_lgb_reg(seed + 101).fit(X, y).predict(X)
    e_in = np.clip(_make_lgb_clf(seed + 102).fit(X, t).predict_proba(X)[:, 1], propensity_clip, 1.0 - propensity_clip)
    t_res_in = t - e_in
    y_res_in = y - g_in
    dml_insample_ate = float(np.sum(t_res_in * y_res_in) / float(np.sum(t_res_in**2)))

    return {
        "e_oof": e_oof,
        "e_clipped": e_clipped,
        "y_res": y_res,
        "t_res": t_res,
        "aipw_ate": round(aipw_ate, 4),
        "aipw_ci_low": round(aipw_ci[0], 4),
        "aipw_ci_high": round(aipw_ci[1], 4),
        "dml_ate": round(dml_ate, 4),
        "dml_se": round(dml_se, 4),
        "dml_ci_low": round(dml_ci[0], 4),
        "dml_ci_high": round(dml_ci[1], 4),
        "dml_insample_ate": round(dml_insample_ate, 4),
    }


def compute_qini_curve(
    y: np.ndarray, t: np.ndarray, uplift_scores: np.ndarray, n_bins: int = 20
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute cumulative Qini uplift gain curve and Qini coefficient (AUUC over random targeting)."""
    order = np.argsort(uplift_scores)[::-1]
    y_ord = np.asarray(y, dtype=float)[order]
    t_ord = np.asarray(t, dtype=int)[order]
    n = len(y_ord)

    fractions = np.linspace(0.0, 1.0, n_bins + 1)
    gains = np.zeros(n_bins + 1, dtype=float)
    for idx, frac in enumerate(fractions):
        if frac == 0.0:
            gains[idx] = 0.0
            continue
        k = max(1, int(round(frac * n)))
        yt = y_ord[:k]
        tt = t_ord[:k]
        n_t = int(np.sum(tt == 1))
        n_c = int(np.sum(tt == 0))
        if n_t == 0 or n_c == 0:
            gains[idx] = 0.0
        else:
            # Incremental gain scaled to population of treated units reached
            gains[idx] = float(np.sum(yt[tt == 1]) - np.sum(yt[tt == 0]) * (n_t / n_c))

    # Random baseline is straight line from (0, 0) to (1, gains[-1])
    random_line = fractions * gains[-1]
    area_model = float(np.trapezoid(gains, fractions))
    area_random = float(np.trapezoid(random_line, fractions))
    qini_auuc = area_model - area_random
    return fractions, gains, round(qini_auuc, 2)


def run_cate_uplift_benchmark(df: pd.DataFrame, config: CausalMLLabConfig) -> dict[str, Any]:
    """Train and evaluate T-Learner, X-Learner, and R-Learner (DML-CATE) on a strict held-out test split."""
    X = df[COVARIATE_COLS].to_numpy(dtype=float)
    t = df["treatment"].to_numpy(dtype=int)
    y = df["outcome"].to_numpy(dtype=float)
    tau_true = df["true_cate"].to_numpy(dtype=float)

    idx = np.arange(len(df))
    tr_idx, te_idx = train_test_split(idx, test_size=config.test_size, stratify=t, random_state=config.seed)
    X_tr, t_tr, y_tr = X[tr_idx], t[tr_idx], y[tr_idx]
    X_te, t_te, y_te, tau_te = X[te_idx], t[te_idx], y[te_idx], tau_true[te_idx]

    # T-Learner
    mu0_t = _make_lgb_reg(config.seed + 201).fit(X_tr[t_tr == 0], y_tr[t_tr == 0])
    mu1_t = _make_lgb_reg(config.seed + 202).fit(X_tr[t_tr == 1], y_tr[t_tr == 1])
    pred_t = mu1_t.predict(X_te) - mu0_t.predict(X_te)

    # X-Learner (Künzel et al. 2019)
    d1 = y_tr[t_tr == 1] - mu0_t.predict(X_tr[t_tr == 1])
    d0 = mu1_t.predict(X_tr[t_tr == 0]) - y_tr[t_tr == 0]
    tau1_x = _make_lgb_reg(config.seed + 203).fit(X_tr[t_tr == 1], d1)
    tau0_x = _make_lgb_reg(config.seed + 204).fit(X_tr[t_tr == 0], d0)
    prop_x = _make_lgb_clf(config.seed + 205).fit(X_tr, t_tr)
    e_te = np.clip(prop_x.predict_proba(X_te)[:, 1], config.propensity_clip, 1.0 - config.propensity_clip)
    pred_x = e_te * tau0_x.predict(X_te) + (1.0 - e_te) * tau1_x.predict(X_te)

    # R-Learner / DML-CATE (Nie & Wager 2021) using out-of-fold nuisances on train fold ONLY
    nuis_tr = estimate_crossfitted_aipw_and_dml(
        X_tr, t_tr, y_tr, n_folds=config.n_folds, propensity_clip=config.propensity_clip, n_bootstrap=50, seed=config.seed + 300
    )
    t_res_tr = nuis_tr["t_res"]
    y_res_tr = nuis_tr["y_res"]
    valid = np.abs(t_res_tr) >= 0.08
    pseudo_y = y_res_tr[valid] / t_res_tr[valid]
    weights = np.square(t_res_tr[valid])
    r_model = _make_lgb_reg(config.seed + 206).fit(X_tr[valid], pseudo_y, sample_weight=weights)
    pred_r = r_model.predict(X_te)

    learners: dict[str, dict[str, Any]] = {}
    for name, preds in [("T-Learner", pred_t), ("X-Learner", pred_x), ("R-Learner (DML-CATE)", pred_r)]:
        pehe = float(np.sqrt(np.mean(np.square(preds - tau_te))))
        corr = float(np.corrcoef(preds, tau_te)[0, 1])
        fracs, gains, qini_auuc = compute_qini_curve(y_te, t_te, preds, n_bins=20)
        learners[name] = {
            "pehe": round(pehe, 4),
            "corr_with_true_cate": round(corr, 4),
            "qini_auuc": qini_auuc,
            "qini_fractions": fracs,
            "qini_gains": gains,
        }

    return {
        "n_train": len(tr_idx),
        "n_test": len(te_idx),
        "zero_leakage": len(set(tr_idx.tolist()) & set(te_idx.tolist())) == 0,
        "learners": learners,
    }


def run_refutation_checks(
    X: np.ndarray, t: np.ndarray, y: np.ndarray, baseline_dml_ate: float, config: CausalMLLabConfig
) -> dict[str, Any]:
    """Run DoWhy/EconML-style Placebo-Treatment and Random-Common-Cause refutations."""
    rng = np.random.default_rng(config.seed + 777)

    # 1. Placebo-treatment refutation: permute treatment randomly -> effect should collapse near 0
    t_placebo = rng.permutation(t)
    placebo_res = estimate_crossfitted_aipw_and_dml(
        X,
        t_placebo,
        y,
        n_folds=config.n_folds,
        propensity_clip=config.propensity_clip,
        n_bootstrap=100,
        seed=config.seed + 801,
    )
    placebo_covers_zero = placebo_res["dml_ci_low"] <= 0.0 <= placebo_res["dml_ci_high"]

    # 2. Random-common-cause refutation: append independent random covariate -> ATE must remain stable
    z_rand = rng.normal(0.0, 1.0, size=(len(y), 1))
    X_rcc = np.hstack([X, z_rand])
    rcc_res = estimate_crossfitted_aipw_and_dml(
        X_rcc,
        t,
        y,
        n_folds=config.n_folds,
        propensity_clip=config.propensity_clip,
        n_bootstrap=100,
        seed=config.seed + 802,
    )
    rcc_abs_shift = abs(rcc_res["dml_ate"] - baseline_dml_ate)

    return {
        "placebo_dml_ate": placebo_res["dml_ate"],
        "placebo_ci_low": placebo_res["dml_ci_low"],
        "placebo_ci_high": placebo_res["dml_ci_high"],
        "placebo_covers_zero": bool(placebo_covers_zero),
        "rcc_dml_ate": rcc_res["dml_ate"],
        "rcc_ci_low": rcc_res["dml_ci_low"],
        "rcc_ci_high": rcc_res["dml_ci_high"],
        "rcc_abs_shift": round(float(rcc_abs_shift), 4),
    }


def run_causal_ml_benchmark(config: CausalMLLabConfig | None = None) -> dict[str, Any]:
    """Execute the full Station 14 Causal ML benchmark (AIPW, DML, CATE/Qini, Refutation)."""
    cfg = config or CausalMLLabConfig()
    df = generate_causal_ml_dataset(cfg)
    X = df[COVARIATE_COLS].to_numpy(dtype=float)
    t = df["treatment"].to_numpy(dtype=int)
    y = df["outcome"].to_numpy(dtype=float)
    true_ate = float(df["true_cate"].mean())

    naive_diff = float(np.mean(y[t == 1]) - np.mean(y[t == 0]))
    est = estimate_crossfitted_aipw_and_dml(
        X,
        t,
        y,
        n_folds=cfg.n_folds,
        propensity_clip=cfg.propensity_clip,
        n_bootstrap=cfg.n_bootstrap,
        seed=cfg.seed,
    )
    overlap = compute_positivity_and_balance(X, t, est["e_oof"], clip=cfg.propensity_clip)
    cate = run_cate_uplift_benchmark(df, cfg)
    refutation = run_refutation_checks(X, t, y, baseline_dml_ate=est["dml_ate"], config=cfg)

    return {
        "config": cfg.model_dump(),
        "n_samples": len(df),
        "n_covariates": len(COVARIATE_COLS),
        "true_ate": round(true_ate, 4),
        "naive_diff": round(naive_diff, 4),
        "naive_bias": round(abs(naive_diff - true_ate), 4),
        "overlap": overlap,
        "estimators": {
            "aipw_ate": est["aipw_ate"],
            "aipw_ci_low": est["aipw_ci_low"],
            "aipw_ci_high": est["aipw_ci_high"],
            "aipw_covers_true": bool(est["aipw_ci_low"] <= true_ate <= est["aipw_ci_high"]),
            "dml_ate": est["dml_ate"],
            "dml_se": est["dml_se"],
            "dml_ci_low": est["dml_ci_low"],
            "dml_ci_high": est["dml_ci_high"],
            "dml_covers_true": bool(est["dml_ci_low"] <= true_ate <= est["dml_ci_high"]),
            "dml_insample_ate": est["dml_insample_ate"],
        },
        "propensity_plot_data": {
            "e_treated": est["e_oof"][t == 1],
            "e_control": est["e_oof"][t == 0],
        },
        "cate": cate,
        "refutation": refutation,
    }


def build_causal_ml_figure(
    benchmark: dict[str, Any], dpi: int = 110
) -> tuple[plt.Figure, tuple[plt.Axes, plt.Axes, plt.Axes]]:
    """Build 3-panel diagnostic figure: Propensity Overlap, ATE Forest + Refutation, and Qini Uplift Curve."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=dpi)
    ax_prop, ax_ate, ax_qini = axes

    clip = benchmark["config"]["propensity_clip"]
    ov = benchmark["overlap"]
    est = benchmark["estimators"]
    ref = benchmark["refutation"]
    true_ate = benchmark["true_ate"]

    # Panel 1: Propensity Score Positivity & Overlap
    pdata = benchmark["propensity_plot_data"]
    bins = np.linspace(0.0, 1.0, 26)
    ax_prop.hist(pdata["e_control"], bins=bins, alpha=0.55, density=True, label="Control (T=0)", color="#2563eb")
    ax_prop.hist(pdata["e_treated"], bins=bins, alpha=0.55, density=True, label="Treated (T=1)", color="#f97316")
    ax_prop.axvline(clip, color="#111827", linestyle="--", linewidth=1.2, label=f"Clip [{clip:.2f}, {1-clip:.2f}]")
    ax_prop.axvline(1.0 - clip, color="#111827", linestyle="--", linewidth=1.2)
    ax_prop.set_title(f"Propensity Overlap (ESS T={ov['treated_ess']:.0f}, C={ov['control_ess']:.0f})")
    ax_prop.set_xlabel("Cross-Fitted Propensity e(X)")
    ax_prop.set_ylabel("Density")
    ax_prop.legend(loc="upper center", fontsize=8.0, frameon=True)
    ax_prop.grid(alpha=0.25, linestyle="--")

    # Panel 2: ATE Estimates (95% CI) vs True ATE + Refutations
    labels = ["Naive Diff\n(Biased)", "AIPW (DR)\nBootstrap CI", "DML\nCross-Fit", "Random Cause\nRefutation", "Placebo T\nRefutation"]
    vals = [benchmark["naive_diff"], est["aipw_ate"], est["dml_ate"], ref["rcc_dml_ate"], ref["placebo_dml_ate"]]
    err_lo = [
        0.0,
        est["aipw_ate"] - est["aipw_ci_low"],
        est["dml_ate"] - est["dml_ci_low"],
        ref["rcc_dml_ate"] - ref["rcc_ci_low"],
        ref["placebo_dml_ate"] - ref["placebo_ci_low"],
    ]
    err_hi = [
        0.0,
        est["aipw_ci_high"] - est["aipw_ate"],
        est["dml_ci_high"] - est["dml_ate"],
        ref["rcc_ci_high"] - ref["rcc_dml_ate"],
        ref["placebo_ci_high"] - ref["placebo_dml_ate"],
    ]
    y_pos = np.arange(len(labels))
    bar_colors = ["#dc2626", "#059669", "#2563eb", "#7c3aed", "#64748b"]
    ax_ate.axvline(true_ate, color="#059669", linestyle="--", linewidth=1.8, label=f"True ATE={true_ate:.2f}")
    ax_ate.axvline(0.0, color="#94a3b8", linestyle=":", linewidth=1.3, label="Zero Effect")
    for idx_m in range(len(labels)):
        ax_ate.errorbar(
            vals[idx_m],
            y_pos[idx_m],
            xerr=[[max(0.0, err_lo[idx_m])], [max(0.0, err_hi[idx_m])]],
            fmt="o",
            color=bar_colors[idx_m],
            capsize=4,
            markersize=7,
            linewidth=2.0,
        )
    ax_ate.set_yticks(y_pos)
    ax_ate.set_yticklabels(labels, fontsize=8.3)
    ax_ate.invert_yaxis()
    ax_ate.set_title("ATE Recovery (95% CI) & Refutations")
    ax_ate.set_xlabel("Estimated Treatment Effect")
    ax_ate.legend(loc="lower right", fontsize=8.0, frameon=True)
    ax_ate.grid(axis="x", alpha=0.25, linestyle="--")

    # Panel 3: Qini Uplift Gain Curves on Held-Out Test Split
    learners = benchmark["cate"]["learners"]
    l_colors = {"T-Learner": "#2563eb", "X-Learner": "#059669", "R-Learner (DML-CATE)": "#dc2626"}
    ref_fracs = None
    ref_end = 0.0
    for name, lm in learners.items():
        ref_fracs = lm["qini_fractions"]
        ref_end = float(lm["qini_gains"][-1])
        ax_qini.plot(
            lm["qini_fractions"] * 100.0,
            lm["qini_gains"],
            label=f"{name} (Qini={lm['qini_auuc']:+.0f})",
            color=l_colors.get(name, "#334155"),
            linewidth=2.1,
        )
    if ref_fracs is not None:
        ax_qini.plot(
            ref_fracs * 100.0,
            ref_fracs * ref_end,
            color="#475569",
            linestyle="--",
            linewidth=1.5,
            label="Random Targeting",
        )
    ax_qini.set_title("Out-of-Sample Qini Uplift Gain Curve")
    ax_qini.set_xlabel("Targeted Population (%)")
    ax_qini.set_ylabel("Cumulative Incremental Gain")
    ax_qini.legend(loc="lower right", fontsize=7.8, frameon=True)
    ax_qini.grid(alpha=0.25, linestyle="--")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig, (ax_prop, ax_ate, ax_qini)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Station 14 Causal ML (AIPW, DML, CATE/Qini, Refutation) Lab")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to save diagnostic PNG figure")
    parser.add_argument("--dpi", type=int, default=110, help="DPI for exported PNG figure")
    args = parser.parse_args(argv)

    bench = run_causal_ml_benchmark()
    est = bench["estimators"]
    ov = bench["overlap"]
    ref = bench["refutation"]

    print(f"True Ground-Truth ATE : {bench['true_ate']:+.4f} (n={bench['n_samples']}, d={bench['n_covariates']})")
    print(f"Naive Confounded Diff : {bench['naive_diff']:+.4f} (bias={bench['naive_bias']:.4f})")
    print(
        f"AIPW (DR) Bootstrap   : {est['aipw_ate']:+.4f} 95% CI [{est['aipw_ci_low']:+.4f}, {est['aipw_ci_high']:+.4f}] "
        f"(covers={est['aipw_covers_true']})"
    )
    print(
        f"DML Cross-Fitted      : {est['dml_ate']:+.4f} 95% CI [{est['dml_ci_low']:+.4f}, {est['dml_ci_high']:+.4f}] "
        f"(covers={est['dml_covers_true']})"
    )
    print(
        f"Overlap & Balance     : prop=[{ov['min_propensity']:.3f}, {ov['max_propensity']:.3f}], "
        f"ESS=(T:{ov['treated_ess']:.0f}, C:{ov['control_ess']:.0f}), max SMD {ov['max_raw_smd']:.3f} -> {ov['max_ipw_smd']:.3f}"
    )
    print(
        f"Refutations           : Placebo={ref['placebo_dml_ate']:+.4f} (0 in CI={ref['placebo_covers_zero']}), "
        f"RandomCommonCause={ref['rcc_dml_ate']:+.4f} (shift={ref['rcc_abs_shift']:.4f})"
    )
    for lname, lm in bench["cate"]["learners"].items():
        print(f"  CATE {lname:<22}: PEHE={lm['pehe']:.4f}, corr={lm['corr_with_true_cate']:.4f}, Qini={lm['qini_auuc']:+.2f}")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fig, _ = build_causal_ml_figure(bench, dpi=args.dpi)
        try:
            fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
        finally:
            plt.close(fig)
        print(f"Saved diagnostic figure to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
