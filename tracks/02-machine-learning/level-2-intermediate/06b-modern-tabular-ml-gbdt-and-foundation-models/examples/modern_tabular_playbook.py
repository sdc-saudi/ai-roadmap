#!/usr/bin/env python3
"""Station 06b: Modern Tabular ML Playbook — Histogram GBDTs (Native Categorical/NaN/Monotonic) & TabPFN v2 Policy."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Literal

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


class TabPFNRegimeRequest(BaseModel):
    """Production workload contract for choosing between TabPFN v2 / TabICL and Histogram GBDTs."""

    n_rows: int = Field(ge=20)
    n_features: int = Field(ge=1)
    latency_sla_ms: float = Field(gt=0.0)
    has_gpu: bool = False
    requires_monotonic_constraints: bool = False
    requires_extrapolation: bool = False


class TabPFNRegimeDecision(BaseModel):
    """Structured Late-2026 tabular model routing decision."""

    recommended_engine: Literal["TabPFN-v2", "TabICL", "LightGBM", "CatBoost"]
    use_tabular_foundation_model: bool
    rejection_reasons: list[str]
    rationale: str


def recommend_tabular_engine(req: TabPFNRegimeRequest) -> TabPFNRegimeDecision:
    """Enforce hard late-2026 production boundaries for TabPFN v2 / TabICL vs Histogram GBDTs."""
    reasons: list[str] = []
    if req.n_rows > 50_000:
        reasons.append("n_rows > 50,000 exceeds practical TabPFN v2 / TabICL in-context window")
    if req.n_features > 500:
        reasons.append("n_features > 500 exceeds TabPFN v2 feature-width regime")
    if (not req.has_gpu) and req.latency_sla_ms < 5.0:
        reasons.append("Strict sub-5ms CPU latency SLA cannot be met by transformer in-context forward pass")
    if req.requires_extrapolation:
        reasons.append("Domain-shift / out-of-support trend extrapolation violates synthetic prior assumptions")
    if req.requires_monotonic_constraints:
        reasons.append("Hard regulatory monotonicity constraints require monotone_constraints in LightGBM/XGBoost")

    if reasons:
        engine: Literal["TabPFN-v2", "TabICL", "LightGBM", "CatBoost"] = (
            "LightGBM" if (req.requires_monotonic_constraints or req.latency_sla_ms < 5.0 or req.n_rows > 50_000) else "CatBoost"
        )
        return TabPFNRegimeDecision(
            recommended_engine=engine,
            use_tabular_foundation_model=False,
            rejection_reasons=reasons,
            rationale=f"Route to {engine}: {len(reasons)} hard foundation-model boundary constraint(s) triggered.",
        )

    if req.n_rows <= 10_000:
        return TabPFNRegimeDecision(
            recommended_engine="TabPFN-v2",
            use_tabular_foundation_model=True,
            rejection_reasons=[],
            rationale="Small-to-medium tabular regime (N <= 10,000) without hard monotonicity/sub-5ms CPU constraints.",
        )
    return TabPFNRegimeDecision(
        recommended_engine="TabICL",
        use_tabular_foundation_model=True,
        rejection_reasons=[],
        rationale="Medium tabular regime (10,000 < N <= 50,000) suited for scalable in-context TabICL with GPU/relaxed SLA.",
    )


def fisher_category_sort_scores(
    categories: np.ndarray,
    g: np.ndarray,
    h: np.ndarray,
    reg_lambda: float = 1.0,
) -> list[tuple[Any, float]]:
    """Compute LightGBM/Fisher exact optimal categorical sort statistic: G_k / (H_k + lambda)."""
    if reg_lambda <= 0.0:
        raise ValueError("reg_lambda must be strictly positive.")
    scored: list[tuple[Any, float]] = []
    for cat in np.unique(categories):
        mask = categories == cat
        score = float(np.sum(g[mask]) / (np.sum(h[mask]) + reg_lambda))
        scored.append((cat, score))
    scored.sort(key=lambda item: item[1])
    return scored


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def benchmark_native_categorical_vs_ohe(n_samples: int = 2200, seed: int = 42) -> dict[str, Any]:
    """Contrast LightGBM Fisher optimal native categorical splits against high-cardinality OHE."""
    rng = np.random.default_rng(seed)
    n_merchants = 80
    n_regions = 30

    merchant_risk = rng.normal(0.0, 1.85, n_merchants)
    region_risk = rng.normal(0.0, 1.05, n_regions)

    m_ids = rng.integers(0, n_merchants, n_samples)
    r_ids = rng.integers(0, n_regions, n_samples)
    amount = rng.normal(0.0, 1.0, n_samples)
    tenure = rng.normal(0.0, 1.0, n_samples)
    velocity = rng.normal(0.0, 1.0, n_samples)

    logits = (
        merchant_risk[m_ids]
        + region_risk[r_ids]
        + 0.85 * amount
        - 0.65 * tenure
        + 0.70 * (amount * velocity)
        - 0.30
        + rng.normal(0.0, 0.35, n_samples)
    )
    y = (rng.uniform(0.0, 1.0, n_samples) < _sigmoid(logits)).astype(np.int64)

    df = pd.DataFrame(
        {
            "merchant_id": pd.Categorical([f"M_{i:03d}" for i in m_ids]),
            "region_code": pd.Categorical([f"R_{i:02d}" for i in r_ids]),
            "amount_z": amount,
            "tenure_z": tenure,
            "velocity_z": velocity,
        }
    )

    X_tr, X_te, y_tr, y_te = train_test_split(df, y, test_size=0.25, stratify=y, random_state=seed)

    # 1) High-cardinality One-Hot Encoding + LightGBM
    ohe = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["merchant_id", "region_code"]),
            ("num", "passthrough", ["amount_z", "tenure_z", "velocity_z"]),
        ]
    )
    t0 = time.perf_counter()
    X_tr_ohe = ohe.fit_transform(X_tr)
    X_te_ohe = ohe.transform(X_te)
    lgb_ohe = lgb.LGBMClassifier(
        n_estimators=120, learning_rate=0.06, num_leaves=15, min_child_samples=15, n_jobs=1, verbose=-1, random_state=seed
    ).fit(X_tr_ohe, y_tr)
    ohe_ms = (time.perf_counter() - t0) * 1000.0
    ohe_probs = lgb_ohe.predict_proba(X_te_ohe)[:, 1]

    # 2) Native pandas.Categorical Fisher-sorted LightGBM
    t1 = time.perf_counter()
    lgb_nat = lgb.LGBMClassifier(
        n_estimators=120,
        learning_rate=0.06,
        num_leaves=15,
        min_child_samples=15,
        min_data_per_group=10,
        cat_smooth=8.0,
        n_jobs=1,
        verbose=-1,
        random_state=seed,
    ).fit(X_tr, y_tr)
    nat_ms = (time.perf_counter() - t1) * 1000.0
    nat_probs = lgb_nat.predict_proba(X_te)[:, 1]

    return {
        "ohe": {
            "n_features": int(X_tr_ohe.shape[1]),
            "fit_ms": float(ohe_ms),
            "pr_auc": float(average_precision_score(y_te, ohe_probs)),
            "roc_auc": float(roc_auc_score(y_te, ohe_probs)),
        },
        "native_categorical": {
            "n_features": int(X_tr.shape[1]),
            "fit_ms": float(nat_ms),
            "pr_auc": float(average_precision_score(y_te, nat_probs)),
            "roc_auc": float(roc_auc_score(y_te, nat_probs)),
        },
    }


def benchmark_native_nan_routing_mnar(n_samples: int = 2000, seed: int = 42) -> dict[str, Any]:
    """Compare destructive mean imputation vs LightGBM/HistGB native NaN routing under MNAR missingness."""
    rng = np.random.default_rng(seed)
    income_z = rng.normal(0.0, 1.0, n_samples)
    # Discrete standard bureau score bands (500..850 in steps of 25) so observed values pack densely at the mean band
    bureau_raw = np.clip(np.round(rng.normal(700.0, 55.0, n_samples) / 25.0) * 25.0, 500.0, 850.0)
    dti_z = rng.normal(0.0, 1.0, n_samples)

    # MNAR mechanism: thin-file / high-risk borrowers have systematically missing bureau_score
    is_missing = rng.uniform(0.0, 1.0, n_samples) < _sigmoid(0.75 * dti_z - 0.65 * income_z - 0.60)
    bureau_observed = np.where(is_missing, np.nan, bureau_raw)

    # Observed bureau_score near 700 is SAFE, whereas missing (NaN) carries strong MNAR default risk.
    # Mean imputation collapses missing high-risk borrowers directly into the dense 700 safe band!
    bureau_centered = (np.where(is_missing, 700.0, bureau_raw) - 700.0) / 55.0
    logits = (
        0.75 * dti_z
        - 0.55 * income_z
        - 0.90 * bureau_centered
        + 3.10 * is_missing.astype(float)
        - 1.65
        + rng.normal(0.0, 0.45, n_samples)
    )
    y = (rng.uniform(0.0, 1.0, n_samples) < _sigmoid(logits)).astype(np.int64)

    df = pd.DataFrame({"income_z": income_z, "bureau_score": bureau_observed, "dti_z": dti_z})
    X_tr, X_te, y_tr, y_te = train_test_split(df, y, test_size=0.25, stratify=y, random_state=seed)

    # 1) Destructive Mean Imputation (rounded to same score band as observed values, erasing MNAR signal)
    imp = SimpleImputer(strategy="median")
    X_tr_imp = pd.DataFrame(imp.fit_transform(X_tr), columns=df.columns)
    X_te_imp = pd.DataFrame(imp.transform(X_te), columns=df.columns)
    lgb_imp = lgb.LGBMClassifier(
        n_estimators=90, learning_rate=0.06, num_leaves=15, max_bin=32, n_jobs=1, verbose=-1, random_state=seed
    ).fit(X_tr_imp, y_tr)
    p_imp = lgb_imp.predict_proba(X_te_imp)[:, 1]

    # 2) Native LightGBM default NaN branch routing
    lgb_nan = lgb.LGBMClassifier(
        n_estimators=90, learning_rate=0.06, num_leaves=15, max_bin=32, n_jobs=1, verbose=-1, random_state=seed
    ).fit(X_tr, y_tr)
    p_nan = lgb_nan.predict_proba(X_te)[:, 1]

    # 3) Native HistGradientBoostingClassifier NaN routing
    hgb_nan = HistGradientBoostingClassifier(
        max_iter=90, learning_rate=0.06, max_leaf_nodes=15, max_bins=32, random_state=seed
    ).fit(X_tr, y_tr)
    p_hgb = hgb_nan.predict_proba(X_te)[:, 1]

    return {
        "missing_rate": float(np.mean(is_missing)),
        "mean_imputed_lgbm": {
            "pr_auc": float(average_precision_score(y_te, p_imp)),
            "log_loss": float(log_loss(y_te, p_imp)),
        },
        "native_nan_lgbm": {
            "pr_auc": float(average_precision_score(y_te, p_nan)),
            "log_loss": float(log_loss(y_te, p_nan)),
        },
        "native_nan_hgb": {
            "pr_auc": float(average_precision_score(y_te, p_hgb)),
            "log_loss": float(log_loss(y_te, p_hgb)),
        },
    }


def benchmark_monotonic_constraints(n_samples: int = 1600, seed: int = 42) -> dict[str, Any]:
    """Prove zero monotonicity violations under monotone_constraints vs unconstrained tree inversions."""
    rng = np.random.default_rng(seed)
    dti = rng.uniform(0.05, 0.85, n_samples)
    credit_score = rng.normal(680.0, 75.0, n_samples)
    income = rng.lognormal(10.5, 0.45, n_samples)
    noise = rng.normal(0.0, 1.0, n_samples)

    # Underlying risk increases with DTI, with noisy local pocket that traps unconstrained trees
    logits = (
        5.2 * (dti - 0.42)
        - 0.014 * (credit_score - 680.0)
        - 0.50 * (np.log(income) - 10.5)
        + rng.normal(0.0, 0.55, n_samples)
    )
    y = (rng.uniform(0.0, 1.0, n_samples) < _sigmoid(logits)).astype(np.int64)

    df = pd.DataFrame(
        {
            "debt_to_income_ratio": dti,
            "credit_score": credit_score,
            "annual_income": income,
            "aux_noise": noise,
        }
    )
    X_tr, X_te, y_tr, y_te = train_test_split(df, y, test_size=0.25, stratify=y, random_state=seed)

    base_params = {
        "n_estimators": 140,
        "learning_rate": 0.08,
        "num_leaves": 31,
        "min_child_samples": 10,
        "n_jobs": 1,
        "verbose": -1,
        "random_state": seed,
    }
    unconstrained = lgb.LGBMClassifier(**base_params).fit(X_tr, y_tr)
    constrained = lgb.LGBMClassifier(**base_params, monotone_constraints=[1, -1, 0, 0]).fit(X_tr, y_tr)

    # Perturb debt_to_income_ratio upward across multiple positive deltas on EVERY test sample
    deltas = (0.04, 0.08, 0.15)
    unc_violations = 0
    con_violations = 0
    p_unc_base = unconstrained.predict_proba(X_te)[:, 1]
    p_con_base = constrained.predict_proba(X_te)[:, 1]

    for delta in deltas:
        X_pert = X_te.copy()
        X_pert["debt_to_income_ratio"] = X_pert["debt_to_income_ratio"] + delta
        p_unc_pert = unconstrained.predict_proba(X_pert)[:, 1]
        p_con_pert = constrained.predict_proba(X_pert)[:, 1]
        unc_violations += int(np.sum(p_unc_pert < p_unc_base - 1e-12))
        con_violations += int(np.sum(p_con_pert < p_con_base - 1e-12))

    # Build smooth response curve for plotting a representative borrower across DTI grid
    dti_grid = np.linspace(0.08, 0.85, 120)
    probe = pd.DataFrame(
        {
            "debt_to_income_ratio": dti_grid,
            "credit_score": np.full_like(dti_grid, 665.0),
            "annual_income": np.full_like(dti_grid, float(np.median(income))),
            "aux_noise": np.zeros_like(dti_grid),
        }
    )
    grid_unc = unconstrained.predict_proba(probe)[:, 1]
    grid_con = constrained.predict_proba(probe)[:, 1]
    grid_con_violations = int(np.sum(np.diff(grid_con) < -1e-12))
    grid_unc_violations = int(np.sum(np.diff(grid_unc) < -1e-12))

    return {
        "n_test_checks": int(len(X_te) * len(deltas)),
        "unconstrained": {
            "violations": unc_violations,
            "grid_violations": grid_unc_violations,
            "roc_auc": float(roc_auc_score(y_te, p_unc_base)),
            "pr_auc": float(average_precision_score(y_te, p_unc_base)),
        },
        "constrained": {
            "violations": con_violations,
            "grid_violations": grid_con_violations,
            "roc_auc": float(roc_auc_score(y_te, p_con_base)),
            "pr_auc": float(average_precision_score(y_te, p_con_base)),
        },
        "response_curve": {
            "dti_grid": dti_grid.tolist(),
            "unconstrained_prob": grid_unc.tolist(),
            "constrained_prob": grid_con.tolist(),
        },
    }


def benchmark_sample_efficiency_regime(
    sizes: tuple[int, ...] = (120, 300, 800, 2000), seed: int = 42
) -> dict[str, Any]:
    """Deterministic small-to-medium sample-efficiency curve across N in [120, 300, 800, 2000]."""
    rng = np.random.default_rng(seed)
    n_total = max(sizes) + 800
    X = rng.normal(0.0, 1.0, (n_total, 8))
    # Mixed linear + nonlinear interaction signal: linear priors thrive at small N; GBDTs dominate at larger N
    logits = (
        1.10 * X[:, 0]
        - 0.95 * X[:, 1]
        + 0.75 * X[:, 2]
        + 1.35 * (X[:, 0] * X[:, 3])
        + 1.15 * ((X[:, 4] > 0.5) & (X[:, 1] < 0.2)).astype(float)
        + 0.65 * np.sin(1.3 * X[:, 5])
        - 0.55
        + rng.normal(0.0, 0.75, n_total)
    )
    y = (rng.uniform(0.0, 1.0, n_total) < _sigmoid(logits)).astype(np.int64)

    X_pool, X_te = X[: max(sizes)], X[max(sizes) :]
    y_pool, y_te = y[: max(sizes)], y[max(sizes) :]

    rows: list[dict[str, Any]] = []
    for n in sizes:
        X_sub, y_sub = X_pool[:n], y_pool[:n]
        lr = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=500))]).fit(
            X_sub, y_sub
        )
        hgb = HistGradientBoostingClassifier(
            max_iter=120, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=max(5, min(20, n // 15)), random_state=seed
        ).fit(X_sub, y_sub)
        lgbm = lgb.LGBMClassifier(
            n_estimators=120,
            learning_rate=0.06,
            num_leaves=15,
            min_child_samples=max(5, min(20, n // 15)),
            n_jobs=1,
            verbose=-1,
            random_state=seed,
        ).fit(X_sub, y_sub)

        rows.append(
            {
                "n_train": int(n),
                "logistic_pr_auc": float(average_precision_score(y_te, lr.predict_proba(X_te)[:, 1])),
                "hgb_pr_auc": float(average_precision_score(y_te, hgb.predict_proba(X_te)[:, 1])),
                "lgbm_pr_auc": float(average_precision_score(y_te, lgbm.predict_proba(X_te)[:, 1])),
            }
        )

    return {"sizes": list(sizes), "records": rows}


def run_modern_tabular_playbook(seed: int = 42) -> dict[str, Any]:
    """Run all 4 pillars of the Late-2026 Modern Tabular ML Playbook."""
    policy_examples = {
        "small_clinical_gpu": recommend_tabular_engine(
            TabPFNRegimeRequest(n_rows=1200, n_features=35, latency_sla_ms=120.0, has_gpu=True)
        ).model_dump(),
        "large_fraud_cpu_sla": recommend_tabular_engine(
            TabPFNRegimeRequest(
                n_rows=250_000, n_features=80, latency_sla_ms=2.5, has_gpu=False, requires_monotonic_constraints=True
            )
        ).model_dump(),
    }
    return {
        "categorical": benchmark_native_categorical_vs_ohe(seed=seed),
        "mnar_nan": benchmark_native_nan_routing_mnar(seed=seed),
        "monotonic": benchmark_monotonic_constraints(seed=seed),
        "sample_efficiency": benchmark_sample_efficiency_regime(seed=seed),
        "policy_examples": policy_examples,
    }


def build_modern_tabular_figure(
    results: dict[str, Any], dpi: int = 110
) -> tuple[plt.Figure, tuple[plt.Axes, plt.Axes]]:
    """Build 2-panel diagnostic figure: Monotonic response curve + Sample-efficiency regime curve."""
    fig, (ax_mono, ax_regime) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=dpi)

    # Panel 1: Unconstrained vs Monotonically Constrained LightGBM response curve
    mono = results["monotonic"]
    rc = mono["response_curve"]
    ax_mono.plot(
        rc["dti_grid"],
        rc["unconstrained_prob"],
        color="#DC2626",
        lw=1.9,
        ls="--",
        alpha=0.85,
        label=f"Unconstrained LGBM ({mono['unconstrained']['violations']} test inversions)",
    )
    ax_mono.plot(
        rc["dti_grid"],
        rc["constrained_prob"],
        color="#0B6E4F",
        lw=2.5,
        label=f"Monotone (+1) LGBM ({mono['constrained']['violations']} inversions)",
    )
    ax_mono.set_title("Monotonic Constraint Verification (DTI Risk Driver)", fontsize=11, fontweight="bold")
    ax_mono.set_xlabel("Debt-to-Income Ratio (DTI)")
    ax_mono.set_ylabel("Predicted Default Probability")
    ax_mono.set_ylim(-0.02, 1.02)
    ax_mono.grid(True, alpha=0.25)
    ax_mono.legend(frameon=False, fontsize=8.5, loc="upper left")

    # Panel 2: Sample-efficiency regime curve (N in [120, 300, 800, 2000])
    recs = results["sample_efficiency"]["records"]
    ns = [r["n_train"] for r in recs]
    ax_regime.plot(ns, [r["logistic_pr_auc"] for r in recs], color="#64748B", lw=2.0, marker="s", label="LogisticRegression (Linear Prior)")
    ax_regime.plot(ns, [r["hgb_pr_auc"] for r in recs], color="#2563EB", lw=2.1, marker="^", label="HistGradientBoosting")
    ax_regime.plot(ns, [r["lgbm_pr_auc"] for r in recs], color="#0B6E4F", lw=2.3, marker="o", label="LightGBM")
    ax_regime.axvspan(100, 450, color="#FEF3C7", alpha=0.55, label="Small-N Regime (TabPFN v2 Sweet Spot)")
    ax_regime.set_xscale("log")
    ax_regime.set_xticks(ns)
    ax_regime.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_regime.set_title("Sample-Efficiency Regime Curve (Small-N vs GBDT Scale)", fontsize=11, fontweight="bold")
    ax_regime.set_xlabel("Training Rows (N, log scale)")
    ax_regime.set_ylabel("Held-Out Test PR-AUC")
    ax_regime.grid(True, alpha=0.25)
    ax_regime.legend(frameon=False, fontsize=8.0, loc="lower right")

    for ax in (ax_mono, ax_regime):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig, (ax_mono, ax_regime)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Station 06b: Modern Tabular ML Playbook (GBDTs & TabPFN v2)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=None, help="Optional PNG output path for diagnostic chart.")
    parser.add_argument("--dpi", type=int, default=110)
    args = parser.parse_args(argv)

    res = run_modern_tabular_playbook(seed=args.seed)
    cat = res["categorical"]
    print(
        f"[Categorical] OHE ({cat['ohe']['n_features']} cols): PR-AUC={cat['ohe']['pr_auc']:.4f} ({cat['ohe']['fit_ms']:.1f}ms) | "
        f"Native Cat ({cat['native_categorical']['n_features']} cols): PR-AUC={cat['native_categorical']['pr_auc']:.4f} "
        f"({cat['native_categorical']['fit_ms']:.1f}ms)"
    )
    nan_r = res["mnar_nan"]
    print(
        f"[MNAR NaN] Mean Imputed PR-AUC={nan_r['mean_imputed_lgbm']['pr_auc']:.4f} vs "
        f"Native NaN LGBM PR-AUC={nan_r['native_nan_lgbm']['pr_auc']:.4f} | "
        f"HistGB PR-AUC={nan_r['native_nan_hgb']['pr_auc']:.4f}"
    )
    mono = res["monotonic"]
    print(
        f"[Monotonicity] Unconstrained violations={mono['unconstrained']['violations']} vs "
        f"Constrained violations={mono['constrained']['violations']} / {mono['n_test_checks']} checks"
    )
    print("[Sample Efficiency] N -> Logistic / HistGB / LightGBM PR-AUC:")
    for r in res["sample_efficiency"]["records"]:
        print(
            f"  N={r['n_train']:4d} -> LR={r['logistic_pr_auc']:.4f} | HGB={r['hgb_pr_auc']:.4f} | LGBM={r['lgbm_pr_auc']:.4f}"
        )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fig, _ = build_modern_tabular_figure(res, dpi=args.dpi)
        try:
            fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
        finally:
            plt.close(fig)
        print(f"Saved diagnostic figure to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
