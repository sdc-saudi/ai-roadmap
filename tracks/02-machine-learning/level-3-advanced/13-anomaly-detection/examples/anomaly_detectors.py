#!/usr/bin/env python3
"""Station 13 Example: Novelty-Split Anomaly Detection (IsolationForest, LOF, EllipticEnvelope, Contextual Residual LGBM).

Enforces a strict normal-only baseline `train` / labeled `val` (threshold calibration under FPR alert budget) /
locked `test` (unbiased evaluation) split on a realistic telemetry & payment-risk tabular dataset containing
both global point outliers AND contextual anomalies that appear normal marginally.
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
from sklearn.covariance import EllipticEnvelope
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import KFold
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

CONTEXT_FEATURES = [
    "hour_of_day",
    "hour_sin",
    "hour_cos",
    "account_tier",
    "req_rate",
    "payload_kb",
    "cpu_pct",
    "mem_pct",
    "disk_io_mb",
]
TARGET_METRIC = "latency_ms"
ALL_FEATURES = [*CONTEXT_FEATURES, TARGET_METRIC]


class AnomalyLabConfig(BaseModel):
    """Validated configuration for the Station 13 novelty-split anomaly detection benchmark."""

    n_normal_train: int = Field(default=1300, ge=400, le=10000)
    n_val: int = Field(default=450, ge=150, le=5000)
    n_test: int = Field(default=450, ge=150, le=5000)
    eval_anomaly_rate: float = Field(default=0.08, gt=0.02, lt=0.25)
    fpr_budget: float = Field(default=0.02, gt=0.002, lt=0.15)
    top_k: int = Field(default=25, ge=5, le=150)
    seed: int = Field(default=42, ge=0)


def _expected_latency(
    hour_cos: np.ndarray,
    tier: np.ndarray,
    req_rate: np.ndarray,
    payload_kb: np.ndarray,
    cpu_pct: np.ndarray,
) -> np.ndarray:
    """Nonlinear context-conditioned latency expectation with diurnal + tier-regime interactions."""
    diurnal = 0.5 * (1.0 - hour_cos)
    tier_regime = np.where(tier >= 2.0, 28.0, np.where(tier >= 1.0, 12.0, 0.0))
    return (
        24.0
        + 26.0 * diurnal
        + tier_regime
        + 0.38 * req_rate
        + 0.22 * payload_kb
        + 0.48 * cpu_pct
        + 22.0 * np.sin(0.05 * req_rate)
        + 0.004 * req_rate * cpu_pct
    )


def _sample_normal_rows(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Generate realistic normal API/payment telemetry with diurnal & tier-conditioned nonlinear latency."""
    hour = rng.integers(0, 24, size=n).astype(float)
    hour_sin = np.sin(2.0 * np.pi * hour / 24.0)
    hour_cos = np.cos(2.0 * np.pi * hour / 24.0)
    tier = rng.choice([0, 1, 2], size=n, p=[0.45, 0.35, 0.20]).astype(float)

    diurnal = 0.5 * (1.0 - hour_cos)
    req_rate = np.clip(25.0 + 55.0 * diurnal + 18.0 * tier + rng.normal(0.0, 9.0, size=n), 5.0, 180.0)
    payload_kb = np.clip(18.0 + 16.0 * tier + 0.14 * req_rate + rng.normal(0.0, 6.5, size=n), 2.0, 125.0)
    cpu_pct = np.clip(16.0 + 0.48 * req_rate + 0.16 * payload_kb + rng.normal(0.0, 5.5, size=n), 5.0, 96.0)
    # Realistic background telemetry dimensions unrelated to latency (dilutes Euclidean LOF / EllipticEnvelope)
    mem_pct = np.clip(45.0 + 18.0 * rng.normal(0.0, 1.0, size=n), 10.0, 92.0)
    disk_io_mb = np.clip(60.0 + 28.0 * rng.normal(0.0, 1.0, size=n), 5.0, 160.0)

    expected_latency = _expected_latency(hour_cos, tier, req_rate, payload_kb, cpu_pct)
    latency_ms = np.clip(expected_latency + rng.normal(0.0, 5.5, size=n), 10.0, 340.0)

    return pd.DataFrame(
        {
            "hour_of_day": hour,
            "hour_sin": hour_sin,
            "hour_cos": hour_cos,
            "account_tier": tier,
            "req_rate": req_rate,
            "payload_kb": payload_kb,
            "cpu_pct": cpu_pct,
            "mem_pct": mem_pct,
            "disk_io_mb": disk_io_mb,
            "latency_ms": latency_ms,
            "is_anomaly": np.zeros(n, dtype=int),
            "anomaly_type": ["normal"] * n,
        }
    )


def _sample_global_anomalies(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Global point outliers pushing multivariate infrastructure telemetry far outside normal support."""
    df = _sample_normal_rows(n, rng)
    half = n // 2
    # Burst flood spikes across infrastructure features
    df.loc[: half - 1, "req_rate"] = rng.uniform(200.0, 265.0, size=half)
    df.loc[: half - 1, "payload_kb"] = rng.uniform(135.0, 195.0, size=half)
    df.loc[: half - 1, "cpu_pct"] = rng.uniform(96.0, 108.0, size=half)
    df.loc[: half - 1, "mem_pct"] = rng.uniform(95.0, 112.0, size=half)
    df.loc[: half - 1, "disk_io_mb"] = rng.uniform(195.0, 280.0, size=half)
    df.loc[: half - 1, "latency_ms"] = rng.uniform(295.0, 410.0, size=half)

    # Disk/memory exfiltration spike (leaves req/payload/cpu/latency on normal manifold -> tests why global detectors still matter!)
    rem = n - half
    df.loc[half:, "mem_pct"] = rng.uniform(102.0, 124.0, size=rem)
    df.loc[half:, "disk_io_mb"] = rng.uniform(225.0, 325.0, size=rem)

    df["is_anomaly"] = 1
    df["anomaly_type"] = "global"
    return df


def _sample_contextual_anomalies(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Contextual anomalies: EVERY marginal feature sits strictly inside normal support,
    yet observed `latency_ms` deviates by ~32-44ms from the nonlinear context expectation!
    """
    df = _sample_normal_rows(n, rng)
    expected = _expected_latency(
        df["hour_cos"].to_numpy(),
        df["account_tier"].to_numpy(),
        df["req_rate"].to_numpy(),
        df["payload_kb"].to_numpy(),
        df["cpu_pct"].to_numpy(),
    )
    # Shift latency into the opposite normal regime (stays strictly inside normal [45, 195] marginal range!)
    shifts = np.where(expected < 115.0, rng.uniform(34.0, 48.0, size=n), -rng.uniform(34.0, 48.0, size=n))
    df["latency_ms"] = np.clip(expected + shifts, 42.0, 195.0)
    df["is_anomaly"] = 1
    df["anomaly_type"] = "contextual"
    return df


def generate_novelty_split_dataset(config: AnomalyLabConfig) -> dict[str, pd.DataFrame]:
    """Create strict disjoint normal-only train, labeled val, and locked test splits (~2,200 rows)."""
    rng = np.random.default_rng(config.seed)
    train_df = _sample_normal_rows(config.n_normal_train, rng)

    def _build_eval_fold(n_total: int) -> pd.DataFrame:
        n_anom = max(6, int(round(n_total * config.eval_anomaly_rate)))
        n_global = n_anom // 2
        n_context = n_anom - n_global
        n_norm = n_total - n_anom
        parts = [
            _sample_normal_rows(n_norm, rng),
            _sample_global_anomalies(n_global, rng),
            _sample_contextual_anomalies(n_context, rng),
        ]
        fold = pd.concat(parts, ignore_index=True)
        perm = rng.permutation(len(fold))
        return fold.iloc[perm].reset_index(drop=True)

    val_df = _build_eval_fold(config.n_val)
    test_df = _build_eval_fold(config.n_test)

    # Assign unique monotonic row IDs to prove zero overlap across splits
    train_df["row_id"] = np.arange(0, len(train_df))
    val_df["row_id"] = np.arange(len(train_df), len(train_df) + len(val_df))
    test_df["row_id"] = np.arange(len(train_df) + len(val_df), len(train_df) + len(val_df) + len(test_df))
    return {"train": train_df, "val": val_df, "test": test_df}


class ContextualResidualDetector:
    """LightGBM contextual residual anomaly detector trained strictly on normal baseline telemetry."""

    def __init__(self, seed: int = 42, n_folds: int = 5) -> None:
        self.seed = seed
        self.n_folds = n_folds
        self.model_: lgb.LGBMRegressor | None = None
        self.oof_median_res_: float = 0.0
        self.oof_scale_: float = 1.0

    def _make_regressor(self, seed: int) -> lgb.LGBMRegressor:
        return lgb.LGBMRegressor(
            n_estimators=160,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=20,
            subsample=0.85,
            colsample_bytree=0.90,
            random_state=seed,
            n_jobs=1,
            verbose=-1,
        )

    def fit(self, train_df: pd.DataFrame) -> ContextualResidualDetector:
        X = train_df[CONTEXT_FEATURES].to_numpy(dtype=float)
        y = train_df[TARGET_METRIC].to_numpy(dtype=float)

        # Estimate residual dispersion out-of-fold so training overfit cannot shrink the denominator
        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=self.seed)
        oof_preds = np.zeros(len(y), dtype=float)
        for fold_idx, (tr_idx, va_idx) in enumerate(kf.split(X)):
            m = self._make_regressor(self.seed + fold_idx + 1)
            m.fit(X[tr_idx], y[tr_idx])
            oof_preds[va_idx] = m.predict(X[va_idx])

        oof_res = y - oof_preds
        self.oof_median_res_ = float(np.median(oof_res))
        mad = float(np.median(np.abs(oof_res - self.oof_median_res_)))
        self.oof_scale_ = max(1.4826 * mad, 1e-6)

        self.model_ = self._make_regressor(self.seed)
        self.model_.fit(X, y)
        return self

    def anomaly_scores(self, df: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("ContextualResidualDetector must be fitted before scoring.")
        X = df[CONTEXT_FEATURES].to_numpy(dtype=float)
        y = df[TARGET_METRIC].to_numpy(dtype=float)
        preds = self.model_.predict(X)
        return np.abs(y - preds - self.oof_median_res_) / self.oof_scale_


def calibrate_alert_budget_threshold(
    val_scores: np.ndarray, val_y: np.ndarray, fpr_budget: float
) -> float:
    """Choose threshold tau* strictly on validation normal-class scores to keep normal FPR <= budget."""
    normal_scores = np.asarray(val_scores, dtype=float)[np.asarray(val_y, dtype=int) == 0]
    n_norm = len(normal_scores)
    if n_norm == 0:
        raise ValueError("Validation fold must contain normal samples for FPR calibration.")
    # Finite-sample conservative quantile: ceiling((n_norm + 1) * (1 - fpr_budget)) / n_norm
    q_level = min(1.0, float(np.ceil((n_norm + 1) * (1.0 - fpr_budget)) / n_norm))
    return float(np.quantile(normal_scores, q_level, method="higher"))


def precision_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Compute Precision@K for the top-K highest anomaly scores."""
    y_arr = np.asarray(y_true, dtype=int)
    s_arr = np.asarray(scores, dtype=float)
    k_eff = min(int(k), len(y_arr))
    if k_eff <= 0:
        return 0.0
    top_idx = np.argsort(s_arr)[::-1][:k_eff]
    return float(np.mean(y_arr[top_idx]))


def evaluate_detector_on_locked_test(
    val_scores: np.ndarray,
    val_y: np.ndarray,
    test_scores: np.ndarray,
    test_y: np.ndarray,
    test_types: np.ndarray,
    fpr_budget: float,
    top_k: int,
) -> dict[str, Any]:
    """Calibrate tau* strictly on val, then evaluate PR-AUC, Precision@K, and budget metrics on locked test."""
    tau_star = calibrate_alert_budget_threshold(val_scores, val_y, fpr_budget=fpr_budget)
    val_norm_mask = val_y == 0
    val_fpr = float(np.mean(val_scores[val_norm_mask] > tau_star))

    test_preds = (test_scores > tau_star).astype(int)
    tp = int(np.sum((test_y == 1) & (test_preds == 1)))
    fp = int(np.sum((test_y == 0) & (test_preds == 1)))
    fn = int(np.sum((test_y == 1) & (test_preds == 0)))
    tn = int(np.sum((test_y == 0) & (test_preds == 0)))

    test_fpr = float(fp / max(1, fp + tn))
    test_recall = float(tp / max(1, tp + fn))
    test_precision = float(tp / max(1, tp + fp))

    global_mask = test_types == "global"
    context_mask = test_types == "contextual"
    global_recall = float(np.mean(test_preds[global_mask])) if np.any(global_mask) else 0.0
    contextual_recall = float(np.mean(test_preds[context_mask])) if np.any(context_mask) else 0.0

    pr_auc = float(average_precision_score(test_y, test_scores))
    p_at_k = precision_at_k(test_y, test_scores, k=top_k)

    # Alert-budget sweep on test (for plotting recall vs normal-class FPR)
    fpr_grid = np.linspace(0.005, 0.10, 20)
    recall_curve: list[float] = []
    for b in fpr_grid:
        t_b = calibrate_alert_budget_threshold(val_scores, val_y, fpr_budget=float(b))
        recall_curve.append(float(np.mean(test_scores[test_y == 1] > t_b)))

    pr_prec, pr_rec, _ = precision_recall_curve(test_y, test_scores)
    return {
        "tau_star": round(tau_star, 6),
        "val_fpr": round(val_fpr, 4),
        "test_fpr": round(test_fpr, 4),
        "test_precision": round(test_precision, 4),
        "test_recall": round(test_recall, 4),
        "pr_auc": round(pr_auc, 4),
        "precision_at_k": round(p_at_k, 4),
        "global_recall": round(global_recall, 4),
        "contextual_recall": round(contextual_recall, 4),
        "pr_curve_recall": pr_rec,
        "pr_curve_precision": pr_prec,
        "budget_fpr_grid": fpr_grid,
        "budget_recall_curve": np.array(recall_curve, dtype=float),
    }


def run_anomaly_benchmark(config: AnomalyLabConfig | None = None) -> dict[str, Any]:
    """Run the complete novelty-split anomaly detection benchmark across 5 detectors."""
    cfg = config or AnomalyLabConfig()
    splits = generate_novelty_split_dataset(cfg)
    train_df, val_df, test_df = splits["train"], splits["val"], splits["test"]

    train_ids = set(train_df["row_id"].tolist())
    val_ids = set(val_df["row_id"].tolist())
    test_ids = set(test_df["row_id"].tolist())
    zero_leakage = (
        len(train_ids & val_ids) == 0
        and len(train_ids & test_ids) == 0
        and len(val_ids & test_ids) == 0
        and int(train_df["is_anomaly"].sum()) == 0
    )

    # Fit scaler strictly on normal train baseline
    scaler = StandardScaler().fit(train_df[ALL_FEATURES].to_numpy(dtype=float))
    X_train_s = scaler.transform(train_df[ALL_FEATURES].to_numpy(dtype=float))
    X_val_s = scaler.transform(val_df[ALL_FEATURES].to_numpy(dtype=float))
    X_test_s = scaler.transform(test_df[ALL_FEATURES].to_numpy(dtype=float))

    X_train_raw = train_df[ALL_FEATURES].to_numpy(dtype=float)
    X_val_raw = val_df[ALL_FEATURES].to_numpy(dtype=float)
    X_test_raw = test_df[ALL_FEATURES].to_numpy(dtype=float)

    # 1. IsolationForest: -score_samples(x) equals 2^(-E(h(x))/c(n)) in [0, 1]
    iso = IsolationForest(
        n_estimators=200,
        max_samples=256,
        contamination="auto",
        random_state=cfg.seed,
        n_jobs=1,
    ).fit(X_train_raw)
    iso_val = -iso.score_samples(X_val_raw)
    iso_test = -iso.score_samples(X_test_raw)

    # 2. LocalOutlierFactor (strict novelty=True, fit ONLY on normal train)
    lof = LocalOutlierFactor(n_neighbors=25, novelty=True, n_jobs=1).fit(X_train_s)
    lof_val = -lof.score_samples(X_val_s)
    lof_test = -lof.score_samples(X_test_s)

    # 3. EllipticEnvelope (robust Mahalanobis covariance on scaled normal train)
    ee = EllipticEnvelope(support_fraction=0.90, contamination=0.01, random_state=cfg.seed).fit(X_train_s)
    ee_val = -ee.decision_function(X_val_s)
    ee_test = -ee.decision_function(X_test_s)

    # 4. Contextual Residual Detector (LightGBM trained on normal baseline context -> target metric)
    ctx = ContextualResidualDetector(seed=cfg.seed, n_folds=5).fit(train_df)
    ctx_val = ctx.anomaly_scores(val_df)
    ctx_test = ctx.anomaly_scores(test_df)

    # 5. Hybrid Detector (train-calibrated 99th-percentile tail scaling of LOF + Contextual Residual — no saturation)
    def _tail_scale(ref_normal: np.ndarray, eval_scores: np.ndarray) -> np.ndarray:
        q50 = float(np.percentile(ref_normal, 50))
        q99 = float(np.percentile(ref_normal, 99))
        return (eval_scores - q50) / max(q99 - q50, 1e-6)

    lof_tr = -lof.score_samples(X_train_s)
    ctx_tr = ctx.anomaly_scores(train_df)
    hyb_val = np.maximum(_tail_scale(lof_tr, lof_val), _tail_scale(ctx_tr, ctx_val))
    hyb_test = np.maximum(_tail_scale(lof_tr, lof_test), _tail_scale(ctx_tr, ctx_test))

    val_y = val_df["is_anomaly"].to_numpy(dtype=int)
    test_y = test_df["is_anomaly"].to_numpy(dtype=int)
    test_types = test_df["anomaly_type"].to_numpy()

    raw_detectors = {
        "IsolationForest": (iso_val, iso_test),
        "LOF (novelty=True)": (lof_val, lof_test),
        "EllipticEnvelope": (ee_val, ee_test),
        "Contextual Residual (LGBM)": (ctx_val, ctx_test),
        "Hybrid (LOF + Contextual)": (hyb_val, hyb_test),
    }

    results: dict[str, dict[str, Any]] = {}
    for name, (vs, ts) in raw_detectors.items():
        results[name] = evaluate_detector_on_locked_test(
            val_scores=vs,
            val_y=val_y,
            test_scores=ts,
            test_y=test_y,
            test_types=test_types,
            fpr_budget=cfg.fpr_budget,
            top_k=cfg.top_k,
        )

    total_rows = len(train_df) + len(val_df) + len(test_df)
    total_anoms = int(val_df["is_anomaly"].sum() + test_df["is_anomaly"].sum())

    return {
        "config": cfg.model_dump(),
        "split_audit": {
            "n_train": len(train_df),
            "n_val": len(val_df),
            "n_test": len(test_df),
            "total_rows": total_rows,
            "train_anomaly_count": int(train_df["is_anomaly"].sum()),
            "val_anomaly_count": int(val_df["is_anomaly"].sum()),
            "test_anomaly_count": int(test_df["is_anomaly"].sum()),
            "test_global_count": int(np.sum(test_types == "global")),
            "test_contextual_count": int(np.sum(test_types == "contextual")),
            "overall_anomaly_rate": round(total_anoms / total_rows, 4),
            "zero_leakage": zero_leakage,
        },
        "detectors": results,
    }


def build_anomaly_figure(
    benchmark: dict[str, Any], dpi: int = 110
) -> tuple[plt.Figure, tuple[plt.Axes, plt.Axes, plt.Axes]]:
    """Build 3-panel diagnostic figure: PR curves, Global vs Contextual recall, and Alert-Budget curve."""
    detectors = benchmark["detectors"]
    fpr_budget = benchmark["config"]["fpr_budget"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=dpi)
    ax_pr, ax_bar, ax_bud = axes

    colors = {
        "IsolationForest": "#2563eb",
        "LOF (novelty=True)": "#7c3aed",
        "EllipticEnvelope": "#d97706",
        "Contextual Residual (LGBM)": "#059669",
        "Hybrid (LOF + Contextual)": "#dc2626",
    }

    # Panel 1: Precision-Recall Curves on Locked Test
    for name, res in detectors.items():
        lw = 2.4 if "Hybrid" in name or "Contextual" in name else 1.7
        ax_pr.plot(
            res["pr_curve_recall"],
            res["pr_curve_precision"],
            label=f"{name} (AP={res['pr_auc']:.3f})",
            color=colors.get(name, "#334155"),
            linewidth=lw,
        )
    ax_pr.set_title("Locked Test PR Curves (Rare Anomalies)")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_xlim(0.0, 1.02)
    ax_pr.set_ylim(0.0, 1.05)
    ax_pr.legend(loc="lower left", fontsize=7.8, frameon=True)
    ax_pr.grid(alpha=0.25, linestyle="--")

    # Panel 2: Global vs Contextual Recall at Val-Calibrated FPR Budget
    short_names = ["IsoForest", "LOF", "EllipticEnv", "Ctx-LGBM", "Hybrid"]
    full_names = list(detectors.keys())
    global_recs = [detectors[k]["global_recall"] for k in full_names]
    ctx_recs = [detectors[k]["contextual_recall"] for k in full_names]
    x = np.arange(len(full_names))
    width = 0.36
    ax_bar.bar(x - width / 2, global_recs, width=width, label="Global Point Outliers", color="#3b82f6")
    ax_bar.bar(x + width / 2, ctx_recs, width=width, label="Contextual Anomalies", color="#10b981")
    ax_bar.set_title(f"Global vs Contextual Recall (@{fpr_budget:.0%} FPR Budget)")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(short_names, rotation=15, fontsize=8.5)
    ax_bar.set_ylabel("Test Recall")
    ax_bar.set_ylim(0.0, 1.12)
    ax_bar.legend(loc="upper left", fontsize=8.2, frameon=True)
    ax_bar.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel 3: Alert-Budget Operating Curve (Recall vs Normal FPR Budget)
    for name, res in detectors.items():
        lw = 2.4 if "Hybrid" in name or "Contextual" in name else 1.7
        ax_bud.plot(
            res["budget_fpr_grid"] * 100.0,
            res["budget_recall_curve"] * 100.0,
            label=name,
            color=colors.get(name, "#334155"),
            linewidth=lw,
        )
    ax_bud.axvline(fpr_budget * 100.0, color="#111827", linestyle=":", linewidth=1.6, label=f"Budget={fpr_budget:.0%} FPR")
    ax_bud.set_title("Alert-Budget Curve (Val-Calibrated -> Test)")
    ax_bud.set_xlabel("Val-Calibrated Normal FPR Budget (%)")
    ax_bud.set_ylabel("Locked Test Anomaly Recall (%)")
    ax_bud.set_ylim(0.0, 105.0)
    ax_bud.legend(loc="lower right", fontsize=7.6, frameon=True)
    ax_bud.grid(alpha=0.25, linestyle="--")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig, (ax_pr, ax_bar, ax_bud)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Station 13 Novelty-Split Anomaly Detection Benchmark")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to export diagnostic PNG figure")
    parser.add_argument("--dpi", type=int, default=110, help="DPI for exported diagnostic PNG")
    args = parser.parse_args(argv)

    bench = run_anomaly_benchmark()
    sa = bench["split_audit"]
    print(
        f"Split audit: train={sa['n_train']} (anoms={sa['train_anomaly_count']}), "
        f"val={sa['n_val']} (anoms={sa['val_anomaly_count']}), "
        f"test={sa['n_test']} (anoms={sa['test_anomaly_count']}: "
        f"{sa['test_global_count']} global + {sa['test_contextual_count']} contextual), "
        f"zero_leakage={sa['zero_leakage']}"
    )
    print(f"{'Detector':<28} {'PR-AUC':>8} {'P@25':>8} {'ValFPR':>8} {'TestFPR':>8} {'GlobalR':>8} {'CtxR':>8}")
    for name, m in bench["detectors"].items():
        print(
            f"{name:<28} {m['pr_auc']:>8.4f} {m['precision_at_k']:>8.4f} "
            f"{m['val_fpr']:>8.4f} {m['test_fpr']:>8.4f} {m['global_recall']:>8.4f} {m['contextual_recall']:>8.4f}"
        )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fig, _ = build_anomaly_figure(bench, dpi=args.dpi)
        try:
            fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
        finally:
            plt.close(fig)
        print(f"Saved diagnostic figure to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
