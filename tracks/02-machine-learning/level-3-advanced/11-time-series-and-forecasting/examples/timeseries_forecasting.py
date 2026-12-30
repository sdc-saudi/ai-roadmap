#!/usr/bin/env python3
"""Track 02 / Station 11: Multi-Series Time-Series Forecasting & Rolling-Origin Backtesting.

Implements a realistic 12-series x 240-day retail demand panel (2,880 rows) comparing:
1. Local SeasonalNaive baseline (m=7)
2. Local Additive Holt-Winters triple exponential smoothing
3. Global LightGBM point + probabilistic quantile forecasters (q10, q50, q90) with strictly
   causal shift(horizon) lag/rolling features, Fourier seasonality, and known-in-advance
   promo/holiday exogenous regressors.

Evaluates all models with true Hyndman MASE (in-sample seasonal naive scaling denominator),
sMAPE, and pinball quantile loss across expanding rolling-origin cutoffs, plus an automated
zero-future-leakage perturbation invariant audit.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.metrics import mean_absolute_error, mean_pinball_loss

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


class ForecastConfig(BaseModel):
    """Validated configuration contract for the multi-series forecasting benchmark."""

    model_config = ConfigDict(extra="forbid")

    n_series: int = Field(default=12, ge=4, le=50)
    n_days: int = Field(default=240, ge=120, le=1000)
    horizon: int = Field(default=14, ge=7, le=28)
    season_length: int = Field(default=7, ge=2, le=30)
    n_splits: int = Field(default=4, ge=2, le=8)
    seed: int = Field(default=42, ge=0)


def generate_retail_demand_panel(config: ForecastConfig | None = None) -> pd.DataFrame:
    """Generate a realistic 12 store-SKU daily retail demand panel (2,880 rows by default)."""
    cfg = config or ForecastConfig()
    rng = np.random.default_rng(cfg.seed)
    dates = pd.date_range("2025-01-01", periods=cfg.n_days, freq="D")

    weekly_pattern = np.array([0.0, -4.0, -3.0, 2.0, 12.0, 18.0, 10.0])
    # Shared national/seasonal holiday days known in advance
    holiday_days = {25, 58, 95, 130, 168, 205, 228}
    holiday_flag_base = np.array([1 if d in holiday_days else 0 for d in range(cfg.n_days)], dtype=int)

    frames: list[pd.DataFrame] = []
    for s_idx in range(cfg.n_series):
        base_level = 75.0 + 18.0 * (s_idx % 4) + 8.0 * (s_idx // 4)
        slope = 0.08 + 0.03 * (s_idx % 3)
        weekly_scale = 0.8 + 0.25 * (s_idx % 4)
        annual_amp = 10.0 + 2.5 * (s_idx % 3)
        phase = 0.35 * s_idx

        # Store-specific promotional calendar (known in advance, clustered in 3-day campaigns)
        promo_flag = np.zeros(cfg.n_days, dtype=int)
        p_day = 10 + (s_idx * 3) % 14
        while p_day < cfg.n_days:
            promo_flag[p_day : min(cfg.n_days, p_day + 3)] = 1
            p_day += 21 + int(rng.integers(0, 5))

        t = np.arange(cfg.n_days, dtype=float)
        trend = base_level + slope * t
        weekly = weekly_scale * weekly_pattern[np.arange(cfg.n_days) % cfg.season_length]
        annual = annual_amp * np.sin(2.0 * np.pi * t / 365.25 + phase)
        promo_lift = promo_flag * (0.28 * base_level)
        holiday_lift = holiday_flag_base * (0.22 * base_level)

        # Mild AR(1) autocorrelated residuals so lags carry genuine signal
        eps = np.zeros(cfg.n_days, dtype=float)
        innov = rng.normal(0.0, 2.8 + 0.02 * base_level, size=cfg.n_days)
        for i in range(cfg.n_days):
            eps[i] = (0.45 * eps[i - 1] if i > 0 else 0.0) + innov[i]

        y = np.maximum(5.0, trend + weekly + annual + promo_lift + holiday_lift + eps)
        frames.append(
            pd.DataFrame(
                {
                    "series_id": f"SKU_{s_idx:02d}",
                    "store_idx": s_idx,
                    "date": dates,
                    "t": np.arange(cfg.n_days, dtype=int),
                    "promo_flag": promo_flag,
                    "holiday_flag": holiday_flag_base,
                    "y": np.round(y, 3),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def hyndman_mase(
    y_train: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    season_length: int = 7,
) -> float:
    """Compute true Hyndman & Koehler (2006) MASE scaled by in-sample seasonal naive MAE."""
    tr = np.asarray(y_train, dtype=float)
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if tr.shape[0] <= season_length:
        raise ValueError("y_train length must exceed season_length for Hyndman MASE.")
    in_sample_scale = float(np.mean(np.abs(tr[season_length:] - tr[:-season_length])))
    if in_sample_scale <= 1e-12:
        raise ValueError("In-sample seasonal naive scale is zero.")
    forecast_mae = float(mean_absolute_error(yt, yp))
    return float(forecast_mae / in_sample_scale)


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute symmetric Mean Absolute Percentage Error (sMAPE) in percentage points (0..200)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    denom = np.maximum(np.abs(yt) + np.abs(yp), 1e-9)
    return float(100.0 * np.mean(2.0 * np.abs(yt - yp) / denom))


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    """Compute quantile pinball loss matching scikit-learn mean_pinball_loss."""
    return float(mean_pinball_loss(y_true, y_pred, alpha=quantile))


def rolling_origin_cutoffs(
    n_days: int, horizon: int = 14, n_splits: int = 4
) -> list[int]:
    """Return expanding rolling-origin train end cutoffs (exclusive) with non-overlapping horizons."""
    first_cutoff = n_days - n_splits * horizon
    if first_cutoff < 90:
        raise ValueError("Insufficient history for requested rolling-origin splits and horizon.")
    return [first_cutoff + k * horizon for k in range(n_splits)]


def seasonal_naive_forecast(
    y_train: np.ndarray, horizon: int, season_length: int = 7
) -> np.ndarray:
    """Repeat the last full seasonal cycle from the training history."""
    tr = np.asarray(y_train, dtype=float)
    return np.array(
        [tr[-season_length + (h % season_length)] for h in range(horizon)], dtype=float
    )


def holt_winters_additive_forecast(
    y_train: np.ndarray,
    horizon: int,
    season_length: int = 7,
    alpha: float = 0.25,
    beta: float = 0.05,
    gamma: float = 0.25,
) -> np.ndarray:
    """Additive Holt-Winters triple exponential smoothing (level + trend + seasonality)."""
    tr = np.asarray(y_train, dtype=float)
    if tr.shape[0] < 2 * season_length:
        raise ValueError("Holt-Winters requires at least two complete seasons of training data.")
    level = float(np.mean(tr[:season_length]))
    trend = float((np.mean(tr[season_length : 2 * season_length]) - level) / season_length)
    seasonals = [float(tr[i] - level) for i in range(season_length)]

    for i in range(season_length, tr.shape[0]):
        y_t = float(tr[i])
        s_idx = i % season_length
        prev_level = level
        level = alpha * (y_t - seasonals[s_idx]) + (1.0 - alpha) * (level + trend)
        trend = beta * (level - prev_level) + (1.0 - beta) * trend
        seasonals[s_idx] = gamma * (y_t - level) + (1.0 - gamma) * seasonals[s_idx]

    return np.array(
        [level + (h + 1) * trend + seasonals[(tr.shape[0] + h) % season_length] for h in range(horizon)],
        dtype=float,
    )


CAUSAL_FEATURE_COLS = [
    "store_idx",
    "t_norm",
    "dow",
    "sin_week",
    "cos_week",
    "sin_year",
    "cos_year",
    "promo_flag",
    "holiday_flag",
    "lag_h",
    "lag_h1",
    "lag_h7",
    "lag_h14",
    "roll_mean_7",
    "roll_std_7",
    "roll_mean_28",
]


def build_causal_panel_features(
    panel: pd.DataFrame, horizon: int = 14, season_length: int = 7
) -> pd.DataFrame:
    """Build strictly causal lag, rolling, Fourier, and known-in-advance exogenous features.

    Every target-derived feature is shifted by at least `horizon` days so that predicting any day
    in (cutoff, cutoff + horizon] uses ONLY targets observed at or before `cutoff`.
    """
    df = panel.sort_values(["series_id", "t"]).copy()
    grp = df.groupby("series_id", sort=False)["y"]

    base_shifted = grp.shift(horizon)
    df["lag_h"] = base_shifted
    df["lag_h1"] = grp.shift(horizon + 1)
    df["lag_h7"] = grp.shift(horizon + season_length)
    df["lag_h14"] = grp.shift(horizon + 2 * season_length)

    # Rolling windows computed strictly on shift(horizon) series (zero future lookahead)
    df["roll_mean_7"] = (
        df.assign(_base=base_shifted)
        .groupby("series_id", sort=False)["_base"]
        .transform(lambda s: s.rolling(7, min_periods=7).mean())
    )
    df["roll_std_7"] = (
        df.assign(_base=base_shifted)
        .groupby("series_id", sort=False)["_base"]
        .transform(lambda s: s.rolling(7, min_periods=7).std(ddof=0))
    )
    df["roll_mean_28"] = (
        df.assign(_base=base_shifted)
        .groupby("series_id", sort=False)["_base"]
        .transform(lambda s: s.rolling(28, min_periods=14).mean())
    )

    # Known-in-advance calendar and Fourier features
    t_arr = df["t"].to_numpy(dtype=float)
    df["t_norm"] = t_arr / 365.25
    df["dow"] = (df["t"] % season_length).astype(int)
    df["sin_week"] = np.sin(2.0 * np.pi * t_arr / float(season_length))
    df["cos_week"] = np.cos(2.0 * np.pi * t_arr / float(season_length))
    df["sin_year"] = np.sin(2.0 * np.pi * t_arr / 365.25)
    df["cos_year"] = np.cos(2.0 * np.pi * t_arr / 365.25)
    return df


def audit_zero_future_leakage(
    panel: pd.DataFrame, cutoff_t: int, horizon: int = 14, season_length: int = 7
) -> dict[str, Any]:
    """Perturb all future targets (t >= cutoff_t) by +10,000 and verify feature invariance."""
    clean_feats = build_causal_panel_features(panel, horizon=horizon, season_length=season_length)
    perturbed_panel = panel.copy()
    perturbed_panel.loc[perturbed_panel["t"] >= cutoff_t, "y"] += 10_000.0
    pert_feats = build_causal_panel_features(perturbed_panel, horizon=horizon, season_length=season_length)

    eval_mask = (clean_feats["t"] < cutoff_t + horizon) & clean_feats[CAUSAL_FEATURE_COLS].notna().all(axis=1)
    a = clean_feats.loc[eval_mask, CAUSAL_FEATURE_COLS].to_numpy(dtype=float)
    b = pert_feats.loc[eval_mask, CAUSAL_FEATURE_COLS].to_numpy(dtype=float)
    max_diff = float(np.max(np.abs(a - b)))
    return {
        "cutoff_t": int(cutoff_t),
        "checked_rows": int(eval_mask.sum()),
        "max_abs_feature_diff": max_diff,
        "zero_leakage_verified": max_diff == 0.0,
    }


def run_global_forecasting_benchmark(
    config: ForecastConfig | None = None,
) -> dict[str, Any]:
    """Run expanding rolling-origin backtesting across 12 retail series."""
    cfg = config or ForecastConfig()
    panel = generate_retail_demand_panel(cfg)
    feats = build_causal_panel_features(panel, horizon=cfg.horizon, season_length=cfg.season_length)
    cutoffs = rolling_origin_cutoffs(cfg.n_days, horizon=cfg.horizon, n_splits=cfg.n_splits)

    leakage_audit = audit_zero_future_leakage(
        panel, cutoff_t=cutoffs[-1], horizon=cfg.horizon, season_length=cfg.season_length
    )

    fold_records: list[dict[str, Any]] = []
    per_series_mase: dict[str, dict[str, list[float]]] = {
        m: {f"SKU_{i:02d}": [] for i in range(cfg.n_series)}
        for m in ("SeasonalNaive", "HoltWinters", "GlobalLightGBM")
    }
    pinball_totals: dict[str, list[float]] = {"q10": [], "q50": [], "q90": [], "naive_q10": [], "naive_q90": []}
    interval_hits: list[float] = []

    last_fold_demo: dict[str, Any] = {}

    for fold_idx, cutoff in enumerate(cutoffs):
        train_df = feats[(feats["t"] < cutoff) & feats[CAUSAL_FEATURE_COLS].notna().all(axis=1)]
        test_df = feats[(feats["t"] >= cutoff) & (feats["t"] < cutoff + cfg.horizon)].copy()

        X_tr = train_df[CAUSAL_FEATURE_COLS]
        y_tr = train_df["y"].to_numpy(dtype=float)
        X_te = test_df[CAUSAL_FEATURE_COLS]

        # Global LightGBM point + quantile models (CPU-safe, deterministic, single-threaded)
        point_model = lgb.LGBMRegressor(
            n_estimators=150,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=15,
            random_state=cfg.seed + fold_idx,
            n_jobs=1,
            verbose=-1,
        )
        point_model.fit(X_tr, y_tr)
        test_df["pred_lgb"] = point_model.predict(X_te)

        for q_name, q_alpha in (("q10", 0.10), ("q50", 0.50), ("q90", 0.90)):
            q_model = lgb.LGBMRegressor(
                objective="quantile",
                alpha=q_alpha,
                n_estimators=100,
                learning_rate=0.05,
                num_leaves=15,
                min_child_samples=25,
                reg_lambda=2.0,
                random_state=cfg.seed + fold_idx,
                n_jobs=1,
                verbose=-1,
            )
            q_model.fit(X_tr, y_tr)
            test_df[f"pred_{q_name}"] = q_model.predict(X_te)

        # Enforce non-crossing quantiles cleanly
        q_stack = np.sort(
            np.column_stack([test_df["pred_q10"], test_df["pred_q50"], test_df["pred_q90"]]),
            axis=1,
        )
        test_df["pred_q10"] = q_stack[:, 0]
        test_df["pred_q50"] = q_stack[:, 1]
        test_df["pred_q90"] = q_stack[:, 2]

        fold_mase: dict[str, list[float]] = {"SeasonalNaive": [], "HoltWinters": [], "GlobalLightGBM": []}
        fold_smape: dict[str, list[float]] = {"SeasonalNaive": [], "HoltWinters": [], "GlobalLightGBM": []}
        fold_mae: dict[str, list[float]] = {"SeasonalNaive": [], "HoltWinters": [], "GlobalLightGBM": []}

        for sid, s_test in test_df.groupby("series_id", sort=True):
            s_hist = panel[(panel["series_id"] == sid) & (panel["t"] < cutoff)].sort_values("t")["y"].to_numpy(dtype=float)
            s_test = s_test.sort_values("t")
            y_true = s_test["y"].to_numpy(dtype=float)

            pred_sn = seasonal_naive_forecast(s_hist, cfg.horizon, cfg.season_length)
            pred_hw = holt_winters_additive_forecast(s_hist, cfg.horizon, cfg.season_length)
            pred_lgb = s_test["pred_lgb"].to_numpy(dtype=float)
            q10 = s_test["pred_q10"].to_numpy(dtype=float)
            q50 = s_test["pred_q50"].to_numpy(dtype=float)
            q90 = s_test["pred_q90"].to_numpy(dtype=float)

            for m_name, y_hat in (
                ("SeasonalNaive", pred_sn),
                ("HoltWinters", pred_hw),
                ("GlobalLightGBM", pred_lgb),
            ):
                m_val = hyndman_mase(s_hist, y_true, y_hat, cfg.season_length)
                fold_mase[m_name].append(m_val)
                fold_smape[m_name].append(smape(y_true, y_hat))
                fold_mae[m_name].append(float(mean_absolute_error(y_true, y_hat)))
                per_series_mase[m_name][sid].append(m_val)

            # Probabilistic metrics: pinball loss vs naive Gaussian band around SeasonalNaive
            in_sample_std = float(np.std(s_hist[cfg.season_length :] - s_hist[: -cfg.season_length]))
            pinball_totals["q10"].append(pinball_loss(y_true, q10, 0.10))
            pinball_totals["q50"].append(pinball_loss(y_true, q50, 0.50))
            pinball_totals["q90"].append(pinball_loss(y_true, q90, 0.90))
            pinball_totals["naive_q10"].append(pinball_loss(y_true, pred_sn - 1.2816 * in_sample_std, 0.10))
            pinball_totals["naive_q90"].append(pinball_loss(y_true, pred_sn + 1.2816 * in_sample_std, 0.90))
            interval_hits.extend(((y_true >= q10) & (y_true <= q90)).astype(float).tolist())

            if fold_idx == len(cutoffs) - 1 and sid == "SKU_00":
                last_fold_demo = {
                    "series_id": sid,
                    "hist_t": np.arange(cutoff - 42, cutoff),
                    "hist_y": s_hist[-42:],
                    "test_t": s_test["t"].to_numpy(dtype=int),
                    "y_true": y_true,
                    "pred_sn": pred_sn,
                    "pred_hw": pred_hw,
                    "pred_lgb": pred_lgb,
                    "q10": q10,
                    "q50": q50,
                    "q90": q90,
                }

        fold_records.append(
            {
                "fold": fold_idx + 1,
                "cutoff_t": int(cutoff),
                "SeasonalNaive_mase": round(float(np.mean(fold_mase["SeasonalNaive"])), 4),
                "HoltWinters_mase": round(float(np.mean(fold_mase["HoltWinters"])), 4),
                "GlobalLightGBM_mase": round(float(np.mean(fold_mase["GlobalLightGBM"])), 4),
                "SeasonalNaive_smape": round(float(np.mean(fold_smape["SeasonalNaive"])), 4),
                "HoltWinters_smape": round(float(np.mean(fold_smape["HoltWinters"])), 4),
                "GlobalLightGBM_smape": round(float(np.mean(fold_smape["GlobalLightGBM"])), 4),
                "GlobalLightGBM_mae": round(float(np.mean(fold_mae["GlobalLightGBM"])), 4),
            }
        )

    summary_models: dict[str, dict[str, float]] = {}
    for m_name in ("SeasonalNaive", "HoltWinters", "GlobalLightGBM"):
        summary_models[m_name] = {
            "mean_mase": round(float(np.mean([f[f"{m_name}_mase"] for f in fold_records])), 4),
            "mean_smape": round(float(np.mean([f[f"{m_name}_smape"] for f in fold_records])), 4),
        }

    per_series_avg = {
        m_name: {sid: round(float(np.mean(vals)), 4) for sid, vals in sdict.items()}
        for m_name, sdict in per_series_mase.items()
    }

    # Explicit contrast showing true Hyndman MASE != out-of-sample RelMAE
    rel_mae_sn = 1.0
    hyndman_sn_mase = summary_models["SeasonalNaive"]["mean_mase"]

    return {
        "config": cfg.model_dump(),
        "panel_summary": {
            "n_rows": int(len(panel)),
            "n_series": int(panel["series_id"].nunique()),
            "n_days": int(panel["t"].nunique()),
            "cutoffs": cutoffs,
        },
        "leakage_audit": leakage_audit,
        "models": summary_models,
        "mase_vs_relmae_audit": {
            "seasonal_naive_relmae": rel_mae_sn,
            "seasonal_naive_hyndman_mase": hyndman_sn_mase,
            "differs_from_relmae": abs(hyndman_sn_mase - rel_mae_sn) > 1e-3,
        },
        "probabilistic": {
            "pinball_q10": round(float(np.mean(pinball_totals["q10"])), 4),
            "pinball_q50": round(float(np.mean(pinball_totals["q50"])), 4),
            "pinball_q90": round(float(np.mean(pinball_totals["q90"])), 4),
            "mean_pinball_lgb": round(
                float(np.mean(pinball_totals["q10"] + pinball_totals["q90"])), 4
            ),
            "mean_pinball_naive": round(
                float(np.mean(pinball_totals["naive_q10"] + pinball_totals["naive_q90"])), 4
            ),
            "interval_80_coverage": round(float(np.mean(interval_hits)), 4),
        },
        "folds": fold_records,
        "per_series_mase": per_series_avg,
        "last_fold_demo": last_fold_demo,
    }


def build_forecasting_figure(results: dict[str, Any], dpi: int = 110) -> tuple[Any, Any]:
    """Build 3-panel multi-series forecasting & rolling-origin MASE diagnostic figure."""
    demo = results["last_fold_demo"]
    folds = results["folds"]
    ps = results["per_series_mase"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=dpi)
    ax_fan, ax_folds, ax_series = axes

    # Panel 1: Representative SKU Actual vs Global LightGBM + q10-q90 interval fan
    ax_fan.plot(demo["hist_t"], demo["hist_y"], color="#6B7280", linewidth=1.4, label="History")
    ax_fan.plot(demo["test_t"], demo["y_true"], color="#111827", linewidth=2.2, marker="o", markersize=3.5, label="Actual")
    ax_fan.plot(demo["test_t"], demo["pred_sn"], color="#DC2626", linestyle=":", linewidth=1.6, label="SeasonalNaive")
    ax_fan.plot(demo["test_t"], demo["pred_hw"], color="#D97706", linestyle="--", linewidth=1.6, label="Holt-Winters")
    ax_fan.plot(demo["test_t"], demo["pred_lgb"], color="#145A46", linewidth=2.3, label="Global LightGBM")
    ax_fan.fill_between(
        demo["test_t"], demo["q10"], demo["q90"], color="#145A46", alpha=0.22, label="q10–q90 Interval (80%)"
    )
    ax_fan.axvline(demo["test_t"][0] - 0.5, color="#374151", linestyle="-.", linewidth=1.1)
    ax_fan.set_title(f"1. {demo['series_id']}: Forecast & q10–q90 Interval Fan", fontsize=10.5, fontweight="bold")
    ax_fan.set_xlabel("Day Index (t)")
    ax_fan.set_ylabel("Daily Demand Units")
    ax_fan.legend(frameon=False, fontsize=7.8, loc="upper left")
    ax_fan.grid(alpha=0.25, linestyle=":")

    # Panel 2: Rolling-Origin Backtest Folds (True Hyndman MASE)
    fold_labels = [f"Fold {f['fold']}\n(t={f['cutoff_t']})" for f in folds]
    x_f = np.arange(len(folds))
    ax_folds.plot(
        x_f, [f["SeasonalNaive_mase"] for f in folds], marker="s", color="#DC2626", linewidth=2.0, label="SeasonalNaive"
    )
    ax_folds.plot(
        x_f, [f["HoltWinters_mase"] for f in folds], marker="^", color="#D97706", linewidth=2.0, label="Holt-Winters"
    )
    ax_folds.plot(
        x_f, [f["GlobalLightGBM_mase"] for f in folds], marker="o", color="#145A46", linewidth=2.4, label="Global LightGBM"
    )
    ax_folds.axhline(1.0, color="#111827", linestyle="--", linewidth=1.3, label="In-Sample Naive Scale (1.0)")
    ax_folds.set_xticks(x_f)
    ax_folds.set_xticklabels(fold_labels, fontsize=8.5)
    ax_folds.set_title("2. Rolling-Origin Backtesting (Hyndman MASE)", fontsize=10.5, fontweight="bold")
    ax_folds.set_ylabel("Mean Hyndman MASE (Lower = Better)")
    ax_folds.legend(frameon=False, fontsize=8.2, loc="upper right")
    ax_folds.grid(alpha=0.25, linestyle=":")

    # Panel 3: Per-Series Hyndman MASE across all 12 Store-SKU Series
    sids = sorted(ps["GlobalLightGBM"].keys())
    x_s = np.arange(len(sids))
    w_bar = 0.28
    ax_series.bar(x_s - w_bar, [ps["SeasonalNaive"][s] for s in sids], width=w_bar, color="#DC2626", alpha=0.8, label="SeasonalNaive")
    ax_series.bar(x_s, [ps["HoltWinters"][s] for s in sids], width=w_bar, color="#D97706", alpha=0.85, label="Holt-Winters")
    ax_series.bar(x_s + w_bar, [ps["GlobalLightGBM"][s] for s in sids], width=w_bar, color="#145A46", alpha=0.95, label="Global LightGBM")
    ax_series.axhline(1.0, color="#111827", linestyle="--", linewidth=1.2)
    ax_series.set_xticks(x_s)
    ax_series.set_xticklabels([s.replace("SKU_", "S") for s in sids], fontsize=8.0)
    ax_series.set_title("3. Per-Series Hyndman MASE (12 Store-SKUs)", fontsize=10.5, fontweight="bold")
    ax_series.set_xlabel("Store-SKU Series")
    ax_series.set_ylabel("Mean Hyndman MASE")
    ax_series.legend(frameon=False, fontsize=8.0, loc="upper right")
    ax_series.grid(axis="y", alpha=0.25, linestyle=":")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig, axes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Multi-Series Global ML Forecasting & Rolling-Origin Backtest")
    parser.add_argument("--out", type=Path, default=None, help="Optional PNG output path for diagnostic figure")
    parser.add_argument("--dpi", type=int, default=110, help="Output PNG DPI (default: 110)")
    args = parser.parse_args(argv)

    res = run_global_forecasting_benchmark()
    ps = res["panel_summary"]
    la = res["leakage_audit"]
    prob = res["probabilistic"]

    print(
        f"Retail Panel: {ps['n_series']} series x {ps['n_days']} days = {ps['n_rows']} rows | "
        f"Cutoffs={ps['cutoffs']} | Zero-Leakage={la['zero_leakage_verified']}"
    )
    for m_name, metrics in res["models"].items():
        print(f"  {m_name:<15} -> Hyndman MASE={metrics['mean_mase']:.4f} | sMAPE={metrics['mean_smape']:.2f}%")
    print(
        f"Probabilistic LightGBM -> Pinball(q10/q50/q90)=({prob['pinball_q10']:.3f}, "
        f"{prob['pinball_q50']:.3f}, {prob['pinball_q90']:.3f}) | "
        f"80% Interval Coverage={prob['interval_80_coverage']:.2%}"
    )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fig, _ = build_forecasting_figure(res, dpi=args.dpi)
        try:
            fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
        finally:
            plt.close(fig)
        print(f"Saved forecasting diagnostics figure to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
