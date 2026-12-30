"""Multi-series daily demand forecasting benchmark with Hyndman MASE, sMAPE, and MAPIE v1 CQR."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from mapie.regression import ConformalizedQuantileRegressor
from pydantic import BaseModel, ConfigDict, Field
from sklearn.metrics import mean_absolute_error

CAUSAL_FEATURE_COLS = [
    "series_idx",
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


class ForecastingBenchConfig(BaseModel):
    """Strict configuration contract for the multi-series forecasting benchmark."""

    model_config = ConfigDict(extra="forbid")

    n_series: int = Field(default=8, ge=4, le=32)
    n_days: int = Field(default=210, ge=140, le=730)
    horizon: int = Field(default=14, ge=7, le=28)
    season_length: int = Field(default=7, ge=2, le=30)
    n_splits: int = Field(default=3, ge=2, le=6)
    cqr_confidence: float = Field(default=0.80, ge=0.50, le=0.95)
    seed: int = Field(default=42, ge=0)


class ForecastingFoldSummary(BaseModel):
    """Per-fold rolling-origin metrics comparing SeasonalNaive against Global LightGBM."""

    model_config = ConfigDict(extra="forbid")

    fold: int
    cutoff_t: int
    seasonal_naive_mase: float
    global_lgbm_mase: float
    seasonal_naive_smape: float
    global_lgbm_smape: float


class ForecastingBenchResult(BaseModel):
    """Validated forecasting benchmark output including Hyndman MASE, sMAPE, and MAPIE CQR."""

    model_config = ConfigDict(extra="forbid")

    n_series: int
    n_days: int
    n_rows: int
    horizon: int
    cutoffs: list[int]
    zero_leakage_verified: bool
    max_abs_leakage_diff: float
    seasonal_naive_mean_mase: float
    global_lgbm_mean_mase: float
    seasonal_naive_mean_smape: float
    global_lgbm_mean_smape: float
    cqr_confidence_level: float
    cqr_empirical_coverage: float
    cqr_mean_interval_width: float
    cqr_non_crossing_verified: bool
    cqr_cal_rows: int
    cqr_test_rows: int
    folds: list[ForecastingFoldSummary]


def generate_demand_panel(config: ForecastingBenchConfig | None = None) -> pd.DataFrame:
    """Generate a deterministic multi-series daily retail demand panel (8 series x 210 days)."""
    cfg = config or ForecastingBenchConfig()
    rng = np.random.default_rng(cfg.seed)
    dates = pd.date_range("2025-01-01", periods=cfg.n_days, freq="D")

    weekly_pattern = np.array([0.0, -4.5, -3.0, 2.0, 11.5, 17.5, 9.5])
    holiday_days = {22, 54, 92, 128, 165, 198}
    holiday_flag_base = np.array([1 if d in holiday_days else 0 for d in range(cfg.n_days)], dtype=int)

    frames: list[pd.DataFrame] = []
    for s_idx in range(cfg.n_series):
        base_level = 80.0 + 20.0 * (s_idx % 4) + 12.0 * (s_idx // 4)
        slope = 0.09 + 0.03 * (s_idx % 3)
        weekly_scale = 0.85 + 0.25 * (s_idx % 4)
        annual_amp = 9.0 + 2.5 * (s_idx % 3)
        phase = 0.40 * s_idx

        promo_flag = np.zeros(cfg.n_days, dtype=int)
        p_day = 12 + (s_idx * 4) % 15
        while p_day < cfg.n_days:
            promo_flag[p_day : min(cfg.n_days, p_day + 3)] = 1
            p_day += 20 + int(rng.integers(0, 5))

        t = np.arange(cfg.n_days, dtype=float)
        trend = base_level + slope * t
        weekly = weekly_scale * weekly_pattern[np.arange(cfg.n_days) % cfg.season_length]
        annual = annual_amp * np.sin(2.0 * np.pi * t / 365.25 + phase)
        promo_lift = promo_flag * (0.30 * base_level)
        holiday_lift = holiday_flag_base * (0.24 * base_level)

        # Mild heteroscedastic AR(1) residuals (promo days carry wider demand variance)
        noise_scale = (2.4 + 0.018 * base_level) * (1.0 + 0.55 * promo_flag)
        eps = np.zeros(cfg.n_days, dtype=float)
        innov = rng.normal(0.0, noise_scale)
        for i in range(cfg.n_days):
            eps[i] = (0.42 * eps[i - 1] if i > 0 else 0.0) + innov[i]

        y = np.maximum(5.0, trend + weekly + annual + promo_lift + holiday_lift + eps)
        frames.append(
            pd.DataFrame(
                {
                    "series_id": f"SKU_{s_idx:02d}",
                    "series_idx": s_idx,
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
        raise ValueError("In-sample seasonal naive scale must be strictly positive.")
    return float(mean_absolute_error(yt, yp) / in_sample_scale)


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute symmetric Mean Absolute Percentage Error (sMAPE) in percentage points."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    denom = np.maximum(np.abs(yt) + np.abs(yp), 1e-9)
    return float(100.0 * np.mean(2.0 * np.abs(yt - yp) / denom))


def seasonal_naive_forecast(
    y_train: np.ndarray, horizon: int, season_length: int = 7
) -> np.ndarray:
    """Repeat the last full seasonal cycle from training history."""
    tr = np.asarray(y_train, dtype=float)
    return np.array(
        [tr[-season_length + (h % season_length)] for h in range(horizon)], dtype=float
    )


def rolling_origin_cutoffs(n_days: int, horizon: int = 14, n_splits: int = 3) -> list[int]:
    """Return expanding rolling-origin train end cutoffs (exclusive) with non-overlapping horizons."""
    first_cutoff = n_days - n_splits * horizon
    if first_cutoff < 90:
        raise ValueError("Insufficient history for requested rolling-origin splits and horizon.")
    return [first_cutoff + k * horizon for k in range(n_splits)]


def build_causal_panel_features(
    panel: pd.DataFrame, horizon: int = 14, season_length: int = 7
) -> pd.DataFrame:
    """Build strictly causal shift(horizon) lags, rolling stats, Fourier, and calendar features."""
    df = panel.sort_values(["series_id", "t"]).copy()
    grp = df.groupby("series_id", sort=False)["y"]

    base_shifted = grp.shift(horizon)
    df["lag_h"] = base_shifted
    df["lag_h1"] = grp.shift(horizon + 1)
    df["lag_h7"] = grp.shift(horizon + season_length)
    df["lag_h14"] = grp.shift(horizon + 2 * season_length)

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
) -> tuple[bool, float]:
    """Perturb all future targets (t >= cutoff_t) by +10,000 and verify feature invariance."""
    clean_feats = build_causal_panel_features(panel, horizon=horizon, season_length=season_length)
    perturbed = panel.copy()
    perturbed.loc[perturbed["t"] >= cutoff_t, "y"] += 10_000.0
    pert_feats = build_causal_panel_features(perturbed, horizon=horizon, season_length=season_length)

    eval_mask = (clean_feats["t"] < cutoff_t + horizon) & clean_feats[CAUSAL_FEATURE_COLS].notna().all(axis=1)
    a = clean_feats.loc[eval_mask, CAUSAL_FEATURE_COLS].to_numpy(dtype=float)
    b = pert_feats.loc[eval_mask, CAUSAL_FEATURE_COLS].to_numpy(dtype=float)
    max_diff = float(np.max(np.abs(a - b)))
    return max_diff == 0.0, max_diff


def run_forecasting_benchmark(
    config: ForecastingBenchConfig | None = None,
) -> ForecastingBenchResult:
    """Run expanding rolling-origin Global LightGBM benchmark + MAPIE v1 CQR intervals."""
    cfg = config or ForecastingBenchConfig()
    panel = generate_demand_panel(cfg)
    feats = build_causal_panel_features(panel, horizon=cfg.horizon, season_length=cfg.season_length)
    cutoffs = rolling_origin_cutoffs(cfg.n_days, horizon=cfg.horizon, n_splits=cfg.n_splits)

    zero_leakage, max_leak_diff = audit_zero_future_leakage(
        panel, cutoff_t=cutoffs[-1], horizon=cfg.horizon, season_length=cfg.season_length
    )

    folds: list[ForecastingFoldSummary] = []
    for fold_idx, cutoff in enumerate(cutoffs):
        tr_df = feats[(feats["t"] < cutoff) & feats[CAUSAL_FEATURE_COLS].notna().all(axis=1)]
        te_df = feats[(feats["t"] >= cutoff) & (feats["t"] < cutoff + cfg.horizon)].copy()

        model = lgb.LGBMRegressor(
            n_estimators=140,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=15,
            random_state=cfg.seed + fold_idx,
            n_jobs=1,
            verbose=-1,
        )
        model.fit(tr_df[CAUSAL_FEATURE_COLS], tr_df["y"].to_numpy(dtype=float))
        te_df["pred_lgb"] = model.predict(te_df[CAUSAL_FEATURE_COLS])

        sn_mases: list[float] = []
        lgb_mases: list[float] = []
        sn_smapes: list[float] = []
        lgb_smapes: list[float] = []

        for sid, s_te in te_df.groupby("series_id", sort=True):
            s_hist = (
                panel[(panel["series_id"] == sid) & (panel["t"] < cutoff)]
                .sort_values("t")["y"]
                .to_numpy(dtype=float)
            )
            s_te = s_te.sort_values("t")
            y_true = s_te["y"].to_numpy(dtype=float)
            y_sn = seasonal_naive_forecast(s_hist, cfg.horizon, cfg.season_length)
            y_lgb = s_te["pred_lgb"].to_numpy(dtype=float)

            sn_mases.append(hyndman_mase(s_hist, y_true, y_sn, cfg.season_length))
            lgb_mases.append(hyndman_mase(s_hist, y_true, y_lgb, cfg.season_length))
            sn_smapes.append(smape(y_true, y_sn))
            lgb_smapes.append(smape(y_true, y_lgb))

        folds.append(
            ForecastingFoldSummary(
                fold=fold_idx + 1,
                cutoff_t=int(cutoff),
                seasonal_naive_mase=round(float(np.mean(sn_mases)), 4),
                global_lgbm_mase=round(float(np.mean(lgb_mases)), 4),
                seasonal_naive_smape=round(float(np.mean(sn_smapes)), 4),
                global_lgbm_smape=round(float(np.mean(lgb_smapes)), 4),
            )
        )

    # Strictly temporal Conformalized Quantile Regression (MAPIE v1) on the final holdout horizon:
    # train on t < cal_start, conformalize on cal_start <= t < final_cutoff, evaluate on final_cutoff <= t < n_days
    final_cutoff = cutoffs[-1]
    cal_days = 2 * cfg.horizon
    cal_start = final_cutoff - cal_days
    valid_feats = feats[feats[CAUSAL_FEATURE_COLS].notna().all(axis=1)]

    cqr_tr = valid_feats[valid_feats["t"] < cal_start]
    cqr_cal = valid_feats[(valid_feats["t"] >= cal_start) & (valid_feats["t"] < final_cutoff)]
    cqr_te = valid_feats[(valid_feats["t"] >= final_cutoff) & (valid_feats["t"] < final_cutoff + cfg.horizon)]

    X_cqr_tr = cqr_tr[CAUSAL_FEATURE_COLS].to_numpy(dtype=float)
    y_cqr_tr = cqr_tr["y"].to_numpy(dtype=float)
    X_cqr_cal = cqr_cal[CAUSAL_FEATURE_COLS].to_numpy(dtype=float)
    y_cqr_cal = cqr_cal["y"].to_numpy(dtype=float)
    X_cqr_te = cqr_te[CAUSAL_FEATURE_COLS].to_numpy(dtype=float)
    y_cqr_te = cqr_te["y"].to_numpy(dtype=float)

    cqr = ConformalizedQuantileRegressor(
        estimator=lgb.LGBMRegressor(
            objective="quantile",
            alpha=0.5,
            n_estimators=120,
            learning_rate=0.05,
            num_leaves=23,
            max_depth=6,
            min_child_samples=20,
            random_state=cfg.seed,
            n_jobs=1,
            verbose=-1,
        ),
        confidence_level=cfg.cqr_confidence,
        prefit=False,
    )
    cqr.fit(X_cqr_tr, y_cqr_tr)
    cqr.conformalize(X_cqr_cal, y_cqr_cal)
    _, y_pis = cqr.predict_interval(X_cqr_te)
    lo = y_pis[:, 0, 0]
    hi = y_pis[:, 1, 0]

    non_crossing = bool(np.all(lo <= hi))
    empirical_cov = float(np.mean((y_cqr_te >= lo) & (y_cqr_te <= hi)))
    mean_width = float(np.mean(hi - lo))

    return ForecastingBenchResult(
        n_series=cfg.n_series,
        n_days=cfg.n_days,
        n_rows=int(len(panel)),
        horizon=cfg.horizon,
        cutoffs=cutoffs,
        zero_leakage_verified=zero_leakage,
        max_abs_leakage_diff=max_leak_diff,
        seasonal_naive_mean_mase=round(float(np.mean([f.seasonal_naive_mase for f in folds])), 4),
        global_lgbm_mean_mase=round(float(np.mean([f.global_lgbm_mase for f in folds])), 4),
        seasonal_naive_mean_smape=round(float(np.mean([f.seasonal_naive_smape for f in folds])), 4),
        global_lgbm_mean_smape=round(float(np.mean([f.global_lgbm_smape for f in folds])), 4),
        cqr_confidence_level=cfg.cqr_confidence,
        cqr_empirical_coverage=round(empirical_cov, 4),
        cqr_mean_interval_width=round(mean_width, 4),
        cqr_non_crossing_verified=non_crossing,
        cqr_cal_rows=int(len(cqr_cal)),
        cqr_test_rows=int(len(cqr_te)),
        folds=folds,
    )
