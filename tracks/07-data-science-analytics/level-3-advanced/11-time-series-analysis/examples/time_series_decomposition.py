#!/usr/bin/env python3
"""Station 11 Example: Additive Time-Series Decomposition, Anomaly Detection & Rolling-Origin Backtest."""

from __future__ import annotations

import math
import random
import statistics


def generate_weekly_orders(n_weeks: int = 208, seed: int = 42) -> list[float]:
    """Generate 4 years of weekly orders with upward trend, 52-week seasonality, and 1 promotional spike."""
    rng = random.Random(seed)
    series: list[float] = []
    for t in range(n_weeks):
        trend = 400.0 + 2.8 * t
        seasonal = 75.0 * math.sin(2.0 * math.pi * (t % 52) / 52.0) + 28.0 * math.cos(4.0 * math.pi * (t % 52) / 52.0)
        spike = 195.0 if t == 78 else 0.0
        noise = rng.gauss(0.0, 14.0)
        series.append(round(trend + seasonal + spike + noise, 2))
    return series


def centered_moving_average(values: list[float], window: int = 52) -> list[float | None]:
    """Compute centered moving average for trend extraction (uses 2xM CMA for even periods)."""
    if window < 1:
        raise ValueError("window must be >= 1")
    n = len(values)
    half = window // 2
    out: list[float | None] = [None] * n
    if window % 2 == 1:
        for i in range(half, n - half):
            out[i] = round(sum(values[i - half : i + half + 1]) / window, 2)
    else:
        for i in range(half, n - half):
            ma_left = sum(values[i - half : i + half]) / window
            ma_right = sum(values[i - half + 1 : i + half + 1]) / window
            out[i] = round(0.5 * (ma_left + ma_right), 2)
    return out


def additive_decompose(values: list[float], period: int = 52) -> dict[str, list[float | None]]:
    """Decompose series into Trend (period-matched CMA), Seasonal (zero-centered), and Residual components."""
    trend = centered_moving_average(values, window=period)
    detrended = [
        (val - tr) if tr is not None else None for val, tr in zip(values, trend)
    ]
    seasonal_buckets: dict[int, list[float]] = {p: [] for p in range(period)}
    for idx, d in enumerate(detrended):
        if d is not None:
            seasonal_buckets[idx % period].append(d)
    raw_seasonal = [
        statistics.median(seasonal_buckets[p]) if seasonal_buckets[p] else 0.0
        for p in range(period)
    ]
    mean_s = statistics.mean(raw_seasonal)
    seasonal_pattern = [round(s - mean_s, 2) for s in raw_seasonal]
    seasonal = [seasonal_pattern[i % period] for i in range(len(values))]
    residual = [
        round(val - tr - sea, 2) if tr is not None else None
        for val, tr, sea in zip(values, trend, seasonal)
    ]
    return {"trend": trend, "seasonal": seasonal, "residual": residual}


def detect_residual_anomalies(residuals: list[float | None], z_thresh: float = 2.5) -> list[tuple[int, float]]:
    """Identify time indices where residual exceeds z_thresh * residual_std."""
    valid = [r for r in residuals if r is not None]
    sd = statistics.stdev(valid) or 1.0
    mu = statistics.mean(valid)
    anomalies: list[tuple[int, float]] = []
    for idx, r in enumerate(residuals):
        if r is not None and abs(r - mu) / sd > z_thresh:
            anomalies.append((idx, round((r - mu) / sd, 2)))
    return anomalies


def rolling_origin_backtest(values: list[float], test_horizon: int = 12, season: int = 52) -> dict[str, dict[str, float]]:
    """Evaluate Seasonal Naive vs Exponential Smoothing (Holt-like level+trend) without future leakage."""
    split_start = len(values) - test_horizon
    naive_errs: list[float] = []
    holt_errs: list[float] = []
    naive_ape: list[float] = []
    holt_ape: list[float] = []

    for h in range(split_start, len(values)):
        train = values[:h]
        actual = values[h]

        # Model 1: Seasonal Naive (value from same week last year)
        pred_naive = train[-season] if len(train) >= season else train[-1]

        # Model 2: Double Exponential Smoothing (alpha=0.35, beta=0.15) on training prefix only
        level, slope = train[0], train[1] - train[0]
        for obs in train[1:]:
            prev_level = level
            level = 0.35 * obs + 0.65 * (level + slope)
            slope = 0.15 * (level - prev_level) + 0.85 * slope
        pred_holt = level + slope

        naive_errs.append(abs(actual - pred_naive))
        holt_errs.append(abs(actual - pred_holt))
        naive_ape.append(abs(actual - pred_naive) / actual * 100.0)
        holt_ape.append(abs(actual - pred_holt) / actual * 100.0)

    return {
        "seasonal_naive": {"mae": round(statistics.mean(naive_errs), 2), "mape_pct": round(statistics.mean(naive_ape), 2)},
        "double_exp_smoothing": {"mae": round(statistics.mean(holt_errs), 2), "mape_pct": round(statistics.mean(holt_ape), 2)},
    }


def main() -> int:
    series = generate_weekly_orders(n_weeks=208, seed=42)
    decomp = additive_decompose(series, period=52)
    anomalies = detect_residual_anomalies(decomp["residual"], z_thresh=2.5)
    yoy_last_week_pct = round(((series[-1] - series[-53]) / series[-53]) * 100.0, 2)
    backtest = rolling_origin_backtest(series, test_horizon=12, season=52)
    seasonal_vals = [s for s in decomp["seasonal"] if s is not None]
    seasonal_span = round(max(seasonal_vals) - min(seasonal_vals), 2)

    print(f"Series length     : {len(series)} weeks")
    print(f"Seasonal Span     : {seasonal_span}")
    print(f"Latest YoY Growth : {yoy_last_week_pct}%")
    print(f"Detected Anomalies: {anomalies}")
    print("Rolling-Origin Backtest (last 12 weeks):", backtest)

    assert len(series) == 208
    assert 130.0 <= seasonal_span <= 190.0  # Full 52-week seasonal amplitude (~156) preserved by 2x52 CMA
    assert any(idx == 78 for idx, _ in anomalies)
    assert backtest["double_exp_smoothing"]["mape_pct"] < backtest["seasonal_naive"]["mape_pct"]
    print("\nAll time-series decomposition & backtest checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
