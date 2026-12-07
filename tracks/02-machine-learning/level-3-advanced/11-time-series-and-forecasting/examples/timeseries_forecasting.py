#!/usr/bin/env python3
"""Station 11 Example: Time-Series Forecasting (Seasonal Naive, Holt-Winters, Lag-Ridge) & Rolling-Origin CV."""

from __future__ import annotations

import math
import random
import statistics


def generate_demand_series(days: int = 112, seed: int = 42) -> list[float]:
    rng = random.Random(seed)
    weekly_effect = [8.0, 4.0, 0.0, -2.0, 3.0, 14.0, 11.0]
    series: list[float] = []
    for t in range(days):
        trend = 50.0 + 0.45 * t
        seas = weekly_effect[t % 7]
        noise = rng.gauss(0.0, 2.0)
        series.append(round(trend + seas + noise, 2))
    return series


def rolling_origin_splits(
    n: int, min_train: int = 56, horizon: int = 7, step: int = 7
) -> list[tuple[int, int]]:
    splits: list[tuple[int, int]] = []
    end = min_train
    while end + horizon <= n:
        splits.append((end, end + horizon))
        end += step
    return splits


def seasonal_naive(train: list[float], horizon: int, season: int = 7) -> list[float]:
    return [train[-season + (h % season)] for h in range(horizon)]


def holt_winters_additive(
    train: list[float],
    horizon: int,
    season: int = 7,
    alpha: float = 0.35,
    beta: float = 0.12,
    gamma: float = 0.25,
) -> list[float]:
    """Additive Holt-Winters (level + trend + seasonality)."""
    if season <= 0 or len(train) < 2 * season:
        raise ValueError("train must contain at least two full seasons with season > 0.")
    init_level = statistics.mean(train[:season])
    init_trend = (statistics.mean(train[season : 2 * season]) - init_level) / season
    seasonals = [train[i] - init_level for i in range(season)]
    level, trend = init_level, init_trend

    for i in range(season, len(train)):
        y_t = train[i]
        s_idx = i % season
        last_level = level
        level = alpha * (y_t - seasonals[s_idx]) + (1.0 - alpha) * (level + trend)
        trend = beta * (level - last_level) + (1.0 - beta) * trend
        seasonals[s_idx] = gamma * (y_t - level) + (1.0 - gamma) * seasonals[s_idx]

    return [level + (h + 1) * trend + seasonals[(len(train) + h) % season] for h in range(horizon)]


def lag_ridge_forecast(train: list[float], horizon: int, lags: tuple[int, ...] = (1, 2, 7)) -> list[float]:
    """Train recursive lag linear regression with strictly causal past lags."""
    max_lag = max(lags)
    X: list[list[float]] = []
    y: list[float] = []
    for t in range(max_lag, len(train)):
        X.append([train[t - lag] for lag in lags])
        y.append(train[t])

    d = len(lags)
    means = [statistics.mean(r[j] for r in X) for j in range(d)]
    stds = [statistics.pstdev(r[j] for r in X) or 1.0 for j in range(d)]
    Xs = [[(r[j] - means[j]) / stds[j] for j in range(d)] for r in X]
    y_mu = statistics.mean(y)

    w = [0.0] * d
    b = y_mu
    lr, l2 = 0.08, 0.02
    for _ in range(250):
        errs = [sum(wi * xj for wi, xj in zip(w, row)) + b - yi for row, yi in zip(Xs, y)]
        for j in range(d):
            grad = (2.0 / len(Xs)) * sum(e * Xs[i][j] for i, e in enumerate(errs)) + 2.0 * l2 * w[j]
            w[j] -= lr * grad
        b -= lr * (2.0 / len(Xs)) * sum(errs)

    history = list(train)
    preds: list[float] = []
    for _ in range(horizon):
        raw_x = [history[-lag] for lag in lags]
        xs = [(raw_x[j] - means[j]) / stds[j] for j in range(d)]
        nxt = sum(wi * xj for wi, xj in zip(w, xs)) + b
        preds.append(nxt)
        history.append(nxt)
    return preds


def mae_rmse(y_true: list[float], y_pred: list[float]) -> tuple[float, float]:
    mae = sum(abs(a - b) for a, b in zip(y_true, y_pred)) / len(y_true)
    rmse = math.sqrt(sum((a - b) ** 2 for a, b in zip(y_true, y_pred)) / len(y_true))
    return mae, rmse


def main() -> int:
    series = generate_demand_series(days=112, seed=42)
    splits = rolling_origin_splits(len(series), min_train=56, horizon=7, step=7)

    results: dict[str, list[float]] = {"SeasonalNaive": [], "HoltWinters": [], "LagRidge": []}
    for tr_end, te_end in splits:
        tr = series[:tr_end]
        te = series[tr_end:te_end]
        for name, fn in [
            ("SeasonalNaive", lambda d: seasonal_naive(d, 7, 7)),
            ("HoltWinters", lambda d: holt_winters_additive(d, 7, 7)),
            ("LagRidge", lambda d: lag_ridge_forecast(d, 7, (1, 2, 7))),
        ]:
            mae, _ = mae_rmse(te, fn(tr))
            results[name].append(mae)

    base_mae = statistics.mean(results["SeasonalNaive"])
    print(f"Rolling-Origin CV ({len(splits)} temporal splits, horizon=7 days):")
    for name, maes in results.items():
        avg_mae = statistics.mean(maes)
        mase = avg_mae / base_mae
        print(f"  {name:<15} -> Mean MAE={avg_mae:6.3f} | MASE={mase:5.3f}")

    hw_mae = statistics.mean(results["HoltWinters"])
    lr_mae = statistics.mean(results["LagRidge"])
    assert hw_mae < base_mae and lr_mae < base_mae
    print("All time-series rolling-origin forecasting checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
