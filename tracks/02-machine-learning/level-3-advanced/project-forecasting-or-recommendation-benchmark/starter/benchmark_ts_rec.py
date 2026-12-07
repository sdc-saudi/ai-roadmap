#!/usr/bin/env python3
"""Level 3 Capstone Starter: Forecasting & Recommendation Benchmark Suite."""

from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict


def benchmark_time_series(seed: int = 42) -> dict[str, float]:
    """Compare Seasonal Naive vs Additive Holt-Winters across 5 expanding rolling-origin splits."""
    rng = random.Random(seed)
    weekly = [6.0, 2.0, -1.0, -3.0, 4.0, 12.0, 9.0]
    series = [round(100.0 + 0.55 * t + weekly[t % 7] + rng.gauss(0, 1.8), 2) for t in range(98)]

    sn_maes: list[float] = []
    hw_maes: list[float] = []
    for end in range(56, 92, 7):
        tr, te = series[:end], series[end : end + 7]
        sn_pred = [tr[-7 + h] for h in range(7)]

        level = statistics.mean(tr[:7])
        trend = (statistics.mean(tr[7:14]) - level) / 7.0
        seas = [tr[i] - level for i in range(7)]
        for i in range(7, len(tr)):
            y_t, s_idx, prev = tr[i], i % 7, level
            level = 0.35 * (y_t - seas[s_idx]) + 0.65 * (level + trend)
            trend = 0.12 * (level - prev) + 0.88 * trend
            seas[s_idx] = 0.25 * (y_t - level) + 0.75 * seas[s_idx]
        hw_pred = [level + (h + 1) * trend + seas[(len(tr) + h) % 7] for h in range(7)]

        sn_maes.append(sum(abs(a - b) for a, b in zip(te, sn_pred)) / 7.0)
        hw_maes.append(sum(abs(a - b) for a, b in zip(te, hw_pred)) / 7.0)

    sn_mae = round(statistics.mean(sn_maes), 4)
    hw_mae = round(statistics.mean(hw_maes), 4)
    return {"seasonal_naive_mae": sn_mae, "holt_winters_mae": hw_mae, "mase": round(hw_mae / sn_mae, 4)}


def benchmark_recommender(seed: int = 42) -> dict[str, float]:
    """Compare Popularity baseline vs Matrix Factorization SGD with per-user holdouts."""
    rng = random.Random(seed)
    n_u, n_i, k = 40, 21, 5
    train: dict[int, dict[int, float]] = defaultdict(dict)
    test: dict[int, dict[int, float]] = defaultdict(dict)
    for u in range(n_u):
        pref = u % 3
        liked = [i for i in range(n_i) if i // 7 == pref]
        other = [i for i in range(n_i) if i // 7 != pref]
        chosen = rng.sample(liked, 5) + rng.sample(other, 4)
        hold = set(chosen[:2])
        for it in chosen:
            val = min(5.0, max(1.0, (4.7 if it // 7 == pref else 1.7) + rng.gauss(0, 0.3)))
            (test if it in hold else train)[u][it] = val

    pop_vals: dict[int, list[float]] = defaultdict(list)
    samples: list[tuple[int, int, float]] = []
    for u, m in train.items():
        for i, r in m.items():
            pop_vals[i].append(r)
            samples.append((u, i, r))
    pop_score = {i: (sum(v) + 6.0) / (len(v) + 2.0) for i, v in pop_vals.items()}

    mu = statistics.mean(r for _, _, r in samples)
    bu, bi = [0.0] * n_u, [0.0] * n_i
    P = [[rng.uniform(-0.2, 0.2) for _ in range(k)] for _ in range(n_u)]
    Q = [[rng.uniform(-0.2, 0.2) for _ in range(k)] for _ in range(n_i)]
    for _ in range(45):
        rng.shuffle(samples)
        for u, i, r in samples:
            pred = mu + bu[u] + bi[i] + sum(P[u][f] * Q[i][f] for f in range(k))
            err = r - max(1.0, min(5.0, pred))
            bu[u] += 0.05 * (err - 0.04 * bu[u])
            bi[i] += 0.05 * (err - 0.04 * bi[i])
            for f in range(k):
                pu, qi = P[u][f], Q[i][f]
                P[u][f] += 0.05 * (err * qi - 0.04 * pu)
                Q[i][f] += 0.05 * (err * pu - 0.04 * qi)

    def _eval(scorer) -> tuple[float, float]:
        recalls, ndcgs = [], []
        for u, tmap in test.items():
            cands = [i for i in range(n_i) if i not in train[u]]
            ranked = sorted(cands, key=lambda i: scorer(u, i), reverse=True)[:5]
            hits = [1 if it in tmap else 0 for it in ranked]
            recalls.append(sum(hits) / len(tmap))
            dcg = sum(h / math.log2(idx + 2) for idx, h in enumerate(hits))
            idcg = sum(1.0 / math.log2(idx + 2) for idx in range(min(len(tmap), 5)))
            ndcgs.append(dcg / idcg)
        return round(statistics.mean(recalls), 4), round(statistics.mean(ndcgs), 4)

    pop_r, pop_n = _eval(lambda u, i: pop_score.get(i, 3.0))
    mf_r, mf_n = _eval(lambda u, i: mu + bu[u] + bi[i] + sum(P[u][f] * Q[i][f] for f in range(k)))
    return {"pop_recall5": pop_r, "mf_recall5": mf_r, "pop_ndcg5": pop_n, "mf_ndcg5": mf_n}


def main() -> int:
    ts_metrics = benchmark_time_series(seed=42)
    rec_metrics = benchmark_recommender(seed=42)

    print("Forecasting Benchmark (Expanding Window):", ts_metrics)
    print("Recommender Benchmark (Per-User Holdout):", rec_metrics)

    assert ts_metrics["mase"] < 0.80
    assert rec_metrics["mf_recall5"] > rec_metrics["pop_recall5"] + 0.15
    assert rec_metrics["mf_ndcg5"] > rec_metrics["pop_ndcg5"] + 0.15
    print("Level 3 Capstone forecasting & recommender benchmark checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
