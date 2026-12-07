#!/usr/bin/env python3
"""Station 12 Example: Recommender Systems (Popularity, Item-CF, and SGD Matrix Factorization)."""

from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict


def generate_interactions(
    n_users: int = 45, n_items: int = 24, seed: int = 42
) -> dict[int, dict[int, float]]:
    """Generate latent-cluster user-course ratings (3 user interests x 3 topic groups)."""
    rng = random.Random(seed)
    item_group = [i // 8 for i in range(n_items)]
    ratings: dict[int, dict[int, float]] = defaultdict(dict)
    for u in range(n_users):
        pref = u % 3
        liked = [i for i in range(n_items) if item_group[i] == pref]
        other = [i for i in range(n_items) if item_group[i] != pref]
        chosen = rng.sample(liked, 6) + rng.sample(other, 4)
        for item in chosen:
            base = 4.6 if item_group[item] == pref else 1.8
            score = min(5.0, max(1.0, round(base + rng.gauss(0, 0.35), 2)))
            ratings[u][item] = score
    return ratings


def per_user_holdout_split(
    ratings: dict[int, dict[int, float]], n_holdout: int = 2, seed: int = 42
) -> tuple[dict[int, dict[int, float]], dict[int, dict[int, float]]]:
    rng = random.Random(seed)
    train: dict[int, dict[int, float]] = defaultdict(dict)
    test: dict[int, dict[int, float]] = defaultdict(dict)
    for u, item_map in ratings.items():
        items = list(item_map.keys())
        high_items = [i for i in items if item_map[i] >= 3.5]
        rng.shuffle(high_items)
        hold = set(high_items[:n_holdout])
        for it, val in item_map.items():
            if it in hold:
                test[u][it] = val
            else:
                train[u][it] = val
    return train, test


class MatrixFactorizationSGD:
    def __init__(self, n_users: int, n_items: int, k: int = 6, lr: float = 0.04, reg: float = 0.05, epochs: int = 45, seed: int = 42):
        rng = random.Random(seed)
        self.mu = 3.0
        self.bu = [0.0] * n_users
        self.bi = [0.0] * n_items
        self.P = [[rng.uniform(-0.2, 0.2) for _ in range(k)] for _ in range(n_users)]
        self.Q = [[rng.uniform(-0.2, 0.2) for _ in range(k)] for _ in range(n_items)]
        self.k, self.lr, self.reg, self.epochs = k, lr, reg, epochs
        self.rng = rng

    def fit(self, train: dict[int, dict[int, float]]) -> "MatrixFactorizationSGD":
        samples = [(u, i, r) for u, imap in train.items() for i, r in imap.items()]
        self.mu = statistics.mean(r for _, _, r in samples)
        for _ in range(self.epochs):
            self.rng.shuffle(samples)
            for u, i, r in samples:
                pred = self.predict(u, i)
                err = r - pred
                self.bu[u] += self.lr * (err - self.reg * self.bu[u])
                self.bi[i] += self.lr * (err - self.reg * self.bi[i])
                for f in range(self.k):
                    puf, qif = self.P[u][f], self.Q[i][f]
                    self.P[u][f] += self.lr * (err * qif - self.reg * puf)
                    self.Q[i][f] += self.lr * (err * puf - self.reg * qif)
        return self

    def predict(self, u: int, i: int) -> float:
        dot = sum(self.P[u][f] * self.Q[i][f] for f in range(self.k))
        return max(1.0, min(5.0, self.mu + self.bu[u] + self.bi[i] + dot))


def evaluate_ranking(
    train: dict[int, dict[int, float]],
    test: dict[int, dict[int, float]],
    n_items: int,
    scorer,
    k: int = 5,
) -> tuple[float, float, float]:
    recalls: list[float] = []
    ndcgs: list[float] = []
    recommended_catalog: set[int] = set()
    for u, test_items in test.items():
        if not test_items:
            continue
        seen = set(train[u].keys())
        candidates = [i for i in range(n_items) if i not in seen]
        ranked = sorted(candidates, key=lambda i: scorer(u, i), reverse=True)[:k]
        recommended_catalog.update(ranked)
        hits = [1 if it in test_items else 0 for it in ranked]
        recalls.append(sum(hits) / len(test_items))
        dcg = sum(h / math.log2(idx + 2) for idx, h in enumerate(hits))
        idcg = sum(1.0 / math.log2(idx + 2) for idx in range(min(len(test_items), k)))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
    coverage = len(recommended_catalog) / n_items
    return round(statistics.mean(recalls), 4), round(statistics.mean(ndcgs), 4), round(coverage, 4)


def main() -> int:
    n_users, n_items = 45, 24
    ratings = generate_interactions(n_users=n_users, n_items=n_items, seed=42)
    train, test = per_user_holdout_split(ratings, n_holdout=2, seed=42)

    # Popularity baseline: average item rating in train
    item_scores: dict[int, list[float]] = defaultdict(list)
    for imap in train.values():
        for i, r in imap.items():
            item_scores[i].append(r)
    pop_mean = {i: (sum(v) + 6.0) / (len(v) + 2.0) for i, v in item_scores.items()}

    mf = MatrixFactorizationSGD(n_users, n_items, k=6, lr=0.05, reg=0.04, epochs=50, seed=42).fit(train)

    pop_m = evaluate_ranking(train, test, n_items, lambda u, i: pop_mean.get(i, 3.0), k=5)
    mf_m = evaluate_ranking(train, test, n_items, mf.predict, k=5)

    rmse = math.sqrt(
        statistics.mean((r - mf.predict(u, i)) ** 2 for u, imap in test.items() for i, r in imap.items())
    )

    print(f"Popularity Baseline -> Recall@5={pop_m[0]:.4f} | NDCG@5={pop_m[1]:.4f} | Coverage={pop_m[2]:.2%}")
    print(f"Matrix Fact. (SGD)  -> Recall@5={mf_m[0]:.4f} | NDCG@5={mf_m[1]:.4f} | Coverage={mf_m[2]:.2%} | Test RMSE={rmse:.3f}")

    assert mf_m[0] > pop_m[0] + 0.15
    assert mf_m[1] > pop_m[1] + 0.15
    assert mf_m[2] > pop_m[2]
    print("All recommender system ranking & factorization checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
