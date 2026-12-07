#!/usr/bin/env python3
"""Station 08 Example: Unsupervised Learning (K-Means++, Silhouette Score, and 2D PCA)."""

from __future__ import annotations

import math
import random
import statistics


def sq_dist(a: list[float], b: list[float]) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b))


def euclid(a: list[float], b: list[float]) -> float:
    return math.sqrt(sq_dist(a, b))


def kmeans_pp_fit(
    X: list[list[float]], k: int, max_iter: int = 40, seed: int = 42
) -> tuple[list[int], list[list[float]], float]:
    rng = random.Random(seed)
    n, d = len(X), len(X[0])
    centroids = [list(X[rng.randrange(n)])]
    while len(centroids) < k:
        dists = [min(sq_dist(row, c) for c in centroids) for row in X]
        total = sum(dists) or 1.0
        pick = rng.random() * total
        acc = 0.0
        chosen = 0
        for idx, dist in enumerate(dists):
            acc += dist
            if acc >= pick:
                chosen = idx
                break
        centroids.append(list(X[chosen]))

    labels = [0] * n
    for _ in range(max_iter):
        new_labels = [
            min(range(k), key=lambda c_idx: sq_dist(row, centroids[c_idx]))
            for row in X
        ]
        if new_labels == labels:
            break
        labels = new_labels
        for c_idx in range(k):
            members = [X[i] for i in range(n) if labels[i] == c_idx]
            if members:
                centroids[c_idx] = [
                    statistics.mean(m[j] for m in members) for j in range(d)
                ]

    inertia = sum(sq_dist(X[i], centroids[labels[i]]) for i in range(n))
    return labels, centroids, round(inertia, 3)


def silhouette_score(X: list[list[float]], labels: list[int]) -> float:
    n = len(X)
    clusters = sorted(set(labels))
    if len(clusters) < 2:
        return 0.0
    scores: list[float] = []
    for i in range(n):
        own = labels[i]
        same = [euclid(X[i], X[j]) for j in range(n) if j != i and labels[j] == own]
        a_i = statistics.mean(same) if same else 0.0
        b_i = min(
            statistics.mean(euclid(X[i], X[j]) for j in range(n) if labels[j] == c)
            for c in clusters if c != own
        )
        denom = max(a_i, b_i)
        scores.append((b_i - a_i) / denom if denom > 0 else 0.0)
    return round(statistics.mean(scores), 4)


def pca_2d(X: list[list[float]]) -> tuple[list[tuple[float, float]], list[float]]:
    """Compute top-2 principal components via covariance power iteration and deflation."""
    n, d = len(X), len(X[0])
    means = [statistics.mean(r[j] for r in X) for j in range(d)]
    centered = [[r[j] - means[j] for j in range(d)] for r in X]
    cov = [
        [sum(centered[i][a] * centered[i][b] for i in range(n)) / n for b in range(d)]
        for a in range(d)
    ]
    total_var = sum(cov[j][j] for j in range(d)) or 1.0

    def _top_eig(mat: list[list[float]]) -> tuple[list[float], float]:
        vec = [1.0 / math.sqrt(d)] * d
        for _ in range(35):
            nxt = [sum(mat[r][c] * vec[c] for c in range(d)) for r in range(d)]
            norm = math.sqrt(sum(v * v for v in nxt)) or 1.0
            vec = [v / norm for v in nxt]
        eigval = sum(vec[r] * sum(mat[r][c] * vec[c] for c in range(d)) for r in range(d))
        return vec, eigval

    pc1, val1 = _top_eig(cov)
    deflated = [
        [cov[a][b] - val1 * pc1[a] * pc1[b] for b in range(d)]
        for a in range(d)
    ]
    pc2, val2 = _top_eig(deflated)
    proj = [
        (round(sum(row[j] * pc1[j] for j in range(d)), 3), round(sum(row[j] * pc2[j] for j in range(d)), 3))
        for row in centered
    ]
    explained = [round(val1 / total_var, 4), round(val2 / total_var, 4)]
    return proj, explained


def main() -> int:
    rng = random.Random(42)
    centers = [[-4.0, -3.5, 0.5, 1.0], [0.0, 4.0, -2.0, 0.0], [4.5, -1.5, 3.0, -1.0]]
    X: list[list[float]] = []
    for c in centers:
        for _ in range(35):
            X.append([v + rng.gauss(0, 0.65) for v in c])

    best_k, best_sil = -1, -1.0
    print("K-Means++ Cluster Selection:")
    for k in (2, 3, 4, 5):
        labels, _, inertia = kmeans_pp_fit(X, k=k, seed=42)
        sil = silhouette_score(X, labels)
        print(f"  K={k} -> Inertia={inertia:8.2f} | Silhouette={sil:.4f}")
        if sil > best_sil:
            best_k, best_sil = k, sil

    proj_2d, var_ratios = pca_2d(X)
    print(f"\nBest K by Silhouette : K={best_k} (score={best_sil:.4f})")
    print(f"PCA 2D Variance Ratio: PC1={var_ratios[0]:.2%}, PC2={var_ratios[1]:.2%} (Total={sum(var_ratios):.2%})")
    print(f"Sample 2D Projection : {proj_2d[:3]}")

    assert best_k == 3 and best_sil > 0.60
    assert sum(var_ratios) > 0.80
    print("All unsupervised clustering and PCA checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
