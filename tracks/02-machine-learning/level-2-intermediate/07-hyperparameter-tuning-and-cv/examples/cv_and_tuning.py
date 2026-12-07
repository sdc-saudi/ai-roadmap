#!/usr/bin/env python3
"""Station 07 Example: Stratified K-Fold CV, Grid Search, Random Search, and Nested CV."""

from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict


def stratified_kfold_indices(y: list[int], k: int = 5, seed: int = 42) -> list[list[int]]:
    rng = random.Random(seed)
    by_cls: dict[int, list[int]] = defaultdict(list)
    for idx, label in enumerate(y):
        by_cls[label].append(idx)
    folds: list[list[int]] = [[] for _ in range(k)]
    for cls in sorted(by_cls):
        shuffled = list(by_cls[cls])
        rng.shuffle(shuffled)
        for pos, idx in enumerate(shuffled):
            folds[pos % k].append(idx)
    return folds


def fit_eval_logistic(
    X_tr: list[list[float]],
    y_tr: list[int],
    X_va: list[list[float]],
    y_va: list[int],
    lr: float,
    l2: float,
    epochs: int,
) -> float:
    d = len(X_tr[0])
    means = [statistics.mean(r[j] for r in X_tr) for j in range(d)]
    stds = [statistics.pstdev(r[j] for r in X_tr) or 1.0 for j in range(d)]
    Xtr_s = [[(r[j] - means[j]) / stds[j] for j in range(d)] for r in X_tr]
    Xva_s = [[(r[j] - means[j]) / stds[j] for j in range(d)] for r in X_va]

    w = [0.0] * d
    b = 0.0
    n = len(Xtr_s)
    for _ in range(epochs):
        diffs = []
        for row, yi in zip(Xtr_s, y_tr):
            z = max(-30.0, min(30.0, sum(wi * xj for wi, xj in zip(w, row)) + b))
            p = 1.0 / (1.0 + math.exp(-z))
            diffs.append(p - yi)
        for j in range(d):
            grad = sum(df * Xtr_s[i][j] for i, df in enumerate(diffs)) / n + l2 * w[j]
            w[j] -= lr * grad
        b -= lr * sum(diffs) / n

    correct = 0
    for row, yi in zip(Xva_s, y_va):
        z = max(-30.0, min(30.0, sum(wi * xj for wi, xj in zip(w, row)) + b))
        pred = 1 if (1.0 / (1.0 + math.exp(-z))) >= 0.5 else 0
        if pred == yi:
            correct += 1
    return correct / len(y_va)


def cross_val_score(
    X: list[list[float]],
    y: list[int],
    folds: list[list[int]],
    params: dict[str, float | int],
) -> tuple[float, float]:
    scores: list[float] = []
    for k_idx in range(len(folds)):
        val_set = set(folds[k_idx])
        X_tr = [X[i] for i in range(len(X)) if i not in val_set]
        y_tr = [y[i] for i in range(len(X)) if i not in val_set]
        X_va = [X[i] for i in folds[k_idx]]
        y_va = [y[i] for i in folds[k_idx]]
        scores.append(
            fit_eval_logistic(
                X_tr, y_tr, X_va, y_va,
                lr=float(params["lr"]), l2=float(params["l2"]), epochs=int(params["epochs"]),
            )
        )
    return round(statistics.mean(scores), 4), round(statistics.pstdev(scores), 4)


def grid_search(
    X: list[list[float]], y: list[int], grid: list[dict[str, float | int]], k: int = 4, seed: int = 42
) -> tuple[dict[str, float | int], float, list[tuple[dict[str, float | int], float, float]]]:
    folds = stratified_kfold_indices(y, k=k, seed=seed)
    results = []
    for params in grid:
        mean_s, std_s = cross_val_score(X, y, folds, params)
        results.append((params, mean_s, std_s))
    results.sort(key=lambda item: item[1], reverse=True)
    return results[0][0], results[0][1], results


def nested_cv(
    X: list[list[float]], y: list[int], grid: list[dict[str, float | int]], outer_k: int = 4, inner_k: int = 3
) -> tuple[float, float]:
    outer_folds = stratified_kfold_indices(y, k=outer_k, seed=42)
    outer_scores: list[float] = []
    for idx in range(outer_k):
        test_set = set(outer_folds[idx])
        X_dev = [X[i] for i in range(len(X)) if i not in test_set]
        y_dev = [y[i] for i in range(len(X)) if i not in test_set]
        X_te = [X[i] for i in outer_folds[idx]]
        y_te = [y[i] for i in outer_folds[idx]]

        best_p, _, _ = grid_search(X_dev, y_dev, grid, k=inner_k, seed=42 + idx)
        outer_scores.append(
            fit_eval_logistic(
                X_dev, y_dev, X_te, y_te,
                lr=float(best_p["lr"]), l2=float(best_p["l2"]), epochs=int(best_p["epochs"]),
            )
        )
    return round(statistics.mean(outer_scores), 4), round(statistics.pstdev(outer_scores), 4)


def main() -> int:
    rng = random.Random(42)
    X = [[rng.gauss(0, 1.0) for _ in range(4)] for _ in range(180)]
    y = [1 if (1.6 * r[0] - 1.3 * r[1] + 0.5 * r[2] + rng.gauss(0, 0.55)) > 0.1 else 0 for r in X]

    grid = [
        {"lr": lr, "l2": l2, "epochs": ep}
        for lr in (0.08, 0.25)
        for l2 in (0.01, 0.25)
        for ep in (60, 120)
    ]
    best_params, best_cv, all_res = grid_search(X, y, grid, k=4, seed=42)
    nested_mean, nested_std = nested_cv(X, y, grid, outer_k=4, inner_k=3)

    print("Top 3 Grid Configurations (4-Fold Stratified CV):")
    for params, m, sd in all_res[:3]:
        print(f"  {params} -> CV Acc = {m:.4f} ± {sd:.4f}")
    print(f"\nBest Non-Nested CV Score : {best_cv:.4f} with {best_params}")
    print(f"Honest Nested CV Score   : {nested_mean:.4f} ± {nested_std:.4f}")

    assert best_cv > 0.84 and nested_mean > 0.82
    assert best_params["l2"] in {0.01, 0.25}
    print("All hyperparameter tuning and nested CV checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
