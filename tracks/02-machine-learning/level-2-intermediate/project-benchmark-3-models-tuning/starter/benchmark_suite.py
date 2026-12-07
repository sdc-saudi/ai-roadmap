#!/usr/bin/env python3
"""Level 2 Capstone Starter: Fair 3-Model Benchmark with Stratified CV, Tuning & Calibration."""

from __future__ import annotations

import math
import random
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass, field


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def logit(p: float) -> float:
    p = min(1.0 - 1e-6, max(1e-6, p))
    return math.log(p / (1.0 - p))


def roc_auc_score(y_true: list[int], y_scores: list[float]) -> float:
    pos, neg = sum(y_true), len(y_true) - sum(y_true)
    if pos == 0 or neg == 0:
        return 0.5
    pairs = sorted(zip(y_scores, y_true), reverse=True)
    tp = fp = 0
    pfpr = ptpr = auc = 0.0
    i = 0
    while i < len(pairs):
        s = pairs[i][0]
        while i < len(pairs) and pairs[i][0] == s:
            if pairs[i][1] == 1:
                tp += 1
            else:
                fp += 1
            i += 1
        tpr, fpr = tp / pos, fp / neg
        auc += (fpr - pfpr) * (tpr + ptpr) / 2.0
        pfpr, ptpr = fpr, tpr
    return round(auc, 4)


def brier_score(y_true: list[int], probs: list[float]) -> float:
    return round(sum((p - y) ** 2 for p, y in zip(probs, y_true)) / len(y_true), 5)


@dataclass
class TreeNode:
    f: int | None = None
    t: float | None = None
    l: "TreeNode | None" = None
    r: "TreeNode | None" = None
    v: float = 0.0


class FastTree:
    def __init__(self, max_depth: int = 3, max_features: int | None = None, seed: int = 42):
        self.max_depth = max_depth
        self.max_features = max_features
        self.seed = seed
        self.root: TreeNode | None = None

    def _fit(self, X: list[list[float]], y: list[float], depth: int, rng: random.Random) -> TreeNode:
        mu = statistics.mean(y)
        if depth >= self.max_depth or len(y) < 6 or len(set(y)) == 1:
            return TreeNode(v=mu)
        n, d = len(y), len(X[0])
        feats = rng.sample(range(d), self.max_features) if (self.max_features and self.max_features < d) else list(range(d))
        ts, tsq = sum(y), sum(v * v for v in y)
        base = tsq - (ts * ts) / n
        bg, bf, bt = 0.0, None, None
        for f in feats:
            pairs = sorted((X[i][f], y[i]) for i in range(n))
            ls = lc = 0.0
            for i in range(n - 1):
                ls += pairs[i][1]
                lc += 1
                if pairs[i][0] == pairs[i + 1][0]:
                    continue
                rc, rs = n - lc, ts - ls
                g = base - (tsq - (ls * ls) / lc - (rs * rs) / rc)
                if g > bg + 1e-12:
                    bg, bf, bt = g, f, 0.5 * (pairs[i][0] + pairs[i + 1][0])
        if bf is None or bt is None:
            return TreeNode(v=mu)
        lx, ly, rx, ry = [], [], [], []
        for row, yi in zip(X, y):
            if row[bf] <= bt:
                lx.append(row); ly.append(yi)
            else:
                rx.append(row); ry.append(yi)
        return TreeNode(bf, bt, self._fit(lx, ly, depth + 1, rng), self._fit(rx, ry, depth + 1, rng), mu)

    def fit(self, X: list[list[float]], y: list[float]) -> "FastTree":
        self.root = self._fit(X, y, 0, random.Random(self.seed))
        return self

    def _p1(self, node: TreeNode, row: list[float]) -> float:
        if node.f is None or node.t is None or node.l is None or node.r is None:
            return node.v
        return self._p1(node.l if row[node.f] <= node.t else node.r, row)

    def predict(self, X: list[list[float]]) -> list[float]:
        assert self.root is not None
        return [self._p1(self.root, r) for r in X]


class LogisticFamily:
    def __init__(self, lr: float = 0.2, l2: float = 0.01, epochs: int = 160):
        self.lr, self.l2, self.epochs = lr, l2, epochs
        self.w: list[float] = []
        self.b = 0.0
        self.means: list[float] = []
        self.stds: list[float] = []

    def fit(self, X: list[list[float]], y: list[int]) -> "LogisticFamily":
        n, d = len(X), len(X[0])
        self.means = [statistics.mean(r[j] for r in X) for j in range(d)]
        self.stds = [statistics.pstdev(r[j] for r in X) or 1.0 for j in range(d)]
        Xs = [[(r[j] - self.means[j]) / self.stds[j] for j in range(d)] for r in X]
        self.w, self.b = [0.0] * d, 0.0
        for _ in range(self.epochs):
            diffs = [sigmoid(sum(wi * xj for wi, xj in zip(self.w, r)) + self.b) - yi for r, yi in zip(Xs, y)]
            for j in range(d):
                self.w[j] -= self.lr * (sum(df * Xs[i][j] for i, df in enumerate(diffs)) / n + self.l2 * self.w[j])
            self.b -= self.lr * sum(diffs) / n
        return self

    def predict_proba(self, X: list[list[float]]) -> list[float]:
        return [
            sigmoid(sum(self.w[j] * ((r[j] - self.means[j]) / self.stds[j]) for j in range(len(self.w))) + self.b)
            for r in X
        ]


class RandomForestFamily:
    def __init__(self, n_trees: int = 18, max_depth: int = 4, seed: int = 42):
        self.n_trees, self.max_depth, self.seed = n_trees, max_depth, seed
        self.trees: list[FastTree] = []

    def fit(self, X: list[list[float]], y: list[int]) -> "RandomForestFamily":
        rng = random.Random(self.seed)
        n, d = len(X), len(X[0])
        yf = [float(v) for v in y]
        self.trees = []
        for t in range(self.n_trees):
            idx = [rng.randrange(n) for _ in range(n)]
            self.trees.append(
                FastTree(max_depth=self.max_depth, max_features=max(1, d - 1), seed=self.seed + t)
                .fit([X[i] for i in idx], [yf[i] for i in idx])
            )
        return self

    def predict_proba(self, X: list[list[float]]) -> list[float]:
        return [sum(col) / len(self.trees) for col in zip(*(tr.predict(X) for tr in self.trees))]


class GradientBoostingFamily:
    def __init__(self, n_trees: int = 30, lr: float = 0.25, max_depth: int = 2, seed: int = 42):
        self.n_trees, self.lr, self.max_depth, self.seed = n_trees, lr, max_depth, seed
        self.base_z = 0.0
        self.trees: list[FastTree] = []

    def fit(self, X: list[list[float]], y: list[int]) -> "GradientBoostingFamily":
        p0 = min(0.99, max(0.01, statistics.mean(y)))
        self.base_z = logit(p0)
        zs = [self.base_z] * len(y)
        self.trees = []
        for t in range(self.n_trees):
            res = [float(yi) - sigmoid(z) for yi, z in zip(y, zs)]
            tr = FastTree(max_depth=self.max_depth, seed=self.seed + t).fit(X, res)
            zs = [z + self.lr * s for z, s in zip(zs, tr.predict(X))]
            self.trees.append(tr)
        return self

    def predict_proba(self, X: list[list[float]]) -> list[float]:
        zs = [self.base_z] * len(X)
        for tr in self.trees:
            zs = [z + self.lr * s for z, s in zip(zs, tr.predict(X))]
        return [sigmoid(z) for z in zs]


def stratified_folds(y: list[int], k: int = 4, seed: int = 42) -> list[list[int]]:
    rng = random.Random(seed)
    by_c: dict[int, list[int]] = defaultdict(list)
    for i, yi in enumerate(y):
        by_c[yi].append(i)
    folds: list[list[int]] = [[] for _ in range(k)]
    for idxs in by_c.values():
        arr = list(idxs)
        rng.shuffle(arr)
        for p, i in enumerate(arr):
            folds[p % k].append(i)
    return folds


def main() -> int:
    rng = random.Random(42)
    X = [[rng.uniform(-2.0, 2.0) for _ in range(4)] for _ in range(280)]
    y = [1 if ((r[0] * r[1] > 0.35 or r[2] > 1.1) ^ (rng.random() < 0.06)) else 0 for r in X]
    folds = stratified_folds(y, k=4, seed=42)

    specs = [
        ("LogisticRegression", lambda: LogisticFamily(lr=0.2, l2=0.02, epochs=160)),
        ("RandomForest(d=4)", lambda: RandomForestFamily(n_trees=18, max_depth=4, seed=42)),
        ("GradientBoosting", lambda: GradientBoostingFamily(n_trees=30, lr=0.25, max_depth=2, seed=42)),
    ]

    leaderboard: list[dict[str, object]] = []
    for name, builder in specs:
        oof_probs = [0.0] * len(y)
        t0 = time.perf_counter()
        for f in range(4):
            va_set = set(folds[f])
            X_tr = [X[i] for i in range(len(X)) if i not in va_set]
            y_tr = [y[i] for i in range(len(X)) if i not in va_set]
            X_va = [X[i] for i in folds[f]]
            model = builder().fit(X_tr, y_tr)
            for idx, p in zip(folds[f], model.predict_proba(X_va)):
                oof_probs[idx] = p
        ms = round((time.perf_counter() - t0) * 1000, 1)
        leaderboard.append(
            {"model": name, "roc_auc": roc_auc_score(y, oof_probs), "brier": brier_score(y, oof_probs), "cv_ms": ms}
        )

    leaderboard.sort(key=lambda r: float(r["roc_auc"]), reverse=True)
    print("3-Model Stratified 4-Fold CV Leaderboard:")
    for row in leaderboard:
        print(f"  {str(row['model']):<20} | ROC-AUC={row['roc_auc']:.4f} | Brier={row['brier']:.5f} | CV Time={row['cv_ms']} ms")

    winner = leaderboard[0]
    assert winner["model"] in {"RandomForest(d=4)", "GradientBoosting"}
    assert float(winner["roc_auc"]) > 0.85
    print("Level 2 Capstone 3-model benchmark checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
