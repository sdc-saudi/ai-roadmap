#!/usr/bin/env python3
"""Station 13 Example: Anomaly Detection via Modified Z-Score (MAD) and Pure-Python Isolation Forest."""

from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass, field


def _c_factor(n: int) -> float:
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * (math.log(n - 1) + 0.5772156649) - (2.0 * (n - 1) / n)


@dataclass
class ITreeNode:
    feature: int | None = None
    split: float | None = None
    left: "ITreeNode | None" = None
    right: "ITreeNode | None" = None
    size: int = 0


def build_itree(X: list[list[float]], height: int, max_height: int, rng: random.Random) -> ITreeNode:
    if height >= max_height or len(X) <= 1:
        return ITreeNode(size=len(X))
    d = len(X[0])
    f = rng.randrange(d)
    vals = [r[f] for r in X]
    lo, hi = min(vals), max(vals)
    if lo == hi:
        return ITreeNode(size=len(X))
    split = rng.uniform(lo, hi)
    left = [r for r in X if r[f] < split]
    right = [r for r in X if r[f] >= split]
    if not left or not right:
        return ITreeNode(size=len(X))
    return ITreeNode(
        feature=f,
        split=split,
        left=build_itree(left, height + 1, max_height, rng),
        right=build_itree(right, height + 1, max_height, rng),
        size=len(X),
    )


def path_length(node: ITreeNode, x: list[float], depth: int = 0) -> float:
    if node.feature is None or node.split is None or node.left is None or node.right is None:
        return depth + _c_factor(node.size)
    if x[node.feature] < node.split:
        return path_length(node.left, x, depth + 1)
    return path_length(node.right, x, depth + 1)


@dataclass
class IsolationForestDetector:
    n_trees: int = 60
    sample_size: int = 128
    seed: int = 42
    trees: list[ITreeNode] = field(default_factory=list)
    _fit_sample_size: int = 0

    def fit(self, X: list[list[float]]) -> "IsolationForestDetector":
        if not X:
            raise ValueError("Cannot fit IsolationForestDetector on empty dataset.")
        rng = random.Random(self.seed)
        sub_n = min(self.sample_size, len(X))
        self._fit_sample_size = sub_n
        max_h = math.ceil(math.log2(max(2, sub_n)))
        self.trees = []
        for _ in range(self.n_trees):
            sample = rng.sample(X, sub_n)
            self.trees.append(build_itree(sample, 0, max_h, rng))
        return self

    def anomaly_scores(self, X: list[list[float]]) -> list[float]:
        if not self.trees:
            raise ValueError("IsolationForestDetector must be fitted before scoring.")
        c_n = _c_factor(self._fit_sample_size or self.sample_size) or 1.0
        scores: list[float] = []
        for row in X:
            avg_h = statistics.mean(path_length(t, row) for t in self.trees)
            scores.append(2.0 ** (-avg_h / c_n))
        return scores


def mad_zscore_flags(values: list[float], z_thresh: float = 3.5) -> list[int]:
    med = statistics.median(values)
    mad = statistics.median([abs(v - med) for v in values]) or 1e-6
    return [1 if (0.6745 * abs(v - med) / mad) > z_thresh else 0 for v in values]


def precision_recall_f1(y_true: list[int], y_pred: list[int]) -> tuple[float, float, float]:
    tp = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 1)
    fp = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 0)
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return round(p, 4), round(r, 4), round(f1, 4)


def main() -> int:
    rng = random.Random(42)
    # Normal correlated API latency vs CPU usage + contextual anomalies (off-diagonal) & point spikes
    X: list[list[float]] = []
    y_true: list[int] = []
    for _ in range(220):
        cpu = rng.uniform(10.0, 80.0)
        lat = 20.0 + 1.5 * cpu + rng.gauss(0.0, 6.0)
        X.append([cpu, lat])
        y_true.append(0)

    # Inject 16 contextual & extreme anomalies
    anomalies = [[12.0, 175.0], [15.0, 168.0], [82.0, 15.0], [78.0, 18.0]] * 4
    for pt in anomalies:
        X.append([pt[0] + rng.gauss(0, 1.5), pt[1] + rng.gauss(0, 2.0)])
        y_true.append(1)

    # Univariate MAD misses contextual combinations inside normal univariate ranges!
    mad_preds = mad_zscore_flags([r[1] for r in X], z_thresh=3.0)

    # Isolation Forest detects multivariate/contextual isolation cleanly
    iso = IsolationForestDetector(n_trees=60, sample_size=128, seed=42).fit(X)
    scores = iso.anomaly_scores(X)
    cutoff = sorted(scores, reverse=True)[18]  # top ~8% contamination threshold
    iso_preds = [1 if s >= cutoff else 0 for s in scores]

    mad_m = precision_recall_f1(y_true, mad_preds)
    iso_m = precision_recall_f1(y_true, iso_preds)

    print(f"Univariate MAD Z-Score (P, R, F1): {mad_m}")
    print(f"Isolation Forest       (P, R, F1): {iso_m}")

    assert iso_m[2] > mad_m[2] and iso_m[1] >= 0.75
    print("All anomaly detection checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
