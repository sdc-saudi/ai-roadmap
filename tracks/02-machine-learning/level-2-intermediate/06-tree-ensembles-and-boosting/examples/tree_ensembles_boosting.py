#!/usr/bin/env python3
"""Station 06 Example: Decision Tree, Random Forest, and Gradient Boosting from Scratch."""

from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass, field


@dataclass
class TreeNode:
    feature: int | None = None
    threshold: float | None = None
    left: "TreeNode | None" = None
    right: "TreeNode | None" = None
    value: float = 0.0


@dataclass
class RegressionTree:
    max_depth: int = 3
    min_samples_split: int = 6
    max_features: int | None = None
    seed: int = 42
    root: TreeNode | None = None

    def _fit_node(
        self, X: list[list[float]], y: list[float], depth: int, rng: random.Random
    ) -> TreeNode:
        mean_val = statistics.mean(y)
        if depth >= self.max_depth or len(y) < self.min_samples_split or len(set(y)) == 1:
            return TreeNode(value=mean_val)

        n = len(y)
        d = len(X[0])
        feat_indices = list(range(d))
        if self.max_features is not None and self.max_features < d:
            feat_indices = rng.sample(feat_indices, self.max_features)

        total_sum = sum(y)
        total_sq = sum(v * v for v in y)
        base_sse = total_sq - (total_sum * total_sum) / n

        best_gain = 0.0
        best_feat: int | None = None
        best_thresh: float | None = None

        for f in feat_indices:
            pairs = sorted((X[i][f], y[i]) for i in range(n))
            left_sum = 0.0
            left_cnt = 0
            for i in range(n - 1):
                val, target = pairs[i]
                left_sum += target
                left_cnt += 1
                next_val = pairs[i + 1][0]
                if val == next_val:
                    continue
                right_cnt = n - left_cnt
                right_sum = total_sum - left_sum
                sse_split = (
                    (total_sq - (left_sum * left_sum) / left_cnt - (right_sum * right_sum) / right_cnt)
                )
                gain = base_sse - sse_split
                if gain > best_gain + 1e-12:
                    best_gain = gain
                    best_feat = f
                    best_thresh = 0.5 * (val + next_val)

        if best_feat is None or best_thresh is None:
            return TreeNode(value=mean_val)

        left_X, left_y, right_X, right_y = [], [], [], []
        for row, yi in zip(X, y):
            if row[best_feat] <= best_thresh:
                left_X.append(row)
                left_y.append(yi)
            else:
                right_X.append(row)
                right_y.append(yi)

        return TreeNode(
            feature=best_feat,
            threshold=best_thresh,
            left=self._fit_node(left_X, left_y, depth + 1, rng),
            right=self._fit_node(right_X, right_y, depth + 1, rng),
            value=mean_val,
        )

    def fit(self, X: list[list[float]], y: list[float]) -> "RegressionTree":
        if not X or len(X) != len(y):
            raise ValueError("X and y must be non-empty and equal length.")
        self.root = self._fit_node(X, y, 0, random.Random(self.seed))
        return self

    def _predict_one(self, node: TreeNode, row: list[float]) -> float:
        if node.feature is None or node.threshold is None or node.left is None or node.right is None:
            return node.value
        branch = node.left if row[node.feature] <= node.threshold else node.right
        return self._predict_one(branch, row)

    def predict(self, X: list[list[float]]) -> list[float]:
        assert self.root is not None
        return [self._predict_one(self.root, row) for row in X]


@dataclass
class RandomForestClassifier:
    n_estimators: int = 20
    max_depth: int = 4
    max_features: int = 2
    seed: int = 42
    trees: list[RegressionTree] = field(default_factory=list)

    def fit(self, X: list[list[float]], y: list[int]) -> "RandomForestClassifier":
        rng = random.Random(self.seed)
        n = len(X)
        self.trees = []
        y_float = [float(v) for v in y]
        for t in range(self.n_estimators):
            idxs = [rng.randrange(n) for _ in range(n)]
            bx = [X[i] for i in idxs]
            by = [y_float[i] for i in idxs]
            tree = RegressionTree(
                max_depth=self.max_depth,
                max_features=self.max_features,
                seed=self.seed + t + 1,
            ).fit(bx, by)
            self.trees.append(tree)
        return self

    def predict_proba(self, X: list[list[float]]) -> list[float]:
        all_preds = [tree.predict(X) for tree in self.trees]
        return [sum(col) / len(self.trees) for col in zip(*all_preds)]


@dataclass
class GradientBoostingClassifier:
    n_estimators: int = 55
    lr: float = 0.55
    max_depth: int = 3
    seed: int = 42
    base_logit: float = 0.0
    trees: list[RegressionTree] = field(default_factory=list)

    @staticmethod
    def _sigmoid(z: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))

    def fit(self, X: list[list[float]], y: list[int]) -> "GradientBoostingClassifier":
        p0 = min(0.99, max(0.01, statistics.mean(y)))
        self.base_logit = math.log(p0 / (1.0 - p0))
        logits = [self.base_logit] * len(y)
        self.trees = []
        for t in range(self.n_estimators):
            probs = [self._sigmoid(z) for z in logits]
            residuals = [float(yi) - pi for yi, pi in zip(y, probs)]
            tree = RegressionTree(max_depth=self.max_depth, seed=self.seed + t).fit(X, residuals)
            step = tree.predict(X)
            logits = [z + self.lr * s for z, s in zip(logits, step)]
            self.trees.append(tree)
        return self

    def predict_proba(self, X: list[list[float]]) -> list[float]:
        logits = [self.base_logit] * len(X)
        for tree in self.trees:
            step = tree.predict(X)
            logits = [z + self.lr * s for z, s in zip(logits, step)]
        return [self._sigmoid(z) for z in logits]


def generate_nonlinear_data(n: int = 320, seed: int = 42) -> tuple[list[list[float]], list[int]]:
    """Non-linear quadrant + threshold rules where linear boundaries fail."""
    rng = random.Random(seed)
    X: list[list[float]] = []
    y: list[int] = []
    for _ in range(n):
        x1 = rng.uniform(-2.0, 2.0)
        x2 = rng.uniform(-2.0, 2.0)
        x3 = rng.uniform(-1.0, 1.0)  # noise feature
        signal = (x1 * x2 > 0.25) or (abs(x1) > 1.45 and x2 > -0.5)
        if rng.random() < 0.06:
            signal = not signal
        X.append([x1, x2, x3])
        y.append(1 if signal else 0)
    return X, y


def accuracy(y_true: list[int], probs: list[float]) -> float:
    preds = [1 if p >= 0.5 else 0 for p in probs]
    return round(sum(1 for a, b in zip(y_true, preds) if a == b) / len(y_true), 4)


def main() -> int:
    X, y = generate_nonlinear_data(n=340, seed=42)
    X_tr, y_tr = X[:240], y[:240]
    X_te, y_te = X[240:], y[240:]

    stump = RegressionTree(max_depth=1).fit(X_tr, [float(v) for v in y_tr])
    rf = RandomForestClassifier(n_estimators=25, max_depth=4, max_features=2, seed=42).fit(X_tr, y_tr)
    gb = GradientBoostingClassifier(n_estimators=55, lr=0.55, max_depth=3, seed=42).fit(X_tr, y_tr)

    acc_stump = accuracy(y_te, stump.predict(X_te))
    acc_rf = accuracy(y_te, rf.predict_proba(X_te))
    acc_gb = accuracy(y_te, gb.predict_proba(X_te))

    print(f"Single Stump (Depth 1) Test Accuracy : {acc_stump:.4f}")
    print(f"Random Forest (25 trees) Test Acc    : {acc_rf:.4f}")
    print(f"Gradient Boosting (55 trees) Test Acc: {acc_gb:.4f}")

    assert acc_rf > acc_stump + 0.12
    assert acc_gb > acc_stump + 0.12
    print("All tree ensemble and boosting checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
