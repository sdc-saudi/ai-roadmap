#!/usr/bin/env python3
"""Station 04 Example: Linear Regression (Ridge) & Logistic Regression via Gradient Descent."""

from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass, field


def standardize_fit_transform(
    X_train: list[list[float]], X_test: list[list[float]]
) -> tuple[list[list[float]], list[list[float]]]:
    d = len(X_train[0])
    means = [statistics.mean(row[j] for row in X_train) for j in range(d)]
    stds = [statistics.pstdev(row[j] for row in X_train) or 1.0 for j in range(d)]
    tr_s = [[(row[j] - means[j]) / stds[j] for j in range(d)] for row in X_train]
    te_s = [[(row[j] - means[j]) / stds[j] for j in range(d)] for row in X_test]
    return tr_s, te_s


@dataclass
class LinearRegressionGD:
    lr: float = 0.08
    epochs: int = 250
    l2: float = 0.01
    weights: list[float] = field(default_factory=list)
    bias: float = 0.0
    loss_history: list[float] = field(default_factory=list)

    def fit(self, X: list[list[float]], y: list[float]) -> "LinearRegressionGD":
        n, d = len(X), len(X[0])
        self.weights = [0.0] * d
        self.bias = 0.0
        self.loss_history = []
        for _ in range(self.epochs):
            preds = [sum(w * xj for w, xj in zip(self.weights, row)) + self.bias for row in X]
            errors = [p - yi for p, yi in zip(preds, y)]
            mse = sum(e * e for e in errors) / n
            self.loss_history.append(mse)
            grad_b = (2.0 / n) * sum(errors)
            for j in range(d):
                grad_w = (2.0 / n) * sum(e * X[i][j] for i, e in enumerate(errors)) + 2.0 * self.l2 * self.weights[j]
                self.weights[j] -= self.lr * grad_w
            self.bias -= self.lr * grad_b
        return self

    def predict(self, X: list[list[float]]) -> list[float]:
        return [sum(w * xj for w, xj in zip(self.weights, row)) + self.bias for row in X]


def sigmoid(z: float) -> float:
    z = max(-35.0, min(35.0, z))
    return 1.0 / (1.0 + math.exp(-z))


@dataclass
class LogisticRegressionGD:
    lr: float = 0.15
    epochs: int = 300
    l2: float = 0.01
    weights: list[float] = field(default_factory=list)
    bias: float = 0.0
    loss_history: list[float] = field(default_factory=list)

    def fit(self, X: list[list[float]], y: list[int]) -> "LogisticRegressionGD":
        n, d = len(X), len(X[0])
        self.weights = [0.0] * d
        self.bias = 0.0
        self.loss_history = []
        for _ in range(self.epochs):
            probs = [sigmoid(sum(w * xj for w, xj in zip(self.weights, row)) + self.bias) for row in X]
            eps = 1e-12
            bce = -sum(
                yi * math.log(max(eps, p)) + (1 - yi) * math.log(max(eps, 1.0 - p))
                for p, yi in zip(probs, y)
            ) / n
            self.loss_history.append(bce)
            diffs = [p - yi for p, yi in zip(probs, y)]
            grad_b = sum(diffs) / n
            for j in range(d):
                grad_w = (sum(df * X[i][j] for i, df in enumerate(diffs)) / n) + self.l2 * self.weights[j]
                self.weights[j] -= self.lr * grad_w
            self.bias -= self.lr * grad_b
        return self

    def predict_proba(self, X: list[list[float]]) -> list[float]:
        return [sigmoid(sum(w * xj for w, xj in zip(self.weights, row)) + self.bias) for row in X]

    def predict(self, X: list[list[float]], threshold: float = 0.5) -> list[int]:
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]


def r2_score(y_true: list[float], y_pred: list[float]) -> float:
    mu = statistics.mean(y_true)
    ss_res = sum((yt - yp) ** 2 for yt, yp in zip(y_true, y_pred))
    ss_tot = sum((yt - mu) ** 2 for yt in y_true) or 1.0
    return 1.0 - ss_res / ss_tot


def main() -> int:
    rng = random.Random(42)

    # Task A: Linear Regression (Cloud Monthly Cost Prediction)
    X_reg = [[rng.uniform(1, 32), rng.uniform(4, 128)] for _ in range(240)]
    y_reg = [15.0 + 4.5 * x[0] + 0.8 * x[1] + rng.gauss(0, 1.5) for x in X_reg]
    tr_Xr, te_Xr = standardize_fit_transform(X_reg[:180], X_reg[180:])
    reg = LinearRegressionGD(lr=0.1, epochs=250, l2=0.005).fit(tr_Xr, y_reg[:180])
    reg_r2 = r2_score(y_reg[180:], reg.predict(te_Xr))

    # Task B: Logistic Regression (Subscription Churn Classification)
    X_clf = [[rng.gauss(0, 1.2), rng.gauss(0, 1.2)] for _ in range(260)]
    y_clf = [1 if (1.8 * x[0] - 1.4 * x[1] + rng.gauss(0, 0.4)) > 0.2 else 0 for x in X_clf]
    tr_Xc, te_Xc = standardize_fit_transform(X_clf[:200], X_clf[200:])
    clf = LogisticRegressionGD(lr=0.2, epochs=250, l2=0.01).fit(tr_Xc, y_clf[:200])
    preds_clf = clf.predict(te_Xc)
    acc = sum(1 for yt, yp in zip(y_clf[200:], preds_clf) if yt == yp) / len(preds_clf)

    print(f"Linear Regression  MSE : {reg.loss_history[0]:.2f} -> {reg.loss_history[-1]:.2f} | Test R2={reg_r2:.4f}")
    print(f"Logistic Regression BCE: {clf.loss_history[0]:.4f} -> {clf.loss_history[-1]:.4f} | Test Acc={acc:.4f}")

    assert reg.loss_history[-1] < reg.loss_history[0] * 0.1
    assert reg_r2 > 0.96
    assert clf.loss_history[-1] < clf.loss_history[0] * 0.5
    assert acc > 0.88
    print("All linear & logistic regression gradient descent checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
