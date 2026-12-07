#!/usr/bin/env python3
"""Station 17 Example: Modular Fit/Transform/Serialize Pipeline, Mini-Batch SGD & Early Stopping."""

from __future__ import annotations

import json
import math
import random
import statistics
import time
from dataclasses import dataclass, field


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


@dataclass
class ModularMLPipeline:
    """Unified preprocessing + Mini-Batch SGD classifier with JSON serialization (zero train/serve skew)."""

    batch_size: int = 32
    lr: float = 0.25
    l2: float = 0.005
    max_epochs: int = 120
    patience: int = 12
    seed: int = 42

    medians: list[float] = field(default_factory=list)
    means: list[float] = field(default_factory=list)
    stds: list[float] = field(default_factory=list)
    weights: list[float] = field(default_factory=list)
    bias: float = 0.0
    best_epoch: int = 0

    def _fit_transform_prep(self, X_raw: list[list[float | None]]) -> list[list[float]]:
        d = len(X_raw[0])
        self.medians = [
            statistics.median([float(r[j]) for r in X_raw if r[j] is not None]) for j in range(d)
        ]
        imputed = [
            [self.medians[j] if r[j] is None else float(r[j]) for j in range(d)] for r in X_raw
        ]
        self.means = [statistics.mean(r[j] for r in imputed) for j in range(d)]
        self.stds = [statistics.pstdev(r[j] for r in imputed) or 1.0 for j in range(d)]
        return [[(r[j] - self.means[j]) / self.stds[j] for j in range(d)] for r in imputed]

    def transform_only(self, X_raw: list[list[float | None]]) -> list[list[float]]:
        d = len(self.medians)
        return [
            [((self.medians[j] if r[j] is None else float(r[j])) - self.means[j]) / self.stds[j] for j in range(d)]
            for r in X_raw
        ]

    @staticmethod
    def _bce(X: list[list[float]], y: list[int], w: list[float], b: float) -> float:
        eps = 1e-12
        total = 0.0
        for r, yi in zip(X, y):
            p = sigmoid(sum(wi * xj for wi, xj in zip(w, r)) + b)
            total -= yi * math.log(max(eps, p)) + (1 - yi) * math.log(max(eps, 1.0 - p))
        return total / len(y)

    def fit(
        self,
        X_tr_raw: list[list[float | None]],
        y_tr: list[int],
        X_va_raw: list[list[float | None]],
        y_va: list[int],
    ) -> "ModularMLPipeline":
        X_tr = self._fit_transform_prep(X_tr_raw)
        X_va = self.transform_only(X_va_raw)
        d = len(X_tr[0])
        self.weights = [0.0] * d
        self.bias = 0.0

        rng = random.Random(self.seed)
        best_val_loss = float("inf")
        best_state = (list(self.weights), self.bias, 0)
        wait = 0

        indices = list(range(len(X_tr)))
        for epoch in range(1, self.max_epochs + 1):
            rng.shuffle(indices)
            step_lr = self.lr / (1.0 + 0.02 * epoch)
            for start in range(0, len(indices), self.batch_size):
                batch_idx = indices[start : start + self.batch_size]
                bn = len(batch_idx)
                gw = [0.0] * d
                gb = 0.0
                for idx in batch_idx:
                    row, yi = X_tr[idx], y_tr[idx]
                    diff = sigmoid(sum(wi * xj for wi, xj in zip(self.weights, row)) + self.bias) - yi
                    gb += diff
                    for j in range(d):
                        gw[j] += diff * row[j]
                for j in range(d):
                    self.weights[j] -= step_lr * (gw[j] / bn + self.l2 * self.weights[j])
                self.bias -= step_lr * (gb / bn)

            val_loss = self._bce(X_va, y_va, self.weights, self.bias)
            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                best_state = (list(self.weights), self.bias, epoch)
                wait = 0
            else:
                wait += 1
                if wait >= self.patience:
                    break

        self.weights, self.bias, self.best_epoch = best_state
        return self

    def predict_proba(self, X_raw: list[list[float | None]]) -> list[float]:
        Xs = self.transform_only(X_raw)
        return [sigmoid(sum(wi * xj for wi, xj in zip(self.weights, row)) + self.bias) for row in Xs]

    def to_json(self) -> str:
        return json.dumps(
            {
                "medians": self.medians,
                "means": self.means,
                "stds": self.stds,
                "weights": self.weights,
                "bias": self.bias,
                "best_epoch": self.best_epoch,
            }
        )

    @classmethod
    def from_json(cls, payload: str) -> "ModularMLPipeline":
        data = json.loads(payload)
        pipe = cls()
        pipe.medians = data["medians"]
        pipe.means = data["means"]
        pipe.stds = data["stds"]
        pipe.weights = data["weights"]
        pipe.bias = data["bias"]
        pipe.best_epoch = data["best_epoch"]
        return pipe


def main() -> int:
    rng = random.Random(42)
    X_raw: list[list[float | None]] = []
    y: list[int] = []
    for _ in range(360):
        x0 = None if rng.random() < 0.05 else rng.gauss(10.0, 3.0)
        x1 = rng.gauss(-2.0, 1.5)
        x2 = rng.uniform(0.0, 1.0)
        v0 = 10.0 if x0 is None else x0
        z = 0.6 * (v0 - 10.0) - 1.1 * (x1 + 2.0) + 0.8 * (x2 - 0.5)
        y.append(1 if rng.random() < sigmoid(z) else 0)
        X_raw.append([x0, x1, x2])

    pipe = ModularMLPipeline(batch_size=32, lr=0.25, max_epochs=120, patience=10, seed=42)
    pipe.fit(X_raw[:220], y[:220], X_raw[220:290], y[220:290])

    # Serialize and reload to verify zero train/serving skew
    artifact_json = pipe.to_json()
    reloaded = ModularMLPipeline.from_json(artifact_json)

    test_X = X_raw[290:]
    test_y = y[290:]
    probs_orig = pipe.predict_proba(test_X)

    latencies_ms: list[float] = []
    probs_served: list[float] = []
    for row in test_X:
        t0 = time.perf_counter()
        probs_served.append(reloaded.predict_proba([row])[0])
        latencies_ms.append((time.perf_counter() - t0) * 1000)

    max_skew = max(abs(a - b) for a, b in zip(probs_orig, probs_served))
    test_acc = sum(1 for yt, p in zip(test_y, probs_served) if (1 if p >= 0.5 else 0) == yt) / len(test_y)
    latencies_ms.sort()
    p95_ms = latencies_ms[int(0.95 * (len(latencies_ms) - 1))]

    print(f"Early Stopped at Epoch : {pipe.best_epoch} / {pipe.max_epochs}")
    print(f"Serialized Artifact KB : {len(artifact_json)/1024:.2f} KB")
    print(f"Train/Serving Max Skew : {max_skew:.12f}")
    print(f"Served Test Accuracy   : {test_acc:.4f} | Single-Row p95 Latency={p95_ms:.4f} ms")

    assert max_skew == 0.0
    assert test_acc > 0.78
    assert pipe.best_epoch <= pipe.max_epochs
    print("All modular pipeline, early stopping & serving checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
