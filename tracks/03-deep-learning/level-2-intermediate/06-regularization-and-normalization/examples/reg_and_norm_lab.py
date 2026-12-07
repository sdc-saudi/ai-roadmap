#!/usr/bin/env python3
"""Station 06 Example: Inverted Dropout, BatchNorm vs LayerNorm, and L2 regularization generalization gap."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


def inverted_dropout(activations: list[float], drop_prob: float, training: bool, rng: random.Random) -> list[float]:
    """Scale kept units by 1/(1-p) during training so eval needs zero rescaling."""
    if not training or drop_prob == 0.0:
        return list(activations)
    keep_prob = 1.0 - drop_prob
    return [(val / keep_prob if rng.random() < keep_prob else 0.0) for val in activations]


def layer_norm(vec: list[float], eps: float = 1e-5) -> list[float]:
    """Normalize across features of a single sample (independent of batch size)."""
    mean = sum(vec) / len(vec)
    var = sum((x - mean) ** 2 for x in vec) / len(vec)
    inv_std = 1.0 / math.sqrt(var + eps)
    return [(x - mean) * inv_std for x in vec]


@dataclass
class BatchNorm1D:
    num_features: int
    momentum: float = 0.1
    eps: float = 1e-5
    running_mean: list[float] = field(init=False)
    running_var: list[float] = field(init=False)

    def __post_init__(self) -> None:
        self.running_mean = [0.0] * self.num_features
        self.running_var = [1.0] * self.num_features

    def forward(self, batch: list[list[float]], training: bool = True) -> list[list[float]]:
        n = len(batch)
        out = [[0.0] * self.num_features for _ in range(n)]
        for j in range(self.num_features):
            col = [batch[i][j] for i in range(n)]
            if training:
                mu = sum(col) / n
                var = sum((v - mu) ** 2 for v in col) / n
                self.running_mean[j] = (1.0 - self.momentum) * self.running_mean[j] + self.momentum * mu
                self.running_var[j] = (1.0 - self.momentum) * self.running_var[j] + self.momentum * var
            else:
                mu = self.running_mean[j]
                var = self.running_var[j]
            inv_std = 1.0 / math.sqrt(var + self.eps)
            for i in range(n):
                out[i][j] = (batch[i][j] - mu) * inv_std
        return out


def fit_ridge_vs_unreg(l2_lambda: float) -> tuple[float, float, float]:
    """Demonstrate overfitting on high-dimensional noisy features vs L2 weight decay regularization."""
    rng = random.Random(42)
    num_feats = 18
    # True underlying signal: y = 2.0*x0 + noise, plus 17 spurious noise features
    def make_split(n: int) -> list[tuple[list[float], float]]:
        rows = []
        for _ in range(n):
            x0 = rng.uniform(-1.5, 1.5)
            feats = [x0] + [rng.gauss(0.0, 1.0) for _ in range(num_feats - 1)]
            y = 2.0 * x0 + rng.gauss(0.0, 0.7)
            rows.append((feats, y))
        return rows

    train_s, val_s = make_split(16), make_split(80)
    w = [0.0] * num_feats
    lr = 0.02
    for _ in range(400):
        grad = [0.0] * num_feats
        for feats, y in train_s:
            pred = sum(wi * fi for wi, fi in zip(w, feats))
            err = pred - y
            for j in range(num_feats):
                grad[j] += (2.0 * err * feats[j]) / len(train_s)
        for j in range(num_feats):
            w[j] -= lr * (grad[j] + 2.0 * l2_lambda * w[j])

    def mse(split: list[tuple[list[float], float]]) -> float:
        return sum((sum(wi * fi for wi, fi in zip(w, f)) - y) ** 2 for f, y in split) / len(split)

    tr_mse, va_mse = mse(train_s), mse(val_s)
    w_norm = math.sqrt(sum(wi * wi for wi in w))
    return tr_mse, va_mse, w_norm


def main() -> int:
    # 1. Inverted Dropout expected magnitude preservation
    rng = random.Random(42)
    vec = [1.0] * 1000
    dropped = inverted_dropout(vec, drop_prob=0.25, training=True, rng=rng)
    train_mean = sum(dropped) / len(dropped)
    eval_out = inverted_dropout([2.0, 4.0, 6.0], drop_prob=0.25, training=False, rng=rng)
    print(f"Inverted Dropout mean (p=0.25): train={train_mean:.4f} (target ~1.0) | eval={eval_out}")
    assert abs(train_mean - 1.0) < 0.08
    assert eval_out == [2.0, 4.0, 6.0]

    # 2. BatchNorm vs LayerNorm
    batch = [[10.0, 2.0, 1.0], [14.0, 6.0, 5.0], [12.0, 4.0, 3.0]]
    bn = BatchNorm1D(3)
    bn_out = bn.forward(batch, training=True)
    ln_out = [layer_norm(row) for row in batch]
    print(f"BatchNorm col0 mean={sum(r[0] for r in bn_out)/3:.5f} | LayerNorm row0 mean={sum(ln_out[0])/3:.5f}")
    assert abs(sum(ln_out[0]) / 3) < 1e-6

    # 3. L2 Weight Decay Generalization Gap
    tr0, va0, norm0 = fit_ridge_vs_unreg(l2_lambda=0.0)
    tr_reg, va_reg, norm_reg = fit_ridge_vs_unreg(l2_lambda=0.15)
    print(f"No Reg   -> train_mse={tr0:.4f}, val_mse={va0:.4f}, ||w||={norm0:.3f}")
    print(f"L2=0.15  -> train_mse={tr_reg:.4f}, val_mse={va_reg:.4f}, ||w||={norm_reg:.3f}")
    assert va_reg < va0 and norm_reg < norm0
    print("All Station 06 regularization & normalization checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
