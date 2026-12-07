#!/usr/bin/env python3
"""Station 04 Example: Image classification basics."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

CLASSES = ("circle", "square", "triangle")


def render_shape(cls_name: str, rng: random.Random, size: int = 16) -> list[list[int]]:
    """Render synthetic 16x16 grayscale shape with slight shift, scale, and sensor noise."""
    cx = size / 2.0 + rng.uniform(-1.5, 1.5)
    cy = size / 2.0 + rng.uniform(-1.5, 1.5)
    rad = rng.uniform(4.0, 5.5)
    img: list[list[int]] = []
    for y in range(size):
        row: list[int] = []
        for x in range(size):
            inside = False
            dx, dy = x - cx, y - cy
            if cls_name == "circle":
                inside = (dx * dx + dy * dy) <= rad * rad
            elif cls_name == "square":
                inside = abs(dx) <= rad * 0.9 and abs(dy) <= rad * 0.9
            elif cls_name == "triangle":
                top = cy - rad
                bot = cy + rad
                if top <= y <= bot:
                    half_w = ((y - top) / max(1e-6, bot - top)) * rad * 1.1
                    inside = abs(x - cx) <= half_w
            base = 210 if inside else 25
            noisy = max(0, min(255, base + rng.randint(-12, 12)))
            row.append(noisy)
        img.append(row)
    return img


def extract_shape_features(img: list[list[int]]) -> list[float]:
    """Extract 20 translation-aware features: 4x4 pooled grid + 4 geometric descriptors."""
    h, w = len(img), len(img[0])
    feats: list[float] = []
    # 4x4 spatial cell normalized intensities (16 features)
    for by in range(4):
        for bx in range(4):
            patch = [
                img[y][x] / 255.0
                for y in range(by * 4, (by + 1) * 4)
                for x in range(bx * 4, (bx + 1) * 4)
            ]
            feats.append(sum(patch) / len(patch))

    # Translation-invariant bounding-box geometric descriptors (4 features)
    fg_pts = [(x, y) for y in range(h) for x in range(w) if img[y][x] > 120]
    if not fg_pts:
        return feats + [0.0, 0.0, 0.0, 0.0]
    xs = [p[0] for p in fg_pts]
    ys = [p[1] for p in fg_pts]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    bw, bh = max(1, x1 - x0 + 1), max(1, y1 - y0 + 1)
    extent = len(fg_pts) / (bw * bh)  # ~1.0 square, ~0.785 circle, ~0.50 triangle
    fg_set = set(fg_pts)
    corner_hits = sum(
        1 for cx, cy in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)) if (cx, cy) in fg_set
    ) / 4.0  # ~1.0 square, ~0.0 circle/diamond, ~0.5 triangle bottom
    top_w = sum(1 for x in range(x0, x1 + 1) if (x, y0 + max(0, bh // 5)) in fg_set) / bw
    bot_w = sum(1 for x in range(x0, x1 + 1) if (x, y1 - max(0, bh // 5)) in fg_set) / bw
    feats.extend([extent, corner_hits, top_w, bot_w - top_w])
    return feats


def softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


@dataclass
class SoftmaxClassifier:
    """Linear softmax image classifier trained with SGD + L2 weight decay."""

    num_features: int
    num_classes: int
    weights: list[list[float]]
    bias: list[float]

    @classmethod
    def create(cls, num_features: int, num_classes: int, seed: int = 42) -> "SoftmaxClassifier":
        rng = random.Random(seed)
        w = [[rng.uniform(-0.05, 0.05) for _ in range(num_features)] for _ in range(num_classes)]
        b = [0.0] * num_classes
        return cls(num_features, num_classes, w, b)

    def predict_proba(self, x: list[float]) -> list[float]:
        logits = [
            sum(self.weights[c][j] * x[j] for j in range(self.num_features)) + self.bias[c]
            for c in range(self.num_classes)
        ]
        return softmax(logits)

    def predict(self, x: list[float]) -> int:
        probs = self.predict_proba(x)
        return max(range(self.num_classes), key=lambda idx: probs[idx])

    def fit(
        self,
        X: list[list[float]],
        y: list[int],
        epochs: int = 120,
        lr: float = 0.8,
        l2: float = 1e-3,
    ) -> list[float]:
        losses: list[float] = []
        n = len(X)
        for _ in range(epochs):
            total_loss = 0.0
            grad_w = [[0.0] * self.num_features for _ in range(self.num_classes)]
            grad_b = [0.0] * self.num_classes
            for xi, target in zip(X, y):
                probs = self.predict_proba(xi)
                total_loss += -math.log(max(1e-9, probs[target]))
                for c in range(self.num_classes):
                    err = probs[c] - (1.0 if c == target else 0.0)
                    grad_b[c] += err
                    for j in range(self.num_features):
                        grad_w[c][j] += err * xi[j]
            for c in range(self.num_classes):
                self.bias[c] -= lr * (grad_b[c] / n)
                for j in range(self.num_features):
                    self.weights[c][j] -= lr * ((grad_w[c][j] / n) + l2 * self.weights[c][j])
            losses.append(round(total_loss / n, 4))
        return losses


def build_dataset(per_class: int, seed: int) -> tuple[list[list[float]], list[int]]:
    rng = random.Random(seed)
    X, y = [], []
    for idx, cname in enumerate(CLASSES):
        for _ in range(per_class):
            X.append(extract_shape_features(render_shape(cname, rng)))
            y.append(idx)
    return X, y


def main() -> int:
    X_train, y_train = build_dataset(per_class=40, seed=42)
    X_val, y_val = build_dataset(per_class=15, seed=99)

    clf = SoftmaxClassifier.create(num_features=len(X_train[0]), num_classes=len(CLASSES), seed=42)
    loss_history = clf.fit(X_train, y_train, epochs=150, lr=1.2, l2=1e-3)

    train_acc = sum(1 for x, t in zip(X_train, y_train) if clf.predict(x) == t) / len(y_train)
    val_acc = sum(1 for x, t in zip(X_val, y_val) if clf.predict(x) == t) / len(y_val)

    print(f"Dataset Split: Train={len(X_train)} | Val={len(X_val)} | Feature Dim={len(X_train[0])}")
    print(f"Loss Curve   : Epoch 1={loss_history[0]:.4f} -> Epoch 75={loss_history[74]:.4f} -> Epoch 150={loss_history[-1]:.4f}")
    print(f"Accuracy     : Train={train_acc:.2%} | Validation={val_acc:.2%}")
    sample_probs = [round(p, 3) for p in clf.predict_proba(X_val[0])]
    print(f"Sample Val[0] (true={CLASSES[y_val[0]]}) probs={dict(zip(CLASSES, sample_probs))}")

    assert loss_history[-1] < loss_history[0]
    assert train_acc >= 0.90
    assert val_acc >= 0.85
    assert abs(sum(clf.predict_proba(X_val[0])) - 1.0) < 1e-6
    print("Station 04 Notebook: All self-checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
