#!/usr/bin/env python3
"""Starter implementation for Level 1 Capstone: Image Classifier and Evaluation."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass

CLASSES = ("circle", "square", "triangle", "diamond")


def clamp_u8(val: float) -> int:
    return max(0, min(255, int(round(val))))


def render_rgb_shape(cls_name: str, rng: random.Random, size: int = 16) -> list[list[tuple[int, int, int]]]:
    """Render synthetic 16x16 RGB scene with foreground object and mild noise."""
    cx = size / 2.0 + rng.uniform(-1.3, 1.3)
    cy = size / 2.0 + rng.uniform(-1.3, 1.3)
    rad = rng.uniform(4.2, 5.4)
    palette = {"circle": (220, 70, 60), "square": (60, 190, 90), "triangle": (70, 120, 230), "diamond": (210, 170, 50)}
    fg_rgb = palette[cls_name]
    img: list[list[tuple[int, int, int]]] = []
    for y in range(size):
        row = []
        for x in range(size):
            dx, dy = x - cx, y - cy
            inside = False
            if cls_name == "circle":
                inside = (dx * dx + dy * dy) <= rad * rad
            elif cls_name == "square":
                inside = abs(dx) <= rad * 0.9 and abs(dy) <= rad * 0.9
            elif cls_name == "triangle":
                top, bot = cy - rad, cy + rad
                if top <= y <= bot:
                    inside = abs(x - cx) <= ((y - top) / max(1e-6, bot - top)) * rad * 1.15
            elif cls_name == "diamond":
                inside = (abs(dx) + abs(dy)) <= rad * 1.15
            base = fg_rgb if inside else (25, 28, 35)
            row.append(tuple(clamp_u8(c + rng.randint(-12, 12)) for c in base))  # type: ignore[arg-type]
        img.append(row)
    return img


def encode_ppm_p6(img: list[list[tuple[int, int, int]]]) -> bytes:
    h, w = len(img), len(img[0])
    header = f"P6\n{w} {h}\n255\n".encode("ascii")
    return header + bytes(c for row in img for rgb in row for c in rgb)


def rgb_to_gray(img: list[list[tuple[int, int, int]]]) -> list[list[int]]:
    return [[clamp_u8(0.299 * r + 0.587 * g + 0.114 * b) for (r, g, b) in row] for row in img]


def gaussian_blur_3x3(gray: list[list[int]]) -> list[list[float]]:
    k = [[1, 2, 1], [2, 4, 2], [1, 2, 1]]
    h, w = len(gray), len(gray[0])
    out = [[0.0] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            acc = 0.0
            for dy in (-1, 0, 1):
                ny = max(0, min(h - 1, y + dy))
                for dx in (-1, 0, 1):
                    nx = max(0, min(w - 1, x + dx))
                    acc += gray[ny][nx] * k[dy + 1][dx + 1]
            out[y][x] = acc / 16.0
    return out


def extract_hybrid_features(gray_smooth: list[list[float]]) -> list[float]:
    """24-dim feature vector: 4x4 grid pooling + 4 orientation energy bins + 4 geometric cues."""
    h, w = len(gray_smooth), len(gray_smooth[0])
    feats: list[float] = []
    for by in range(4):
        for bx in range(4):
            vals = [
                gray_smooth[y][x] / 255.0
                for y in range(by * 4, (by + 1) * 4)
                for x in range(bx * 4, (bx + 1) * 4)
            ]
            feats.append(sum(vals) / len(vals))

    ori_bins = [0.0] * 4  # 0, 45, 90, 135 deg
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            gx = gray_smooth[y][x + 1] - gray_smooth[y][x - 1]
            gy = gray_smooth[y + 1][x] - gray_smooth[y - 1][x]
            mag = math.hypot(gx, gy)
            ang = math.degrees(math.atan2(gy, gx)) % 180.0
            ori_bins[min(3, int(ang // 45.0))] += mag
    norm = math.sqrt(sum(v * v for v in ori_bins) + 1e-6)
    feats.extend(v / norm for v in ori_bins)

    fg = [(x, y) for y in range(h) for x in range(w) if gray_smooth[y][x] > 95.0]
    if fg:
        xs, ys = [p[0] for p in fg], [p[1] for p in fg]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        bw, bh = max(1, x1 - x0 + 1), max(1, y1 - y0 + 1)
        extent = len(fg) / (bw * bh)
        fg_set = set(fg)
        corners = sum(1 for cx, cy in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)) if (cx, cy) in fg_set) / 4.0
        top_w = sum(1 for x in range(x0, x1 + 1) if (x, y0 + max(0, bh // 5)) in fg_set) / bw
        bot_w = sum(1 for x in range(x0, x1 + 1) if (x, y1 - max(0, bh // 5)) in fg_set) / bw
        feats.extend([extent, corners, top_w, bot_w - top_w])
    else:
        feats.extend([0.0, 0.0, 0.0, 0.0])
    return feats


def softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


@dataclass
class VisionClassifier:
    num_features: int
    num_classes: int
    w: list[list[float]]
    b: list[float]

    @classmethod
    def init(cls, num_features: int, num_classes: int, seed: int = 42) -> "VisionClassifier":
        rng = random.Random(seed)
        return cls(
            num_features,
            num_classes,
            [[rng.uniform(-0.05, 0.05) for _ in range(num_features)] for _ in range(num_classes)],
            [0.0] * num_classes,
        )

    def predict_proba(self, x: list[float]) -> list[float]:
        return softmax([sum(self.w[c][j] * x[j] for j in range(self.num_features)) + self.b[c] for c in range(self.num_classes)])

    def fit(self, X: list[list[float]], y: list[int], epochs: int = 160, lr: float = 1.2, l2: float = 1e-3) -> None:
        n = len(X)
        for _ in range(epochs):
            gw = [[0.0] * self.num_features for _ in range(self.num_classes)]
            gb = [0.0] * self.num_classes
            for xi, target in zip(X, y):
                probs = self.predict_proba(xi)
                for c in range(self.num_classes):
                    g = probs[c] - (1.0 if c == target else 0.0)
                    gb[c] += g
                    for j in range(self.num_features):
                        gw[c][j] += g * xi[j]
            for c in range(self.num_classes):
                self.b[c] -= lr * (gb[c] / n)
                for j in range(self.num_features):
                    self.w[c][j] -= lr * ((gw[c][j] / n) + l2 * self.w[c][j])


def evaluate_predictions(probs_list: list[list[float]], targets: list[int]) -> dict:
    n_cls = len(CLASSES)
    cm = [[0] * n_cls for _ in range(n_cls)]
    top1_hits, top2_hits = 0, 0
    for probs, t in zip(probs_list, targets):
        ranked = sorted(range(n_cls), key=lambda i: probs[i], reverse=True)
        cm[t][ranked[0]] += 1
        top1_hits += int(ranked[0] == t)
        top2_hits += int(t in ranked[:2])
    f1s = []
    for c in range(n_cls):
        tp = cm[c][c]
        fp = sum(cm[r][c] for r in range(n_cls) if r != c)
        fn = sum(cm[c][col] for col in range(n_cls) if col != c)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append((2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0)
    return {
        "top1_acc": round(top1_hits / len(targets), 4),
        "top2_acc": round(top2_hits / len(targets), 4),
        "macro_f1": round(sum(f1s) / n_cls, 4),
        "confusion_matrix": cm,
    }


def main() -> int:
    rng_tr, rng_val = random.Random(42), random.Random(2026)
    X_train, y_train = [], []
    for idx, cname in enumerate(CLASSES):
        for _ in range(30):
            rgb = render_rgb_shape(cname, rng_tr)
            gray = rgb_to_gray(rgb)
            # Include original + flipped augmentation in training split
            for g_variant in (gray, [list(reversed(r)) for r in gray]):
                X_train.append(extract_hybrid_features(gaussian_blur_3x3(g_variant)))
                y_train.append(idx)

    X_val, y_val = [], []
    sample_ppm_bytes = b""
    for idx, cname in enumerate(CLASSES):
        for j in range(12):
            rgb = render_rgb_shape(cname, rng_val)
            if idx == 0 and j == 0:
                sample_ppm_bytes = encode_ppm_p6(rgb)
            X_val.append(extract_hybrid_features(gaussian_blur_3x3(rgb_to_gray(rgb))))
            y_val.append(idx)

    clf = VisionClassifier.init(len(X_train[0]), len(CLASSES), seed=42)
    clf.fit(X_train, y_train, epochs=180, lr=1.4, l2=1e-3)
    report = evaluate_predictions([clf.predict_proba(x) for x in X_val], y_val)
    report["sample_ppm_bytes"] = len(sample_ppm_bytes)

    print("Level 1 Vision Capstone Evaluation Report:")
    print(json.dumps(report, indent=2))

    assert len(sample_ppm_bytes) > 768
    assert report["top1_acc"] >= 0.85
    assert report["top2_acc"] >= 0.95
    assert report["macro_f1"] >= 0.85
    print("Starter Level 1 vision classifier checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
