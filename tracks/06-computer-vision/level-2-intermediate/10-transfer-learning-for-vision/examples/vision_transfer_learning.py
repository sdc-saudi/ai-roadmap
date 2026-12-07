#!/usr/bin/env python3
"""Station 10 Example: Transfer learning for vision."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

SURFACE_CLASSES = ("clean", "crack", "spot")


def make_surface_patch(cls_name: str, rng: random.Random, size: int = 12) -> list[list[float]]:
    """Create 12x12 industrial surface inspection image with small-sample variations."""
    img = [[0.5 + rng.uniform(-0.08, 0.08) for _ in range(size)] for _ in range(size)]
    offset = rng.randint(-1, 1)
    if cls_name == "crack":
        y_mid = size // 2 + offset
        for x in range(1, size - 1):
            img[y_mid][x] = 0.08 + rng.uniform(-0.04, 0.04)
            img[max(0, y_mid - 1)][x] = 0.25
    elif cls_name == "spot":
        cx, cy = size // 2 + offset, size // 2 + rng.randint(-1, 1)
        for y in range(size):
            for x in range(size):
                if (x - cx) ** 2 + (y - cy) ** 2 <= 4.5:
                    img[y][x] = 0.92 + rng.uniform(-0.05, 0.04)
    return [[max(0.0, min(1.0, v)) for v in row] for row in img]


# Pretrained 3x3 convolutional edge/blob filters (simulating pretrained backbone Conv1 weights)
PRETRAINED_FILTERS: list[list[list[float]]] = [
    [[-1, -1, -1], [2, 2, 2], [-1, -1, -1]],     # Horizontal line detector
    [[-1, 2, -1], [-1, 2, -1], [-1, 2, -1]],     # Vertical line detector
    [[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]],   # Center blob/spot detector
    [[1, 1, 1], [1, 1, 1], [1, 1, 1]],           # Low-pass mean intensity
]


def conv_backbone_features(img: list[list[float]], filters: list[list[list[float]]]) -> list[float]:
    """Apply 4 3x3 filters + 2x2 global spatial pooling -> 16-dim visual embedding."""
    h, w = len(img), len(img[0])
    emb: list[float] = []
    for filt in filters:
        fmap = [[0.0] * (w - 2) for _ in range(h - 2)]
        for y in range(h - 2):
            for x in range(w - 2):
                val = sum(img[y + dy][x + dx] * filt[dy][dx] for dy in range(3) for dx in range(3))
                fmap[y][x] = max(0.0, val)  # ReLU activation
        # 2x2 quadrant average pooling (4 regions per filter -> 4*4 = 16 features)
        mid_y, mid_x = (h - 2) // 2, (w - 2) // 2
        quads = [
            (0, mid_y, 0, mid_x),
            (0, mid_y, mid_x, w - 2),
            (mid_y, h - 2, 0, mid_x),
            (mid_y, h - 2, mid_x, w - 2),
        ]
        for y0, y1, x0, x1 in quads:
            vals = [fmap[r][c] for r in range(y0, y1) for c in range(x0, x1)]
            emb.append(math.tanh((sum(vals) / len(vals)) / 3.0))
    return emb


def softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


@dataclass
class TransferVisionModel:
    """Two-stage model: Conv filters (pretrained or random) + linear adaptation layer + Softmax head."""

    filters: list[list[list[float]]]
    adapter_scale: list[float]  # 16 diagonal backbone adaptation params
    head_w: list[list[float]]
    head_b: list[float]

    @classmethod
    def create(cls, use_pretrained: bool, seed: int = 42) -> "TransferVisionModel":
        rng = random.Random(seed)
        if use_pretrained:
            filters = [[row[:] for row in f] for f in PRETRAINED_FILTERS]
        else:
            filters = [
                [[rng.uniform(-1.0, 1.0) for _ in range(3)] for _ in range(3)]
                for _ in range(4)
            ]
        return cls(
            filters=filters,
            adapter_scale=[1.0] * 16,
            head_w=[[rng.uniform(-0.05, 0.05) for _ in range(16)] for _ in range(3)],
            head_b=[0.0, 0.0, 0.0],
        )

    def predict_proba(self, img: list[list[float]]) -> tuple[list[float], list[float]]:
        base_feat = conv_backbone_features(img, self.filters)
        adapted = [base_feat[i] * self.adapter_scale[i] for i in range(16)]
        logits = [sum(self.head_w[c][j] * adapted[j] for j in range(16)) + self.head_b[c] for c in range(3)]
        return softmax(logits), base_feat

    def fit(
        self,
        imgs: list[list[list[float]]],
        labels: list[int],
        epochs: int = 60,
        lr_head: float = 0.8,
        lr_backbone: float = 0.0,
    ) -> dict[str, int]:
        """Train head and optionally unfreeze adapter scale with discriminative LR."""
        n = len(imgs)
        trainable_params = len(self.head_b) + sum(len(r) for r in self.head_w)
        if lr_backbone > 0.0:
            trainable_params += len(self.adapter_scale)

        for _ in range(epochs):
            gw = [[0.0] * 16 for _ in range(3)]
            gb = [0.0] * 3
            ga = [0.0] * 16
            for img, target in zip(imgs, labels):
                probs, base_feat = self.predict_proba(img)
                for c in range(3):
                    err = probs[c] - (1.0 if c == target else 0.0)
                    gb[c] += err
                    for j in range(16):
                        gw[c][j] += err * (base_feat[j] * self.adapter_scale[j])
                        if lr_backbone > 0.0:
                            ga[j] += err * self.head_w[c][j] * base_feat[j]
            for c in range(3):
                self.head_b[c] -= lr_head * (gb[c] / n)
                for j in range(16):
                    self.head_w[c][j] -= lr_head * ((gw[c][j] / n) + 1e-3 * self.head_w[c][j])
            if lr_backbone > 0.0:
                for j in range(16):
                    self.adapter_scale[j] -= lr_backbone * (ga[j] / n)
        return {"trainable_params": trainable_params}


def eval_accuracy(model: TransferVisionModel, imgs: list[list[list[float]]], labels: list[int]) -> float:
    hits = 0
    for img, t in zip(imgs, labels):
        probs, _ = model.predict_proba(img)
        if max(range(3), key=lambda i: probs[i]) == t:
            hits += 1
    return round(hits / max(1, len(labels)), 4)


def main() -> int:
    rng_tr, rng_val = random.Random(42), random.Random(99)
    # Small labeled target dataset: only 5 images per class (15 train total)
    tr_imgs, tr_labels = [], []
    val_imgs, val_labels = [], []
    for idx, cname in enumerate(SURFACE_CLASSES):
        for _ in range(5):
            tr_imgs.append(make_surface_patch(cname, rng_tr))
            tr_labels.append(idx)
        for _ in range(12):
            val_imgs.append(make_surface_patch(cname, rng_val))
            val_labels.append(idx)

    scratch = TransferVisionModel.create(use_pretrained=False, seed=7)
    s_info = scratch.fit(tr_imgs, tr_labels, epochs=70, lr_head=0.9, lr_backbone=0.1)
    scratch_acc = eval_accuracy(scratch, val_imgs, val_labels)

    frozen = TransferVisionModel.create(use_pretrained=True, seed=7)
    f_info = frozen.fit(tr_imgs, tr_labels, epochs=70, lr_head=0.9, lr_backbone=0.0)
    frozen_acc = eval_accuracy(frozen, val_imgs, val_labels)

    unfrozen = TransferVisionModel.create(use_pretrained=True, seed=7)
    # Stage 1: train head while backbone frozen; Stage 2: discriminative fine-tuning (0.1x LR)
    unfrozen.fit(tr_imgs, tr_labels, epochs=35, lr_head=0.9, lr_backbone=0.0)
    u_info = unfrozen.fit(tr_imgs, tr_labels, epochs=35, lr_head=0.6, lr_backbone=0.06)
    unfrozen_acc = eval_accuracy(unfrozen, val_imgs, val_labels)

    print(f"Small-Data Split: Train={len(tr_imgs)} (5/class) | Val={len(val_imgs)}")
    print(f"1. Random Scratch   : params={s_info['trainable_params']} | Val Acc={scratch_acc:.2%}")
    print(f"2. Frozen Pretrained: params={f_info['trainable_params']} | Val Acc={frozen_acc:.2%}")
    print(f"3. Progressive FT   : params={u_info['trainable_params']} | Val Acc={unfrozen_acc:.2%}")

    assert frozen_acc >= scratch_acc
    assert unfrozen_acc >= 0.88
    assert f_info["trainable_params"] < u_info["trainable_params"]
    print("Station 10 Notebook: All self-checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
