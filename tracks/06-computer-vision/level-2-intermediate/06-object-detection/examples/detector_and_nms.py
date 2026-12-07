#!/usr/bin/env python3
"""Station 06 Example: Object detection."""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass

Box = tuple[int, int, int, int]  # (x1, y1, x2, y2)


@dataclass(frozen=True)
class Detection:
    cls: str
    score: float
    box: Box


TEMPLATES: dict[str, list[list[float]]] = {
    "box": [
        [1.0, 1.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, 1.0, 1.0],
    ],
    "cross": [
        [0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0],
    ],
}


def make_detection_scene(size: int = 24, seed: int = 42) -> tuple[list[list[float]], list[tuple[str, Box]]]:
    """Generate 24x24 grayscale scene with one 'box' and one 'cross' plus mild noise."""
    rng = random.Random(seed)
    img = [[rng.uniform(0.02, 0.12) for _ in range(size)] for _ in range(size)]
    gt_items = [("box", (3, 3, 8, 8)), ("cross", (14, 15, 19, 20))]
    for cls_name, (x1, y1, _, _) in gt_items:
        tmpl = TEMPLATES[cls_name]
        for dy in range(5):
            for dx in range(5):
                if tmpl[dy][dx] > 0.5:
                    img[y1 + dy][x1 + dx] = min(1.0, 0.88 + rng.uniform(-0.05, 0.05))
    return img, gt_items


def box_iou(a: Box, b: Box) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def sliding_window_detect(img: list[list[float]], score_thresh: float = 0.72) -> list[Detection]:
    """Scan 5x5 anchor template across every pixel location using patch match score."""
    h, w = len(img), len(img[0])
    proposals: list[Detection] = []
    for cls_name, tmpl in TEMPLATES.items():
        for y in range(h - 4):
            for x in range(w - 4):
                # Normalized 1 - MAE match score between patch and template
                err = sum(
                    abs(img[y + dy][x + dx] - tmpl[dy][dx])
                    for dy in range(5)
                    for dx in range(5)
                ) / 25.0
                score = round(1.0 - err, 4)
                if score >= score_thresh:
                    proposals.append(Detection(cls_name, score, (x, y, x + 5, y + 5)))
    return proposals


def greedy_nms(detections: list[Detection], iou_thresh: float = 0.25) -> list[Detection]:
    """Class-aware Greedy Non-Maximum Suppression."""
    kept: list[Detection] = []
    by_class: dict[str, list[Detection]] = {}
    for det in detections:
        by_class.setdefault(det.cls, []).append(det)
    for cls_dets in by_class.values():
        ordered = sorted(cls_dets, key=lambda d: d.score, reverse=True)
        while ordered:
            best = ordered.pop(0)
            kept.append(best)
            ordered = [d for d in ordered if box_iou(best.box, d.box) < iou_thresh]
    return sorted(kept, key=lambda d: d.score, reverse=True)


def main() -> int:
    scene, gt_items = make_detection_scene(24, seed=42)
    t0 = time.perf_counter()
    raw_proposals = sliding_window_detect(scene, score_thresh=0.68)
    final_dets = greedy_nms(raw_proposals, iou_thresh=0.20)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print(f"Raw Anchor Proposals (>0.68): {len(raw_proposals)}")
    print(f"Post-NMS Final Detections   : {len(final_dets)} | Time={elapsed_ms:.2f} ms")
    for det in final_dets:
        gt_box = next(b for c, b in gt_items if c == det.cls)
        iou = box_iou(det.box, gt_box)
        print(f"  cls={det.cls:<6} score={det.score:.4f} box={det.box} gt_iou={iou:.3f}")

    assert len(raw_proposals) > len(final_dets)
    assert len(final_dets) == 2
    det_map = {d.cls: d for d in final_dets}
    assert box_iou(det_map["box"].box, (3, 3, 8, 8)) == 1.0
    assert box_iou(det_map["cross"].box, (14, 15, 19, 20)) == 1.0
    print("Station 06 Notebook: All self-checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
