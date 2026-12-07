#!/usr/bin/env python3
"""Station 07 Example: Semantic and instance segmentation."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

Mask = list[list[int]]
RGBScene = list[list[tuple[int, int, int]]]


@dataclass(frozen=True)
class InstanceRegion:
    instance_id: int
    cls_id: int
    area: int
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)


def make_segmentation_scene(size: int = 20) -> tuple[RGBScene, Mask]:
    """Generate 20x20 RGB scene and ground-truth semantic mask (0=sky, 1=road, 2=vehicle)."""
    gt: Mask = [[0 for _ in range(size)] for _ in range(size)]
    scene: RGBScene = [[(30, 50, 120) for _ in range(size)] for _ in range(size)]

    # Road band (rows 13..19)
    for y in range(13, size):
        for x in range(size):
            gt[y][x] = 1
            scene[y][x] = (95, 95, 100)

    # Vehicle instance 1 (left) and instance 2 (right)
    for x1, y1, x2, y2 in [(2, 9, 7, 14), (12, 10, 17, 15)]:
        for y in range(y1, y2):
            for x in range(x1, x2):
                gt[y][x] = 2
                scene[y][x] = (210, 55, 45)
    return scene, gt


def predict_semantic_mask(scene: RGBScene) -> Mask:
    """Pixel-wise semantic classifier mapping RGB cues to {0: sky, 1: road, 2: vehicle}."""
    pred: Mask = []
    for row in scene:
        out_row: list[int] = []
        for r, g, b in row:
            if r > 150 and g < 100:
                out_row.append(2)
            elif abs(r - g) < 20 and abs(g - b) < 20 and r >= 70:
                out_row.append(1)
            else:
                out_row.append(0)
        pred.append(out_row)
    return pred


def compute_miou(pred: Mask, gt: Mask, num_classes: int = 3) -> tuple[float, dict[int, float]]:
    """Compute per-class IoU and mean IoU (mIoU) across semantic classes."""
    ious: dict[int, float] = {}
    for c in range(num_classes):
        inter = 0
        union = 0
        for prow, grow in zip(pred, gt):
            for p, g in zip(prow, grow):
                if p == c and g == c:
                    inter += 1
                if p == c or g == c:
                    union += 1
        ious[c] = round(inter / union, 4) if union > 0 else 1.0
    miou = round(sum(ious.values()) / num_classes, 4)
    return miou, ious


def extract_instances(semantic_mask: Mask, target_class: int = 2) -> tuple[Mask, list[InstanceRegion]]:
    """4-connected BFS connected-component instance labeling for a semantic class."""
    h, w = len(semantic_mask), len(semantic_mask[0])
    inst_map: Mask = [[0] * w for _ in range(h)]
    instances: list[InstanceRegion] = []
    next_id = 1

    for sy in range(h):
        for sx in range(w):
            if semantic_mask[sy][sx] != target_class or inst_map[sy][sx] != 0:
                continue
            q = deque([(sx, sy)])
            inst_map[sy][sx] = next_id
            coords: list[tuple[int, int]] = []
            while q:
                x, y = q.popleft()
                coords.append((x, y))
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < w and 0 <= ny < h and semantic_mask[ny][nx] == target_class and inst_map[ny][nx] == 0:
                        inst_map[ny][nx] = next_id
                        q.append((nx, ny))
            xs = [c[0] for c in coords]
            ys = [c[1] for c in coords]
            instances.append(
                InstanceRegion(next_id, target_class, len(coords), (min(xs), min(ys), max(xs) + 1, max(ys) + 1))
            )
            next_id += 1
    return inst_map, instances


def main() -> int:
    scene, gt_mask = make_segmentation_scene(20)
    pred_mask = predict_semantic_mask(scene)
    miou, class_ious = compute_miou(pred_mask, gt_mask, num_classes=3)
    inst_map, vehicle_instances = extract_instances(pred_mask, target_class=2)

    print(f"Semantic mIoU={miou:.4f} | Class IoUs (0=sky, 1=road, 2=vehicle)={class_ious}")
    print(f"Separated Vehicle Instances: {len(vehicle_instances)}")
    for inst in vehicle_instances:
        print(f"  Instance #{inst.instance_id}: area={inst.area} px | bbox={inst.bbox}")

    assert miou == 1.0
    assert len(vehicle_instances) == 2
    assert vehicle_instances[0].area == 25 and vehicle_instances[1].area == 25
    assert inst_map[11][4] == 1 and inst_map[12][14] == 2
    print("Station 07 Notebook: All self-checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
