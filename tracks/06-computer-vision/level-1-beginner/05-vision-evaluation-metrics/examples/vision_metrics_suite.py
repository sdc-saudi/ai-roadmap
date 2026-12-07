#!/usr/bin/env python3
"""Station 05 Example: Vision evaluation metrics."""

from __future__ import annotations

from dataclasses import dataclass

Box = tuple[float, float, float, float]  # (x1, y1, x2, y2)


def top_k_accuracy(probs_list: list[list[float]], targets: list[int], k: int = 1) -> float:
    """Compute Top-K classification accuracy."""
    hits = 0
    for probs, target in zip(probs_list, targets):
        top_k_idx = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)[:k]
        if target in top_k_idx:
            hits += 1
    return hits / max(1, len(targets))


def confusion_matrix_and_f1(preds: list[int], targets: list[int], num_classes: int) -> dict:
    """Compute confusion matrix, per-class Precision/Recall/F1, and Macro-F1."""
    cm = [[0] * num_classes for _ in range(num_classes)]
    for p, t in zip(preds, targets):
        cm[t][p] += 1
    f1s: list[float] = []
    for c in range(num_classes):
        tp = cm[c][c]
        fp = sum(cm[r][c] for r in range(num_classes) if r != c)
        fn = sum(cm[c][col] for col in range(num_classes) if col != c)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        f1s.append(round(f1, 4))
    return {"matrix": cm, "per_class_f1": f1s, "macro_f1": round(sum(f1s) / num_classes, 4)}


def box_iou(a: Box, b: Box) -> float:
    """Compute Intersection over Union (IoU) between two axis-aligned boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def dice_coefficient(pred_mask: list[list[int]], gt_mask: list[list[int]]) -> float:
    """Compute binary segmentation Dice coefficient: 2*|A n B| / (|A| + |B|)."""
    inter = 0
    area_p = 0
    area_g = 0
    for prow, grow in zip(pred_mask, gt_mask):
        for p, g in zip(prow, grow):
            area_p += int(p == 1)
            area_g += int(g == 1)
            inter += int(p == 1 and g == 1)
    denom = area_p + area_g
    return (2.0 * inter / denom) if denom > 0 else 1.0


@dataclass(frozen=True)
class DetectionItem:
    image_id: str
    cls: str
    score: float
    box: Box


def average_precision(
    preds: list[DetectionItem],
    gts: dict[tuple[str, str], list[Box]],
    cls_name: str,
    iou_thresh: float = 0.5,
) -> float:
    """Compute all-point interpolated AP for a single class at a given IoU threshold."""
    cls_preds = sorted([p for p in preds if p.cls == cls_name], key=lambda d: d.score, reverse=True)
    matched: dict[tuple[str, str], list[bool]] = {
        k: [False] * len(v) for k, v in gts.items() if k[1] == cls_name
    }
    total_gt = sum(len(v) for k, v in gts.items() if k[1] == cls_name)
    if total_gt == 0:
        return 0.0

    tps: list[int] = []
    fps: list[int] = []
    for pred in cls_preds:
        key = (pred.image_id, cls_name)
        gt_boxes = gts.get(key, [])
        best_iou = 0.0
        best_idx = -1
        for i, gb in enumerate(gt_boxes):
            if not matched[key][i]:
                iou = box_iou(pred.box, gb)
                if iou > best_iou:
                    best_iou, best_idx = iou, i
        if best_iou >= iou_thresh and best_idx >= 0:
            matched[key][best_idx] = True
            tps.append(1)
            fps.append(0)
        else:
            tps.append(0)
            fps.append(1)

    cum_tp, cum_fp = 0, 0
    recalls, precisions = [0.0], [1.0]
    for tp, fp in zip(tps, fps):
        cum_tp += tp
        cum_fp += fp
        recalls.append(cum_tp / total_gt)
        precisions.append(cum_tp / (cum_tp + cum_fp))
    recalls.append(1.0)
    precisions.append(0.0)
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])
    ap = sum((recalls[i + 1] - recalls[i]) * precisions[i + 1] for i in range(len(recalls) - 1) if recalls[i + 1] > recalls[i])
    return round(ap, 4)


def main() -> int:
    probs = [
        [0.70, 0.20, 0.10],
        [0.35, 0.50, 0.15],
        [0.10, 0.30, 0.60],
        [0.45, 0.40, 0.15],
    ]
    targets = [0, 0, 2, 1]
    preds = [max(range(3), key=lambda i: p[i]) for p in probs]

    top1 = top_k_accuracy(probs, targets, k=1)
    top2 = top_k_accuracy(probs, targets, k=2)
    cm_info = confusion_matrix_and_f1(preds, targets, num_classes=3)

    gts = {
        ("img1", "car"): [(10, 10, 50, 50)],
        ("img2", "car"): [(20, 20, 60, 60)],
        ("img1", "person"): [(5, 5, 15, 35)],
    }
    det_preds = [
        DetectionItem("img1", "car", 0.95, (12, 11, 51, 49)),
        DetectionItem("img2", "car", 0.85, (22, 22, 58, 58)),
        DetectionItem("img2", "car", 0.60, (0, 0, 10, 10)),
        DetectionItem("img1", "person", 0.90, (5, 5, 16, 34)),
    ]
    ap_car = average_precision(det_preds, gts, "car", iou_thresh=0.5)
    ap_person = average_precision(det_preds, gts, "person", iou_thresh=0.5)
    mean_ap = round((ap_car + ap_person) / 2.0, 4)

    gt_mask = [[1, 1, 0], [1, 1, 0], [0, 0, 0]]
    pred_mask = [[1, 1, 0], [0, 1, 1], [0, 0, 0]]
    dice = dice_coefficient(pred_mask, gt_mask)

    print(f"Top-1 Acc={top1:.2%} | Top-2 Acc={top2:.2%} | Macro-F1={cm_info['macro_f1']:.4f}")
    print(f"Confusion Matrix : {cm_info['matrix']}")
    print(f"AP@0.5 (car)={ap_car:.4f} | AP@0.5 (person)={ap_person:.4f} | mAP@0.5={mean_ap:.4f}")
    print(f"Segmentation Dice={dice:.4f}")

    assert top1 == 0.5 and top2 == 1.0
    assert round(box_iou((0, 0, 10, 10), (5, 0, 15, 10)), 4) == round(50 / 150, 4)
    assert ap_car == 1.0 and ap_person == 1.0 and mean_ap == 1.0
    assert round(dice, 4) == 0.75
    print("Station 05 Notebook: All self-checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
