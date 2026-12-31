"""Track 06 / Station 05: Production Vision Evaluation Metrics Suite.

Real ``torchvision.ops.box_iou``, ``torch``, ``cv2``, ``numpy``, ``scikit-learn``, and
``matplotlib`` evaluation suite covering four essential production CV audit pillars:
  1. Exact COCO ``AP@50``, ``AP@75``, and ``mAP@[0.50:0.95]`` across all 10 IoU
     thresholds (``0.50..0.95``), 101-point precision-envelope interpolation, strict
     1-to-1 greedy matching (penalizing duplicate detections as FP), and per-scale
     ``AP_small`` / ``AP_medium`` / ``AP_large`` breakdown.
  2. Vectorized multi-class confusion-matrix ``mIoU``, ``Dice``, and morphological
     ``Boundary F1`` (via ``cv2.morphologyEx`` + ``cv2.distanceTransform``) with safe
     absent-class exclusion (zero ``NaN`` corruption when a class has 0 GT and 0 pred).
  3. Confidence calibration: Expected Calibration Error (``ECE``), reliability bin
     diagnostics, and accuracy-preserving NLL Temperature Scaling ($T^*$) on a real
     compact trained PyTorch classifier cross-checked with ``scikit-learn`` Macro-F1.
  4. Visual corruption robustness slicing using real ``cv2`` transforms (``clean``,
     ``gaussian_blur``, ``low_light_gamma``, ``sensor_noise``, ``occlusion``).
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score
from torchvision.ops import box_iou

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

cv2.setNumThreads(1)
torch.set_num_threads(1)

DET_CLASSES: tuple[str, ...] = ("defect_crack", "bolt_head", "connector_pin")
SEG_CLASSES: tuple[str, ...] = ("background", "component", "scratch", "rare_void")
CLS_CLASSES: tuple[str, ...] = ("ring_part", "bar_part", "diamond_part")
COCO_IOU_THRESHOLDS: tuple[float, ...] = tuple(round(0.50 + 0.05 * k, 2) for k in range(10))
COCO_AREA_RANGES: dict[str, tuple[float, float]] = {
    "all": (0.0, float("inf")),
    "small": (0.0, 32.0 * 32.0),
    "medium": (32.0 * 32.0, 96.0 * 96.0),
    "large": (96.0 * 96.0, float("inf")),
}


@dataclass(frozen=True)
class VisionMetricsConfig:
    """Configuration for deterministic Track 06 / Station 05 evaluation suite."""

    seed: int = 42
    n_det_images: int = 24
    n_seg_images: int = 12
    seg_size: int = 64
    cls_image_size: int = 32
    cls_train_per_class: int = 48
    cls_cal_per_class: int = 36
    cls_test_per_class: int = 36
    cls_epochs: int = 14
    ece_bins: int = 10


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Pillar 1: Exact COCO AP@50, mAP@[0.50:0.95], 101-pt interp, scale buckets
# ---------------------------------------------------------------------------


def _box_areas_xyxy(boxes: np.ndarray) -> np.ndarray:
    if boxes.size == 0:
        return np.zeros((0,), dtype=np.float32)
    w = np.clip(boxes[:, 2] - boxes[:, 0], 0.0, None)
    h = np.clip(boxes[:, 3] - boxes[:, 1], 0.0, None)
    return (w * h).astype(np.float32)


def generate_detection_benchmark(
    n_images: int = 24,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build a realistic multi-image, multi-class detection benchmark across small/medium/large scales.

    Includes true positives with scale-dependent localization jitter (small objects have
    higher relative jitter, mirroring real detectors), duplicate detections on the same GT
    box (must be penalized as FP), class swaps, and pure false alarms.
    """
    rng = np.random.default_rng(seed)
    gts: list[dict[str, Any]] = []
    preds: list[dict[str, Any]] = []

    scale_specs = [
        ("small", 18.0, 26.0, 0.20, 0.18),   # area 324..676 (< 32^2)
        ("medium", 48.0, 74.0, 0.09, 0.08),  # area 2304..5476 (32^2..96^2)
        ("large", 108.0, 140.0, 0.05, 0.04), # area 11664..19600 (>= 96^2)
    ]

    for img_id in range(n_images):
        gt_boxes: list[list[float]] = []
        gt_labels: list[int] = []
        pred_boxes: list[list[float]] = []
        pred_labels: list[int] = []
        pred_scores: list[float] = []

        # 3 objects per image covering all 3 scale buckets & classes
        for slot_idx, (_scale_name, lo_sz, hi_sz, jitter_frac, miss_prob) in enumerate(scale_specs):
            cls_id = (img_id + slot_idx) % len(DET_CLASSES)
            bw = float(rng.uniform(lo_sz, hi_sz))
            bh = float(rng.uniform(lo_sz, hi_sz))
            x1 = float(rng.uniform(10.0, 320.0 - bw))
            y1 = float(rng.uniform(10.0, 320.0 - bh))
            box = [x1, y1, x1 + bw, y1 + bh]
            gt_boxes.append(box)
            gt_labels.append(cls_id)

            if float(rng.random()) < miss_prob:
                continue

            # Primary detection with realistic scale-dependent localization jitter
            dx1 = float(rng.normal(0.0, bw * jitter_frac))
            dy1 = float(rng.normal(0.0, bh * jitter_frac))
            dx2 = float(rng.normal(0.0, bw * jitter_frac))
            dy2 = float(rng.normal(0.0, bh * jitter_frac))
            pbox = [
                max(0.0, x1 + dx1),
                max(0.0, y1 + dy1),
                max(x1 + dx1 + 4.0, x1 + bw + dx2),
                max(y1 + dy1 + 4.0, y1 + bh + dy2),
            ]
            base_score = float(np.clip(rng.uniform(0.62, 0.98) - 0.12 * (slot_idx == 0), 0.25, 0.99))
            pred_boxes.append(pbox)
            pred_labels.append(cls_id)
            pred_scores.append(base_score)

            # Inject high-confidence duplicate detection on ~35% of medium/large boxes
            if slot_idx >= 1 and float(rng.random()) < 0.42:
                dup_box = [pbox[0] + 1.5, pbox[1] + 1.5, pbox[2] - 1.0, pbox[3] - 1.0]
                pred_boxes.append(dup_box)
                pred_labels.append(cls_id)
                pred_scores.append(max(0.20, base_score - 0.06))

        # Add 1 spurious false-positive background detection per image
        fp_sz = float(rng.uniform(22.0, 72.0))
        fx1 = float(rng.uniform(0.0, 320.0 - fp_sz))
        fy1 = float(rng.uniform(0.0, 320.0 - fp_sz))
        pred_boxes.append([fx1, fy1, fx1 + fp_sz, fy1 + fp_sz])
        pred_labels.append(int(rng.integers(0, len(DET_CLASSES))))
        pred_scores.append(float(rng.uniform(0.20, 0.68)))

        gts.append(
            {
                "image_id": img_id,
                "boxes": np.asarray(gt_boxes, dtype=np.float32),
                "labels": np.asarray(gt_labels, dtype=np.int64),
            }
        )
        preds.append(
            {
                "image_id": img_id,
                "boxes": np.asarray(pred_boxes, dtype=np.float32),
                "labels": np.asarray(pred_labels, dtype=np.int64),
                "scores": np.asarray(pred_scores, dtype=np.float32),
            }
        )
    return gts, preds


def compute_class_ap_coco101(
    gts: list[dict[str, Any]],
    preds: list[dict[str, Any]],
    *,
    class_id: int,
    iou_threshold: float,
    area_range: tuple[float, float] = (0.0, float("inf")),
    penalize_duplicates: bool = True,
) -> dict[str, Any]:
    """Compute exact 101-point COCO AP for a single class & IoU threshold using ``torchvision.ops.box_iou``."""
    area_lo, area_hi = area_range
    gt_by_img: dict[int, dict[str, Any]] = {}
    total_valid_gt = 0

    for g in gts:
        mask = g["labels"] == class_id
        boxes = g["boxes"][mask]
        areas = _box_areas_xyxy(boxes)
        in_range = (areas >= area_lo) & (areas < area_hi)
        total_valid_gt += int(in_range.sum())
        gt_by_img[int(g["image_id"])] = {
            "boxes": boxes,
            "ignore": ~in_range,
            "matched": np.zeros(len(boxes), dtype=bool),
        }

    # Collect predictions for class_id across all images
    det_records: list[tuple[float, int, np.ndarray, float]] = []
    for p in preds:
        mask = p["labels"] == class_id
        boxes = p["boxes"][mask]
        scores = p["scores"][mask]
        areas = _box_areas_xyxy(boxes)
        for box, score, area in zip(boxes, scores, areas, strict=True):
            det_records.append((float(score), int(p["image_id"]), box, float(area)))

    # Sort globally by descending confidence score
    det_records.sort(key=lambda item: item[0], reverse=True)

    if total_valid_gt == 0:
        return {
            "ap": float("nan"),
            "precision_curve": np.zeros(101, dtype=np.float32),
            "recall_grid": np.linspace(0.0, 1.0, 101, dtype=np.float32),
            "tp": 0,
            "fp": 0,
            "num_gt": 0,
        }

    tps: list[float] = []
    fps: list[float] = []

    for _score, img_id, pbox, parea in det_records:
        gt_entry = gt_by_img.get(img_id)
        if gt_entry is None or len(gt_entry["boxes"]) == 0:
            if area_lo <= parea < area_hi:
                tps.append(0.0)
                fps.append(1.0)
            continue

        ious = box_iou(
            torch.from_numpy(pbox[None, :]).float(),
            torch.from_numpy(gt_entry["boxes"]).float(),
        )[0].numpy()

        # Prefer valid (non-ignored) GT boxes before ignored boxes, mirroring pycocotools
        best_iou = -1.0
        best_idx = -1
        for g_idx, iou_val in enumerate(ious):
            if iou_val < iou_threshold:
                continue
            if penalize_duplicates and gt_entry["matched"][g_idx] and not gt_entry["ignore"][g_idx]:
                continue
            if best_idx >= 0 and not gt_entry["ignore"][best_idx] and gt_entry["ignore"][g_idx]:
                continue
            if iou_val > best_iou:
                best_iou = float(iou_val)
                best_idx = g_idx

        if best_idx >= 0:
            if gt_entry["ignore"][best_idx]:
                # Matched an out-of-scale ignored GT -> neither TP nor FP
                continue
            gt_entry["matched"][best_idx] = True
            tps.append(1.0)
            fps.append(0.0)
        else:
            # Unmatched prediction counts as FP only if its area falls inside the evaluated scale bucket
            if area_lo <= parea < area_hi:
                tps.append(0.0)
                fps.append(1.0)

    if not tps:
        return {
            "ap": 0.0,
            "precision_curve": np.zeros(101, dtype=np.float32),
            "recall_grid": np.linspace(0.0, 1.0, 101, dtype=np.float32),
            "tp": 0,
            "fp": 0,
            "num_gt": total_valid_gt,
        }

    tp_cum = np.cumsum(np.asarray(tps, dtype=np.float64))
    fp_cum = np.cumsum(np.asarray(fps, dtype=np.float64))
    recalls = tp_cum / float(total_valid_gt)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

    # Monotonic right-to-left precision envelope (COCO exact definition)
    prec_env = np.maximum.accumulate(precisions[::-1])[::-1]

    # 101-point COCO recall interpolation grid: r in {0.00, 0.01, ..., 1.00}
    recall_grid = np.linspace(0.0, 1.0, 101, dtype=np.float64)
    interp_prec = np.zeros(101, dtype=np.float64)
    indices = np.searchsorted(recalls, recall_grid, side="left")
    valid = indices < len(prec_env)
    interp_prec[valid] = prec_env[indices[valid]]

    return {
        "ap": float(np.mean(interp_prec)),
        "precision_curve": interp_prec.astype(np.float32),
        "recall_grid": recall_grid.astype(np.float32),
        "tp": int(tp_cum[-1]),
        "fp": int(fp_cum[-1]),
        "num_gt": total_valid_gt,
    }


def evaluate_coco_detection_suite(
    gts: list[dict[str, Any]],
    preds: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute COCO mAP@[0.50:0.95], AP@50, AP@75, duplicate-FP ablation, and scale breakdown."""
    per_thr_map: dict[float, float] = {}
    pr_curves_by_thr: dict[str, np.ndarray] = {}
    per_class_ap50: dict[str, float] = {}

    for thr in COCO_IOU_THRESHOLDS:
        cls_aps: list[float] = []
        cls_curves: list[np.ndarray] = []
        for cls_id, cls_name in enumerate(DET_CLASSES):
            res = compute_class_ap_coco101(gts, preds, class_id=cls_id, iou_threshold=thr)
            if not np.isnan(res["ap"]):
                cls_aps.append(res["ap"])
                cls_curves.append(res["precision_curve"])
            if thr == 0.50:
                per_class_ap50[cls_name] = round(float(res["ap"]), 4)
        per_thr_map[thr] = float(np.mean(cls_aps)) if cls_aps else 0.0
        if thr in (0.50, 0.75, 0.90):
            pr_curves_by_thr[f"{thr:.2f}"] = np.mean(np.stack(cls_curves, axis=0), axis=0)

    # Duplicate-FP ablation at IoU=0.50: compare strict 1-to-1 vs buggy duplicate matching
    buggy_aps = [
        compute_class_ap_coco101(gts, preds, class_id=c, iou_threshold=0.50, penalize_duplicates=False)["ap"]
        for c in range(len(DET_CLASSES))
    ]
    buggy_ap50 = float(np.mean(buggy_aps))

    # Scale breakdown across COCO [0.50:0.95]
    scale_map: dict[str, float] = {}
    for scale_name in ("small", "medium", "large"):
        area_rng = COCO_AREA_RANGES[scale_name]
        vals: list[float] = []
        for thr in COCO_IOU_THRESHOLDS:
            for cls_id in range(len(DET_CLASSES)):
                ap_val = compute_class_ap_coco101(
                    gts, preds, class_id=cls_id, iou_threshold=thr, area_range=area_rng
                )["ap"]
                if not np.isnan(ap_val):
                    vals.append(ap_val)
        scale_map[f"AP_{scale_name}"] = round(float(np.mean(vals)), 4) if vals else 0.0

    ap50 = round(per_thr_map[0.50], 4)
    ap75 = round(per_thr_map[0.75], 4)
    map_50_95 = round(float(np.mean(list(per_thr_map.values()))), 4)

    return {
        "AP50": ap50,
        "AP75": ap75,
        "mAP_50_95": map_50_95,
        "per_threshold_mAP": {f"{k:.2f}": round(v, 4) for k, v in per_thr_map.items()},
        "per_class_AP50": per_class_ap50,
        "buggy_duplicate_AP50": round(buggy_ap50, 4),
        "duplicate_fp_penalty_delta": round(buggy_ap50 - ap50, 4),
        "scale_breakdown": scale_map,
        "pr_curves": pr_curves_by_thr,
        "recall_grid": np.linspace(0.0, 1.0, 101, dtype=np.float32),
    }


# ---------------------------------------------------------------------------
# Pillar 2: Multi-Class mIoU, Dice & Morphological Boundary F1 (NaN-Safe)
# ---------------------------------------------------------------------------


def _extract_binary_boundary(mask: np.ndarray) -> np.ndarray:
    """Extract 1-pixel morphological gradient boundary using real ``cv2.morphologyEx``."""
    u8 = (mask > 0).astype(np.uint8)
    if u8.sum() == 0:
        return u8
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    return (cv2.morphologyEx(u8, cv2.MORPH_GRADIENT, kernel) > 0).astype(np.uint8)


def compute_boundary_f1(gt_bin: np.ndarray, pred_bin: np.ndarray, tolerance_px: int = 2) -> float:
    """Compute Boundary F1 within ``tolerance_px`` using ``cv2.distanceTransform``."""
    gt_b = _extract_binary_boundary(gt_bin)
    pr_b = _extract_binary_boundary(pred_bin)
    gt_cnt = int(gt_b.sum())
    pr_cnt = int(pr_b.sum())
    if gt_cnt == 0 and pr_cnt == 0:
        return float("nan")
    if gt_cnt == 0 or pr_cnt == 0:
        return 0.0

    # Distance from every pixel to nearest boundary pixel
    dist_to_gt = cv2.distanceTransform((1 - gt_b).astype(np.uint8), cv2.DIST_L2, 3)
    dist_to_pr = cv2.distanceTransform((1 - pr_b).astype(np.uint8), cv2.DIST_L2, 3)

    b_prec = float((dist_to_gt[pr_b > 0] <= tolerance_px).mean())
    b_rec = float((dist_to_pr[gt_b > 0] <= tolerance_px).mean())
    if b_prec + b_rec <= 1e-12:
        return 0.0
    return float(2.0 * b_prec * b_rec / (b_prec + b_rec))


def evaluate_segmentation_metrics(
    gt_masks: np.ndarray,
    pred_masks: np.ndarray,
    num_classes: int = 4,
    boundary_tol_px: int = 2,
) -> dict[str, Any]:
    """Compute confusion-matrix mIoU, Dice, and Boundary F1 with safe absent-class handling."""
    gt_flat = gt_masks.astype(np.int64).ravel()
    pr_flat = pred_masks.astype(np.int64).ravel()
    cm = np.bincount(gt_flat * num_classes + pr_flat, minlength=num_classes * num_classes).reshape(
        num_classes, num_classes
    )

    per_class: dict[str, dict[str, Any]] = {}
    present_ious: list[float] = []
    present_dices: list[float] = []
    present_bf1s: list[float] = []
    absent_classes: list[str] = []

    for c in range(num_classes):
        cname = SEG_CLASSES[c] if c < len(SEG_CLASSES) else f"class_{c}"
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)
        denom_iou = tp + fp + fn
        if denom_iou == 0:
            absent_classes.append(cname)
            per_class[cname] = {"present": False, "iou": None, "dice": None, "boundary_f1": None}
            continue

        iou_c = tp / float(denom_iou)
        dice_c = (2.0 * tp) / float(2 * tp + fp + fn)
        bf1_vals: list[float] = []
        for idx in range(gt_masks.shape[0]):
            bf1 = compute_boundary_f1(
                (gt_masks[idx] == c).astype(np.uint8),
                (pred_masks[idx] == c).astype(np.uint8),
                tolerance_px=boundary_tol_px,
            )
            if not np.isnan(bf1):
                bf1_vals.append(bf1)
        bf1_c = float(np.mean(bf1_vals)) if bf1_vals else 0.0

        present_ious.append(iou_c)
        present_dices.append(dice_c)
        if c > 0:  # Foreground classes for Boundary F1
            present_bf1s.append(bf1_c)

        per_class[cname] = {
            "present": True,
            "iou": round(iou_c, 4),
            "dice": round(dice_c, 4),
            "boundary_f1": round(bf1_c, 4),
        }

    return {
        "mIoU": round(float(np.mean(present_ious)), 4) if present_ious else 0.0,
        "mean_Dice": round(float(np.mean(present_dices)), 4) if present_dices else 0.0,
        "mean_Boundary_F1": round(float(np.mean(present_bf1s)), 4) if present_bf1s else 0.0,
        "absent_classes": absent_classes,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def generate_segmentation_benchmark(
    n_images: int = 12,
    size: int = 64,
    seed: int = 42,
    include_rare_void: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize multi-class masks where ``rare_void`` can be intentionally absent (0 GT & 0 pred)."""
    rng = np.random.default_rng(seed)
    gt_list: list[np.ndarray] = []
    pr_list: list[np.ndarray] = []

    for _ in range(n_images):
        gt = np.zeros((size, size), dtype=np.uint8)
        pr = np.zeros((size, size), dtype=np.uint8)
        cx = int(rng.integers(24, 40))
        cy = int(rng.integers(24, 40))
        rad = int(rng.integers(14, 20))

        # Class 1: circular component; pred has small shift/radius jitter
        cv2.circle(gt, (cx, cy), rad, 1, -1)
        shift_x = int(rng.integers(-2, 3))
        shift_y = int(rng.integers(-2, 3))
        cv2.circle(pr, (cx + shift_x, cy + shift_y), max(8, rad + int(rng.integers(-1, 2))), 1, -1)

        # Class 2: thin diagonal scratch; pred slightly shifted (exposes Boundary F1 sensitivity)
        x0, y0 = int(rng.integers(14, 24)), int(rng.integers(14, 24))
        x1, y1 = int(rng.integers(40, 52)), int(rng.integers(40, 52))
        cv2.line(gt, (x0, y0), (x1, y1), 2, thickness=3)
        cv2.line(pr, (x0 + 2, y0 - 1), (x1 + 2, y1 - 1), 2, thickness=3)

        if include_rare_void:
            cv2.rectangle(gt, (6, 6), (12, 12), 3, -1)
            cv2.rectangle(pr, (6, 6), (11, 11), 3, -1)

        gt_list.append(gt.astype(np.int64))
        pr_list.append(pr.astype(np.int64))
    return np.stack(gt_list, axis=0), np.stack(pr_list, axis=0)


# ---------------------------------------------------------------------------
# Pillar 3 & 4: Calibration (ECE + Temperature Scaling) & CV2 Corruption Slices
# ---------------------------------------------------------------------------


def _render_cls_sample(class_idx: int, rng: np.random.Generator, size: int = 32) -> np.ndarray:
    """Render a 32x32 RGB geometric part with randomized background illumination."""
    bg_val = rng.uniform(45.0, 120.0, size=(1, 1, 3)).astype(np.float32)
    img = np.broadcast_to(bg_val, (size, size, 3)).copy()
    img_u8 = np.clip(img, 0, 255).astype(np.uint8)

    cx = size // 2 + int(rng.integers(-3, 4))
    cy = size // 2 + int(rng.integers(-3, 4))
    fg = (
        int(rng.integers(190, 245)),
        int(rng.integers(190, 245)),
        int(rng.integers(190, 245)),
    )
    if class_idx == 0:
        cv2.circle(img_u8, (cx, cy), 9, fg, thickness=3, lineType=cv2.LINE_AA)
    elif class_idx == 1:
        cv2.rectangle(img_u8, (cx - 10, cy - 3), (cx + 10, cy + 3), fg, -1, lineType=cv2.LINE_AA)
    else:
        pts = np.array([[cx, cy - 10], [cx + 9, cy], [cx, cy + 10], [cx - 9, cy]], dtype=np.int32)
        cv2.fillConvexPoly(img_u8, pts, fg, lineType=cv2.LINE_AA)

    noise = rng.normal(0.0, 7.0, size=img_u8.shape).astype(np.float32)
    return np.clip(img_u8.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)


def generate_cls_split(n_per_class: int, seed: int, size: int = 32) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    imgs: list[np.ndarray] = []
    labels: list[int] = []
    for c in range(len(CLS_CLASSES)):
        for _ in range(n_per_class):
            imgs.append(_render_cls_sample(c, rng, size=size))
            labels.append(c)
    perm = rng.permutation(len(labels))
    return np.stack(imgs, axis=0)[perm], np.asarray(labels, dtype=np.int64)[perm]


def apply_cv2_corruption(images_u8: np.ndarray, corruption: str, seed: int = 42) -> np.ndarray:
    """Apply real ``cv2`` visual corruptions (clean, blur, low_light_gamma, sensor_noise, occlusion)."""
    if corruption == "clean":
        return images_u8.copy()

    rng = np.random.default_rng(seed)
    out = np.empty_like(images_u8)
    for i, img in enumerate(images_u8):
        if corruption == "gaussian_blur":
            out[i] = cv2.GaussianBlur(img, (7, 7), sigmaX=2.2)
        elif corruption == "low_light_gamma":
            lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** 2.8) * 255.0, 0, 255).astype(np.uint8)
            out[i] = cv2.LUT(img, lut)
        elif corruption == "sensor_noise":
            noisy = img.astype(np.float32) + rng.normal(0.0, 42.0, size=img.shape).astype(np.float32)
            out[i] = np.clip(noisy, 0.0, 255.0).astype(np.uint8)
        elif corruption == "occlusion":
            occ = img.copy()
            h, w = occ.shape[:2]
            x0 = int(rng.integers(w // 4, w // 2))
            y0 = int(rng.integers(h // 4, h // 2))
            cv2.rectangle(occ, (x0, y0), (min(w - 1, x0 + 13), min(h - 1, y0 + 13)), (20, 20, 20), -1)
            out[i] = occ
        else:
            raise ValueError(f"Unknown corruption slice: {corruption!r}")
    return out


class TinyEvalCNN(nn.Module):
    """Lightweight PyTorch CNN trained offline (< 0.4s on CPU) for calibration & corruption audits."""

    def __init__(self, num_classes: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 12, kernel_size=3, stride=2, padding=1, bias=False),  # 32 -> 16
            nn.BatchNorm2d(12),
            nn.ReLU(inplace=True),
            nn.Conv2d(12, 20, kernel_size=3, stride=2, padding=1, bias=False),  # 16 -> 8
            nn.BatchNorm2d(20),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(20, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _imgs_to_tensor(imgs: np.ndarray) -> torch.Tensor:
    arr = (imgs.astype(np.float32) / 255.0 - 0.5) / 0.5
    return torch.from_numpy(np.transpose(arr, (0, 3, 1, 2))).contiguous()


def compute_ece(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute Expected Calibration Error (ECE) and reliability-bin statistics."""
    confidences = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accuracies = (preds == labels).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_accs: list[float] = []
    bin_confs: list[float] = []
    bin_counts: list[int] = []
    ece = 0.0
    n_total = len(labels)

    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        in_bin = (confidences >= lo) & (confidences <= hi) if b == 0 else (confidences > lo) & (confidences <= hi)
        cnt = int(in_bin.sum())
        bin_counts.append(cnt)
        if cnt == 0:
            bin_accs.append(0.0)
            bin_confs.append(0.0)
            continue
        acc_b = float(accuracies[in_bin].mean())
        conf_b = float(confidences[in_bin].mean())
        bin_accs.append(round(acc_b, 4))
        bin_confs.append(round(conf_b, 4))
        ece += (cnt / float(n_total)) * abs(acc_b - conf_b)

    return {
        "ece": round(float(ece), 4),
        "bin_edges": [round(float(e), 2) for e in edges],
        "bin_accuracies": bin_accs,
        "bin_confidences": bin_confs,
        "bin_counts": bin_counts,
    }


def fit_temperature_scaling(cal_logits: torch.Tensor, cal_labels: torch.Tensor) -> float:
    """Fit scalar temperature $T^* > 0$ minimizing NLL on held-out calibration logits."""
    logits = cal_logits.detach().clone()
    labels = cal_labels.detach().clone()
    log_temp = nn.Parameter(torch.zeros(1, dtype=torch.float32))
    optimizer = torch.optim.LBFGS([log_temp], lr=0.25, max_iter=60)

    def _closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.05, max=25.0)
        loss = F.cross_entropy(logits / temp, labels)
        loss.backward()
        return loss

    optimizer.step(_closure)
    return float(torch.exp(log_temp).clamp(min=0.05, max=25.0).item())


def run_calibration_and_corruption_audit(config: VisionMetricsConfig) -> dict[str, Any]:
    """Train a compact CNN, calibrate via NLL temperature scaling, and evaluate 5 cv2 corruption slices."""
    _set_seed(config.seed + 100)
    x_tr_u8, y_tr = generate_cls_split(config.cls_train_per_class, seed=config.seed + 101, size=config.cls_image_size)
    x_cal_u8, y_cal = generate_cls_split(config.cls_cal_per_class, seed=config.seed + 102, size=config.cls_image_size)
    x_te_u8, y_te = generate_cls_split(config.cls_test_per_class, seed=config.seed + 103, size=config.cls_image_size)

    model = TinyEvalCNN(num_classes=len(CLS_CLASSES))
    opt = torch.optim.AdamW(model.parameters(), lr=6e-3, weight_decay=1e-4)
    x_tr_t = _imgs_to_tensor(x_tr_u8)
    y_tr_t = torch.from_numpy(y_tr)
    gen = torch.Generator().manual_seed(config.seed + 104)

    for _ in range(config.cls_epochs):
        model.train()
        perm = torch.randperm(x_tr_t.shape[0], generator=gen)
        for s in range(0, x_tr_t.shape[0], 32):
            idx = perm[s : s + 32]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x_tr_t[idx]), y_tr_t[idx])
            loss.backward()
            opt.step()

    model.eval()
    # Apply mild realistic visual degradation mix to calibration split & simulate overconfident
    # raw logit sharpening (common in modern deep classifiers trained with large weight norms).
    cal_mix_u8 = x_cal_u8.copy()
    cal_mix_u8[0::3] = apply_cv2_corruption(x_cal_u8[0::3], "sensor_noise", seed=config.seed + 105)
    cal_mix_u8[1::3] = apply_cv2_corruption(x_cal_u8[1::3], "occlusion", seed=config.seed + 106)

    raw_overconfidence_scale = 3.2
    with torch.inference_mode():
        cal_logits = model(_imgs_to_tensor(cal_mix_u8)) * raw_overconfidence_scale
    y_cal_t = torch.from_numpy(y_cal)

    nll_before = float(F.cross_entropy(cal_logits, y_cal_t).item())
    probs_cal_before = F.softmax(cal_logits, dim=1).numpy()
    ece_before = compute_ece(probs_cal_before, y_cal, n_bins=config.ece_bins)
    acc_before = float((probs_cal_before.argmax(axis=1) == y_cal).mean())

    opt_temp = fit_temperature_scaling(cal_logits, y_cal_t)
    with torch.inference_mode():
        cal_logits_scaled = cal_logits / opt_temp
        nll_after = float(F.cross_entropy(cal_logits_scaled, y_cal_t).item())
        probs_cal_after = F.softmax(cal_logits_scaled, dim=1).numpy()
    ece_after = compute_ece(probs_cal_after, y_cal, n_bins=config.ece_bins)
    acc_after = float((probs_cal_after.argmax(axis=1) == y_cal).mean())

    # Evaluate 5 real cv2 visual corruption slices
    slice_names = ("clean", "gaussian_blur", "low_light_gamma", "sensor_noise", "occlusion")
    slice_metrics: dict[str, dict[str, Any]] = {}
    for s_idx, s_name in enumerate(slice_names):
        corrupted = apply_cv2_corruption(x_te_u8, s_name, seed=config.seed + 200 + s_idx)
        with torch.inference_mode():
            logits = model(_imgs_to_tensor(corrupted)) * raw_overconfidence_scale
            probs_raw = F.softmax(logits, dim=1).numpy()
            probs_cal = F.softmax(logits / opt_temp, dim=1).numpy()
        preds = probs_cal.argmax(axis=1)
        acc = float((preds == y_te).mean())
        macro_f1 = float(f1_score(y_te, preds, average="macro", zero_division=0))
        cm_slice = confusion_matrix(y_te, preds, labels=list(range(len(CLS_CLASSES)))).tolist()
        slice_metrics[s_name] = {
            "accuracy": round(acc, 4),
            "macro_f1": round(macro_f1, 4),
            "raw_ece": compute_ece(probs_raw, y_te, n_bins=config.ece_bins)["ece"],
            "calibrated_ece": compute_ece(probs_cal, y_te, n_bins=config.ece_bins)["ece"],
            "confusion_matrix": cm_slice,
        }

    return {
        "calibration": {
            "temperature": round(opt_temp, 4),
            "nll_before": round(nll_before, 4),
            "nll_after": round(nll_after, 4),
            "ece_before": ece_before["ece"],
            "ece_after": ece_after["ece"],
            "acc_before": round(acc_before, 4),
            "acc_after": round(acc_after, 4),
            "reliability_before": ece_before,
            "reliability_after": ece_after,
        },
        "corruption_slices": slice_metrics,
    }


def plot_vision_metrics_diagnostics(
    report: dict[str, Any],
    out_path: Path | None = None,
) -> plt.Figure:
    """Render 3-panel diagnostic figure (PR curves, Reliability Diagram, Corruption Slices)."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=130)

    # Panel 1: COCO Precision-Recall Curves at IoU 0.50, 0.75, 0.90
    det = report["detection"]
    r_grid = det["recall_grid"]
    colors = {"0.50": "#1f77b4", "0.75": "#ff7f0e", "0.90": "#d62728"}
    for thr_str, col in colors.items():
        curve = det["pr_curves"][thr_str]
        axes[0].plot(r_grid, curve, lw=2.0, color=col, label=f"IoU={thr_str} (mAP={det['per_threshold_mAP'][thr_str]:.2f})")
    axes[0].set_xlim(0.0, 1.02)
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_xlabel("Recall (101-pt COCO grid)")
    axes[0].set_ylabel("Interpolated Precision")
    axes[0].set_title(f"1. COCO PR Curves\nmAP@[.50:.95]={det['mAP_50_95']:.3f} | AP50={det['AP50']:.3f}")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="lower left", fontsize=8)

    # Panel 2: Reliability Diagram (Before vs After NLL Temperature Scaling)
    cal = report["calibration"]
    rel_b = cal["reliability_before"]
    rel_a = cal["reliability_after"]
    centers = np.linspace(0.05, 0.95, len(rel_b["bin_accuracies"]))
    axes[1].plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect Calibration")
    axes[1].bar(centers - 0.02, rel_b["bin_accuracies"], width=0.04, alpha=0.75, color="#d62728",
                label=f"Before (ECE={cal['ece_before']:.3f})")
    axes[1].bar(centers + 0.02, rel_a["bin_accuracies"], width=0.04, alpha=0.80, color="#2ca02c",
                label=f"After T={cal['temperature']:.2f} (ECE={cal['ece_after']:.3f})")
    axes[1].set_xlim(0.0, 1.0)
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_xlabel("Predicted Confidence Bin")
    axes[1].set_ylabel("Empirical Accuracy")
    axes[1].set_title("2. Reliability Diagram & Temp Scaling")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper left", fontsize=8)

    # Panel 3: Visual Corruption Robustness Slicing (Accuracy & Calibrated ECE)
    slices = report["corruption_slices"]
    s_names = list(slices.keys())
    accs = [slices[k]["accuracy"] for k in s_names]
    eces = [slices[k]["calibrated_ece"] for k in s_names]
    x_pos = np.arange(len(s_names))
    axes[2].bar(x_pos - 0.18, accs, width=0.35, color="#1f77b4", label="Accuracy")
    axes[2].bar(x_pos + 0.18, eces, width=0.35, color="#ff7f0e", label="Calibrated ECE")
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels(["Clean", "Blur", "LowLight", "Noise", "Occl."], fontsize=8.5)
    axes[2].set_ylim(0.0, 1.08)
    axes[2].set_ylabel("Score")
    axes[2].set_title("3. cv2 Corruption Robustness Slices")
    axes[2].grid(True, axis="y", alpha=0.3)
    axes[2].legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=130, bbox_inches="tight")
    return fig


def run_vision_metrics_suite(config: VisionMetricsConfig | None = None) -> dict[str, Any]:
    """Run all 4 Track 06 / Station 05 evaluation pillars deterministically."""
    cfg = config or VisionMetricsConfig()

    # 1. Exact COCO Detection mAP@[0.50:0.95] & scale breakdown
    gts, preds = generate_detection_benchmark(n_images=cfg.n_det_images, seed=cfg.seed)
    det_report = evaluate_coco_detection_suite(gts, preds)

    # 2. Multi-class Segmentation mIoU, Dice & Boundary F1 with absent rare_void class
    gt_masks, pr_masks = generate_segmentation_benchmark(
        n_images=cfg.n_seg_images, size=cfg.seg_size, seed=cfg.seed + 10, include_rare_void=False
    )
    seg_report = evaluate_segmentation_metrics(gt_masks, pr_masks, num_classes=len(SEG_CLASSES))

    # 3 & 4. Calibration (ECE + Temperature Scaling) & 5 cv2 Corruption Slices
    cal_corr = run_calibration_and_corruption_audit(cfg)

    return {
        "detection": det_report,
        "segmentation": seg_report,
        "calibration": cal_corr["calibration"],
        "corruption_slices": cal_corr["corruption_slices"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Track 06 / Station 05: Production Vision Evaluation Metrics Suite")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    parser.add_argument("--out", type=Path, default=None, help="Optional PNG output path for 3-panel diagnostic plot")
    args = parser.parse_args(argv)

    cfg = VisionMetricsConfig(seed=args.seed)
    report = run_vision_metrics_suite(config=cfg)

    det = report["detection"]
    seg = report["segmentation"]
    cal = report["calibration"]
    print("=== Track 06 / Station 05: Vision Evaluation Metrics Suite ===")
    print(
        f"1) COCO Detection: AP@50={det['AP50']:.4f} | AP@75={det['AP75']:.4f} | "
        f"mAP@[.50:.95]={det['mAP_50_95']:.4f} | dup_FP_penalty={det['duplicate_fp_penalty_delta']:+.4f}"
    )
    print(f"   Scale breakdown: {det['scale_breakdown']}")
    print(
        f"2) Segmentation: mIoU={seg['mIoU']:.4f} | mean_Dice={seg['mean_Dice']:.4f} | "
        f"Boundary_F1={seg['mean_Boundary_F1']:.4f} | absent_excluded={seg['absent_classes']}"
    )
    print(
        f"3) Calibration: T*={cal['temperature']:.3f} | NLL {cal['nll_before']:.4f} -> {cal['nll_after']:.4f} | "
        f"ECE {cal['ece_before']:.4f} -> {cal['ece_after']:.4f} | Acc {cal['acc_before']:.4f} == {cal['acc_after']:.4f}"
    )
    print("4) cv2 Corruption Robustness Slices:")
    for s_name, sm in report["corruption_slices"].items():
        print(
            f"   - {s_name:16s}: Acc={sm['accuracy']:.3f} | Macro-F1={sm['macro_f1']:.3f} | "
            f"RawECE={sm['raw_ece']:.3f} -> CalECE={sm['calibrated_ece']:.3f}"
        )

    if args.out is not None:
        fig = plot_vision_metrics_diagnostics(report, out_path=args.out)
        plt.close(fig)
        print(f"\nSaved 3-panel diagnostic figure to: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
