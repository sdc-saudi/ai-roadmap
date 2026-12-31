"""Track 06 / Station 06 — Object Detection: GIoU/CIoU, Batched NMS, FPN/FCOS & DETR Hungarian Matching.

Self-contained, deterministic, CPU/GPU-compatible computer vision lab using real PyTorch,
torchvision.ops (box_iou, generalized_box_iou, generalized_box_iou_loss, complete_box_iou_loss,
nms, batched_nms, FeaturePyramidNetwork), scipy.optimize.linear_sum_assignment, OpenCV, NumPy,
and Matplotlib.
"""

from __future__ import annotations

import argparse
import os
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import cv2
import matplotlib

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib import patches
from scipy.optimize import linear_sum_assignment
from torchvision.ops import (
    FeaturePyramidNetwork,
    batched_nms,
    box_iou,
    complete_box_iou_loss,
    generalized_box_iou,
    generalized_box_iou_loss,
    nms,
)

cv2.setNumThreads(1)
torch.set_num_threads(1)

CLASS_NAMES: tuple[str, ...] = ("person", "bicycle", "cone")
CLASS_COLORS_RGB: tuple[tuple[int, int, int], ...] = (
    (220, 70, 65),
    (55, 140, 215),
    (235, 175, 45),
)


@dataclass(frozen=True)
class DetectionLabConfig:
    """Configuration for deterministic Track 06 / Station 06 object detection experiments."""

    seed: int = 42
    image_size: int = 128
    opt_steps: int = 115
    opt_lr: float = 0.58
    nms_iou_thresh: float = 0.50
    num_eval_scenes: int = 12


# ---------------------------------------------------------------------------
# 1. Non-Overlapping Box Gradient Proof: 1 - IoU vs. GIoU vs. CIoU
# ---------------------------------------------------------------------------
def run_box_loss_gradient_proof(
    steps: int = 120,
    lr: float = 0.65,
) -> dict[str, Any]:
    """Prove via PyTorch autograd that 1-IoU has exact 0 gradient on disjoint boxes while GIoU/CIoU converge."""
    init_coords = [4.0, 6.0, 20.0, 14.0]  # 16x8 (2:1 wide aspect ratio)
    gt_coords = [42.0, 38.0, 52.0, 58.0]  # 10x20 (1:2 tall aspect ratio), strictly disjoint
    gt_box = torch.tensor([gt_coords], dtype=torch.float32)

    initial_iou = float(box_iou(torch.tensor([init_coords], dtype=torch.float32), gt_box).item())
    results: dict[str, Any] = {
        "init_box": init_coords,
        "gt_box": gt_coords,
        "initial_iou": round(initial_iou, 6),
        "losses": {},
    }

    for loss_name in ("iou", "giou", "ciou"):
        # Parameterize (cx, cy, log_w, log_h) so box stays strictly valid (x2 > x1, y2 > y1)
        x1, y1, x2, y2 = init_coords
        cx0 = 0.5 * (x1 + x2)
        cy0 = 0.5 * (y1 + y2)
        w0 = x2 - x1
        h0 = y2 - y1

        # First measure exact initial gradient directly w.r.t. xyxy box coordinates
        raw_box = torch.tensor([init_coords], dtype=torch.float32, requires_grad=True)
        if loss_name == "iou":
            init_loss = 1.0 - box_iou(raw_box, gt_box).mean()
        elif loss_name == "giou":
            init_loss = generalized_box_iou_loss(raw_box, gt_box, reduction="mean")
        else:
            init_loss = complete_box_iou_loss(raw_box, gt_box, reduction="mean")
        init_loss.backward()
        assert raw_box.grad is not None
        init_grad_norm = float(raw_box.grad.norm().item())

        # Now run Adam optimization over (cx, cy, w, h)
        params = torch.tensor([[cx0, cy0, w0, h0]], dtype=torch.float32, requires_grad=True)
        optimizer = torch.optim.Adam([params], lr=lr)

        iou_history: list[float] = []
        loss_history: list[float] = []
        box_snapshots: list[list[float]] = []

        for step in range(steps):
            optimizer.zero_grad()
            cx = params[:, 0]
            cy = params[:, 1]
            w = F.softplus(params[:, 2]) + 1.0
            h = F.softplus(params[:, 3]) + 1.0
            pred_box = torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)

            if loss_name == "iou":
                loss = 1.0 - box_iou(pred_box, gt_box).mean()
            elif loss_name == "giou":
                loss = generalized_box_iou_loss(pred_box, gt_box, reduction="mean")
            else:
                loss = complete_box_iou_loss(pred_box, gt_box, reduction="mean")

            loss.backward()
            optimizer.step()

            with torch.no_grad():
                cx_n = params[:, 0]
                cy_n = params[:, 1]
                w_n = F.softplus(params[:, 2]) + 1.0
                h_n = F.softplus(params[:, 3]) + 1.0
                cur_box = torch.stack(
                    [cx_n - 0.5 * w_n, cy_n - 0.5 * h_n, cx_n + 0.5 * w_n, cy_n + 0.5 * h_n],
                    dim=-1,
                )
                cur_iou = float(box_iou(cur_box, gt_box).item())
                iou_history.append(round(cur_iou, 5))
                loss_history.append(round(float(loss.item()), 5))
                if step in (0, steps // 3, (2 * steps) // 3, steps - 1):
                    box_snapshots.append([round(float(v), 2) for v in cur_box[0].tolist()])

        final_box = box_snapshots[-1]
        gt_w, gt_h = gt_coords[2] - gt_coords[0], gt_coords[3] - gt_coords[1]
        f_w, f_h = final_box[2] - final_box[0], final_box[3] - final_box[1]
        aspect_err = abs((f_w / max(f_h, 1e-6)) - (gt_w / gt_h))
        steps_to_50 = next((i + 1 for i, v in enumerate(iou_history) if v >= 0.50), None)

        results["losses"][loss_name] = {
            "initial_grad_norm": round(init_grad_norm, 6),
            "initial_loss": round(float(init_loss.item()), 5),
            "final_iou": iou_history[-1],
            "final_box": final_box,
            "aspect_ratio_error": round(aspect_err, 4),
            "steps_to_iou_50": steps_to_50,
            "iou_history": iou_history,
            "loss_history": loss_history,
            "box_snapshots": box_snapshots,
        }

    return results


# ---------------------------------------------------------------------------
# 2. Class-Aware batched_nms vs. Class-Agnostic NMS on Overlapping Classes
# ---------------------------------------------------------------------------
def _render_rgb_scene(
    image_size: int,
    objects: list[dict[str, Any]],
    rng: np.random.Generator,
) -> np.ndarray:
    """Render a realistic textured RGB scene with lighting gradient and geometric objects via OpenCV."""
    yy, xx = np.mgrid[0:image_size, 0:image_size].astype(np.float32)
    bg_r = 215.0 - 30.0 * (yy / image_size) + 12.0 * np.sin(xx / 14.0)
    bg_g = 222.0 - 25.0 * (xx / image_size) + 10.0 * np.cos(yy / 16.0)
    bg_b = 228.0 - 20.0 * ((xx + yy) / (2.0 * image_size))
    img = np.stack([bg_r, bg_g, bg_b], axis=-1)
    img += rng.normal(0.0, 4.0, size=img.shape).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)

    for obj in objects:
        x1, y1, x2, y2 = [int(round(v)) for v in obj["box"]]
        cls_id = int(obj["class_id"])
        color = CLASS_COLORS_RGB[cls_id % len(CLASS_COLORS_RGB)]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        if cls_id == 0:
            cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness=-1)
            cv2.rectangle(img, (x1, y1), (x2, y2), (40, 20, 20), thickness=1)
        elif cls_id == 1:
            rx = max(2, (x2 - x1) // 2)
            ry = max(2, (y2 - y1) // 2)
            cv2.ellipse(img, (cx, cy), (rx, ry), 0, 0, 360, color, thickness=3)
            cv2.line(img, (x1 + 3, cy), (x2 - 3, cy), color, thickness=2)
        else:
            pts = np.array([[cx, y1], [x1, y2], [x2, y2]], dtype=np.int32)
            cv2.fillConvexPoly(img, pts, color)
            cv2.polylines(img, [pts], isClosed=True, color=(70, 50, 10), thickness=1)
    return img


def run_nms_comparison_demo(
    image_size: int = 128,
    iou_thresh: float = 0.50,
    seed: int = 42,
) -> dict[str, Any]:
    """Demonstrate why class-agnostic NMS drops overlapping distinct-class objects while batched_nms keeps them."""
    rng = np.random.default_rng(seed)

    # Person (cls=0) tightly overlapping Bicycle (cls=1) with IoU > 0.65, plus a separate Cone (cls=2)
    gt_objects = [
        {"class_id": 0, "box": [24.0, 20.0, 74.0, 96.0]},
        {"class_id": 1, "box": [28.0, 32.0, 82.0, 100.0]},
        {"class_id": 2, "box": [92.0, 68.0, 118.0, 108.0]},
    ]
    scene_rgb = _render_rgb_scene(image_size, gt_objects, rng)

    # Cross-class overlap between person and bicycle
    cross_class_iou = float(
        box_iou(
            torch.tensor([gt_objects[0]["box"]], dtype=torch.float32),
            torch.tensor([gt_objects[1]["box"]], dtype=torch.float32),
        ).item()
    )

    # Dense proposals: 3 jittered boxes per GT object
    prop_boxes: list[list[float]] = []
    prop_scores: list[float] = []
    prop_labels: list[int] = []

    jitter_specs = [
        (0.0, 0.0, 0.0, 0.0, 0.96),
        (2.0, -2.0, 1.5, 1.5, 0.84),
        (-2.5, 1.5, -1.5, -2.0, 0.72),
    ]
    for obj in gt_objects:
        bx1, by1, bx2, by2 = obj["box"]
        cls_id = int(obj["class_id"])
        score_offset = -0.04 * cls_id
        for dx1, dy1, dx2, dy2, base_score in jitter_specs:
            prop_boxes.append([bx1 + dx1, by1 + dy1, bx2 + dx2, by2 + dy2])
            prop_scores.append(round(base_score + score_offset, 4))
            prop_labels.append(cls_id)

    boxes_t = torch.tensor(prop_boxes, dtype=torch.float32)
    scores_t = torch.tensor(prop_scores, dtype=torch.float32)
    labels_t = torch.tensor(prop_labels, dtype=torch.int64)

    keep_agnostic = nms(boxes_t, scores_t, iou_thresh)
    keep_batched = batched_nms(boxes_t, scores_t, labels_t, iou_thresh)

    agnostic_classes = sorted({int(labels_t[i].item()) for i in keep_agnostic})
    batched_classes = sorted({int(labels_t[i].item()) for i in keep_batched})
    gt_classes = sorted({int(o["class_id"]) for o in gt_objects})

    return {
        "scene_rgb": scene_rgb,
        "gt_objects": gt_objects,
        "cross_class_iou": round(cross_class_iou, 4),
        "raw_proposal_count": len(prop_boxes),
        "raw_boxes": prop_boxes,
        "raw_scores": prop_scores,
        "raw_labels": prop_labels,
        "agnostic_keep_indices": keep_agnostic.tolist(),
        "batched_keep_indices": keep_batched.tolist(),
        "agnostic_count": int(keep_agnostic.numel()),
        "batched_count": int(keep_batched.numel()),
        "agnostic_classes_recovered": agnostic_classes,
        "batched_classes_recovered": batched_classes,
        "agnostic_class_recall": round(len(agnostic_classes) / len(gt_classes), 4),
        "batched_class_recall": round(len(batched_classes) / len(gt_classes), 4),
    }


# ---------------------------------------------------------------------------
# 3. Real Multi-Scale FPN + Anchor-Free (FCOS) vs. DETR Hungarian Bipartite Matching
# ---------------------------------------------------------------------------
class CompactFPNBackbone(nn.Module):
    """Lightweight ConvNet backbone producing strides 8 (C3), 16 (C4), 32 (C5) fed into torchvision FPN."""

    def __init__(self, fpn_channels: int = 64) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),  # /2
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 24, kernel_size=3, stride=2, padding=1, bias=False),  # /4
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
        )
        self.c3 = nn.Sequential(
            nn.Conv2d(24, 32, kernel_size=3, stride=2, padding=1, bias=False),  # /8
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.c4 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),  # /16
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.c5 = nn.Sequential(
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1, bias=False),  # /32
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
        )
        self.fpn = FeaturePyramidNetwork(
            in_channels_list=[32, 64, 96],
            out_channels=fpn_channels,
        )

    def forward(self, x: torch.Tensor) -> OrderedDict[str, torch.Tensor]:
        h = self.stem(x)
        f3 = self.c3(h)
        f4 = self.c4(f3)
        f5 = self.c5(f4)
        feats: OrderedDict[str, torch.Tensor] = OrderedDict(
            [("P3", f3), ("P4", f4), ("P5", f5)]
        )
        return self.fpn(feats)


def assign_fcos_multiscale_targets(
    gt_boxes: torch.Tensor,
    gt_labels: torch.Tensor,
    image_size: int = 128,
) -> dict[str, Any]:
    """Perform scale-aware anchor-free (FCOS) target assignment across FPN levels P3 (/8), P4 (/16), P5 (/32)."""
    level_specs = [
        ("P3", 8, 0.0, 26.0),
        ("P4", 16, 26.0, 52.0),
        ("P5", 32, 52.0, float("inf")),
    ]
    per_level: dict[str, Any] = {}
    total_positive_anchors = 0

    for level_name, stride, min_side, max_side in level_specs:
        grid_dim = image_size // stride
        centers = (torch.arange(grid_dim, dtype=torch.float32) + 0.5) * stride
        gy, gx = torch.meshgrid(centers, centers, indexing="ij")
        pts_x = gx.reshape(-1)
        pts_y = gy.reshape(-1)

        matched_targets: list[dict[str, Any]] = []
        for idx in range(gt_boxes.shape[0]):
            x1, y1, x2, y2 = gt_boxes[idx].tolist()
            side = max(x2 - x1, y2 - y1)
            if not (min_side <= side < max_side):
                continue

            l_dist = pts_x - x1
            r_dist = x2 - pts_x
            t_dist = pts_y - y1
            b_dist = y2 - pts_y
            inside = (l_dist > 0.0) & (r_dist > 0.0) & (t_dist > 0.0) & (b_dist > 0.0)

            if not bool(inside.any()):
                # Guarantee at least the nearest grid center inside/closest to the GT box center
                cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                nearest = int(torch.argmin((pts_x - cx) ** 2 + (pts_y - cy) ** 2).item())
                inside[nearest] = True

            pos_idx = torch.nonzero(inside, as_tuple=False).squeeze(-1)
            l_p = torch.clamp(l_dist[pos_idx], min=1e-3)
            r_p = torch.clamp(r_dist[pos_idx], min=1e-3)
            t_p = torch.clamp(t_dist[pos_idx], min=1e-3)
            b_p = torch.clamp(b_dist[pos_idx], min=1e-3)
            centerness = torch.sqrt(
                (torch.minimum(l_p, r_p) / torch.maximum(l_p, r_p))
                * (torch.minimum(t_p, b_p) / torch.maximum(t_p, b_p))
            )
            total_positive_anchors += int(pos_idx.numel())
            matched_targets.append(
                {
                    "gt_index": idx,
                    "class_id": int(gt_labels[idx].item()),
                    "box_max_side": round(side, 2),
                    "positive_cells": int(pos_idx.numel()),
                    "mean_centerness": round(float(centerness.mean().item()), 4),
                }
            )

        per_level[level_name] = {
            "stride": stride,
            "grid_shape": [grid_dim, grid_dim],
            "assigned_gt_count": len(matched_targets),
            "positive_cell_count": sum(t["positive_cells"] for t in matched_targets),
            "targets": matched_targets,
        }

    return {
        "levels": per_level,
        "total_assigned_gts": sum(v["assigned_gt_count"] for v in per_level.values()),
        "total_positive_cells": total_positive_anchors,
    }


def detr_hungarian_match(
    pred_logits: torch.Tensor,
    pred_boxes: torch.Tensor,
    gt_labels: torch.Tensor,
    gt_boxes: torch.Tensor,
    image_size: float = 128.0,
    lambda_cls: float = 2.0,
    lambda_l1: float = 5.0,
    lambda_giou: float = 2.0,
) -> dict[str, Any]:
    """Compute exact DETR bipartite 1-to-1 matching via SciPy Hungarian linear_sum_assignment.

    Cost matrix: C[i, j] = -lambda_cls * p_i(c_j) + lambda_l1 * ||b_hat_i - b_j||_1 + lambda_giou * (1 - GIoU).
    """
    with torch.no_grad():
        probs = F.softmax(pred_logits, dim=-1)  # (N_q, C + 1)
        cost_cls = -probs[:, gt_labels]  # (N_q, M)
        pred_norm = pred_boxes / image_size
        gt_norm = gt_boxes / image_size
        cost_l1 = torch.cdist(pred_norm, gt_norm, p=1)  # (N_q, M)
        giou_mat = generalized_box_iou(pred_boxes, gt_boxes)  # (N_q, M)
        cost_giou = 1.0 - giou_mat
        cost_matrix = (lambda_cls * cost_cls + lambda_l1 * cost_l1 + lambda_giou * cost_giou).cpu().numpy()

    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    matched_cost = float(cost_matrix[row_ind, col_ind].sum())
    matched_ious = [
        round(float(box_iou(pred_boxes[r : r + 1], gt_boxes[c : c + 1]).item()), 4)
        for r, c in zip(row_ind.tolist(), col_ind.tolist(), strict=True)
    ]
    return {
        "query_indices": [int(r) for r in row_ind.tolist()],
        "gt_indices": [int(c) for c in col_ind.tolist()],
        "total_matching_cost": round(matched_cost, 4),
        "matched_ious": matched_ious,
        "cost_matrix": cost_matrix.tolist(),
    }


def compute_coco_map(
    predictions: list[dict[str, Any]],
    ground_truths: list[dict[str, Any]],
    num_classes: int = 3,
    iou_thresholds: list[float] | None = None,
) -> dict[str, Any]:
    """Compute exact COCO AP@50, AP@75, and mAP@[0.50:0.95] with 101-point interpolation & strict 1-to-1 matching."""
    thresholds = iou_thresholds or [round(0.50 + 0.05 * i, 2) for i in range(10)]
    recall_points = np.linspace(0.0, 1.0, 101)

    per_thresh_map: dict[str, float] = {}
    pr_curve_50: dict[str, list[float]] = {"recall": [], "precision": []}

    for thresh in thresholds:
        class_aps: list[float] = []
        all_rec_50: list[np.ndarray] = []
        all_prec_50: list[np.ndarray] = []

        for cls_id in range(num_classes):
            gt_by_img: dict[int, torch.Tensor] = {}
            matched_by_img: dict[int, np.ndarray] = {}
            total_gt = 0

            for img_id, gt in enumerate(ground_truths):
                mask = gt["labels"] == cls_id
                boxes = gt["boxes"][mask]
                gt_by_img[img_id] = boxes
                matched_by_img[img_id] = np.zeros(boxes.shape[0], dtype=bool)
                total_gt += int(boxes.shape[0])

            if total_gt == 0:
                continue

            cls_preds: list[tuple[float, int, torch.Tensor]] = []
            for img_id, pred in enumerate(predictions):
                mask = pred["labels"] == cls_id
                p_boxes = pred["boxes"][mask]
                p_scores = pred["scores"][mask]
                for b, s in zip(p_boxes, p_scores, strict=True):
                    cls_preds.append((float(s.item()), img_id, b))

            cls_preds.sort(key=lambda item: item[0], reverse=True)
            tp = np.zeros(len(cls_preds), dtype=np.float64)
            fp = np.zeros(len(cls_preds), dtype=np.float64)

            for idx, (_score, img_id, box) in enumerate(cls_preds):
                g_boxes = gt_by_img[img_id]
                if g_boxes.shape[0] == 0:
                    fp[idx] = 1.0
                    continue
                ious = box_iou(box.unsqueeze(0), g_boxes).squeeze(0).numpy()
                best_j = int(np.argmax(ious))
                if ious[best_j] >= thresh and not matched_by_img[img_id][best_j]:
                    tp[idx] = 1.0
                    matched_by_img[img_id][best_j] = True
                else:
                    fp[idx] = 1.0

            cum_tp = np.cumsum(tp)
            cum_fp = np.cumsum(fp)
            rec = cum_tp / max(total_gt, 1)
            prec = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)

            interp_prec = np.array(
                [float(prec[rec >= r].max()) if np.any(rec >= r) else 0.0 for r in recall_points]
            )
            class_aps.append(float(interp_prec.mean()))
            if abs(thresh - 0.50) < 1e-6:
                all_rec_50.append(recall_points)
                all_prec_50.append(interp_prec)

        per_thresh_map[f"{thresh:.2f}"] = round(float(np.mean(class_aps)) if class_aps else 0.0, 4)
        if abs(thresh - 0.50) < 1e-6 and all_prec_50:
            pr_curve_50 = {
                "recall": [round(float(x), 4) for x in recall_points.tolist()],
                "precision": [round(float(x), 4) for x in np.mean(all_prec_50, axis=0).tolist()],
            }

    return {
        "AP50": per_thresh_map.get("0.50", 0.0),
        "AP75": per_thresh_map.get("0.75", 0.0),
        "mAP_50_95": round(float(np.mean(list(per_thresh_map.values()))), 4),
        "per_threshold_mAP": per_thresh_map,
        "pr_curve_50": pr_curve_50,
    }


def run_fpn_fcos_detr_benchmark(cfg: DetectionLabConfig) -> dict[str, Any]:
    """Run real FPN forward pass, FCOS multi-scale assignment, DETR Hungarian matching, and COCO mAP eval."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    # Multi-scale showcase scene containing small (P3), medium (P4), and large (P5) objects
    showcase_gt = [
        {"class_id": 2, "box": [12.0, 14.0, 30.0, 32.0]},   # 18x18 -> P3 (small)
        {"class_id": 1, "box": [44.0, 26.0, 82.0, 62.0]},   # 38x36 -> P4 (medium)
        {"class_id": 0, "box": [48.0, 40.0, 112.0, 114.0]}, # 64x74 -> P5 (large, overlaps medium)
    ]
    showcase_rgb = _render_rgb_scene(cfg.image_size, showcase_gt, rng)

    # 1) Real PyTorch FeaturePyramidNetwork forward pass
    fpn_net = CompactFPNBackbone(fpn_channels=64)
    fpn_net.eval()
    img_tensor = torch.from_numpy(showcase_rgb).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    with torch.no_grad():
        pyramid = fpn_net(img_tensor)
    fpn_shapes = {k: list(v.shape) for k, v in pyramid.items()}

    # 2) Anchor-Free (FCOS) scale-aware assignment on showcase GT
    gt_boxes_t = torch.tensor([o["box"] for o in showcase_gt], dtype=torch.float32)
    gt_labels_t = torch.tensor([o["class_id"] for o in showcase_gt], dtype=torch.int64)
    fcos_assign = assign_fcos_multiscale_targets(gt_boxes_t, gt_labels_t, image_size=cfg.image_size)

    # 3) DETR 1-to-1 Hungarian matching on N_q=8 learnable query predictions -> 3 GT targets (0 NMS!)
    query_boxes_list = [
        [12.5, 14.5, 29.5, 31.5],    # Query 0 -> matches small cone
        [80.0, 10.0, 110.0, 35.0],   # Query 1 -> background (no-object)
        [45.0, 27.0, 81.0, 61.0],    # Query 2 -> matches medium bicycle
        [6.0, 88.0, 30.0, 116.0],    # Query 3 -> background
        [49.0, 41.0, 111.0, 113.0],  # Query 4 -> matches large person
        [16.0, 48.0, 40.0, 74.0],    # Query 5 -> background
        [92.0, 84.0, 120.0, 118.0],  # Query 6 -> background
        [52.0, 4.0, 76.0, 22.0],     # Query 7 -> background
    ]
    # Logits over [person=0, bicycle=1, cone=2, no_object=3]
    query_logits = torch.tensor(
        [
            [-1.2, -1.0, 3.4, -1.5],  # Q0: cone
            [-1.5, -1.4, -1.2, 3.2],  # Q1: no-object
            [-0.8, 3.3, -1.2, -1.4],  # Q2: bicycle
            [-1.6, -1.5, -1.3, 3.5],  # Q3: no-object
            [3.6, -0.7, -1.3, -1.6],  # Q4: person
            [-1.4, -1.3, -1.5, 3.1],  # Q5: no-object
            [-1.5, -1.5, -1.4, 3.3],  # Q6: no-object
            [-1.3, -1.4, -1.2, 3.0],  # Q7: no-object
        ],
        dtype=torch.float32,
    )
    query_boxes_t = torch.tensor(query_boxes_list, dtype=torch.float32)
    hungarian = detr_hungarian_match(
        query_logits,
        query_boxes_t,
        gt_labels_t,
        gt_boxes_t,
        image_size=float(cfg.image_size),
    )

    # 4) Multi-scene COCO mAP@[0.50:0.95] benchmark: Raw vs Agnostic NMS vs Batched NMS vs DETR Hungarian
    ground_truths: list[dict[str, Any]] = []
    preds_raw: list[dict[str, Any]] = []
    preds_agnostic: list[dict[str, Any]] = []
    preds_batched: list[dict[str, Any]] = []
    preds_detr: list[dict[str, Any]] = []

    for _scene_idx in range(cfg.num_eval_scenes):
        # Each scene has 3 objects including an overlapping distinct-class pair (cls 0 & cls 1)
        ox = float(rng.uniform(16.0, 44.0))
        oy = float(rng.uniform(14.0, 34.0))
        w0, h0 = float(rng.uniform(44.0, 56.0)), float(rng.uniform(54.0, 68.0))
        b0 = [ox, oy, ox + w0, oy + h0]
        b1 = [ox + 4.0, oy + 6.0, ox + w0 + 6.0, oy + h0 + 2.0]  # IoU > 0.65 with b0!
        cx2 = float(rng.uniform(86.0, 102.0))
        cy2 = float(rng.uniform(76.0, 96.0))
        b2 = [cx2, cy2, cx2 + 20.0, cy2 + 22.0]

        gt_b = torch.tensor([b0, b1, b2], dtype=torch.float32)
        gt_l = torch.tensor([0, 1, 2], dtype=torch.int64)
        ground_truths.append({"boxes": gt_b, "labels": gt_l})

        # Dense multi-proposal predictions: scene-varying confidences mean high-confidence duplicates
        # from easy scenes rank ahead of true detections in harder scenes (degrading raw COCO mAP!)
        r_boxes: list[list[float]] = []
        r_scores: list[float] = []
        r_labels: list[int] = []
        scene_conf_scale = 0.62 + 0.35 * (_scene_idx / max(cfg.num_eval_scenes - 1, 1))
        for idx_o, (gb, gl) in enumerate(zip([b0, b1, b2], [0, 1, 2], strict=True)):
            base_conf = min(0.97, scene_conf_scale - 0.04 * idx_o)
            for dup_idx, (scale_j, conf_drop) in enumerate(
                [(0.9, 0.0), (1.8, 0.015), (2.4, 0.03), (3.0, 0.045)]
            ):
                noise = rng.normal(0.0, scale_j, size=4)
                pb = [
                    float(np.clip(gb[0] + noise[0], 0.0, cfg.image_size - 4.0)),
                    float(np.clip(gb[1] + noise[1], 0.0, cfg.image_size - 4.0)),
                    float(np.clip(gb[2] + noise[2], 4.0, cfg.image_size)),
                    float(np.clip(gb[3] + noise[3], 4.0, cfg.image_size)),
                ]
                pb[2] = max(pb[2], pb[0] + 4.0)
                pb[3] = max(pb[3], pb[1] + 4.0)
                r_boxes.append(pb)
                r_scores.append(max(0.25, base_conf - conf_drop - 0.005 * dup_idx))
                r_labels.append(gl)
        # Add 2 medium-confidence background false positives
        r_boxes.append([2.0, 96.0, 20.0, 118.0])
        r_scores.append(0.42)
        r_labels.append(2)
        r_boxes.append([4.0, 4.0, 24.0, 22.0])
        r_scores.append(0.38)
        r_labels.append(1)

        rb_t = torch.tensor(r_boxes, dtype=torch.float32)
        rs_t = torch.tensor(r_scores, dtype=torch.float32)
        rl_t = torch.tensor(r_labels, dtype=torch.int64)

        preds_raw.append({"boxes": rb_t, "scores": rs_t, "labels": rl_t})

        k_ag = nms(rb_t, rs_t, cfg.nms_iou_thresh)
        preds_agnostic.append({"boxes": rb_t[k_ag], "scores": rs_t[k_ag], "labels": rl_t[k_ag]})

        k_ba = batched_nms(rb_t, rs_t, rl_t, cfg.nms_iou_thresh)
        preds_batched.append({"boxes": rb_t[k_ba], "scores": rs_t[k_ba], "labels": rl_t[k_ba]})

        # DETR 1-to-1 query set predictions (exact 1 query per object, 0 NMS post-processing!)
        d_boxes: list[list[float]] = []
        d_scores: list[float] = []
        d_labels: list[int] = []
        for gb, gl in zip([b0, b1, b2], [0, 1, 2], strict=True):
            noise = rng.normal(0.0, 0.75, size=4)
            pb = [
                float(np.clip(gb[0] + noise[0], 0.0, cfg.image_size - 4.0)),
                float(np.clip(gb[1] + noise[1], 0.0, cfg.image_size - 4.0)),
                float(np.clip(gb[2] + noise[2], 4.0, cfg.image_size)),
                float(np.clip(gb[3] + noise[3], 4.0, cfg.image_size)),
            ]
            pb[2] = max(pb[2], pb[0] + 4.0)
            pb[3] = max(pb[3], pb[1] + 4.0)
            d_boxes.append(pb)
            d_scores.append(float(rng.uniform(0.86, 0.96)))
            d_labels.append(gl)
        preds_detr.append(
            {
                "boxes": torch.tensor(d_boxes, dtype=torch.float32),
                "scores": torch.tensor(d_scores, dtype=torch.float32),
                "labels": torch.tensor(d_labels, dtype=torch.int64),
            }
        )

    coco_eval = {
        "raw_dense": compute_coco_map(preds_raw, ground_truths),
        "agnostic_nms": compute_coco_map(preds_agnostic, ground_truths),
        "batched_nms": compute_coco_map(preds_batched, ground_truths),
        "detr_hungarian_no_nms": compute_coco_map(preds_detr, ground_truths),
    }

    return {
        "showcase_rgb": showcase_rgb,
        "showcase_gt": showcase_gt,
        "fpn_shapes": fpn_shapes,
        "fcos_assignment": fcos_assign,
        "detr_hungarian": hungarian,
        "query_boxes": query_boxes_list,
        "coco_eval": coco_eval,
    }


def run_object_detection_lab(config: DetectionLabConfig | None = None) -> dict[str, Any]:
    """Run the complete Track 06 / Station 06 Object Detection laboratory."""
    cfg = config or DetectionLabConfig()
    box_loss_proof = run_box_loss_gradient_proof(steps=cfg.opt_steps, lr=cfg.opt_lr)
    nms_demo = run_nms_comparison_demo(
        image_size=cfg.image_size,
        iou_thresh=cfg.nms_iou_thresh,
        seed=cfg.seed,
    )
    fpn_detr = run_fpn_fcos_detr_benchmark(cfg)
    return {
        "box_loss_proof": box_loss_proof,
        "nms_demo": nms_demo,
        "fpn_detr": fpn_detr,
    }


def plot_detection_diagnostics(
    report: dict[str, Any],
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Render a 3-panel diagnostic grid: (1) IoU/GIoU/CIoU trajectories, (2) Agnostic vs Batched NMS, (3) PR & DETR."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=130)

    # Panel 1: Non-Overlapping Box Loss Optimization Trajectories
    ax1 = axes[0]
    losses = report["box_loss_proof"]["losses"]
    steps = np.arange(1, len(losses["iou"]["iou_history"]) + 1)
    ax1.plot(steps, losses["iou"]["iou_history"], color="#C62828", lw=2.2, ls="--", label="1 - IoU (grad=0.0)")
    ax1.plot(steps, losses["giou"]["iou_history"], color="#1565C0", lw=2.2, label="GIoU Loss")
    ax1.plot(steps, losses["ciou"]["iou_history"], color="#2E7D32", lw=2.4, label="CIoU Loss")
    ax1.set_title("1) Disjoint Box Optimization (IoU vs GIoU vs CIoU)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Adam Optimization Step")
    ax1.set_ylabel("Box IoU with Ground Truth")
    ax1.set_ylim(-0.04, 1.05)
    ax1.grid(alpha=0.3)
    ax1.legend(loc="lower right", fontsize=8.5)

    # Panel 2: Class-Agnostic vs Class-Aware batched_nms Overlay
    ax2 = axes[1]
    nms_d = report["nms_demo"]
    ax2.imshow(nms_d["scene_rgb"])
    # Draw class-aware batched_nms survivors (solid) and mark dropped distinct-class box (dashed red)
    agnostic_set = set(nms_d["agnostic_keep_indices"])
    for idx in nms_d["batched_keep_indices"]:
        x1, y1, x2, y2 = nms_d["raw_boxes"][idx]
        lbl = nms_d["raw_labels"][idx]
        sc = nms_d["raw_scores"][idx]
        dropped_by_agnostic = idx not in agnostic_set
        edge_c = "#D32F2F" if dropped_by_agnostic else "#1B5E20"
        ls = "--" if dropped_by_agnostic else "-"
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2.2, edgecolor=edge_c, facecolor="none", ls=ls)
        ax2.add_patch(rect)
        tag = f"{CLASS_NAMES[lbl]} {sc:.2f}" + (" [DROPPED agnostic]" if dropped_by_agnostic else "")
        ax2.text(
            x1,
            max(4, y1 - 3),
            tag,
            color="white",
            fontsize=7.2,
            fontweight="bold",
            bbox={"facecolor": edge_c, "alpha": 0.85, "pad": 1.2, "edgecolor": "none"},
        )
    ax2.set_title(
        f"2) batched_nms ({nms_d['batched_count']}) vs Agnostic ({nms_d['agnostic_count']})",
        fontsize=10.5,
        fontweight="bold",
    )
    ax2.axis("off")

    # Panel 3: COCO PR Curves & mAP@[0.50:0.95] Comparison (Raw vs Agnostic vs Batched vs DETR)
    ax3 = axes[2]
    coco = report["fpn_detr"]["coco_eval"]
    styles = [
        ("raw_dense", "Raw Dense (No NMS)", "#9E9E9E", ":"),
        ("agnostic_nms", "Class-Agnostic NMS", "#E65100", "--"),
        ("batched_nms", "Class-Aware batched_nms", "#1565C0", "-."),
        ("detr_hungarian_no_nms", "DETR Hungarian (0 NMS)", "#2E7D32", "-"),
    ]
    for key, label, col, ls in styles:
        m = coco[key]
        pr = m["pr_curve_50"]
        ax3.plot(
            pr["recall"],
            pr["precision"],
            color=col,
            ls=ls,
            lw=2.2,
            label=f"{label}\n(AP50={m['AP50']:.2f}, mAP={m['mAP_50_95']:.2f})",
        )
    ax3.set_title("3) FPN/NMS vs DETR Hungarian PR Curve @ IoU=0.50", fontsize=10.5, fontweight="bold")
    ax3.set_xlabel("Recall")
    ax3.set_ylabel("Interpolated Precision")
    ax3.set_xlim(0.0, 1.02)
    ax3.set_ylim(0.0, 1.06)
    ax3.grid(alpha=0.3)
    ax3.legend(loc="lower left", fontsize=7.6)

    fig.tight_layout()
    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dest, dpi=130, bbox_inches="tight")
    return fig


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Track 06 / Station 06 Object Detection lab."""
    parser = argparse.ArgumentParser(description="Track 06 / Station 06 Object Detection Diagnostics")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--out", type=str, default=None, help="Optional PNG output path for 3-panel plot")
    args = parser.parse_args(argv)

    cfg = DetectionLabConfig(seed=args.seed)
    report = run_object_detection_lab(cfg)

    losses = report["box_loss_proof"]["losses"]
    nms_d = report["nms_demo"]
    fpn_d = report["fpn_detr"]
    coco = fpn_d["coco_eval"]

    print(
        f"Box Loss Autograd (disjoint initial_iou={report['box_loss_proof']['initial_iou']:.2f}): "
        f"1-IoU grad={losses['iou']['initial_grad_norm']:.4f} final_iou={losses['iou']['final_iou']:.4f} | "
        f"GIoU grad={losses['giou']['initial_grad_norm']:.4f} final_iou={losses['giou']['final_iou']:.4f} | "
        f"CIoU grad={losses['ciou']['initial_grad_norm']:.4f} final_iou={losses['ciou']['final_iou']:.4f}"
    )
    print(
        f"NMS Comparison (cross_class_iou={nms_d['cross_class_iou']:.3f}): "
        f"raw={nms_d['raw_proposal_count']} -> agnostic={nms_d['agnostic_count']} "
        f"(recall={nms_d['agnostic_class_recall']:.2f}) vs batched_nms={nms_d['batched_count']} "
        f"(recall={nms_d['batched_class_recall']:.2f})"
    )
    print(f"FPN Pyramid Shapes: {fpn_d['fpn_shapes']}")
    print(
        f"DETR Hungarian 1-to-1 Match: queries={fpn_d['detr_hungarian']['query_indices']} -> "
        f"gts={fpn_d['detr_hungarian']['gt_indices']} | matched_ious={fpn_d['detr_hungarian']['matched_ious']}"
    )
    print(
        "COCO mAP@[.50:.95]: "
        f"raw={coco['raw_dense']['mAP_50_95']:.4f} | "
        f"agnostic={coco['agnostic_nms']['mAP_50_95']:.4f} | "
        f"batched_nms={coco['batched_nms']['mAP_50_95']:.4f} | "
        f"detr_hungarian={coco['detr_hungarian_no_nms']['mAP_50_95']:.4f}"
    )

    if args.out:
        fig = plot_detection_diagnostics(report, out_path=args.out)
        plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
