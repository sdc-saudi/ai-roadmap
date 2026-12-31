"""Track 06 / Station 07 — Semantic & Instance Segmentation: Compact U-Net, Dice+Focal Loss & Watershed.

Self-contained, deterministic, CPU/GPU-compatible computer vision lab using real PyTorch,
torchvision.ops (masks_to_boxes), OpenCV (distanceTransform, morphologyEx, watershed),
NumPy, and Matplotlib.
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

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib import patches
from torchvision.ops import masks_to_boxes

cv2.setNumThreads(1)
torch.set_num_threads(1)

SEG_CLASS_NAMES: tuple[str, ...] = ("background", "substrate", "rare_defect", "absent_artifact")


@dataclass(frozen=True)
class SegmentationLabConfig:
    """Configuration for deterministic Track 06 / Station 07 segmentation experiments."""

    seed: int = 42
    image_size: int = 64
    train_samples: int = 16
    val_samples: int = 8
    epochs: int = 14
    batch_size: int = 4
    lr: float = 1.0e-2


# ---------------------------------------------------------------------------
# 1. Synthetic Multi-Class Imbalanced Industrial/Medical Dataset (< 4% rare defect)
# ---------------------------------------------------------------------------
def generate_imbalanced_segmentation_dataset(
    num_samples: int,
    image_size: int = 64,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate 64x64 RGB scenes with extreme class imbalance (class 2 rare defect < 4% of pixels).

    No hardcoded RGB threshold can solve this dataset: lighting, hue shift, and sensor noise vary
    across samples so a learned spatial U-Net encoder-decoder is genuinely required.
    """
    rng = np.random.default_rng(seed)
    images = np.zeros((num_samples, image_size, image_size, 3), dtype=np.uint8)
    masks = np.zeros((num_samples, image_size, image_size), dtype=np.int64)

    yy, xx = np.mgrid[0:image_size, 0:image_size].astype(np.float32)

    for idx in range(num_samples):
        # Class 0: textured background with varying illumination gradient
        base_tone = rng.uniform(95.0, 145.0, size=3)
        grad_x = rng.uniform(-22.0, 22.0) * (xx / image_size)
        grad_y = rng.uniform(-22.0, 22.0) * (yy / image_size)
        ripple = 8.0 * np.sin(xx / rng.uniform(4.0, 7.0) + rng.uniform(0.0, 6.28))
        img = np.empty((image_size, image_size, 3), dtype=np.float32)
        for ch in range(3):
            img[:, :, ch] = base_tone[ch] + grad_x + grad_y + ripple

        mask = np.zeros((image_size, image_size), dtype=np.int64)

        # Class 1: large organic/wafer substrate region (~22-30% pixels) with local cross-hatch texture
        cx1 = int(rng.integers(20, image_size - 20))
        cy1 = int(rng.integers(20, image_size - 20))
        rx1 = int(rng.integers(14, 21))
        ry1 = int(rng.integers(14, 21))
        sub_mask = np.zeros((image_size, image_size), dtype=np.uint8)
        cv2.ellipse(sub_mask, (cx1, cy1), (rx1, ry1), int(rng.integers(0, 180)), 0, 360, 1, thickness=-1)
        sub_bool = sub_mask.astype(bool)
        mask[sub_bool] = 1

        # Distinct spatial texture + slight cool/warm shift (overlaps background intensities across dataset)
        sub_shift = np.array([rng.uniform(-26.0, -14.0), rng.uniform(12.0, 24.0), rng.uniform(22.0, 36.0)])
        hatch = 14.0 * np.sin((xx + yy) / 2.2)
        for ch in range(3):
            img[:, :, ch] = np.where(sub_bool, img[:, :, ch] + sub_shift[ch] + hatch, img[:, :, ch])

        # Class 2: rare micro-defect / lesion strictly inside substrate (~1.2% of pixels, < 4%!)
        # Moderate contrast + noisy background makes plain unweighted CE under-segment or collapse!
        dx = int(np.clip(cx1 + rng.integers(-rx1 // 3, rx1 // 3 + 1), 10, image_size - 10))
        dy = int(np.clip(cy1 + rng.integers(-ry1 // 3, ry1 // 3 + 1), 10, image_size - 10))
        rad = 4
        def_mask = np.zeros((image_size, image_size), dtype=np.uint8)
        cv2.circle(def_mask, (dx, dy), rad, 1, thickness=-1)
        halo_mask = np.zeros((image_size, image_size), dtype=np.uint8)
        cv2.circle(halo_mask, (dx, dy), rad + 2, 1, thickness=2)

        def_bool = def_mask.astype(bool)
        halo_bool = halo_mask.astype(bool) & (~def_bool)
        mask[def_bool] = 2

        # Contextual defect contrast (distinct halo + core, ~1.2% prior: plain CE lags while Dice+Focal excels)
        img[halo_bool, 0] = np.clip(img[halo_bool, 0] + 42.0, 0, 255)
        img[halo_bool, 1] = np.clip(img[halo_bool, 1] + 38.0, 0, 255)
        img[halo_bool, 2] = np.clip(img[halo_bool, 2] - 18.0, 0, 255)

        img[def_bool, 0] = np.clip(img[def_bool, 0] + 78.0, 0, 255)
        img[def_bool, 1] = np.clip(img[def_bool, 1] - 42.0, 0, 255)
        img[def_bool, 2] = np.clip(img[def_bool, 2] - 48.0, 0, 255)

        # Add a confounding warm patch outside substrate (background distractor) so simple color rules fail
        bx_d = int(rng.integers(5, 14))
        by_d = int(rng.integers(5, 14))
        cv2.circle(img, (bx_d, by_d), 3, (175, 108, 96), thickness=-1)

        img += rng.normal(0.0, 8.0, size=img.shape).astype(np.float32)
        images[idx] = np.clip(img, 0, 255).astype(np.uint8)
        masks[idx] = mask

    return images, masks


# ---------------------------------------------------------------------------
# 2. Real Compact PyTorch U-Net with Encoder-Decoder Skip Connections
# ---------------------------------------------------------------------------
class ConvBlock(nn.Module):
    """Double 3x3 Conv2d + GroupNorm + ReLU block (stable on small segmentation batches)."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CompactUNet(nn.Module):
    """Compact PyTorch U-Net with 2 downsampling stages, bottleneck, and skip-connected decoder."""

    def __init__(self, in_channels: int = 3, num_classes: int = 3, base_ch: int = 8) -> None:
        super().__init__()
        self.enc1 = ConvBlock(in_channels, base_ch)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(base_ch, base_ch * 2)
        self.pool2 = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock(base_ch * 2, base_ch * 4)

        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(base_ch * 4, base_ch * 2)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(base_ch * 2, base_ch)

        self.head = nn.Conv2d(base_ch, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))

        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


# ---------------------------------------------------------------------------
# 3. Loss Functions: Unweighted CE vs. Multi-Class Focal vs. Soft Dice / Tversky + Focal
# ---------------------------------------------------------------------------
def multiclass_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float = 2.0,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Multi-class Focal Loss: -alpha_t * (1 - p_t)^gamma * log(p_t)."""
    log_probs = F.log_softmax(logits, dim=1)
    probs = log_probs.exp()
    target_idx = targets.unsqueeze(1)
    log_pt = log_probs.gather(1, target_idx).squeeze(1)
    pt = probs.gather(1, target_idx).squeeze(1)
    focal_term = (1.0 - pt).pow(gamma) * (-log_pt)
    if class_weights is not None:
        alpha = class_weights.to(logits.device)[targets]
        focal_term = focal_term * alpha
    return focal_term.mean()


def soft_tversky_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.35,
    beta: float = 0.65,
    smooth: float = 1.0,
    foreground_only: bool = True,
) -> torch.Tensor:
    """Soft Tversky Loss (reduces to Soft Dice when alpha=beta=0.5) emphasizing minority recall (beta > alpha)."""
    num_classes = logits.shape[1]
    probs = F.softmax(logits, dim=1)
    one_hot = F.one_hot(targets, num_classes=num_classes).permute(0, 3, 1, 2).float()

    start_cls = 1 if (foreground_only and num_classes > 1) else 0
    probs_f = probs[:, start_cls:]
    one_hot_f = one_hot[:, start_cls:]

    dims = (0, 2, 3)
    tp = (probs_f * one_hot_f).sum(dim=dims)
    fp = (probs_f * (1.0 - one_hot_f)).sum(dim=dims)
    fn = ((1.0 - probs_f) * one_hot_f).sum(dim=dims)

    tversky = (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)
    return 1.0 - tversky.mean()


def dice_focal_composite_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Composite Soft Tversky/Dice + Focal loss designed for extreme pixel-level class imbalance."""
    # Emphasize minority defect class while letting Focal down-weight easy background pixels
    cls_w = torch.tensor([0.25, 1.0, 8.0], dtype=logits.dtype, device=logits.device)
    loss_f = multiclass_focal_loss(logits, targets, gamma=2.0, class_weights=cls_w)
    loss_tv = soft_tversky_dice_loss(logits, targets, alpha=0.40, beta=0.60, foreground_only=True)
    return 0.45 * loss_f + 0.55 * loss_tv


# ---------------------------------------------------------------------------
# 4. Exact Confusion-Matrix mIoU & Morphological Boundary F1 (NaN-Safe!)
# ---------------------------------------------------------------------------
def _boundary_f1_single(gt_bin: np.ndarray, pred_bin: np.ndarray, tolerance_px: float = 2.0) -> float:
    """Compute morphological Boundary F1 within tolerance_px using cv2.morphologyEx + distanceTransform."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    gt_u8 = (gt_bin.astype(np.uint8)) * 255
    pr_u8 = (pred_bin.astype(np.uint8)) * 255

    gt_edge = (cv2.morphologyEx(gt_u8, cv2.MORPH_GRADIENT, kernel) > 0)
    pr_edge = (cv2.morphologyEx(pr_u8, cv2.MORPH_GRADIENT, kernel) > 0)

    gt_count = int(gt_edge.sum())
    pr_count = int(pr_edge.sum())
    if gt_count == 0 and pr_count == 0:
        return 1.0
    if gt_count == 0 or pr_count == 0:
        return 0.0

    gt_dist = cv2.distanceTransform((~gt_edge).astype(np.uint8), cv2.DIST_L2, 3)
    pr_dist = cv2.distanceTransform((~pr_edge).astype(np.uint8), cv2.DIST_L2, 3)

    precision = float((gt_dist[pr_edge] <= tolerance_px).mean())
    recall = float((pr_dist[gt_edge] <= tolerance_px).mean())
    if precision + recall == 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def evaluate_segmentation_nan_safe(
    gt_masks: np.ndarray,
    pred_masks: np.ndarray,
    num_classes: int = 4,
    class_names: tuple[str, ...] = SEG_CLASS_NAMES,
) -> dict[str, Any]:
    """Compute cumulative confusion-matrix mIoU, Dice, and Boundary F1 excluding absent classes (0 NaN)."""
    gt_flat = gt_masks.reshape(-1)
    pr_flat = pred_masks.reshape(-1)
    cm = np.bincount(gt_flat * num_classes + pr_flat, minlength=num_classes * num_classes).reshape(
        num_classes, num_classes
    )

    per_class: dict[str, Any] = {}
    present_ious: list[float] = []
    present_dices: list[float] = []
    present_bf1s: list[float] = []
    absent_classes: list[str] = []

    for c in range(num_classes):
        name = class_names[c] if c < len(class_names) else f"class_{c}"
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)
        denom = tp + fp + fn

        if denom == 0:
            absent_classes.append(name)
            per_class[name] = {"present": False, "iou": None, "dice": None, "boundary_f1": None}
            continue

        iou_c = tp / denom
        dice_c = (2.0 * tp) / (2.0 * tp + fp + fn)

        bf1_vals = [
            _boundary_f1_single(gt_masks[i] == c, pred_masks[i] == c)
            for i in range(gt_masks.shape[0])
            if np.any(gt_masks[i] == c) or np.any(pred_masks[i] == c)
        ]
        bf1_c = float(np.mean(bf1_vals)) if bf1_vals else 1.0

        present_ious.append(iou_c)
        present_dices.append(dice_c)
        present_bf1s.append(bf1_c)
        per_class[name] = {
            "present": True,
            "iou": round(iou_c, 4),
            "dice": round(dice_c, 4),
            "boundary_f1": round(bf1_c, 4),
        }

    return {
        "mIoU": round(float(np.mean(present_ious)) if present_ious else 0.0, 4),
        "mean_Dice": round(float(np.mean(present_dices)) if present_dices else 0.0, 4),
        "mean_Boundary_F1": round(float(np.mean(present_bf1s)) if present_bf1s else 0.0, 4),
        "absent_classes": absent_classes,
        "per_class": per_class,
    }


# ---------------------------------------------------------------------------
# 5. Train & Compare Plain CE vs. Dice + Focal U-Net
# ---------------------------------------------------------------------------
def _train_single_unet(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    val_x: torch.Tensor,
    val_y_np: np.ndarray,
    mode: str,
    cfg: SegmentationLabConfig,
) -> dict[str, Any]:
    """Train a CompactUNet from identical initial weights using either 'ce' or 'dice_focal' loss."""
    torch.manual_seed(cfg.seed)
    model = CompactUNet(in_channels=3, num_classes=3, base_ch=8)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    loss_history: list[float] = []
    rare_iou_history: list[float] = []
    n_train = train_x.shape[0]

    for epoch in range(cfg.epochs):
        model.train()
        perm = torch.arange(n_train) if epoch % 2 == 0 else torch.flip(torch.arange(n_train), dims=[0])
        epoch_loss = 0.0
        batches = 0
        for start in range(0, n_train, cfg.batch_size):
            idx = perm[start : start + cfg.batch_size]
            xb = train_x[idx]
            yb = train_y[idx]
            optimizer.zero_grad()
            logits = model(xb)
            loss = F.cross_entropy(logits, yb) if mode == "ce" else dice_focal_composite_loss(logits, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
            batches += 1

        loss_history.append(round(epoch_loss / max(batches, 1), 4))

        model.eval()
        with torch.no_grad():
            val_preds = model(val_x).argmax(dim=1).cpu().numpy()
        # Fast rare-class IoU tracking per epoch
        tp = int(((val_y_np == 2) & (val_preds == 2)).sum())
        fp = int(((val_y_np != 2) & (val_preds == 2)).sum())
        fn = int(((val_y_np == 2) & (val_preds != 2)).sum())
        rare_iou = tp / max(tp + fp + fn, 1)
        rare_iou_history.append(round(rare_iou, 4))

    model.eval()
    with torch.no_grad():
        final_preds = model(val_x).argmax(dim=1).cpu().numpy()

    # Evaluate on 4-class schema so class 3 ('absent_artifact') verifies NaN-safe absent-class exclusion!
    metrics = evaluate_segmentation_nan_safe(val_y_np, final_preds, num_classes=4)
    return {
        "loss_history": loss_history,
        "rare_iou_history": rare_iou_history,
        "metrics": metrics,
        "val_preds": final_preds,
    }


# ---------------------------------------------------------------------------
# 6. Touching-Instance Separation: Distance Transform + Marker-Controlled cv2.watershed
# ---------------------------------------------------------------------------
def run_watershed_touching_instances_demo(scene_size: int = 96) -> dict[str, Any]:
    """Prove Distance-Transform + cv2.watershed splits 4 touching objects where connectedComponents fails."""
    # Four deliberately touching circular industrial parts arranged in a 2x2 touching cluster
    gt_circles = [
        (33, 33, 15),
        (59, 33, 15),
        (33, 59, 15),
        (59, 59, 15),
    ]
    gt_instance_masks: list[np.ndarray] = []
    binary_mask = np.zeros((scene_size, scene_size), dtype=np.uint8)
    scene_rgb = np.full((scene_size, scene_size, 3), 232, dtype=np.uint8)

    for inst_id, (cx, cy, rad) in enumerate(gt_circles, start=1):
        m = np.zeros((scene_size, scene_size), dtype=np.uint8)
        cv2.circle(m, (cx, cy), rad, 1, thickness=-1)
        gt_instance_masks.append(m)
        binary_mask = np.maximum(binary_mask, m * 255)
        shade = 70 + inst_id * 18
        cv2.circle(scene_rgb, (cx, cy), rad, (shade, shade + 25, 175), thickness=-1)
        cv2.circle(scene_rgb, (cx, cy), rad, (35, 45, 70), thickness=1)

    # 1) Naive Connected Components merges all 4 touching circles into 1 giant blob!
    num_cc, cc_labels = cv2.connectedComponents(binary_mask)
    naive_count = int(num_cc - 1)

    # 2) Distance-Transform + Marker-Controlled cv2.watershed
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    sure_bg = cv2.dilate(binary_mask, kernel, iterations=2)
    dist_transform = cv2.distanceTransform(binary_mask, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist_transform, 0.55 * float(dist_transform.max()), 255, cv2.THRESH_BINARY)
    sure_fg_u8 = sure_fg.astype(np.uint8)
    unknown = cv2.subtract(sure_bg, sure_fg_u8)

    num_markers, markers = cv2.connectedComponents(sure_fg_u8)
    markers = markers + 1
    markers[unknown == 255] = 0

    scene_bgr = cv2.cvtColor(scene_rgb, cv2.COLOR_RGB2BGR)
    ws_markers = cv2.watershed(scene_bgr, markers.copy())

    # Extract individual instance binary masks (label >= 2) and tight boxes via torchvision.ops.masks_to_boxes
    separated_masks: list[np.ndarray] = []
    for lbl in range(2, num_markers + 1):
        inst_m = (ws_markers == lbl).astype(np.uint8)
        if int(inst_m.sum()) >= 20:
            separated_masks.append(inst_m)

    if separated_masks:
        stacked_t = torch.from_numpy(np.stack(separated_masks, axis=0))
        boxes_xyxy = masks_to_boxes(stacked_t).numpy().tolist()
    else:
        boxes_xyxy = []

    # Compute best-match Dice per GT instance
    per_instance_dice: list[float] = []
    for gt_m in gt_instance_masks:
        best_d = 0.0
        for pred_m in separated_masks:
            inter = float((gt_m & pred_m).sum())
            denom = float(gt_m.sum() + pred_m.sum())
            best_d = max(best_d, (2.0 * inter) / max(denom, 1.0))
        per_instance_dice.append(round(best_d, 4))

    return {
        "scene_rgb": scene_rgb,
        "binary_mask": binary_mask,
        "dist_transform": dist_transform,
        "cc_labels": cc_labels,
        "ws_markers": ws_markers,
        "true_instance_count": len(gt_circles),
        "naive_cc_count": naive_count,
        "watershed_count": len(separated_masks),
        "watershed_boxes": [[round(float(v), 1) for v in b] for b in boxes_xyxy],
        "mean_instance_dice": round(float(np.mean(per_instance_dice)), 4),
    }


def run_segmentation_lab(config: SegmentationLabConfig | None = None) -> dict[str, Any]:
    """Run the complete Track 06 / Station 07 Semantic & Instance Segmentation lab."""
    cfg = config or SegmentationLabConfig()

    train_imgs, train_masks = generate_imbalanced_segmentation_dataset(
        num_samples=cfg.train_samples,
        image_size=cfg.image_size,
        seed=cfg.seed,
    )
    val_imgs, val_masks = generate_imbalanced_segmentation_dataset(
        num_samples=cfg.val_samples,
        image_size=cfg.image_size,
        seed=cfg.seed + 1000,
    )

    rare_pixel_ratio = float((train_masks == 2).mean())
    substrate_pixel_ratio = float((train_masks == 1).mean())
    bg_pixel_ratio = float((train_masks == 0).mean())

    # Normalize RGB images to [0, 1] BCHW float32 tensors
    train_x = torch.from_numpy(train_imgs).permute(0, 3, 1, 2).float() / 255.0
    train_y = torch.from_numpy(train_masks).long()
    val_x = torch.from_numpy(val_imgs).permute(0, 3, 1, 2).float() / 255.0

    # Quick sanity check on loss mathematical properties
    with torch.no_grad():
        probe_model = CompactUNet(in_channels=3, num_classes=3, base_ch=8)
        probe_out = probe_model(val_x[:2])
        unet_out_shape = list(probe_out.shape)
        focal_val = float(multiclass_focal_loss(probe_out, torch.from_numpy(val_masks[:2]).long()).item())
        tversky_val = float(soft_tversky_dice_loss(probe_out, torch.from_numpy(val_masks[:2]).long()).item())

    ce_run = _train_single_unet(train_x, train_y, val_x, val_masks, mode="ce", cfg=cfg)
    df_run = _train_single_unet(train_x, train_y, val_x, val_masks, mode="dice_focal", cfg=cfg)
    watershed_demo = run_watershed_touching_instances_demo(scene_size=96)

    return {
        "dataset_stats": {
            "train_samples": cfg.train_samples,
            "val_samples": cfg.val_samples,
            "image_size": cfg.image_size,
            "bg_pixel_ratio": round(bg_pixel_ratio, 4),
            "substrate_pixel_ratio": round(substrate_pixel_ratio, 4),
            "rare_defect_pixel_ratio": round(rare_pixel_ratio, 4),
        },
        "unet_output_shape": unet_out_shape,
        "loss_sanity": {"focal_init": round(focal_val, 4), "tversky_init": round(tversky_val, 4)},
        "val_sample_rgb": val_imgs[0],
        "val_sample_gt": val_masks[0],
        "ce_run": ce_run,
        "dice_focal_run": df_run,
        "watershed_demo": watershed_demo,
    }


def _colorize_mask(mask: np.ndarray) -> np.ndarray:
    palette = np.array(
        [
            [30, 41, 59],     # 0: background (slate)
            [56, 189, 248],   # 1: substrate (sky blue)
            [239, 68, 68],    # 2: rare_defect (bright red)
        ],
        dtype=np.uint8,
    )
    return palette[np.clip(mask, 0, 2)]


def plot_segmentation_diagnostics(
    report: dict[str, Any],
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Render 3-panel diagnostic grid: (1) GT vs CE vs Dice+Focal masks, (2) Rare-IoU curves, (3) Watershed."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=130)

    # Panel 1: 2x2 composite tile inside Panel 1 (RGB | GT / Plain CE | Dice+Focal)
    ax1 = axes[0]
    rgb = report["val_sample_rgb"]
    gt_col = _colorize_mask(report["val_sample_gt"])
    ce_col = _colorize_mask(report["ce_run"]["val_preds"][0])
    df_col = _colorize_mask(report["dice_focal_run"]["val_preds"][0])
    pad = np.full((rgb.shape[0], 3, 3), 255, dtype=np.uint8)
    top_row = np.concatenate([rgb, pad, gt_col], axis=1)
    bot_row = np.concatenate([ce_col, pad, df_col], axis=1)
    hpad = np.full((3, top_row.shape[1], 3), 255, dtype=np.uint8)
    grid_img = np.concatenate([top_row, hpad, bot_row], axis=0)
    ax1.imshow(grid_img)
    ax1.set_title("1) Top: RGB | GT  —  Bottom: Plain CE | Dice+Focal", fontsize=10.0, fontweight="bold")
    ax1.axis("off")

    # Panel 2: Training Convergence — Rare-Defect IoU & Loss Curves
    ax2 = axes[1]
    ce_hist = report["ce_run"]["rare_iou_history"]
    df_hist = report["dice_focal_run"]["rare_iou_history"]
    epochs = np.arange(1, len(ce_hist) + 1)
    ax2.plot(epochs, ce_hist, color="#C62828", lw=2.2, ls="--", label="Plain CE — Rare Defect IoU")
    ax2.plot(epochs, df_hist, color="#2E7D32", lw=2.4, label="Dice + Focal — Rare Defect IoU")
    ax2.set_title("2) Extreme Imbalance (<4% Defect): Rare-Class IoU", fontsize=10.2, fontweight="bold")
    ax2.set_xlabel("Training Epoch")
    ax2.set_ylabel("Validation Rare-Defect IoU")
    ax2.set_ylim(-0.04, 1.05)
    ax2.grid(alpha=0.3)
    ax2.legend(loc="lower right", fontsize=8.5)

    # Panel 3: Touching-Object Instance Separation (Watershed + masks_to_boxes)
    ax3 = axes[2]
    ws = report["watershed_demo"]
    ws_vis = ws["scene_rgb"].copy()
    ws_vis[ws["ws_markers"] == -1] = [255, 215, 0]  # watershed ridge lines in gold
    ax3.imshow(ws_vis)
    colors = ["#E53935", "#1E88E5", "#43A047", "#8E24AA"]
    for i, box in enumerate(ws["watershed_boxes"]):
        x1, y1, x2, y2 = box
        col = colors[i % len(colors)]
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=2.0, edgecolor=col, facecolor="none")
        ax3.add_patch(rect)
        ax3.text(
            x1 + 1,
            max(4, y1 - 2),
            f"ID {i + 1}",
            color="white",
            fontsize=8.0,
            fontweight="bold",
            bbox={"facecolor": col, "alpha": 0.85, "pad": 1.0, "edgecolor": "none"},
        )
    ax3.set_title(
        f"3) Watershed Split: {ws['watershed_count']}/{ws['true_instance_count']} "
        f"(Naive CC={ws['naive_cc_count']})",
        fontsize=10.2,
        fontweight="bold",
    )
    ax3.axis("off")

    fig.tight_layout()
    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dest, dpi=130, bbox_inches="tight")
    return fig


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Track 06 / Station 07 Segmentation lab."""
    parser = argparse.ArgumentParser(description="Track 06 / Station 07 U-Net & Watershed Diagnostics")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--epochs", type=int, default=12, help="Training epochs per U-Net")
    parser.add_argument("--out", type=str, default=None, help="Optional PNG output path for 3-panel plot")
    args = parser.parse_args(argv)

    cfg = SegmentationLabConfig(seed=args.seed, epochs=args.epochs)
    report = run_segmentation_lab(cfg)

    ds = report["dataset_stats"]
    ce_m = report["ce_run"]["metrics"]
    df_m = report["dice_focal_run"]["metrics"]
    ws = report["watershed_demo"]

    print(
        f"Dataset Imbalance (64x64): bg={ds['bg_pixel_ratio']:.3f} | "
        f"substrate={ds['substrate_pixel_ratio']:.3f} | rare_defect={ds['rare_defect_pixel_ratio']:.4f} (<0.04)"
    )
    print(
        f"Plain CE U-Net     : mIoU={ce_m['mIoU']:.4f} | rare_IoU={ce_m['per_class']['rare_defect']['iou']:.4f} | "
        f"rare_BF1={ce_m['per_class']['rare_defect']['boundary_f1']:.4f} | absent={ce_m['absent_classes']}"
    )
    print(
        f"Dice+Focal U-Net   : mIoU={df_m['mIoU']:.4f} | rare_IoU={df_m['per_class']['rare_defect']['iou']:.4f} | "
        f"rare_BF1={df_m['per_class']['rare_defect']['boundary_f1']:.4f} | absent={df_m['absent_classes']}"
    )
    print(
        f"Touching Instances : true={ws['true_instance_count']} | naive_CC={ws['naive_cc_count']} | "
        f"watershed={ws['watershed_count']} | mean_Dice={ws['mean_instance_dice']:.4f}"
    )

    if args.out:
        fig = plot_segmentation_diagnostics(report, out_path=args.out)
        plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
