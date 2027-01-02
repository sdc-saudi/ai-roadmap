#!/usr/bin/env python3
"""Track 06 / Station 17 — Real-Time Vision Profiling with torch.profiler,
Roofline Bottleneck Analysis (CNN vs. ViT), and SAHI Tiled Tiny-Object Detection.

Strictly offline using real PyTorch (torch.profiler + GroupNorm FCN detector),
TorchVision (torchvision.ops.batched_nms & box_iou), OpenCV, NumPy, and Matplotlib.
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.profiler as tprof
from torchvision.ops import batched_nms, box_iou

cv2.setNumThreads(1)
torch.set_num_threads(1)


@dataclass(frozen=True)
class ProfilerSahiConfig:
    """Deterministic configuration for Track 06 / Station 17 Profiling & SAHI Lab."""

    seed: int = 42
    resolutions: tuple[int, ...] = (64, 128, 192, 256)
    scene_size: int = 256
    tile_size: int = 64
    overlaps: tuple[float, ...] = (0.0, 0.25, 0.40)
    train_epochs: int = 34
    fast: bool = False


def set_deterministic_seed(seed: int) -> None:
    """Seed NumPy and PyTorch deterministically."""
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# 1. Real Vision Models & Vision Roofline Analytical Model (CNN vs. ViT)
# ---------------------------------------------------------------------------


class ProfiledCNNBackbone(nn.Module):
    """Linear-scaling O(H*W) convolutional vision backbone for profiler sweeps."""

    def __init__(self, width: int = 24) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, width, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, width),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, width, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(4, width),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, width, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, width),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ProfiledViTBlock(nn.Module):
    """Quadratic-scaling O((HW/P^2)^2) PatchEmbed + Self-Attention vision block."""

    def __init__(self, patch_size: int = 16, embed_dim: int = 64, num_heads: int = 4) -> None:
        super().__init__()
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads=num_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tok = self.patch_embed(x).flatten(2).transpose(1, 2)  # (B, N, D)
        tok = self.norm(tok)
        out, _ = self.attn(tok, tok, tok, need_weights=False)
        return tok + out


def compute_vision_roofline_point(
    resolution: int,
    arch: str,
    peak_tflops: float = 65.0,
    mem_bw_gbs: float = 320.0,
) -> dict[str, float]:
    """Compute exact FLOPs, memory bytes, Arithmetic Intensity I, and Roofline ceiling."""
    h = w = resolution
    bytes_per_elem = 4.0  # FP32 baseline

    if arch == "cnn":
        # 3 conv layers: (3->24 s2), (24->24 s1), (24->24 s2)
        c0, c1 = 3, 24
        h1, w1 = h // 2, w // 2
        h2, w2 = h // 4, w // 4
        flops = (
            2.0 * (3 * 3 * c0 * c1) * h1 * w1
            + 2.0 * (3 * 3 * c1 * c1) * h1 * w1
            + 2.0 * (3 * 3 * c1 * c1) * h2 * w2
        )
        weight_bytes = bytes_per_elem * (9 * c0 * c1 + 9 * c1 * c1 + 9 * c1 * c1)
        act_bytes = bytes_per_elem * (c0 * h * w + 3 * c1 * h1 * w1 + c1 * h2 * w2)
        total_bytes = weight_bytes + act_bytes
    elif arch == "vit":
        # Patch=16, D=64, 4 heads: QKV projections + quadratic QK^T & Attn*V + O proj
        p, d = 16, 64
        n_tokens = (h // p) * (w // p)
        patch_flops = 2.0 * (3 * p * p * d) * n_tokens
        qkv_out_flops = 2.0 * 4.0 * n_tokens * d * d
        attn_quad_flops = 4.0 * (n_tokens * n_tokens) * d
        flops = patch_flops + qkv_out_flops + attn_quad_flops
        weight_bytes = bytes_per_elem * (3 * p * p * d + 4 * d * d)
        act_bytes = bytes_per_elem * (3 * h * w + 5 * n_tokens * d + 4 * n_tokens * n_tokens)
        total_bytes = weight_bytes + act_bytes
    else:
        raise ValueError(f"Unsupported arch: {arch}")

    intensity = flops / max(1.0, total_bytes)
    ridge_point = (peak_tflops * 1e12) / (mem_bw_gbs * 1e9)
    attainable_tflops = min(peak_tflops, (mem_bw_gbs * 1e9 * intensity) / 1e12)
    regime = "memory_bound" if intensity < ridge_point else "compute_bound"
    return {
        "resolution": float(resolution),
        "mflops": round(flops / 1e6, 3),
        "mbytes": round(total_bytes / 1e6, 4),
        "arithmetic_intensity": round(intensity, 2),
        "ridge_point": round(ridge_point, 2),
        "attainable_tflops": round(attainable_tflops, 3),
        "regime": regime,
    }


def profile_vision_stages(resolutions: tuple[int, ...] = (64, 128, 192, 256), seed: int = 42) -> dict[str, Any]:
    """Run real torch.profiler CPU profiling + per-stage timers across resolutions."""
    set_deterministic_seed(seed)
    cnn = ProfiledCNNBackbone(width=24).eval()
    vit = ProfiledViTBlock(patch_size=16, embed_dim=64, num_heads=4).eval()

    rng = np.random.default_rng(seed)
    raw_source = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)

    # Candidate detection boxes for realistic NMS postprocessing benchmark
    n_cand = 160
    cand_x1 = torch.rand(n_cand) * 200.0
    cand_y1 = torch.rand(n_cand) * 200.0
    cand_boxes = torch.stack([cand_x1, cand_y1, cand_x1 + 24.0, cand_y1 + 24.0], dim=1)
    cand_scores = torch.rand(n_cand)
    cand_labels = torch.zeros(n_cand, dtype=torch.int64)

    resolution_rows: list[dict[str, Any]] = []
    profiler_stage_us: dict[str, float] = {}
    top_ops: list[dict[str, Any]] = []

    with torch.no_grad():
        for res in resolutions:
            # Warmup once
            resized_w = cv2.resize(raw_source, (res, res), interpolation=cv2.INTER_AREA)
            x_w = torch.from_numpy(resized_w).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            _ = cnn(x_w)
            _ = vit(x_w)

            t0 = time.perf_counter()
            resized = cv2.resize(raw_source, (res, res), interpolation=cv2.INTER_AREA)
            x = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            t1 = time.perf_counter()
            _ = cnn(x)
            t2 = time.perf_counter()
            _ = vit(x)
            t3 = time.perf_counter()
            _ = batched_nms(cand_boxes, cand_scores, cand_labels, iou_threshold=0.45)
            t4 = time.perf_counter()

            cnn_rf = compute_vision_roofline_point(res, "cnn")
            vit_rf = compute_vision_roofline_point(res, "vit")
            resolution_rows.append(
                {
                    "resolution": res,
                    "preprocess_ms": round((t1 - t0) * 1000.0, 4),
                    "cnn_infer_ms": round((t2 - t1) * 1000.0, 4),
                    "vit_infer_ms": round((t3 - t2) * 1000.0, 4),
                    "nms_post_ms": round((t4 - t3) * 1000.0, 4),
                    "cnn_roofline": cnn_rf,
                    "vit_roofline": vit_rf,
                }
            )

        # Capture real torch.profiler.profile trace at 192x192 with record_function markers
        with tprof.profile(
            activities=[tprof.ProfilerActivity.CPU],
            record_shapes=True,
        ) as prof:
            for _ in range(3):
                with tprof.record_function("stage_preprocess"):
                    img_192 = cv2.resize(raw_source, (192, 192), interpolation=cv2.INTER_AREA)
                    x_192 = torch.from_numpy(img_192).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                with tprof.record_function("stage_backbone_forward"):
                    _ = cnn(x_192)
                    _ = vit(x_192)
                with tprof.record_function("stage_nms_postprocess"):
                    _ = batched_nms(cand_boxes, cand_scores, cand_labels, iou_threshold=0.45)

        for evt in prof.key_averages():
            if evt.key in {"stage_preprocess", "stage_backbone_forward", "stage_nms_postprocess"}:
                profiler_stage_us[evt.key] = round(float(evt.cpu_time_total) / max(1, evt.count), 2)

        sorted_evts = sorted(prof.key_averages(), key=lambda e: e.self_cpu_time_total, reverse=True)
        for evt in sorted_evts[:6]:
            top_ops.append(
                {
                    "op": evt.key,
                    "self_cpu_us": round(float(evt.self_cpu_time_total), 1),
                    "count": int(evt.count),
                }
            )

    cnn_scale_ratio = resolution_rows[-1]["cnn_roofline"]["mflops"] / max(
        1e-9, resolution_rows[0]["cnn_roofline"]["mflops"]
    )
    vit_scale_ratio = resolution_rows[-1]["vit_roofline"]["mflops"] / max(
        1e-9, resolution_rows[0]["vit_roofline"]["mflops"]
    )
    return {
        "resolutions": resolution_rows,
        "profiler_stage_us": profiler_stage_us,
        "top_cpu_ops": top_ops,
        "cnn_256_vs_64_flop_ratio": round(cnn_scale_ratio, 2),
        "vit_256_vs_64_flop_ratio": round(vit_scale_ratio, 2),
    }


# ---------------------------------------------------------------------------
# 2. SAHI (Slicing Aided Hyper Inference) for Tiny Objects in 256x256 Frames
# ---------------------------------------------------------------------------


def _draw_tiny_defect(canvas: np.ndarray, cx: int, cy: int, box_size: int = 10) -> None:
    """Draw a distinctive 10x10 bright defect target (high-contrast cross + ring)."""
    half = box_size // 2
    x1, y1 = max(0, cx - half), max(0, cy - half)
    x2, y2 = min(canvas.shape[1] - 1, cx + half - 1), min(canvas.shape[0] - 1, cy + half - 1)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (245, 72, 42), thickness=1)
    cv2.circle(canvas, (cx, cy), 3, (250, 228, 70), thickness=-1)
    cv2.line(canvas, (x1 + 1, cy), (x2 - 1, cy), (255, 255, 240), thickness=1)


def synthesize_aerial_defect_scene(
    scene_size: int = 256,
    defect_size: int = 10,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a 256x256 industrial/aerial inspection image with 10 tiny (10x10) targets.

    Several targets sit deliberately on 64px tile boundaries (x=64, 128, 192) to prove why
    overlapping SAHI slices recover boundary-split tiny objects!
    """
    rng = np.random.default_rng(seed)
    # Textured asphalt/panel background with subtle distractors
    bg = rng.normal(52.0, 9.0, size=(scene_size, scene_size, 3))
    scene = np.clip(bg, 20, 95).astype(np.uint8)
    for g in range(32, scene_size, 32):
        cv2.line(scene, (g, 0), (g, scene_size - 1), (62, 66, 72), thickness=1)
        cv2.line(scene, (0, g), (scene_size - 1, g), (62, 66, 72), thickness=1)

    # 10 tiny defect centers: 4 squarely inside tiles + 6 on/near 64px tile seams!
    centers = [
        (28, 28),
        (64, 34),   # seam x=64
        (128, 42),  # seam x=128
        (214, 30),
        (36, 128),  # seam y=128
        (96, 98),
        (162, 128), # seam y=128
        (192, 168), # seam x=192
        (64, 212),  # seam x=64
        (220, 218),
    ]
    gt_boxes: list[list[float]] = []
    half = defect_size // 2
    for cx, cy in centers:
        _draw_tiny_defect(scene, cx, cy, box_size=defect_size)
        gt_boxes.append([float(cx - half), float(cy - half), float(cx + half), float(cy + half)])

    return scene, np.array(gt_boxes, dtype=np.float32)


class TinyDefectHeatmapDetector(nn.Module):
    """Compact fully-convolutional GroupNorm detector: (B, 3, 64, 64) -> (B, 1, 16, 16) logits."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),  # 32x32
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 24, kernel_size=3, stride=2, padding=1, bias=False),  # 16x16
            nn.GroupNorm(4, 24),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 16, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


def train_tiny_defect_detector(epochs: int = 34, seed: int = 42) -> TinyDefectHeatmapDetector:
    """Train TinyDefectHeatmapDetector on 64x64 synthetic tiles containing 10x10 defects
    and negative half-clipped / downscaled distractors so full-frame shrink & split seams fail cleanly.
    """
    set_deterministic_seed(seed)
    rng = np.random.default_rng(seed + 7)
    n_tiles = 32
    tiles = np.zeros((n_tiles, 64, 64, 3), dtype=np.uint8)
    targets = np.zeros((n_tiles, 1, 16, 16), dtype=np.float32)

    for i in range(n_tiles):
        bg = np.clip(rng.normal(52.0, 9.0, size=(64, 64, 3)), 20, 95).astype(np.uint8)
        for g in (16, 32, 48):
            cv2.line(bg, (g, 0), (g, 63), (62, 66, 72), thickness=1)
            cv2.line(bg, (0, g), (63, g), (62, 66, 72), thickness=1)
        if i < 24:
            # Positive tiles with 2-3 intact 10x10 defects in interior
            n_defects = int(rng.integers(2, 4))
            for _ in range(n_defects):
                cx = int(rng.integers(10, 54))
                cy = int(rng.integers(10, 54))
                _draw_tiny_defect(bg, cx, cy, box_size=10)
                gx, gy = cx // 4, cy // 4
                targets[i, 0, gy, gx] = 1.0
        else:
            # Hard-negative tiles: 3x3 blurred downscaled specks + border-clipped half-defects
            for _ in range(4):
                sx = int(rng.integers(8, 56))
                sy = int(rng.integers(8, 56))
                cv2.rectangle(bg, (sx - 1, sy - 1), (sx + 1, sy + 1), (120, 105, 65), thickness=-1)
            # Half-clipped seam defects along tile borders (target = 0 because object is severed)
            _draw_tiny_defect(bg, 0, int(rng.integers(12, 52)), box_size=10)
            _draw_tiny_defect(bg, 63, int(rng.integers(12, 52)), box_size=10)
            _draw_tiny_defect(bg, int(rng.integers(12, 52)), 0, box_size=10)
            _draw_tiny_defect(bg, int(rng.integers(12, 52)), 63, box_size=10)
        tiles[i] = bg

    x_train = torch.from_numpy(tiles).permute(0, 3, 1, 2).float() / 255.0
    y_train = torch.from_numpy(targets)

    model = TinyDefectHeatmapDetector()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-2, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([45.0]))

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        logits = model(x_train)
        loss = loss_fn(logits, y_train)
        loss.backward()
        optimizer.step()
        scheduler.step()

    model.eval()
    return model


def detect_on_64x64_tile(
    model: TinyDefectHeatmapDetector,
    tile_rgb: np.ndarray,
    score_thresh: float = 0.72,
    box_size: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Run detector on one 64x64 RGB tile and decode 3x3 local-max heatmap peaks into boxes."""
    x = torch.from_numpy(tile_rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    with torch.no_grad():
        probs_4d = torch.sigmoid(model(x))  # (1, 1, 16, 16)
        local_max = F.max_pool2d(probs_4d, kernel_size=3, stride=1, padding=1)
        peaks = (probs_4d == local_max) & (probs_4d >= score_thresh)
        probs = probs_4d[0, 0]
    ys, xs = torch.where(peaks[0, 0])
    if len(xs) == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    half = box_size / 2.0
    boxes: list[list[float]] = []
    scores: list[float] = []
    for y_idx, x_idx in zip(ys.tolist(), xs.tolist(), strict=True):
        cx = (x_idx + 0.5) * 4.0
        cy = (y_idx + 0.5) * 4.0
        boxes.append([max(0.0, cx - half), max(0.0, cy - half), min(64.0, cx + half), min(64.0, cy + half)])
        scores.append(float(probs[y_idx, x_idx].item()))

    b_t = torch.tensor(boxes, dtype=torch.float32)
    s_t = torch.tensor(scores, dtype=torch.float32)
    keep = batched_nms(b_t, s_t, torch.zeros(len(scores), dtype=torch.int64), iou_threshold=0.20)
    return b_t[keep].numpy(), s_t[keep].numpy()


def compute_sahi_slice_coords(
    img_h: int,
    img_w: int,
    tile_size: int = 64,
    overlap_ratio: float = 0.25,
) -> list[tuple[int, int, int, int]]:
    """Generate overlapping (x1, y1, x2, y2) tile windows covering the full frame."""
    step = max(1, int(round(tile_size * (1.0 - overlap_ratio))))
    xs = list(range(0, max(1, img_w - tile_size + 1), step))
    if xs[-1] + tile_size < img_w:
        xs.append(img_w - tile_size)
    ys = list(range(0, max(1, img_h - tile_size + 1), step))
    if ys[-1] + tile_size < img_h:
        ys.append(img_h - tile_size)
    return [(x, y, x + tile_size, y + tile_size) for y in ys for x in xs]


def run_sahi_inference(
    model: TinyDefectHeatmapDetector,
    scene_rgb: np.ndarray,
    tile_size: int = 64,
    overlap_ratio: float = 0.25,
    score_thresh: float = 0.65,
    nms_iou: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Run SAHI overlapping slice inference + global box projection + cross-tile batched_nms."""
    h, w = scene_rgb.shape[:2]
    slices = compute_sahi_slice_coords(h, w, tile_size=tile_size, overlap_ratio=overlap_ratio)

    all_boxes: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    t0 = time.perf_counter()
    for x1, y1, x2, y2 in slices:
        tile = scene_rgb[y1:y2, x1:x2]
        local_boxes, local_scores = detect_on_64x64_tile(model, tile, score_thresh=score_thresh)
        if len(local_boxes):
            # Ignore detections clipped strictly against an internal tile edge when overlap > 0
            if overlap_ratio > 0.0:
                cx = 0.5 * (local_boxes[:, 0] + local_boxes[:, 2])
                cy = 0.5 * (local_boxes[:, 1] + local_boxes[:, 3])
                keep_interior = np.ones(len(local_boxes), dtype=bool)
                if x1 > 0:
                    keep_interior &= cx >= 4.0
                if x2 < w:
                    keep_interior &= cx <= tile_size - 4.0
                if y1 > 0:
                    keep_interior &= cy >= 4.0
                if y2 < h:
                    keep_interior &= cy <= tile_size - 4.0
                local_boxes = local_boxes[keep_interior]
                local_scores = local_scores[keep_interior]
            if len(local_boxes):
                proj = local_boxes.copy()
                proj[:, [0, 2]] += float(x1)
                proj[:, [1, 3]] += float(y1)
                all_boxes.append(proj)
                all_scores.append(local_scores)

    if not all_boxes:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), len(slices), elapsed_ms

    cat_boxes = torch.from_numpy(np.concatenate(all_boxes, axis=0))
    cat_scores = torch.from_numpy(np.concatenate(all_scores, axis=0))
    keep = batched_nms(cat_boxes, cat_scores, torch.zeros(len(cat_scores), dtype=torch.int64), iou_threshold=nms_iou)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return cat_boxes[keep].numpy(), cat_scores[keep].numpy(), len(slices), elapsed_ms


def evaluate_detections(
    pred_boxes: np.ndarray,
    gt_boxes: np.ndarray,
    iou_thresh: float = 0.30,
) -> dict[str, float]:
    """Compute detection precision, recall, and F1 using torchvision.ops.box_iou."""
    n_gt = len(gt_boxes)
    n_pred = len(pred_boxes)
    if n_pred == 0:
        return {"tp": 0.0, "fp": 0.0, "fn": float(n_gt), "precision": 0.0, "recall": 0.0, "f1": 0.0}

    ious = box_iou(torch.from_numpy(pred_boxes), torch.from_numpy(gt_boxes)).numpy()
    matched_gt: set[int] = set()
    tp = 0
    for p_idx in range(n_pred):
        best_gt = int(np.argmax(ious[p_idx]))
        if ious[p_idx, best_gt] >= iou_thresh and best_gt not in matched_gt:
            matched_gt.add(best_gt)
            tp += 1
    fp = n_pred - tp
    fn = n_gt - tp
    precision = tp / max(1, n_pred)
    recall = tp / max(1, n_gt)
    f1 = (2.0 * precision * recall) / max(1e-9, precision + recall)
    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def run_profiler_and_sahi_lab(config: ProfilerSahiConfig | None = None) -> dict[str, Any]:
    """Execute full torch.profiler + Vision Roofline + SAHI tiny-object Pareto benchmark."""
    cfg = config or ProfilerSahiConfig()
    epochs = max(28, cfg.train_epochs - 6) if cfg.fast else cfg.train_epochs

    # 1) Real torch.profiler + Vision Roofline scaling
    prof_summary = profile_vision_stages(resolutions=cfg.resolutions, seed=cfg.seed)

    # 2) Train tiny defect detector & synthesize 256x256 high-res scene
    detector = train_tiny_defect_detector(epochs=epochs, seed=cfg.seed)
    scene_rgb, gt_boxes = synthesize_aerial_defect_scene(scene_size=cfg.scene_size, seed=cfg.seed)

    # Baseline: naive full-frame downscale 256x256 -> 64x64 loses tiny 10x10 objects!
    t0 = time.perf_counter()
    downscaled = cv2.resize(scene_rgb, (cfg.tile_size, cfg.tile_size), interpolation=cv2.INTER_AREA)
    ff_boxes_small, ff_scores = detect_on_64x64_tile(detector, downscaled, score_thresh=0.72)
    scale_f = cfg.scene_size / float(cfg.tile_size)
    ff_boxes = ff_boxes_small * scale_f
    ff_ms = (time.perf_counter() - t0) * 1000.0
    ff_metrics = evaluate_detections(ff_boxes, gt_boxes)

    # SAHI Pareto sweep across overlap ratios (0%, 25%, 40%)
    sahi_sweep: list[dict[str, Any]] = []
    best_sahi_boxes = np.zeros((0, 4), dtype=np.float32)
    for ov in cfg.overlaps:
        boxes, scores, n_tiles, elapsed_ms = run_sahi_inference(
            detector, scene_rgb, tile_size=cfg.tile_size, overlap_ratio=ov, score_thresh=0.72, nms_iou=0.20
        )
        m = evaluate_detections(boxes, gt_boxes)
        if abs(ov - 0.25) < 1e-6:
            best_sahi_boxes = boxes
        sahi_sweep.append(
            {
                "overlap_ratio": ov,
                "num_tiles": n_tiles,
                "latency_ms": round(elapsed_ms, 3),
                "num_detections": len(boxes),
                **m,
            }
        )

    return {
        "profiling": prof_summary,
        "sahi_full_frame": {
            "num_tiles": 1,
            "latency_ms": round(ff_ms, 3),
            "num_detections": len(ff_boxes),
            **ff_metrics,
        },
        "sahi_pareto": sahi_sweep,
        "_visuals": {
            "scene_rgb": scene_rgb,
            "gt_boxes": gt_boxes,
            "full_frame_boxes": ff_boxes,
            "sahi_25_boxes": best_sahi_boxes,
        },
    }


def render_diagnostic_figure(report: dict[str, Any], out_path: Path | None = None) -> plt.Figure:
    """Create 3-panel diagnostic PNG: Roofline Scaling, Full-Frame vs SAHI, Profiler & Pareto."""
    prof = report["profiling"]
    rows = prof["resolutions"]
    vis = report["_visuals"]
    ff = report["sahi_full_frame"]
    sweep = report["sahi_pareto"]

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.6), dpi=130)
    fig.patch.set_facecolor("#ffffff")

    # Panel 1: Vision Roofline + Resolution FLOPs Scaling
    ax0 = axes[0]
    intensities = np.logspace(-0.2, 3.0, 200)
    peak_tflops, mem_bw_gbs = 65.0, 320.0
    roof = np.minimum(peak_tflops, (mem_bw_gbs * 1e9 * intensities) / 1e12)
    ax0.loglog(intensities, roof, color="#111827", linewidth=2.0, label="Edge Roofline (65 TF, 320 GB/s)")

    cnn_i = [r["cnn_roofline"]["arithmetic_intensity"] for r in rows]
    cnn_p = [r["cnn_roofline"]["attainable_tflops"] for r in rows]
    vit_i = [r["vit_roofline"]["arithmetic_intensity"] for r in rows]
    vit_p = [r["vit_roofline"]["attainable_tflops"] for r in rows]
    ax0.scatter(cnn_i, cnn_p, color="#2563eb", s=55, zorder=4, label=f"CNN ({prof['cnn_256_vs_64_flop_ratio']}x FLOPs)")
    ax0.scatter(vit_i, vit_p, color="#dc2626", marker="^", s=65, zorder=4, label=f"ViT ({prof['vit_256_vs_64_flop_ratio']}x FLOPs)")
    ax0.axvline(peak_tflops * 1e3 / mem_bw_gbs, color="#6b7280", linestyle=":", linewidth=1.2)
    ax0.set_xlabel("Arithmetic Intensity (FLOPs / Byte)", fontsize=9)
    ax0.set_ylabel("Attainable TFLOP/s", fontsize=9)
    ax0.set_title("Vision Roofline & CNN vs ViT Scaling", fontsize=10.2, fontweight="bold")
    ax0.grid(True, which="both", alpha=0.25)
    ax0.legend(frameon=False, fontsize=8)

    # Panel 2: 256x256 Inspection Frame — Full-Frame Misses vs SAHI 25% Overlap Recoveries
    ax1 = axes[1]
    ax1.imshow(vis["scene_rgb"])
    for gx1, gy1, gx2, gy2 in vis["gt_boxes"]:
        ax1.add_patch(mpatches.Rectangle((gx1, gy1), gx2 - gx1, gy2 - gy1, fill=False, edgecolor="#fde047", linewidth=1.2, linestyle="--"))
    for bx1, by1, bx2, by2 in vis["sahi_25_boxes"]:
        ax1.add_patch(mpatches.Rectangle((bx1 - 1, by1 - 1), (bx2 - bx1) + 2, (by2 - by1) + 2, fill=False, edgecolor="#22c55e", linewidth=1.6))
    for fx1, fy1, fx2, fy2 in vis["full_frame_boxes"]:
        ax1.add_patch(mpatches.Rectangle((fx1, fy1), fx2 - fx1, fy2 - fy1, fill=False, edgecolor="#ef4444", linewidth=1.6))
    s25 = next(item for item in sweep if abs(item["overlap_ratio"] - 0.25) < 1e-6)
    ax1.set_title(
        f"Tiny 10x10 Targets: Full={ff['recall']:.0%} vs SAHI-25%={s25['recall']:.0%}",
        fontsize=10,
        fontweight="bold",
    )
    ax1.axis("off")

    # Panel 3: torch.profiler Stage Breakdown & SAHI Overlap Recall/Tile Trade-off
    ax2 = axes[2]
    labels_p = ["Full\n(1 tile)"] + [f"SAHI\n{int(it['overlap_ratio'] * 100)}%\n({it['num_tiles']}t)" for it in sweep]
    recalls = [ff["recall"] * 100.0] + [it["recall"] * 100.0 for it in sweep]
    x = np.arange(len(labels_p))
    bars = ax2.bar(x, recalls, color=["#dc2626", "#f59e0b", "#059669", "#0284c7"], width=0.55)
    for bar, r_val in zip(bars, recalls, strict=True):
        ax2.text(bar.get_x() + bar.get_width() / 2, r_val + 2.5, f"{r_val:.0f}%", ha="center", fontsize=8.5)
    ax2.set_ylim(0, 116)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels_p, fontsize=8.5)
    ax2.set_ylabel("Tiny-Object Recall (%)", fontsize=9)
    stage_us = prof["profiler_stage_us"]
    ax2.set_title(
        f"SAHI Pareto | Prof(192): Fwd={stage_us.get('stage_backbone_forward', 0):.0f}us",
        fontsize=9.8,
        fontweight="bold",
    )
    ax2.grid(axis="y", alpha=0.3)

    fig.suptitle("Real-Time Vision Profiling: torch.profiler, Roofline & SAHI Tiny-Object Recovery", fontsize=11.8, fontweight="bold")
    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, format="png", dpi=130)
    return fig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Track 06 / Station 17 Profiler, Roofline & SAHI Lab")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--out", type=Path, default=None, help="Optional PNG output path")
    args = parser.parse_args(argv)

    cfg = ProfilerSahiConfig(seed=args.seed, fast=args.fast)
    report = run_profiler_and_sahi_lab(cfg)
    prof = report["profiling"]
    ff = report["sahi_full_frame"]

    print(
        f"Vision Roofline (64->256): CNN FLOPs {prof['cnn_256_vs_64_flop_ratio']}x vs "
        f"ViT FLOPs {prof['vit_256_vs_64_flop_ratio']}x"
    )
    print(f"torch.profiler CPU Stages (192x192, us): {prof['profiler_stage_us']}")
    print(
        f"Full-Frame 64x64 Baseline: Recall={ff['recall']:.2%} | Precision={ff['precision']:.2%} | "
        f"Detections={ff['num_detections']}"
    )
    for row in report["sahi_pareto"]:
        print(
            f"  SAHI overlap={int(row['overlap_ratio'] * 100):2d}% | tiles={row['num_tiles']:2d} | "
            f"Recall={row['recall']:.2%} | Precision={row['precision']:.2%} | Lat={row['latency_ms']:.2f}ms"
        )

    if args.out is not None:
        fig = render_diagnostic_figure(report, out_path=args.out)
        plt.close(fig)
        print(f"Saved diagnostic PNG -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
