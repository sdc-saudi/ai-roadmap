#!/usr/bin/env python3
"""Track 06 / Station 20 — End-to-End Production Computer Vision System:
Skew-Free Pillow EXIF RGB Ingestion, PyTorch GroupNorm -> ONNX Runtime SAHI Tiled
Detection with TorchVision batched_nms, Automated OpenCV PDPL Irreversible Redaction,
Laplacian Blur & Illumination PSI Drift Monitoring, and FastAPI ASGI Service with
OpenTelemetry Tracing & Isolated Prometheus Metrics.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import concurrent.futures
import io
import os
import tempfile
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")

import cv2
import httpx
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException, Response
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from PIL import Image, ImageOps
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field
from torchvision.ops import batched_nms, box_iou

cv2.setNumThreads(1)
torch.set_num_threads(1)

TARGET_CLASSES = ("forklift", "safety_beacon")
Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class ProductionVisionConfig:
    """Deterministic configuration for Track 06 / Station 20 Production Vision System."""

    seed: int = 42
    scene_size: int = 160
    tile_size: int = 64
    tile_overlap: float = 0.25
    train_steps: int = 28
    psi_drift_threshold: float = 0.25
    laplacian_blur_floor: float = 35.0
    fast: bool = False


def set_deterministic_seed(seed: int) -> None:
    """Seed NumPy and PyTorch deterministically."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def _run_coro_sync(coro: Any) -> Any:
    """Run an async coroutine safely from sync CLI scripts OR inside running Jupyter/Colab event loops."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


# ---------------------------------------------------------------------------
# 1. Skew-Free Pillow EXIF Orientation & RGB Ingestion
# ---------------------------------------------------------------------------


def decode_exif_normalized_rgb(image_bytes: bytes) -> tuple[np.ndarray, bool, int]:
    """Decode image bytes via Pillow, apply ImageOps.exif_transpose, and return uint8 RGB array."""
    with Image.open(io.BytesIO(image_bytes)) as pil_img:
        orig_orientation = int(pil_img.getexif().get(274, 1))
        transposed = ImageOps.exif_transpose(pil_img)
        rgb_pil = transposed.convert("RGB")
        rgb_arr = np.asarray(rgb_pil, dtype=np.uint8).copy()
    return rgb_arr, (orig_orientation != 1), orig_orientation


def encode_rgb_to_jpeg(rgb_arr: np.ndarray, quality: int = 92, exif_orientation: int = 1) -> bytes:
    """Encode an RGB uint8 numpy array to JPEG bytes with optional EXIF Orientation tag."""
    pil_img = Image.fromarray(rgb_arr)
    buf = io.BytesIO()
    if exif_orientation != 1:
        exif = Image.Exif()
        exif[274] = exif_orientation
        pil_img.save(buf, format="JPEG", quality=quality, exif=exif)
    else:
        pil_img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 2. Synthetic Wide-Angle Industrial Scenes (Small Targets + PII Faces/Plates)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IndustrialScenePacket:
    frame_id: int
    condition: str  # "nominal", "defocus_blur", "low_light_drift"
    rgb: np.ndarray
    jpeg_bytes: bytes
    gt_boxes: list[tuple[int, Box]]  # (class_id, (x1, y1, x2, y2))
    gt_pii_boxes: list[Box]


def _draw_small_target(canvas: np.ndarray, cls_id: int, cx: int, cy: int) -> Box:
    """Draw a 12x12 small target: class 0 = emerald forklift square, class 1 = cyan safety beacon."""
    half = 6
    x1, y1 = cx - half, cy - half
    x2, y2 = cx + half, cy + half
    if cls_id == 0:
        # Vivid emerald-green forklift marker (high G, low R/B — orthogonal to warm skin PII)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (24, 232, 84), thickness=-1)
        cv2.rectangle(canvas, (x1 + 2, y1 + 2), (x2 - 2, y2 - 2), (18, 120, 48), thickness=1)
    else:
        # Vivid cyan-blue safety beacon (high B & G, low R — orthogonal to warm skin & white plate)
        cv2.circle(canvas, (cx, cy), half, (25, 205, 245), thickness=-1)
        cv2.circle(canvas, (cx, cy), 2, (240, 250, 255), thickness=-1)
    return (x1, y1, x2, y2)


def _draw_pii_face_and_plate(canvas: np.ndarray, fx: int, fy: int, px: int, py: int) -> list[Box]:
    """Draw a realistic warm-skin face oval (26x26) and high-contrast license plate (14x40)."""
    # Face (26x26)
    cv2.ellipse(canvas, (fx + 13, fy + 13), (10, 12), 0, 0, 360, (216, 168, 136), thickness=-1)
    cv2.circle(canvas, (fx + 9, fy + 10), 2, (28, 28, 32), thickness=-1)
    cv2.circle(canvas, (fx + 17, fy + 10), 2, (28, 28, 32), thickness=-1)
    cv2.rectangle(canvas, (fx + 9, fy + 17), (fx + 17, fy + 19), (165, 62, 62), thickness=-1)
    face_box = (fx, fy, fx + 26, fy + 26)

    # License plate (40x14)
    cv2.rectangle(canvas, (px, py), (px + 40, py + 14), (240, 240, 234), thickness=-1)
    cv2.rectangle(canvas, (px, py), (px + 40, py + 14), (25, 25, 25), thickness=1)
    for slot in range(4):
        sx = px + 4 + slot * 8
        cv2.rectangle(canvas, (sx, py + 3), (sx + 4, py + 11), (20, 20, 22), thickness=-1)
    plate_box = (px, py, px + 40, py + 14)
    return [face_box, plate_box]


def synthesize_industrial_stream(
    scene_size: int = 160,
    seed: int = 42,
    fast: bool = False,
) -> list[IndustrialScenePacket]:
    """Synthesize wide-angle 160x160 frames: nominal, defocused blur, and low-light drift."""
    rng = np.random.default_rng(seed)
    conditions = (
        ("nominal", "nominal", "nominal", "defocus_blur", "low_light_drift", "low_light_drift")
        if fast
        else (
            "nominal",
            "nominal",
            "nominal",
            "nominal",
            "nominal",
            "defocus_blur",
            "low_light_drift",
            "low_light_drift",
        )
    )
    packets: list[IndustrialScenePacket] = []

    for idx, cond in enumerate(conditions):
        canvas = np.full((scene_size, scene_size, 3), (46, 52, 62), dtype=np.uint8)
        # Subtle asphalt lane lines
        cv2.line(canvas, (10, 82), (scene_size - 10, 82), (62, 70, 82), thickness=1)

        gt_targets: list[tuple[int, Box]] = []
        # 3 small targets aligned close to 8x8 spatial cells (including tile seams around x=52, y=52!)
        coords = [
            (0, 20 + ((idx * 2) % 3) * 8, 28 + ((idx) % 3) * 8),
            (1, 52 + ((idx) % 3) * 8, 52 + ((idx * 2) % 3) * 8),
            (0, 116 + ((idx) % 3) * 8, 108 + ((idx * 2) % 2) * 8),
        ]
        for cls_id, cx, cy in coords:
            box = _draw_small_target(canvas, cls_id, cx, cy)
            gt_targets.append((cls_id, box))

        # PII face (top-right) and license plate (bottom-left)
        pii_boxes = _draw_pii_face_and_plate(
            canvas,
            fx=116 - (idx % 3) * 4,
            fy=16 + (idx % 2) * 4,
            px=16 + (idx % 3) * 6,
            py=126 + (idx % 2) * 4,
        )

        noisy = np.clip(canvas.astype(np.float32) + rng.normal(0.0, 2.5, size=canvas.shape), 0, 255).astype(np.uint8)
        if cond == "defocus_blur":
            noisy = cv2.GaussianBlur(noisy, (15, 15), sigmaX=5.2)
        elif cond == "low_light_drift":
            noisy = np.clip(noisy.astype(np.float32) * 0.28 + 6.0, 0, 255).astype(np.uint8)

        jpg = encode_rgb_to_jpeg(noisy, quality=92)
        packets.append(
            IndustrialScenePacket(
                frame_id=idx,
                condition=cond,
                rgb=noisy,
                jpeg_bytes=jpg,
                gt_boxes=gt_targets,
                gt_pii_boxes=pii_boxes,
            )
        )
    return packets


# ---------------------------------------------------------------------------
# 3. GroupNorm Anchor-Free Spatial Detector -> ONNX Runtime + SAHI batched_nms
# ---------------------------------------------------------------------------


class CompactSahiDetectorNet(nn.Module):
    """Stride-8 GroupNorm FCN detector mapping (B, 3, H, W) -> (B, 3, H/8, W/8) class/bg logits."""

    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, 8),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 12, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, 12),
            nn.ReLU(inplace=True),
            nn.Conv2d(12, 12, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, 12),
            nn.ReLU(inplace=True),
            nn.Conv2d(12, num_classes + 1, kernel_size=1, stride=1, padding=0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def train_compact_sahi_detector(tile_size: int = 64, steps: int = 24, seed: int = 42) -> CompactSahiDetectorNet:
    """Train GroupNorm FCN detector deterministically on synthetic 64x64 tiles (<0.10s on CPU)."""
    set_deterministic_seed(seed)
    rng = np.random.default_rng(seed)
    n_tiles = 18
    stride = 8
    grid_n = tile_size // stride

    xs = np.zeros((n_tiles, tile_size, tile_size, 3), dtype=np.uint8)
    ys = np.zeros((n_tiles, grid_n, grid_n), dtype=np.int64)

    for i in range(n_tiles):
        tile = np.full((tile_size, tile_size, 3), (46, 52, 62), dtype=np.uint8)
        if i % 3 == 0:
            cv2.ellipse(tile, (16, 48), (8, 9), 0, 0, 360, (216, 168, 136), thickness=-1)
        elif i % 3 == 1:
            cv2.rectangle(tile, (10, 46), (42, 56), (238, 238, 232), thickness=-1)

        used_cells: set[tuple[int, int]] = set()
        for k in range(2):
            cls_id = (i + k) % 2
            gx = 1 + ((i * 3 + k * 2) % (grid_n - 2))
            gy = 1 + ((i * 2 + k * 3) % (grid_n - 4))
            if (gx, gy) in used_cells:
                gx = min(grid_n - 2, gx + 1)
            used_cells.add((gx, gy))
            cx, cy = gx * stride + 4, gy * stride + 4
            _draw_small_target(tile, cls_id, cx, cy)
            ys[i, gy, gx] = cls_id + 1

        noisy = np.clip(tile.astype(np.float32) + rng.normal(0.0, 2.5, size=tile.shape), 0, 255).astype(np.uint8)
        xs[i] = noisy

    x_tensor = torch.from_numpy(xs.astype(np.float32) / 255.0).permute(0, 3, 1, 2)
    y_tensor = torch.from_numpy(ys)

    model = CompactSahiDetectorNet(num_classes=len(TARGET_CLASSES))
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=0.05, weight_decay=1e-4)
    class_weights = torch.tensor([1.0, 16.0, 16.0], dtype=torch.float32)

    for _ in range(steps):
        opt.zero_grad()
        logits = model(x_tensor)
        loss = F.cross_entropy(logits, y_tensor, weight=class_weights)
        loss.backward()
        opt.step()

    return model.eval()


def export_detector_to_onnx_session(
    model: CompactSahiDetectorNet,
    onnx_path: Path,
    tile_size: int = 64,
) -> tuple[ort.InferenceSession, float]:
    """Export GroupNorm PyTorch detector to ONNX (dynamo=False) and verify ONNX Runtime parity."""
    dummy = torch.zeros((1, 3, tile_size, tile_size), dtype=torch.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        warnings.simplefilter("ignore", torch.jit.TracerWarning)
        torch.onnx.export(
            model,
            (dummy,),
            str(onnx_path),
            input_names=["tile_rgb"],
            output_names=["grid_logits"],
            dynamic_axes={"tile_rgb": {0: "batch"}, "grid_logits": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    probe = torch.rand((2, 3, tile_size, tile_size), dtype=torch.float32)
    with torch.no_grad():
        pt_out = model(probe).numpy()
    ort_out = np.asarray(session.run(None, {"tile_rgb": probe.numpy()})[0], dtype=np.float32)
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    return session, max_diff


def _generate_sahi_tile_origins(scene_size: int, tile_size: int, overlap: float) -> list[tuple[int, int]]:
    step = max(8, int(round(tile_size * (1.0 - overlap))))
    xs = list(range(0, max(1, scene_size - tile_size + 1), step))
    if xs[-1] + tile_size < scene_size:
        xs.append(scene_size - tile_size)
    ys = list(range(0, max(1, scene_size - tile_size + 1), step))
    if ys[-1] + tile_size < scene_size:
        ys.append(scene_size - tile_size)
    return [(x0, y0) for y0 in ys for x0 in xs]


def run_sahi_onnx_inference(
    rgb_scene: np.ndarray,
    ort_session: ort.InferenceSession,
    tile_size: int = 64,
    overlap: float = 0.25,
    conf_thresh: float = 0.52,
    nms_iou_thresh: float = 0.35,
) -> list[dict[str, Any]]:
    """Run batched SAHI overlapping tiled inference in ONNX Runtime + TorchVision batched_nms."""
    h, w, _ = rgb_scene.shape
    origins = _generate_sahi_tile_origins(min(h, w), tile_size=tile_size, overlap=overlap)
    tiles_np = np.stack(
        [
            (rgb_scene[y0 : y0 + tile_size, x0 : x0 + tile_size].astype(np.float32) / 255.0).transpose(2, 0, 1)
            for (x0, y0) in origins
        ],
        axis=0,
    )
    logits = np.asarray(ort_session.run(None, {"tile_rgb": tiles_np})[0], dtype=np.float32)
    probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()

    raw_boxes: list[list[float]] = []
    raw_scores: list[float] = []
    raw_labels: list[int] = []
    stride = 8
    box_half = 7.0

    for t_idx, (x0, y0) in enumerate(origins):
        for cls_idx in range(len(TARGET_CLASSES)):
            cls_prob_map = probs[t_idx, cls_idx + 1]
            ys, xs = np.where(cls_prob_map >= conf_thresh)
            for gy, gx in zip(ys.tolist(), xs.tolist(), strict=True):
                cx = float(x0 + gx * stride + 4)
                cy = float(y0 + gy * stride + 4)
                raw_boxes.append([max(0.0, cx - box_half), max(0.0, cy - box_half), min(float(w), cx + box_half), min(float(h), cy + box_half)])
                raw_scores.append(float(cls_prob_map[gy, gx]))
                raw_labels.append(cls_idx)

    if not raw_boxes:
        return []

    boxes_t = torch.tensor(raw_boxes, dtype=torch.float32)
    scores_t = torch.tensor(raw_scores, dtype=torch.float32)
    labels_t = torch.tensor(raw_labels, dtype=torch.int64)
    keep = batched_nms(boxes_t, scores_t, labels_t, iou_threshold=nms_iou_thresh)

    detections: list[dict[str, Any]] = []
    for k in keep.tolist():
        b = [round(float(v), 2) for v in boxes_t[k].tolist()]
        lbl = int(labels_t[k].item())
        detections.append(
            {
                "class_id": lbl,
                "class_name": TARGET_CLASSES[lbl],
                "confidence": round(float(scores_t[k].item()), 4),
                "box": b,
            }
        )
    return detections


def run_naive_fullframe_onnx_inference(
    rgb_scene: np.ndarray,
    ort_session: ort.InferenceSession,
    tile_size: int = 64,
    conf_thresh: float = 0.52,
) -> list[dict[str, Any]]:
    """Baseline full-frame downscale to 64x64 showing small-object recall collapse vs SAHI."""
    h, w, _ = rgb_scene.shape
    down = cv2.resize(rgb_scene, (tile_size, tile_size), interpolation=cv2.INTER_AREA)
    inp = (down.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
    logits = np.asarray(ort_session.run(None, {"tile_rgb": inp})[0], dtype=np.float32)
    probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()[0]

    scale_x = w / float(tile_size)
    scale_y = h / float(tile_size)
    dets: list[dict[str, Any]] = []
    for cls_idx in range(len(TARGET_CLASSES)):
        ys, xs = np.where(probs[cls_idx + 1] >= conf_thresh)
        for gy, gx in zip(ys.tolist(), xs.tolist(), strict=True):
            cx = (gx * 8 + 4) * scale_x
            cy = (gy * 8 + 4) * scale_y
            dets.append(
                {
                    "class_id": cls_idx,
                    "class_name": TARGET_CLASSES[cls_idx],
                    "confidence": float(probs[cls_idx + 1, gy, gx]),
                    "box": [cx - 7.0, cy - 7.0, cx + 7.0, cy + 7.0],
                }
            )
    return dets


def _compute_detection_recall(preds: list[dict[str, Any]], gt_boxes: list[tuple[int, Box]]) -> float:
    if not gt_boxes:
        return 1.0
    if not preds:
        return 0.0
    pred_b = torch.tensor([p["box"] for p in preds], dtype=torch.float32)
    pred_c = [int(p["class_id"]) for p in preds]
    hits = 0
    for cls_id, gb in gt_boxes:
        gt_t = torch.tensor([[float(gb[0]), float(gb[1]), float(gb[2]), float(gb[3])]], dtype=torch.float32)
        ious = box_iou(gt_t, pred_b)[0].tolist()
        if any(iou >= 0.25 and pc == cls_id for iou, pc in zip(ious, pred_c, strict=True)):
            hits += 1
    return hits / float(len(gt_boxes))


# ---------------------------------------------------------------------------
# 4. Automated OpenCV PDPL Irreversible Redaction & Visual Drift Monitor (Laplacian + PSI)
# ---------------------------------------------------------------------------


def localize_and_redact_pdpl_pii(frame_rgb: np.ndarray, seed: int = 42) -> tuple[np.ndarray, list[Box]]:
    """Localize faces & license plates via OpenCV (no GT access) and apply irreversible masking."""
    h, w, _ = frame_rgb.shape
    hsv = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2HSV)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    hsv[:, :, 2] = clahe.apply(hsv[:, :, 2])
    eq_rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    ycrcb = cv2.cvtColor(eq_rgb, cv2.COLOR_RGB2YCrCb)

    boxes: list[Box] = []
    # 1) Warm skin chromaticity contour for faces (orthogonal to emerald/cyan industrial targets!)
    skin_mask = cv2.inRange(ycrcb, np.array([50, 134, 82], dtype=np.uint8), np.array([255, 184, 134], dtype=np.uint8))
    skin_closed = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    cnts_f, _ = cv2.findContours(skin_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in cnts_f:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if 12 <= bw <= 48 and 12 <= bh <= 48 and 0.55 <= (bw / float(max(1, bh))) <= 1.65:
            boxes.append((max(0, x - 4), max(0, y - 5), min(w, x + bw + 4), min(h, y + bh + 4)))

    # 2) ANPR Blackhat dark-glyph-on-bright-plate contour + bright rectangular plate body cue
    gray = cv2.cvtColor(eq_rgb, cv2.COLOR_RGB2GRAY)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 5)))
    sobel_x = cv2.convertScaleAbs(cv2.Sobel(blackhat, cv2.CV_16S, 1, 0, ksize=3))
    _, plate_bin = cv2.threshold(sobel_x, 42, 255, cv2.THRESH_BINARY)
    plate_closed = cv2.morphologyEx(plate_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5)))
    cnts_p, _ = cv2.findContours(plate_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in cnts_p:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if 16 <= bw <= 82 and 6 <= bh <= 32 and 1.4 <= (bw / float(max(1, bh))) <= 6.5:
            boxes.append((max(0, x - 3), max(0, y - 3), min(w, x + bw + 3), min(h, y + bh + 3)))

    # Deduplicate overlapping candidate PII boxes
    merged: list[Box] = []
    for cand in sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True):
        if all(
            (max(0, min(cand[2], p[2]) - max(cand[0], p[0])) * max(0, min(cand[3], p[3]) - max(cand[1], p[1])))
            / float(max(1, (cand[2] - cand[0]) * (cand[3] - cand[1])))
            < 0.45
            for p in merged
        ):
            merged.append(cand)
    boxes = merged

    redacted = frame_rgb.copy()
    rng = np.random.default_rng(seed)
    for x1, y1, x2, y2 in boxes:
        roi_shape = redacted[y1:y2, x1:x2].shape
        if roi_shape[0] == 0 or roi_shape[1] == 0:
            continue
        # Irreversible constant neutral floor + band-limited stochastic masking noise
        noise_mask = cv2.GaussianBlur(
            np.full(roi_shape, 92.0, dtype=np.float32) + rng.normal(0.0, 32.0, size=roi_shape).astype(np.float32),
            (7, 7),
            sigmaX=1.8,
        )
        redacted[y1:y2, x1:x2] = np.clip(noise_mask, 0, 255).astype(np.uint8)

    return redacted, boxes


def compute_luminance_histogram(frame_rgb: np.ndarray, num_bins: int = 16) -> np.ndarray:
    """Compute normalized 16-bin grayscale luminance probability distribution."""
    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    hist, _ = np.histogram(gray, bins=num_bins, range=(0, 256))
    probs = hist.astype(np.float64) / max(1.0, float(hist.sum()))
    return probs


def compute_visual_drift_metrics(
    frame_rgb: np.ndarray,
    ref_hist: np.ndarray,
    laplacian_floor: float = 35.0,
    psi_threshold: float = 0.25,
) -> dict[str, Any]:
    """Compute cv2.Laplacian focus variance and illumination Population Stability Index (PSI)."""
    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    cur_hist = compute_luminance_histogram(frame_rgb, num_bins=len(ref_hist))
    eps = 1e-4
    p = np.clip(cur_hist, eps, 1.0)
    q = np.clip(ref_hist, eps, 1.0)
    psi = float(np.sum((p - q) * np.log(p / q)))
    blur_alert = lap_var < laplacian_floor
    psi_alert = psi >= psi_threshold
    return {
        "laplacian_variance": round(lap_var, 3),
        "illumination_psi": round(psi, 4),
        "blur_alert": blur_alert,
        "illumination_drift_alert": psi_alert,
        "any_drift_alert": bool(blur_alert or psi_alert),
    }


# ---------------------------------------------------------------------------
# 5. FastAPI ASGI Service (/healthz, /readyz, /v1/inspect, /metrics) + OTel + Prometheus
# ---------------------------------------------------------------------------


class VisionInspectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    frame_id: int = Field(ge=0)
    camera_id: str = Field(min_length=2, max_length=64)
    image_b64: str = Field(min_length=16)


class VisionInspectResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    frame_id: int
    camera_id: str
    width: int
    height: int
    exif_transposed: bool
    detections: list[dict[str, Any]]
    pdpl_redacted_regions: int
    laplacian_variance: float
    illumination_psi: float
    drift_alert: bool
    stage_ms: dict[str, float]
    trace_id: str


def create_production_vision_app(
    ort_session: ort.InferenceSession,
    ref_hist: np.ndarray,
    cfg: ProductionVisionConfig | None = None,
) -> tuple[FastAPI, CollectorRegistry, InMemorySpanExporter]:
    """Build isolated FastAPI ASGI service with OpenTelemetry spans and Prometheus metrics."""
    conf = cfg or ProductionVisionConfig()
    registry = CollectorRegistry()

    req_counter = Counter(
        "vision_inspect_requests_total",
        "Total vision inspection requests processed",
        ["camera_id"],
        registry=registry,
    )
    det_counter = Counter(
        "vision_sahi_detections_total",
        "Total SAHI batched_nms detections emitted",
        ["class_name"],
        registry=registry,
    )
    redact_counter = Counter(
        "vision_pdpl_redactions_total",
        "Total PII regions irreversibly redacted under Saudi PDPL",
        registry=registry,
    )
    drift_counter = Counter(
        "vision_visual_drift_alerts_total",
        "Total visual quality/drift alerts (defocus blur or illumination PSI)",
        ["kind"],
        registry=registry,
    )
    stage_hist = Histogram(
        "vision_stage_duration_seconds",
        "Per-stage execution time in seconds",
        ["stage"],
        registry=registry,
    )
    psi_gauge = Gauge("vision_illumination_psi", "Latest frame illumination PSI", registry=registry)
    lap_gauge = Gauge("vision_laplacian_variance", "Latest frame Laplacian focus variance", registry=registry)

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("sdc.t06.s20.production_vision")

    app = FastAPI(title="SDC Production Vision System", version="2.0.0")

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "service": "production-vision-system"}

    @app.get("/readyz")
    async def readyz() -> dict[str, Any]:
        providers = ort_session.get_providers()
        return {"ready": True, "onnx_providers": providers, "tile_size": conf.tile_size}

    @app.post("/v1/inspect", response_model=VisionInspectResponse)
    async def inspect(req: VisionInspectRequest) -> VisionInspectResponse:
        stage_ms: dict[str, float] = {}
        with tracer.start_as_current_span("vision.inspect") as root_span:
            root_span.set_attribute("vision.frame_id", req.frame_id)
            root_span.set_attribute("vision.camera_id", req.camera_id)

            # Stage 1: Skew-free Pillow EXIF decode
            with tracer.start_as_current_span("vision.exif_ingest") as sp_ing:
                t0 = time.perf_counter()
                try:
                    raw_bytes = base64.b64decode(req.image_b64, validate=True)
                    rgb_arr, exif_changed, orig_orient = decode_exif_normalized_rgb(raw_bytes)
                except Exception as exc:
                    raise HTTPException(status_code=400, detail=f"Invalid image payload: {exc}") from exc
                dt = time.perf_counter() - t0
                stage_hist.labels(stage="exif_ingest").observe(dt)
                stage_ms["exif_ingest"] = round(dt * 1000.0, 4)
                sp_ing.set_attribute("vision.exif_orientation", orig_orient)
                sp_ing.set_attribute("vision.exif_transposed", exif_changed)

            # Stage 2: SAHI overlapping tiled ONNX Runtime inference + batched_nms
            with tracer.start_as_current_span("vision.sahi_onnx_nms") as sp_inf:
                t1 = time.perf_counter()
                if min(rgb_arr.shape[0], rgb_arr.shape[1]) >= conf.tile_size:
                    dets = run_sahi_onnx_inference(
                        rgb_arr,
                        ort_session,
                        tile_size=conf.tile_size,
                        overlap=conf.tile_overlap,
                    )
                else:
                    dets = run_naive_fullframe_onnx_inference(rgb_arr, ort_session, tile_size=conf.tile_size)
                dt = time.perf_counter() - t1
                stage_hist.labels(stage="sahi_onnx_nms").observe(dt)
                stage_ms["sahi_onnx_nms"] = round(dt * 1000.0, 4)
                sp_inf.set_attribute("vision.detections_count", len(dets))
                for d in dets:
                    det_counter.labels(class_name=d["class_name"]).inc()

            # Stage 3: Automated OpenCV PDPL irreversible PII redaction
            with tracer.start_as_current_span("vision.pdpl_redact") as sp_red:
                t2 = time.perf_counter()
                _, pii_boxes = localize_and_redact_pdpl_pii(rgb_arr, seed=conf.seed + req.frame_id)
                dt = time.perf_counter() - t2
                stage_hist.labels(stage="pdpl_redact").observe(dt)
                stage_ms["pdpl_redact"] = round(dt * 1000.0, 4)
                redact_counter.inc(len(pii_boxes))
                sp_red.set_attribute("vision.pdpl_redacted_count", len(pii_boxes))

            # Stage 4: Visual quality & illumination PSI drift detector
            with tracer.start_as_current_span("vision.drift_monitor") as sp_drf:
                t3 = time.perf_counter()
                drift = compute_visual_drift_metrics(
                    rgb_arr,
                    ref_hist=ref_hist,
                    laplacian_floor=conf.laplacian_blur_floor,
                    psi_threshold=conf.psi_drift_threshold,
                )
                dt = time.perf_counter() - t3
                stage_hist.labels(stage="drift_monitor").observe(dt)
                stage_ms["drift_monitor"] = round(dt * 1000.0, 4)
                psi_gauge.set(drift["illumination_psi"])
                lap_gauge.set(drift["laplacian_variance"])
                if drift["blur_alert"]:
                    drift_counter.labels(kind="defocus_blur").inc()
                if drift["illumination_drift_alert"]:
                    drift_counter.labels(kind="illumination_psi").inc()
                sp_drf.set_attribute("vision.drift_alert", drift["any_drift_alert"])

            req_counter.labels(camera_id=req.camera_id).inc()
            trace_hex = f"{root_span.get_span_context().trace_id:032x}"

        return VisionInspectResponse(
            frame_id=req.frame_id,
            camera_id=req.camera_id,
            width=int(rgb_arr.shape[1]),
            height=int(rgb_arr.shape[0]),
            exif_transposed=exif_changed,
            detections=dets,
            pdpl_redacted_regions=len(pii_boxes),
            laplacian_variance=drift["laplacian_variance"],
            illumination_psi=drift["illumination_psi"],
            drift_alert=drift["any_drift_alert"],
            stage_ms=stage_ms,
            trace_id=trace_hex,
        )

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(content=generate_latest(registry), media_type="text/plain; version=0.0.4")

    return app, registry, exporter


async def _exercise_asgi_production_pipeline(
    packets: list[IndustrialScenePacket],
    ort_session: ort.InferenceSession,
    ref_hist: np.ndarray,
    cfg: ProductionVisionConfig,
) -> dict[str, Any]:
    """Exercise all FastAPI endpoints over httpx.ASGITransport across nominal, EXIF, and drift frames."""
    app, _, exporter = create_production_vision_app(ort_session, ref_hist, cfg)
    transport = httpx.ASGITransport(app=app)

    frame_reports: list[dict[str, Any]] = []
    async with httpx.AsyncClient(transport=transport, base_url="http://vision-prod.local") as client:
        r_health = await client.get("/healthz")
        r_ready = await client.get("/readyz")

        for pkt in packets:
            resp = await client.post(
                "/v1/inspect",
                json={
                    "frame_id": pkt.frame_id,
                    "camera_id": "yard-cam-01",
                    "image_b64": base64.b64encode(pkt.jpeg_bytes).decode("ascii"),
                },
            )
            body = resp.json()
            body["condition"] = pkt.condition
            frame_reports.append(body)

        # Rotated EXIF Orientation=6 (90 CW) payload on rectangular 128x96 frame -> transposed 96x128
        rect_rgb = np.full((96, 128, 3), (46, 52, 62), dtype=np.uint8)
        exif_jpg = encode_rgb_to_jpeg(rect_rgb, exif_orientation=6)
        r_exif = await client.post(
            "/v1/inspect",
            json={
                "frame_id": 90,
                "camera_id": "mobile-inspector-02",
                "image_b64": base64.b64encode(exif_jpg).decode("ascii"),
            },
        )
        r_invalid = await client.post(
            "/v1/inspect",
            json={"frame_id": 91, "camera_id": "bad-cam", "image_b64": "%%%invalid-base64%%%"},
        )
        r_metrics = await client.get("/metrics")

    spans = exporter.get_finished_spans()
    stage_names = ("vision.exif_ingest", "vision.sahi_onnx_nms", "vision.pdpl_redact", "vision.drift_monitor")
    stage_mean_ms: dict[str, float] = {}
    for sname in stage_names:
        vals = [
            (s.end_time - s.start_time) / 1e6
            for s in spans
            if s.name == sname and s.end_time is not None and s.start_time is not None
        ]
        stage_mean_ms[sname] = round(float(np.mean(vals)) if vals else 0.0, 4)

    return {
        "healthz_status": r_health.status_code,
        "readyz_status": r_ready.status_code,
        "readyz_body": r_ready.json(),
        "frame_reports": frame_reports,
        "exif_response": r_exif.json(),
        "invalid_status": r_invalid.status_code,
        "metrics_status": r_metrics.status_code,
        "metrics_text": r_metrics.text,
        "otel_span_count": len(spans),
        "otel_unique_spans": sorted({s.name for s in spans}),
        "otel_stage_mean_ms": stage_mean_ms,
    }


def run_production_vision_lab(config: ProductionVisionConfig | None = None) -> dict[str, Any]:
    """Train GroupNorm FCN -> export ONNX -> run SAHI vs full-frame + PDPL + Drift + FastAPI ASGI."""
    cfg = config or ProductionVisionConfig()
    steps = 18 if cfg.fast else cfg.train_steps
    set_deterministic_seed(cfg.seed)

    model = train_compact_sahi_detector(tile_size=cfg.tile_size, steps=steps, seed=cfg.seed)
    packets = synthesize_industrial_stream(scene_size=cfg.scene_size, seed=cfg.seed, fast=cfg.fast)
    nominal_packets = [p for p in packets if p.condition == "nominal"]
    ref_hist = np.mean([compute_luminance_histogram(p.rgb) for p in nominal_packets[:3]], axis=0)

    with tempfile.TemporaryDirectory(prefix="sdc_t06_s20_") as tmp_dir:
        onnx_path = Path(tmp_dir) / "sahi_detector_fp32.onnx"
        ort_session, onnx_max_diff = export_detector_to_onnx_session(model, onnx_path, tile_size=cfg.tile_size)

        sahi_recalls: list[float] = []
        naive_recalls: list[float] = []
        for pkt in nominal_packets:
            s_dets = run_sahi_onnx_inference(
                pkt.rgb, ort_session, tile_size=cfg.tile_size, overlap=cfg.tile_overlap
            )
            n_dets = run_naive_fullframe_onnx_inference(pkt.rgb, ort_session, tile_size=cfg.tile_size)
            sahi_recalls.append(_compute_detection_recall(s_dets, pkt.gt_boxes))
            naive_recalls.append(_compute_detection_recall(n_dets, pkt.gt_boxes))

        sample_redacted_rgb, sample_pii_boxes = localize_and_redact_pdpl_pii(packets[0].rgb, seed=cfg.seed)
        sample_sahi_dets = run_sahi_onnx_inference(
            packets[0].rgb, ort_session, tile_size=cfg.tile_size, overlap=cfg.tile_overlap
        )
        asgi_report = _run_coro_sync(_exercise_asgi_production_pipeline(packets, ort_session, ref_hist, cfg))

    mean_sahi_recall = round(float(np.mean(sahi_recalls)), 4)
    mean_naive_recall = round(float(np.mean(naive_recalls)), 4)
    nominal_redactions = [r["pdpl_redacted_regions"] for r in asgi_report["frame_reports"] if r["condition"] == "nominal"]

    release_approved = (
        onnx_max_diff < 1e-4
        and mean_sahi_recall >= 0.85
        and min(nominal_redactions) >= 2
        and asgi_report["healthz_status"] == 200
        and asgi_report["readyz_status"] == 200
    )

    return {
        "onnx_max_abs_diff": round(onnx_max_diff, 7),
        "sahi_small_object_recall": mean_sahi_recall,
        "naive_downscale_recall": mean_naive_recall,
        "sahi_recall_gain": round(mean_sahi_recall - mean_naive_recall, 4),
        "sample_raw_rgb": packets[0].rgb,
        "sample_redacted_rgb": sample_redacted_rgb,
        "sample_pii_boxes": sample_pii_boxes,
        "sample_sahi_detections": sample_sahi_dets,
        "asgi": asgi_report,
        "release_status": "APPROVED" if release_approved else "BLOCKED",
    }


def render_diagnostic_figure(report: dict[str, Any], out_path: Path | None = None) -> plt.Figure:
    """Render 3-panel diagnostic PNG: SAHI + PDPL Redacted Frame, Laplacian/PSI Drift Timeline, OTel Latency."""
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.7), dpi=130)
    fig.patch.set_facecolor("#ffffff")

    # Panel 1: SAHI ONNX Detections + Automated cv2 PDPL Redacted Scene
    ax0 = axes[0]
    ax0.imshow(report["sample_redacted_rgb"])
    for det in report["sample_sahi_detections"]:
        x1, y1, x2, y2 = det["box"]
        col = "#10b981" if det["class_id"] == 0 else "#06b6d4"
        rect = mpatches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=col, linewidth=2.0)
        ax0.add_patch(rect)
        ax0.text(x1, max(8, y1 - 3), f"{det['class_name'][:6]} {det['confidence']:.2f}", color=col, fontsize=7.5, fontweight="bold")
    for px1, py1, px2, py2 in report["sample_pii_boxes"]:
        prect = mpatches.Rectangle((px1, py1), px2 - px1, py2 - py1, fill=False, edgecolor="#ef4444", linestyle="--", linewidth=1.8)
        ax0.add_patch(prect)
        ax0.text(px1, min(154, py2 + 9), "PDPL Redacted", color="#ef4444", fontsize=7.5, fontweight="bold")
    ax0.set_title(
        f"SAHI ONNX + PDPL Redaction (Recall={report['sahi_small_object_recall']:.2f})",
        fontsize=9.8,
        fontweight="bold",
    )
    ax0.axis("off")

    # Panel 2: Laplacian Blur & Illumination PSI Drift Timeline
    ax1 = axes[1]
    f_reps = report["asgi"]["frame_reports"]
    f_ids = [r["frame_id"] for r in f_reps]
    psis = [r["illumination_psi"] for r in f_reps]
    laps = [r["laplacian_variance"] for r in f_reps]

    ax1.plot(f_ids, psis, marker="o", color="#dc2626", linewidth=2.0, label="Illumination PSI")
    ax1.axhline(0.25, color="#dc2626", linestyle=":", linewidth=1.2, label="PSI Drift Gate (0.25)")
    ax1.set_xlabel("Frame ID (0-4 Nominal, 5 Blur, 6-7 Night Shift)", fontsize=8.5)
    ax1.set_ylabel("Illumination PSI", color="#dc2626", fontsize=9)
    ax1.grid(alpha=0.3)
    ax1_r = ax1.twinx()
    ax1_r.plot(f_ids, laps, marker="s", color="#2563eb", linestyle="--", linewidth=1.8, label="Laplacian Var")
    ax1_r.axhline(35.0, color="#2563eb", linestyle=":", linewidth=1.2)
    ax1_r.set_ylabel("Laplacian Focus Variance", color="#2563eb", fontsize=9)
    ax1.set_title("Visual Quality & Illumination Drift Timeline", fontsize=9.8, fontweight="bold")

    # Panel 3: OpenTelemetry Per-Stage Span Breakdown
    ax2 = axes[2]
    wf = report["asgi"]["otel_stage_mean_ms"]
    stages = ["vision.exif_ingest", "vision.sahi_onnx_nms", "vision.pdpl_redact", "vision.drift_monitor"]
    vals = [wf.get(s, 0.0) for s in stages]
    y_pos = np.arange(len(stages))
    colors = ["#0284c7", "#059669", "#dc2626", "#7c3aed"]
    ax2.barh(y_pos, vals, color=colors, height=0.55)
    for yi, v in zip(y_pos, vals, strict=True):
        ax2.text(v + max(0.03, max(vals) * 0.03), yi, f"{v:.2f} ms", va="center", fontsize=8.5)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([s.replace("vision.", "") for s in stages], fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Mean Stage Duration (ms)", fontsize=9)
    ax2.set_title(f"OpenTelemetry Stage Latency ({report['asgi']['otel_span_count']} spans)", fontsize=9.8, fontweight="bold")
    ax2.grid(axis="x", alpha=0.3)

    fig.suptitle("Production Vision System: SAHI ONNX, PDPL Anonymization, Drift & ASGI Telemetry", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, format="png", dpi=130)
    return fig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Track 06 / Station 20 End-to-End Production Vision System")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--out", type=Path, default=None, help="Optional output path for 3-panel diagnostic PNG")
    args = parser.parse_args(argv)

    report = run_production_vision_lab(ProductionVisionConfig(seed=args.seed, fast=args.fast))
    asgi = report["asgi"]
    print(
        f"ONNX Parity max_diff={report['onnx_max_abs_diff']:.2e} | "
        f"SAHI Recall={report['sahi_small_object_recall']:.2f} vs Naive={report['naive_downscale_recall']:.2f} "
        f"(gain=+{report['sahi_recall_gain']:.2f})"
    )
    print(
        f"FastAPI ASGI /healthz={asgi['healthz_status']} /readyz={asgi['readyz_status']} | "
        f"EXIF(128x96->transposed)={asgi['exif_response']['width']}x{asgi['exif_response']['height']} | "
        f"OTel spans={asgi['otel_span_count']} | Release={report['release_status']}"
    )
    if args.out is not None:
        fig = render_diagnostic_figure(report, out_path=args.out)
        plt.close(fig)
        print(f"Saved diagnostic PNG -> {args.out}")
    return 0 if report["release_status"] == "APPROVED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
