#!/usr/bin/env python3
"""Track 06 / Station 16 — Edge Inference, Real ONNX Export, INT8 Quantization,
and Training-Serving Preprocessing Skew Elimination.

Strictly offline using real PyTorch (GroupNorm Depthwise-Separable CNN), TorchVision,
ONNX + ONNX Runtime (onnxruntime.quantization.quantize_dynamic + InferenceSession),
OpenCV, Pillow, NumPy, and Matplotlib.
"""

from __future__ import annotations

import argparse
import logging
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
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torchvision.transforms.functional as tvf
from onnxruntime.quantization import QuantType, quantize_dynamic
from PIL import Image

cv2.setNumThreads(1)
torch.set_num_threads(1)

CLASS_NAMES = ("amber_stripes", "cobalt_rings", "crimson_cross", "emerald_grid")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class EdgeOptimizationConfig:
    """Deterministic configuration for Track 06 / Station 16 Edge Inference Lab."""

    seed: int = 42
    image_size: int = 64
    n_train_per_class: int = 9
    n_eval_per_class: int = 9
    train_epochs: int = 12
    bench_iters: int = 10
    fast: bool = False


def set_deterministic_seed(seed: int) -> None:
    """Seed NumPy and PyTorch deterministically."""
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# 1. Architectural Efficiency Math (Standard vs. Depthwise-Separable Conv2D)
# ---------------------------------------------------------------------------


def conv_cost_comparison(
    h_out: int = 64,
    w_out: int = 64,
    c_in: int = 64,
    c_out: int = 128,
    k: int = 3,
) -> dict[str, float]:
    """Compare parameter count & MACs between Standard Conv2D and Depthwise-Separable Conv2D."""
    std_params = (k * k * c_in) * c_out
    std_macs = std_params * h_out * w_out

    dw_params = (k * k * c_in) + (c_in * c_out)
    dw_macs = dw_params * h_out * w_out
    return {
        "std_params": float(std_params),
        "dw_sep_params": float(dw_params),
        "std_macs": float(std_macs),
        "dw_sep_macs": float(dw_macs),
        "compute_reduction_x": round(std_macs / dw_macs, 2),
        "theoretical_ratio": round((1.0 / c_out) + (1.0 / (k * k)), 4),
    }


def quantize_symmetric_int8(values: np.ndarray) -> tuple[np.ndarray, float]:
    """Per-tensor symmetric INT8 quantization: q = clip(round(x / s), -127, 127)."""
    arr = np.asarray(values, dtype=np.float32)
    max_abs = float(np.max(np.abs(arr))) if arr.size else 0.0
    scale = max_abs / 127.0 if max_abs > 1e-12 else 1.0
    q = np.clip(np.rint(arr / scale), -127, 127).astype(np.int8)
    return q, scale


# ---------------------------------------------------------------------------
# 2. Synthetic 64x64 RGB Industrial Vision Dataset (Chromatic + High-Freq Geometry)
# ---------------------------------------------------------------------------


def _render_highres_sample(cls_id: int, highres: int, rng: np.random.Generator) -> np.ndarray:
    """Render a 192x192 RGB uint8 frame with distinct color channels + fine geometry."""
    img = np.full((highres, highres, 3), (28, 30, 36), dtype=np.uint8)
    jitter = int(rng.integers(-6, 7))
    cx = highres // 2 + jitter
    cy = highres // 2 + int(rng.integers(-6, 7))

    # Deliberately pair RGB-channel-sensitive hues with distinct spatial patterns so
    # BGR channel swaps and unscaled uint8 inputs induce measurable serving skew.
    if cls_id == 0:
        # Warm amber/red horizontal stripes (high R, medium G, low B)
        col = (235, 130, 28)
        for y in range(18, highres - 18, 18):
            cv2.rectangle(img, (16, y), (highres - 16, y + 6), col, thickness=-1)
    elif cls_id == 1:
        # Cool cobalt/blue concentric rings (low R, medium G, high B -> swapped with red in BGR!)
        col = (30, 120, 240)
        for rad in (62, 42, 22):
            cv2.circle(img, (cx, cy), rad, col, thickness=7)
    elif cls_id == 2:
        # Strong crimson diagonal X-truss (high R, low G, low B)
        col = (238, 38, 52)
        cv2.line(img, (20, 20), (highres - 20, highres - 20), col, thickness=12)
        cv2.line(img, (highres - 20, 20), (20, highres - 20), col, thickness=12)
        cv2.rectangle(img, (cx - 20, cy - 20), (cx + 20, cy + 20), (245, 70, 60), thickness=6)
    else:
        # Deep emerald vertical grid (low R, high G, low-med B)
        col = (36, 220, 74)
        for x in range(18, highres - 18, 18):
            cv2.rectangle(img, (x, 16), (x + 6, highres - 16), col, thickness=-1)

    noise = rng.normal(0.0, 5.0, size=img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def resize_pil_lanczos(img_rgb: np.ndarray, size: int) -> np.ndarray:
    """Canonical antialiased Pillow LANCZOS resize (RGB uint8 -> RGB uint8)."""
    pil_img = Image.fromarray(img_rgb)
    resized = pil_img.resize((size, size), resample=Image.Resampling.LANCZOS)
    return np.asarray(resized, dtype=np.uint8)


def resize_cv2_nearest(img_rgb: np.ndarray, size: int) -> np.ndarray:
    """Naive non-antialiased cv2.INTER_NEAREST resize showing aliasing distortion."""
    return cv2.resize(img_rgb, (size, size), interpolation=cv2.INTER_NEAREST)


def generate_vision_dataset(
    n_per_class: int,
    size: int = 64,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (rgb_64_uint8, rgb_192_uint8, labels) deterministically."""
    rng = np.random.default_rng(seed)
    highres = size * 3
    imgs_low: list[np.ndarray] = []
    imgs_hi: list[np.ndarray] = []
    labels: list[int] = []
    for cls_id in range(len(CLASS_NAMES)):
        for _ in range(n_per_class):
            hi = _render_highres_sample(cls_id, highres, rng)
            imgs_hi.append(hi)
            imgs_low.append(resize_pil_lanczos(hi, size))
            labels.append(cls_id)
    order = rng.permutation(len(labels))
    return (
        np.stack(imgs_low, axis=0)[order],
        np.stack(imgs_hi, axis=0)[order],
        np.array(labels, dtype=np.int64)[order],
    )


def preprocess_canonical_rgb(images_uint8: np.ndarray) -> torch.Tensor:
    """Canonical training preprocessing: uint8 NHWC RGB -> float32 NCHW ImageNet-normalized."""
    tensors = [
        tvf.normalize(
            tvf.to_tensor(img),  # scales uint8 [0..255] -> float32 [0..1] in NCHW
            mean=list(IMAGENET_MEAN),
            std=list(IMAGENET_STD),
        )
        for img in images_uint8
    ]
    return torch.stack(tensors, dim=0)


# ---------------------------------------------------------------------------
# 3. Compact GroupNorm Depthwise-Separable Vision Network + Baked-Preprocess Wrapper
# ---------------------------------------------------------------------------


class DepthwiseSeparableBlock(nn.Module):
    """Depthwise 3x3 + Pointwise 1x1 block with GroupNorm for cross-CPU determinism."""

    def __init__(self, c_in: int, c_out: int, stride: int = 1) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            c_in, c_in, kernel_size=3, stride=stride, padding=1, groups=c_in, bias=False
        )
        self.gn1 = nn.GroupNorm(4, c_in)
        self.pointwise = nn.Conv2d(c_in, c_out, kernel_size=1, bias=False)
        self.gn2 = nn.GroupNorm(4, c_out)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.gn1(self.depthwise(x)))
        return self.act(self.gn2(self.pointwise(x)))


class CompactEdgeVisionNet(nn.Module):
    """Compact Depthwise-Separable CNN + MLP head (Linear-heavy for INT8 dynamic savings)."""

    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True),
        )
        self.stage1 = DepthwiseSeparableBlock(16, 32, stride=2)
        self.stage2 = DepthwiseSeparableBlock(32, 64, stride=2)
        self.pool = nn.AdaptiveAvgPool2d((2, 2))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.pool(x)
        return self.head(x)


class BakedPreprocessEdgeNet(nn.Module):
    """End-to-end vision module baking uint8 NHWC RGB -> ImageNet float32 inside the ONNX graph."""

    def __init__(self, backbone: CompactEdgeVisionNet) -> None:
        super().__init__()
        self.backbone = backbone
        mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, x_uint8_nhwc: torch.Tensor) -> torch.Tensor:
        x = x_uint8_nhwc.to(torch.float32) * (1.0 / 255.0)
        x = x.permute(0, 3, 1, 2)
        x = (x - self.mean) / self.std
        return self.backbone(x)


def train_edge_model(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    epochs: int = 14,
    seed: int = 42,
) -> CompactEdgeVisionNet:
    """Train CompactEdgeVisionNet deterministically with AdamW + CosineAnnealingLR."""
    set_deterministic_seed(seed)
    model = CompactEdgeVisionNet(num_classes=len(CLASS_NAMES))
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    n = train_x.shape[0]
    batch_size = min(16, n)
    for _ in range(epochs):
        for start in range(0, n, batch_size):
            xb = train_x[start : start + batch_size]
            yb = train_y[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    return model


# ---------------------------------------------------------------------------
# 4. Real ONNX Export, Dynamic INT8 Quantization & Parity / Skew Benchmarks
# ---------------------------------------------------------------------------


def _make_cpu_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def _benchmark_ort_latency(
    session: ort.InferenceSession,
    input_name: str,
    sample_batch: np.ndarray,
    iters: int,
) -> tuple[float, np.ndarray]:
    """Warm up and measure mean single-batch ONNX Runtime CPU latency in ms."""
    for _ in range(3):
        _ = session.run(None, {input_name: sample_batch})
    t0 = time.perf_counter()
    out = None
    for _ in range(iters):
        out = session.run(None, {input_name: sample_batch})[0]
    elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, iters)
    assert out is not None
    return elapsed_ms, np.asarray(out, dtype=np.float32)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    fa = a.reshape(-1).astype(np.float64)
    fb = b.reshape(-1).astype(np.float64)
    denom = max(1e-12, float(np.linalg.norm(fa) * np.linalg.norm(fb)))
    return float(np.dot(fa, fb) / denom)


def _accuracy_from_logits(logits: np.ndarray, labels: np.ndarray) -> float:
    preds = np.argmax(logits, axis=1)
    return float(np.mean(preds == labels))


def run_edge_optimization_lab(
    config: EdgeOptimizationConfig | None = None,
) -> dict[str, Any]:
    """Execute end-to-end ONNX export, INT8 quantization, and preprocessing-skew audit."""
    cfg = config or EdgeOptimizationConfig()
    epochs = max(10, cfg.train_epochs // 2) if cfg.fast else cfg.train_epochs
    iters = 6 if cfg.fast else cfg.bench_iters
    set_deterministic_seed(cfg.seed)

    # 1) Architecture MACs & symmetric INT8 math
    arch_cost = conv_cost_comparison(h_out=cfg.image_size, w_out=cfg.image_size, c_in=64, c_out=128, k=3)

    # 2) Dataset generation & canonical PyTorch training
    train_rgb, _, train_labels = generate_vision_dataset(
        cfg.n_train_per_class, size=cfg.image_size, seed=cfg.seed
    )
    eval_rgb, eval_hi, eval_labels = generate_vision_dataset(
        cfg.n_eval_per_class, size=cfg.image_size, seed=cfg.seed + 101
    )

    train_x = preprocess_canonical_rgb(train_rgb)
    eval_x = preprocess_canonical_rgb(eval_rgb)
    model = train_edge_model(train_x, torch.from_numpy(train_labels), epochs=epochs, seed=cfg.seed)

    with torch.no_grad():
        torch_eval_logits = model(eval_x).numpy()
    torch_eval_acc = _accuracy_from_logits(torch_eval_logits, eval_labels)

    # 3) Real torch.onnx.export (dynamo=False) -> ONNX Runtime FP32 vs INT8 dynamic quantization
    with tempfile.TemporaryDirectory(prefix="sdc_t06_s16_") as tmp_dir:
        tmp = Path(tmp_dir)
        fp32_onnx = tmp / "edge_vision_fp32.onnx"
        int8_onnx = tmp / "edge_vision_int8.onnx"
        baked_onnx = tmp / "edge_vision_baked_uint8.onnx"

        dummy_fp32 = torch.zeros((1, 3, cfg.image_size, cfg.image_size), dtype=torch.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            warnings.simplefilter("ignore", torch.jit.TracerWarning)
            torch.onnx.export(
                model,
                (dummy_fp32,),
                str(fp32_onnx),
                input_names=["input_nchw"],
                output_names=["logits"],
                dynamic_axes={"input_nchw": {0: "batch"}, "logits": {0: "batch"}},
                opset_version=17,
                dynamo=False,
            )
        onnx.checker.check_model(str(fp32_onnx))

        root_logger = logging.getLogger()
        prev_level = root_logger.level
        root_logger.setLevel(logging.ERROR)
        try:
            quantize_dynamic(
                model_input=str(fp32_onnx),
                model_output=str(int8_onnx),
                weight_type=QuantType.QUInt8,
            )
        finally:
            root_logger.setLevel(prev_level)

        fp32_bytes = fp32_onnx.stat().st_size
        int8_bytes = int8_onnx.stat().st_size
        size_reduction_x = round(fp32_bytes / max(1, int8_bytes), 2)

        sess_fp32 = _make_cpu_session(fp32_onnx)
        sess_int8 = _make_cpu_session(int8_onnx)

        eval_x_np = eval_x.numpy().astype(np.float32)
        fp32_ms, ort_fp32_logits = _benchmark_ort_latency(sess_fp32, "input_nchw", eval_x_np, iters=iters)
        int8_ms, ort_int8_logits = _benchmark_ort_latency(sess_int8, "input_nchw", eval_x_np, iters=iters)

        export_max_abs_diff = float(np.max(np.abs(torch_eval_logits - ort_fp32_logits)))
        int8_cosine = _cosine_similarity(ort_fp32_logits, ort_int8_logits)
        logit_residuals = (ort_fp32_logits - ort_int8_logits).reshape(-1)
        int8_rmse = float(np.sqrt(np.mean(logit_residuals**2)))
        fp32_acc = _accuracy_from_logits(ort_fp32_logits, eval_labels)
        int8_acc = _accuracy_from_logits(ort_int8_logits, eval_labels)

        # 4) Preprocessing skew ablation on FP32 ONNX model
        # Skew A: OpenCV BGR-vs-RGB channel swap
        eval_bgr = eval_rgb[..., ::-1].copy()
        bgr_x_np = preprocess_canonical_rgb(eval_bgr).numpy().astype(np.float32)
        bgr_logits = np.asarray(sess_fp32.run(None, {"input_nchw": bgr_x_np})[0], dtype=np.float32)
        bgr_acc = _accuracy_from_logits(bgr_logits, eval_labels)

        # Skew B: Missing /255.0 uint8 -> float32 scaling (feeding raw [0..255] directly)
        unscaled_np = np.transpose(eval_rgb.astype(np.float32), (0, 3, 1, 2))
        unscaled_logits = np.asarray(sess_fp32.run(None, {"input_nchw": unscaled_np})[0], dtype=np.float32)
        unscaled_acc = _accuracy_from_logits(unscaled_logits, eval_labels)
        unscaled_logit_mae = float(np.mean(np.abs(unscaled_logits - ort_fp32_logits)))

        # Skew C: Naive cv2.INTER_NEAREST vs canonical PIL LANCZOS downsampling aliasing
        nearest_imgs = np.stack([resize_cv2_nearest(hi, cfg.image_size) for hi in eval_hi], axis=0)
        resize_pixel_mae = float(np.mean(np.abs(nearest_imgs.astype(np.float32) - eval_rgb.astype(np.float32))))
        nearest_x_np = preprocess_canonical_rgb(nearest_imgs).numpy().astype(np.float32)
        nearest_logits = np.asarray(sess_fp32.run(None, {"input_nchw": nearest_x_np})[0], dtype=np.float32)
        nearest_acc = _accuracy_from_logits(nearest_logits, eval_labels)
        nearest_logit_mae = float(np.mean(np.abs(nearest_logits - ort_fp32_logits)))

        # 5) Export Baked End-to-End ONNX Graph accepting raw uint8 RGB (N, H, W, 3)
        baked_model = BakedPreprocessEdgeNet(model).eval()
        dummy_uint8 = torch.zeros((1, cfg.image_size, cfg.image_size, 3), dtype=torch.uint8)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            warnings.simplefilter("ignore", torch.jit.TracerWarning)
            torch.onnx.export(
                baked_model,
                (dummy_uint8,),
                str(baked_onnx),
                input_names=["raw_rgb_uint8"],
                output_names=["logits"],
                dynamic_axes={"raw_rgb_uint8": {0: "batch"}, "logits": {0: "batch"}},
                opset_version=17,
                dynamo=False,
            )
        onnx.checker.check_model(str(baked_onnx))
        sess_baked = _make_cpu_session(baked_onnx)
        baked_logits = np.asarray(
            sess_baked.run(None, {"raw_rgb_uint8": eval_rgb})[0], dtype=np.float32
        )
        baked_max_abs_diff = float(np.max(np.abs(baked_logits - torch_eval_logits)))
        baked_acc = _accuracy_from_logits(baked_logits, eval_labels)

    return {
        "architecture_cost": arch_cost,
        "onnx_quantization": {
            "fp32_bytes": fp32_bytes,
            "int8_bytes": int8_bytes,
            "size_reduction_x": size_reduction_x,
            "fp32_latency_ms": round(fp32_ms, 3),
            "int8_latency_ms": round(int8_ms, 3),
            "fp32_fps": round((len(eval_labels) * 1000.0) / max(1e-6, fp32_ms), 1),
            "int8_fps": round((len(eval_labels) * 1000.0) / max(1e-6, int8_ms), 1),
            "export_max_abs_diff": export_max_abs_diff,
            "int8_cosine_similarity": round(int8_cosine, 6),
            "int8_logit_rmse": round(int8_rmse, 5),
            "torch_eval_acc": round(torch_eval_acc, 4),
            "fp32_acc": round(fp32_acc, 4),
            "int8_acc": round(int8_acc, 4),
            "acc_delta": round(abs(fp32_acc - int8_acc), 4),
        },
        "preprocessing_skew": {
            "clean_rgb_acc": round(fp32_acc, 4),
            "bgr_swap_acc": round(bgr_acc, 4),
            "bgr_accuracy_drop": round(fp32_acc - bgr_acc, 4),
            "unscaled_uint8_acc": round(unscaled_acc, 4),
            "unscaled_accuracy_drop": round(fp32_acc - unscaled_acc, 4),
            "unscaled_logit_mae": round(unscaled_logit_mae, 4),
            "nearest_resize_acc": round(nearest_acc, 4),
            "resize_pixel_mae": round(resize_pixel_mae, 3),
            "nearest_logit_mae": round(nearest_logit_mae, 4),
            "baked_onnx_acc": round(baked_acc, 4),
            "baked_max_abs_diff": baked_max_abs_diff,
        },
        "_arrays": {
            "fp32_logits": ort_fp32_logits,
            "int8_logits": ort_int8_logits,
            "logit_residuals": logit_residuals,
        },
    }


def render_diagnostic_figure(report: dict[str, Any], out_path: Path | None = None) -> plt.Figure:
    """Create 3-panel diagnostic figure: FP32 vs INT8, Skew Collapse vs Baked ONNX, Residuals."""
    q = report["onnx_quantization"]
    s = report["preprocessing_skew"]
    residuals = report["_arrays"]["logit_residuals"]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4), dpi=130)
    fig.patch.set_facecolor("#ffffff")

    # Panel 1: FP32 vs INT8 Footprint & Accuracy
    ax0 = axes[0]
    metrics = ["Model Size\n(KB)", "Batch Lat.\n(ms x10)", "Eval Acc.\n(%)"]
    fp32_vals = [q["fp32_bytes"] / 1024.0, q["fp32_latency_ms"] * 10.0, q["fp32_acc"] * 100.0]
    int8_vals = [q["int8_bytes"] / 1024.0, q["int8_latency_ms"] * 10.0, q["int8_acc"] * 100.0]
    x = np.arange(len(metrics))
    w = 0.36
    ax0.bar(x - w / 2, fp32_vals, width=w, color="#2563eb", label="ONNX FP32")
    ax0.bar(x + w / 2, int8_vals, width=w, color="#059669", label="ONNX INT8")
    ax0.set_xticks(x)
    ax0.set_xticklabels(metrics, fontsize=9)
    ax0.set_title(f"FP32 vs INT8 ({q['size_reduction_x']}x Smaller)", fontsize=10.5, fontweight="bold")
    ax0.grid(axis="y", alpha=0.3)
    ax0.legend(frameon=False, fontsize=8.5)

    # Panel 2: Preprocessing Skew Accuracy Collapse vs Baked ONNX Parity
    ax1 = axes[1]
    modes = ["Clean\nRGB", "BGR\nSwap", "Unscaled\nuint8", "cv2\nNearest", "Baked\nONNX"]
    accs = [
        s["clean_rgb_acc"] * 100.0,
        s["bgr_swap_acc"] * 100.0,
        s["unscaled_uint8_acc"] * 100.0,
        s["nearest_resize_acc"] * 100.0,
        s["baked_onnx_acc"] * 100.0,
    ]
    colors = ["#2563eb", "#dc2626", "#ea580c", "#d97706", "#059669"]
    bars = ax1.bar(modes, accs, color=colors, width=0.58)
    for bar, val in zip(bars, accs, strict=True):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 2.0, f"{val:.0f}%", ha="center", fontsize=8.5)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Accuracy (%)", fontsize=9)
    ax1.set_title(f"Skew Collapse vs Baked Parity (diff={s['baked_max_abs_diff']:.1e})", fontsize=10, fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)

    # Panel 3: Quantization Logit Residual Error Distribution
    ax2 = axes[2]
    ax2.hist(residuals, bins=24, color="#7c3aed", alpha=0.82, edgecolor="#ffffff")
    ax2.axvline(0.0, color="#111827", linestyle="--", linewidth=1.1)
    ax2.set_xlabel("FP32 - INT8 Logit Residual", fontsize=9)
    ax2.set_ylabel("Count", fontsize=9)
    ax2.set_title(
        f"INT8 Error Dist. (cos={q['int8_cosine_similarity']:.4f}, RMSE={q['int8_logit_rmse']:.3f})",
        fontsize=10,
        fontweight="bold",
    )
    ax2.grid(axis="y", alpha=0.3)

    fig.suptitle("Edge Vision Deployment: Real ONNX INT8 Quantization & Skew-Free Serving", fontsize=12, fontweight="bold")
    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, format="png", dpi=130)
    return fig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Track 06 / Station 16 Edge ONNX & Quantization Lab")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--out", type=Path, default=None, help="Optional PNG output path")
    args = parser.parse_args(argv)

    cfg = EdgeOptimizationConfig(seed=args.seed, fast=args.fast)
    report = run_edge_optimization_lab(cfg)
    arch = report["architecture_cost"]
    q = report["onnx_quantization"]
    s = report["preprocessing_skew"]

    print(
        f"Depthwise-Separable Efficiency: {arch['compute_reduction_x']}x fewer MACs "
        f"({int(arch['std_macs']):,} -> {int(arch['dw_sep_macs']):,})"
    )
    print(
        f"ONNX Runtime FP32 vs INT8: {q['fp32_bytes']:,} B -> {q['int8_bytes']:,} B "
        f"({q['size_reduction_x']}x smaller) | Cosine={q['int8_cosine_similarity']} | "
        f"Acc {q['fp32_acc']:.2%} vs {q['int8_acc']:.2%}"
    )
    print(
        f"Preprocessing Skew: Clean={s['clean_rgb_acc']:.2%} | BGR Swap={s['bgr_swap_acc']:.2%} | "
        f"Unscaled uint8={s['unscaled_uint8_acc']:.2%} | Baked ONNX={s['baked_onnx_acc']:.2%} "
        f"(max_abs_diff={s['baked_max_abs_diff']:.2e})"
    )

    if args.out is not None:
        fig = render_diagnostic_figure(report, out_path=args.out)
        plt.close(fig)
        print(f"Saved diagnostic PNG -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
