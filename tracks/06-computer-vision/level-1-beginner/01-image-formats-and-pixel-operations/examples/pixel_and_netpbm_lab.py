"""Track 06 / Station 01: Image Formats, Color Spaces, EXIF Pitfalls, sRGB Linearization & CLAHE.

Production-grade CPU-only computer vision foundations using Pillow, OpenCV (headless),
PyTorch, and NumPy:
  1. OpenCV BGR uint8 (H, W, C) vs Pillow RGB vs PyTorch float32 (B, C, H, W) tensor
     layout, ImageNet normalization, and memory contiguity.
  2. EXIF Orientation Tag 6 (90 deg CW) silent killer: real in-memory JPEG synthesis
     demonstrating un-transposed aspect-ratio & bbox collapse vs PIL.ImageOps.exif_transpose.
  3. IEC 61966-2-1 sRGB gamma (~2.2) vs linear-light intensity blending.
  4. CIELAB / HSV illumination invariance under shadow shifts + cv2.createCLAHE local
     contrast recovery on low-contrast inspection/document imagery.
  5. Lossless PNG/PPM P6 header & pixel identity vs lossy JPEG compression artifacts.
"""

from __future__ import annotations

import argparse
import io
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import cv2
import matplotlib
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps

cv2.setNumThreads(1)
torch.set_num_threads(1)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
EXIF_ORIENTATION_TAG = 274


@dataclass(frozen=True)
class PixelFormatsConfig:
    """Deterministic configuration for Station 01 vision foundations lab."""

    height: int = 96
    width: int = 160
    seed: int = 42
    jpeg_quality: int = 90
    clahe_clip_limit: float = 3.0
    clahe_grid_size: tuple[int, int] = (4, 4)


def make_inspection_scene(
    height: int = 96, width: int = 160, seed: int = 42
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Create an asymmetric RGB uint8 calibration & document-inspection scene with a red target box.

    Returns:
        rgb: uint8 array of shape (height, width, 3) in RGB order.
        target_box_xyxy: (x1, y1, x2, y2) bounding box of the primary crimson marker.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    bg_r = np.clip(228 - 0.15 * xx - 0.10 * yy, 180, 235)
    bg_g = np.clip(232 - 0.12 * xx - 0.08 * yy, 185, 238)
    bg_b = np.clip(238 - 0.08 * xx - 0.12 * yy, 190, 242)
    rgb = np.stack([bg_r, bg_g, bg_b], axis=-1).astype(np.uint8)

    pil_img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_img)

    # Asymmetric top-left crimson calibration target (breaks 90-deg symmetry for EXIF test)
    x1, y1 = int(width * 0.08), int(height * 0.12)
    x2, y2 = int(width * 0.34), int(height * 0.44)
    draw.rectangle([x1, y1, x2, y2], fill=(220, 32, 36))

    # Emerald patch (bottom-left) and cobalt patch (top-right)
    draw.rectangle(
        [int(width * 0.08), int(height * 0.56), int(width * 0.34), int(height * 0.86)],
        fill=(28, 172, 72),
    )
    draw.rectangle(
        [int(width * 0.68), int(height * 0.12), int(width * 0.92), int(height * 0.44)],
        fill=(32, 86, 224),
    )

    # Simulated bilingual document text lines (bottom-right dark strokes)
    for row_idx in range(5):
        ry = int(height * (0.56 + row_idx * 0.065))
        rx_end = int(width * (0.91 - (row_idx % 2) * 0.08))
        draw.rectangle([int(width * 0.44), ry, rx_end, ry + 3], fill=(42, 46, 54))

    # Mild sensor read noise (+-2 levels) for realism without hurting color masks
    out = np.asarray(pil_img, dtype=np.int16)
    noise = rng.integers(-2, 3, size=out.shape, dtype=np.int16)
    out = np.clip(out + noise, 0, 255).astype(np.uint8)
    return out, (x1, y1, x2, y2)


def rgb_to_pytorch_imagenet_tensor(rgb_uint8: np.ndarray) -> torch.Tensor:
    """Convert RGB uint8 (H, W, 3) image to contiguous float32 (1, 3, H, W) ImageNet-normalized tensor."""
    if rgb_uint8.ndim != 3 or rgb_uint8.shape[2] != 3 or rgb_uint8.dtype != np.uint8:
        raise ValueError(f"Expected RGB uint8 (H, W, 3), got shape={rgb_uint8.shape}, dtype={rgb_uint8.dtype}")
    arr = np.ascontiguousarray(rgb_uint8, dtype=np.float32) / 255.0
    norm = (arr - IMAGENET_MEAN) / IMAGENET_STD
    # Permute HWC -> CHW then enforce contiguous layout and add batch axis (B=1)
    tensor_chw = torch.from_numpy(norm).permute(2, 0, 1).contiguous()
    return tensor_chw.unsqueeze(0)


def pytorch_imagenet_tensor_to_rgb(tensor_bchw: torch.Tensor) -> np.ndarray:
    """Invert ImageNet normalization from (1, 3, H, W) float32 tensor back to RGB uint8 (H, W, 3)."""
    if tensor_bchw.ndim != 4 or tensor_bchw.shape[0] != 1 or tensor_bchw.shape[1] != 3:
        raise ValueError(f"Expected (1, 3, H, W) tensor, got {tuple(tensor_bchw.shape)}")
    chw = tensor_bchw.squeeze(0).detach().cpu().numpy()
    hwc = np.transpose(chw, (1, 2, 0))
    restored = np.clip((hwc * IMAGENET_STD + IMAGENET_MEAN) * 255.0, 0.0, 255.0)
    return np.rint(restored).astype(np.uint8)


def analyze_layout_and_channel_swap(rgb_uint8: np.ndarray) -> dict[str, Any]:
    """Contrast OpenCV BGR uint8, Pillow RGB, and PyTorch normalized float32 BCHW tensor."""
    bgr_uint8 = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR)
    # Silent channel-swap bug: feed BGR straight into an RGB-trained model
    tensor_rgb = rgb_to_pytorch_imagenet_tensor(rgb_uint8)
    tensor_bgr_bug = rgb_to_pytorch_imagenet_tensor(bgr_uint8)

    # Demonstrate non-contiguous permute before .contiguous()
    raw_permuted = torch.from_numpy(rgb_uint8).permute(2, 0, 1)
    contiguous_chw = raw_permuted.contiguous()

    # Exact round-trip check
    restored_rgb = pytorch_imagenet_tensor_to_rgb(tensor_rgb)
    roundtrip_max_err = int(np.max(np.abs(rgb_uint8.astype(np.int16) - restored_rgb.astype(np.int16))))

    # Quantify silent BGR-vs-RGB swap error on the red/blue channels
    swap_pixel_mae = float(np.mean(np.abs(rgb_uint8.astype(np.float32) - bgr_uint8.astype(np.float32))))
    tensor_swap_l1 = float(torch.mean(torch.abs(tensor_rgb - tensor_bgr_bug)).item())

    return {
        "hwc_shape": tuple(rgb_uint8.shape),
        "bchw_shape": tuple(tensor_rgb.shape),
        "tensor_dtype": str(tensor_rgb.dtype),
        "raw_permuted_contiguous": bool(raw_permuted.is_contiguous()),
        "final_tensor_contiguous": bool(tensor_rgb.is_contiguous()),
        "contiguous_chw_stride": tuple(contiguous_chw.stride()),
        "roundtrip_max_abs_err": roundtrip_max_err,
        "bgr_swap_pixel_mae": round(swap_pixel_mae, 4),
        "bgr_swap_tensor_l1": round(tensor_swap_l1, 4),
        "bgr_uint8": bgr_uint8,
    }


def _box_iou_xyxy(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    """Compute IoU between two (x1, y1, x2, y2) boxes."""
    ix1, iy1 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    ix2, iy2 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def _detect_red_target_box(rgb_uint8: np.ndarray) -> tuple[int, int, int, int]:
    """Detect the crimson calibration marker's bounding box in an RGB uint8 image."""
    r = rgb_uint8[:, :, 0].astype(np.int16)
    g = rgb_uint8[:, :, 1].astype(np.int16)
    b = rgb_uint8[:, :, 2].astype(np.int16)
    mask = (r > 150) & ((r - g) > 90) & ((r - b) > 90)
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return (0, 0, 0, 0)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def simulate_exif_orientation_killer(
    rgb_uint8: np.ndarray,
    true_box_xyxy: tuple[int, int, int, int],
    jpeg_quality: int = 92,
) -> dict[str, Any]:
    """Synthesize a real JPEG with EXIF Orientation=6 (90 deg CW) and prove exif_transpose fixes it."""
    # Stored sensor pixels are rotated 90 deg CCW (k=1 in np.rot90); EXIF tag 6 instructs viewer to rotate 90 deg CW
    raw_sensor_pixels = np.rot90(rgb_uint8, k=1).copy()
    pil_raw = Image.fromarray(raw_sensor_pixels)
    exif = Image.Exif()
    exif[EXIF_ORIENTATION_TAG] = 6  # Rotate 90 CW

    buf = io.BytesIO()
    pil_raw.save(buf, format="JPEG", quality=jpeg_quality, exif=exif.tobytes())
    jpeg_bytes = buf.getvalue()

    # 1. Naive load ignoring EXIF orientation (mirrors cv2.IMREAD_UNCHANGED | IMREAD_IGNORE_ORIENTATION / raw PIL)
    buf_arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    naive_bgr = cv2.imdecode(buf_arr, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    naive_rgb = cv2.cvtColor(naive_bgr, cv2.COLOR_BGR2RGB)
    naive_box = _detect_red_target_box(naive_rgb)
    naive_iou = _box_iou_xyxy(naive_box, true_box_xyxy)

    # 2. Safe load via PIL.ImageOps.exif_transpose
    with Image.open(io.BytesIO(jpeg_bytes)) as opened:
        embedded_tag = int(opened.getexif().get(EXIF_ORIENTATION_TAG, 1))
        fixed_pil = ImageOps.exif_transpose(opened)
        fixed_rgb = np.asarray(fixed_pil.convert("RGB"), dtype=np.uint8)
    fixed_box = _detect_red_target_box(fixed_rgb)
    fixed_iou = _box_iou_xyxy(fixed_box, true_box_xyxy)

    true_h, true_w = rgb_uint8.shape[:2]
    naive_h, naive_w = naive_rgb.shape[:2]
    fixed_h, fixed_w = fixed_rgb.shape[:2]

    return {
        "embedded_exif_tag": embedded_tag,
        "true_shape_hw": (true_h, true_w),
        "naive_shape_hw": (naive_h, naive_w),
        "fixed_shape_hw": (fixed_h, fixed_w),
        "true_aspect_ratio": round(true_w / true_h, 4),
        "naive_aspect_ratio": round(naive_w / naive_h, 4),
        "fixed_aspect_ratio": round(fixed_w / fixed_h, 4),
        "true_box_xyxy": true_box_xyxy,
        "naive_detected_box_xyxy": naive_box,
        "fixed_detected_box_xyxy": fixed_box,
        "naive_bbox_iou": round(naive_iou, 4),
        "fixed_bbox_iou": round(fixed_iou, 4),
        "naive_rgb": naive_rgb,
        "fixed_rgb": fixed_rgb,
        "jpeg_bytes_len": len(jpeg_bytes),
    }


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Exact IEC 61966-2-1 sRGB [0, 1] -> linear-light [0, 1] transfer function."""
    x = np.clip(np.asarray(srgb, dtype=np.float64), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Exact IEC 61966-2-1 linear-light [0, 1] -> sRGB [0, 1] transfer function."""
    x = np.clip(np.asarray(linear, dtype=np.float64), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def benchmark_srgb_vs_linear_blending() -> dict[str, Any]:
    """Prove why naive sRGB 50/50 averaging darkens physical midtones (~21.4% vs 50% physical luminance)."""
    ramp = np.linspace(0.0, 1.0, 256, dtype=np.float64)
    roundtrip_max_err = float(np.max(np.abs(linear_to_srgb(srgb_to_linear(ramp)) - ramp)))

    # 50/50 black (0.0) & white (1.0) checkerboard average
    black_srgb, white_srgb = np.array([0.0]), np.array([1.0])
    naive_srgb_avg = float(0.5 * (black_srgb[0] + white_srgb[0]))
    naive_physical_luminance = float(srgb_to_linear(np.array([naive_srgb_avg]))[0])

    linear_avg = float(0.5 * (srgb_to_linear(black_srgb)[0] + srgb_to_linear(white_srgb)[0]))
    correct_srgb_avg = float(linear_to_srgb(np.array([linear_avg]))[0])

    # Midtone relative luminance error of naive sRGB averaging
    luminance_relative_drop = (linear_avg - naive_physical_luminance) / linear_avg

    return {
        "roundtrip_max_err": roundtrip_max_err,
        "naive_srgb_50_50": round(naive_srgb_avg, 4),
        "naive_physical_luminance": round(naive_physical_luminance, 4),
        "linear_physical_luminance": round(linear_avg, 4),
        "linear_correct_srgb_50_50": round(correct_srgb_avg, 4),
        "naive_luminance_drop_pct": round(luminance_relative_drop * 100.0, 2),
    }


def _histogram_entropy_bits(gray_uint8: np.ndarray) -> float:
    """Compute Shannon entropy in bits for a uint8 grayscale image."""
    hist = cv2.calcHist([gray_uint8], [0], None, [256], [0, 256]).ravel()
    probs = hist / float(hist.sum())
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def benchmark_colorspaces_and_clahe(
    rgb_uint8: np.ndarray,
    clip_limit: float = 3.0,
    tile_grid_size: tuple[int, int] = (4, 4),
) -> dict[str, Any]:
    """Compare RGB vs HSV/CIELAB under shadow shifts and evaluate cv2.createCLAHE contrast recovery."""
    h, w = rgb_uint8.shape[:2]
    # Apply a smooth 45%..65% shadow gradient across columns
    shadow_grad = np.linspace(0.45, 0.65, w, dtype=np.float32)[None, :, None]
    shadowed_rgb = np.clip(rgb_uint8.astype(np.float32) * shadow_grad, 0, 255).astype(np.uint8)

    # Evaluate invariance on the saturated crimson marker region
    x1, y1, x2, y2 = int(w * 0.10), int(h * 0.16), int(w * 0.30), int(h * 0.40)
    patch_orig = rgb_uint8[y1:y2, x1:x2]
    patch_shad = shadowed_rgb[y1:y2, x1:x2]

    rgb_drift_norm = float(
        np.mean(np.abs(patch_orig.astype(np.float32) - patch_shad.astype(np.float32))) / 255.0
    )

    hsv_orig = cv2.cvtColor(patch_orig, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv_shad = cv2.cvtColor(patch_shad, cv2.COLOR_RGB2HSV).astype(np.float32)
    # Circular hue distance in OpenCV's [0, 180) scale normalized to [0, 1]
    dh = np.abs(hsv_orig[:, :, 0] - hsv_shad[:, :, 0])
    dh_circ = np.minimum(dh, 180.0 - dh) / 180.0
    hsv_hue_drift_norm = float(np.mean(dh_circ))

    lab_orig = cv2.cvtColor(patch_orig, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_shad = cv2.cvtColor(patch_shad, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_l_drop = float(np.mean(lab_orig[:, :, 0] - lab_shad[:, :, 0]))
    lab_ab_drift_norm = float(np.mean(np.abs(lab_orig[:, :, 1:] - lab_shad[:, :, 1:])) / 255.0)
    # Perceptual CIELAB hue angle atan2(b* - 128, a* - 128) stays tightly invariant under shadow
    ang_orig = np.arctan2(lab_orig[:, :, 2] - 128.0, lab_orig[:, :, 1] - 128.0)
    ang_shad = np.arctan2(lab_shad[:, :, 2] - 128.0, lab_shad[:, :, 1] - 128.0)
    ang_diff = np.abs(np.arctan2(np.sin(ang_orig - ang_shad), np.cos(ang_orig - ang_shad)))
    lab_hue_drift_norm = float(np.mean(ang_diff) / math.pi)

    # Synthesize a severely washed-out low-contrast bilingual inspection/document sheet (range ~[102, 134])
    doc = np.full((h, w), 126, dtype=np.float32)
    yy_d, xx_d = np.mgrid[0:h, 0:w]
    # Soft uneven scanner illumination plus faint text/grid inspection lines
    doc += 6.0 * np.sin(xx_d / 28.0) + 4.0 * np.cos(yy_d / 18.0)
    for r_idx in range(6, h - 6, 10):
        doc[r_idx : r_idx + 3, 10 : w - 10] -= 18.0
    for c_idx in range(14, w - 10, 22):
        doc[8 : h - 8, c_idx : c_idx + 2] -= 12.0
    low_contrast_gray = np.clip(doc, 96, 140).astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    clahe_gray = clahe.apply(low_contrast_gray)

    raw_std = float(np.std(low_contrast_gray))
    clahe_std = float(np.std(clahe_gray))
    raw_entropy = _histogram_entropy_bits(low_contrast_gray)
    clahe_entropy = _histogram_entropy_bits(clahe_gray)

    def _michelson(g: np.ndarray) -> float:
        p5, p95 = float(np.percentile(g, 5)), float(np.percentile(g, 95))
        return (p95 - p5) / (p95 + p5 + 1e-6)

    raw_michelson = _michelson(low_contrast_gray)
    clahe_michelson = _michelson(clahe_gray)

    return {
        "rgb_shadow_drift_norm": round(rgb_drift_norm, 4),
        "hsv_hue_drift_norm": round(hsv_hue_drift_norm, 4),
        "lab_l_channel_drop": round(lab_l_drop, 2),
        "lab_ab_chroma_drift_norm": round(lab_ab_drift_norm, 4),
        "lab_hue_angle_drift_norm": round(lab_hue_drift_norm, 4),
        "low_contrast_std": round(raw_std, 2),
        "clahe_std": round(clahe_std, 2),
        "clahe_contrast_gain": round(clahe_std / max(raw_std, 1e-6), 2),
        "raw_michelson_contrast": round(raw_michelson, 4),
        "clahe_michelson_contrast": round(clahe_michelson, 4),
        "raw_entropy_bits": round(raw_entropy, 3),
        "clahe_entropy_bits": round(clahe_entropy, 3),
        "low_contrast_gray": low_contrast_gray,
        "clahe_gray": clahe_gray,
    }


def benchmark_lossless_vs_lossy_codecs(rgb_uint8: np.ndarray, jpeg_quality: int = 70) -> dict[str, Any]:
    """Compare PNG lossless round-trip & PPM P6 header against lossy JPEG compression PSNR."""
    pil_img = Image.fromarray(rgb_uint8)

    png_buf = io.BytesIO()
    pil_img.save(png_buf, format="PNG")
    png_bytes = png_buf.getvalue()
    png_decoded = np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGB"), dtype=np.uint8)
    png_max_err = int(np.max(np.abs(rgb_uint8.astype(np.int16) - png_decoded.astype(np.int16))))

    # Binary PPM P6 header & exact payload
    h, w = rgb_uint8.shape[:2]
    ppm_bytes = f"P6\n{w} {h}\n255\n".encode("ascii") + np.ascontiguousarray(rgb_uint8).tobytes()

    jpg_buf = io.BytesIO()
    pil_img.save(jpg_buf, format="JPEG", quality=jpeg_quality)
    jpg_bytes = jpg_buf.getvalue()
    jpg_decoded = np.asarray(Image.open(io.BytesIO(jpg_bytes)).convert("RGB"), dtype=np.uint8)
    mse = float(np.mean((rgb_uint8.astype(np.float64) - jpg_decoded.astype(np.float64)) ** 2))
    psnr_db = 10.0 * math.log10((255.0**2) / max(mse, 1e-12))

    return {
        "png_magic_valid": png_bytes.startswith(b"\x89PNG\r\n\x1a\n"),
        "png_bytes_len": len(png_bytes),
        "png_max_abs_err": png_max_err,
        "ppm_p6_magic_valid": ppm_bytes.startswith(b"P6\n"),
        "ppm_p6_bytes_len": len(ppm_bytes),
        "jpeg_bytes_len": len(jpg_bytes),
        "jpeg_psnr_db": round(psnr_db, 2),
        "jpeg_compression_vs_ppm": round(len(ppm_bytes) / max(len(jpg_bytes), 1), 2),
    }


def run_pixel_formats_lab(config: PixelFormatsConfig | None = None) -> dict[str, Any]:
    """Run all Station 01 deterministic vision format & pixel-operation benchmarks."""
    cfg = config or PixelFormatsConfig()
    rgb_scene, target_box = make_inspection_scene(height=cfg.height, width=cfg.width, seed=cfg.seed)
    layout = analyze_layout_and_channel_swap(rgb_scene)
    exif = simulate_exif_orientation_killer(rgb_scene, target_box, jpeg_quality=cfg.jpeg_quality)
    gamma = benchmark_srgb_vs_linear_blending()
    color_clahe = benchmark_colorspaces_and_clahe(
        rgb_scene, clip_limit=cfg.clahe_clip_limit, tile_grid_size=cfg.clahe_grid_size
    )
    codecs = benchmark_lossless_vs_lossy_codecs(rgb_scene, jpeg_quality=70)

    return {
        "config": cfg,
        "rgb_scene": rgb_scene,
        "target_box_xyxy": target_box,
        "layout": layout,
        "exif": exif,
        "gamma": gamma,
        "color_clahe": color_clahe,
        "codecs": codecs,
    }


def plot_pixel_format_diagnostics(report: dict[str, Any], out_path: Path | None = None):
    """Render a 2x3 visual diagnostic grid for BGR swap, EXIF tag 6, sRGB gamma, and CLAHE."""
    if out_path is not None:
        matplotlib.use("Agg", force=False)
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    rgb_scene = report["rgb_scene"]
    bgr_swapped = report["layout"]["bgr_uint8"]
    exif = report["exif"]
    gamma = report["gamma"]
    cc = report["color_clahe"]

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6), dpi=110)

    # 1. True RGB vs BGR-swapped bug
    axes[0, 0].imshow(rgb_scene)
    axes[0, 0].set_title("1. True RGB (Pillow / PyTorch)")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(bgr_swapped)
    axes[0, 1].set_title(f"2. Silent BGR Swap Bug (MAE={report['layout']['bgr_swap_pixel_mae']:.1f})")
    axes[0, 1].axis("off")

    # 3. EXIF Orientation Tag 6 naive vs fixed
    axes[0, 2].imshow(exif["naive_rgb"])
    x1, y1, x2, y2 = exif["true_box_xyxy"]
    axes[0, 2].add_patch(
        patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor="yellow", facecolor="none", linestyle="--")
    )
    axes[0, 2].set_title(f"3. Naive EXIF Tag=6 Load (IoU={exif['naive_bbox_iou']:.2f})")
    axes[0, 2].axis("off")

    axes[1, 0].imshow(exif["fixed_rgb"])
    fx1, fy1, fx2, fy2 = exif["fixed_detected_box_xyxy"]
    axes[1, 0].add_patch(
        patches.Rectangle((fx1, fy1), fx2 - fx1, fy2 - fy1, linewidth=2, edgecolor="lime", facecolor="none")
    )
    axes[1, 0].set_title(f"4. PIL exif_transpose Fixed (IoU={exif['fixed_bbox_iou']:.2f})")
    axes[1, 0].axis("off")

    # 5. sRGB Gamma curve + 50/50 midtone blend proof
    xs = np.linspace(0.0, 1.0, 200)
    axes[1, 1].plot(xs, srgb_to_linear(xs), label="sRGB -> Linear (IEC 61966-2-1)", color="#1f77b4", lw=2)
    axes[1, 1].plot(xs, xs, "--", label="Identity (Linear)", color="gray", lw=1)
    axes[1, 1].scatter(
        [gamma["naive_srgb_50_50"], gamma["linear_correct_srgb_50_50"]],
        [gamma["naive_physical_luminance"], gamma["linear_physical_luminance"]],
        color=["#d62728", "#2ca02c"],
        zorder=5,
        s=55,
    )
    axes[1, 1].annotate(
        f"Naive sRGB 0.50\n(lum={gamma['naive_physical_luminance']:.2f})",
        xy=(gamma["naive_srgb_50_50"], gamma["naive_physical_luminance"]),
        xytext=(0.12, 0.42),
        arrowprops={"arrowstyle": "->", "color": "#d62728"},
        fontsize=8,
    )
    axes[1, 1].annotate(
        f"Linear 50% -> sRGB {gamma['linear_correct_srgb_50_50']:.2f}",
        xy=(gamma["linear_correct_srgb_50_50"], gamma["linear_physical_luminance"]),
        xytext=(0.35, 0.78),
        arrowprops={"arrowstyle": "->", "color": "#2ca02c"},
        fontsize=8,
    )
    axes[1, 1].set_title("5. sRGB Gamma vs Linear-Light 50/50 Blend")
    axes[1, 1].set_xlabel("Encoded sRGB")
    axes[1, 1].set_ylabel("Physical Luminance")
    axes[1, 1].grid(alpha=0.3)
    axes[1, 1].legend(fontsize=7.5, loc="upper left")

    # 6. Low-contrast raw vs CLAHE side-by-side strip
    divider = np.full((cc["low_contrast_gray"].shape[0], 3), 255, dtype=np.uint8)
    split_w = cc["low_contrast_gray"].shape[1] // 2
    comp_strip = np.hstack([cc["low_contrast_gray"][:, :split_w], divider, cc["clahe_gray"][:, split_w:]])
    axes[1, 2].imshow(comp_strip, cmap="gray", vmin=0, vmax=255)
    axes[1, 2].set_title(f"6. Raw (left) vs CLAHE (right) — {cc['clahe_contrast_gain']:.1f}x Std Gain")
    axes[1, 2].axis("off")

    fig.suptitle("Track 06 / Station 01 — Image Formats, EXIF Orientation, sRGB Gamma & CLAHE", fontsize=12)
    fig.tight_layout()

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, format="png", bbox_inches="tight")
        plt.close(fig)
    return fig


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Track 06 / Station 01 image formats & pixel operations lab.")
    parser.add_argument("--out", type=Path, default=None, help="Optional PNG path to save diagnostic grid.")
    args = parser.parse_args()

    report = run_pixel_formats_lab()
    layout = report["layout"]
    exif = report["exif"]
    gamma = report["gamma"]
    cc = report["color_clahe"]
    codecs = report["codecs"]

    print("=== Track 06 / Station 01: Image Formats & Pixel Operations ===")
    print(
        f"Layouts: HWC={layout['hwc_shape']} -> PyTorch BCHW={layout['bchw_shape']} ({layout['tensor_dtype']}), "
        f"contiguous={layout['final_tensor_contiguous']}, roundtrip_err={layout['roundtrip_max_abs_err']}, "
        f"BGR-swap MAE={layout['bgr_swap_pixel_mae']:.2f}"
    )
    print(
        f"EXIF Tag {exif['embedded_exif_tag']}: naive shape={exif['naive_shape_hw']} (IoU={exif['naive_bbox_iou']:.3f}) "
        f"-> exif_transpose shape={exif['fixed_shape_hw']} (IoU={exif['fixed_bbox_iou']:.3f})"
    )
    print(
        f"sRGB Gamma: naive 50/50 -> physical lum={gamma['naive_physical_luminance']:.4f} "
        f"(-{gamma['naive_luminance_drop_pct']:.1f}% dark!) vs linear-light sRGB={gamma['linear_correct_srgb_50_50']:.4f}"
    )
    print(
        f"Illumination & CLAHE: RGB drift={cc['rgb_shadow_drift_norm']:.4f} vs HSV Hue drift={cc['hsv_hue_drift_norm']:.4f}; "
        f"CLAHE std {cc['low_contrast_std']:.1f} -> {cc['clahe_std']:.1f} ({cc['clahe_contrast_gain']:.2f}x gain)"
    )
    print(
        f"Codecs: PNG lossless err={codecs['png_max_abs_err']} ({codecs['png_bytes_len']}B), "
        f"JPEG q=70 PSNR={codecs['jpeg_psnr_db']:.2f}dB ({codecs['jpeg_bytes_len']}B)"
    )

    if args.out is not None:
        plot_pixel_format_diagnostics(report, out_path=args.out)
        print(f"Saved diagnostic PNG to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
