"""Track 06 / Station 03: Target-Synchronized Augmentation (transforms.v2), L2-Hys HOG & Perceptual Hash Leakage Audit.

Real CPU-only computer vision feature extraction and data-pipeline engineering using
`torchvision.transforms.v2` (`tv_tensors`), `torch`, headless `cv2`, `Pillow`, and `NumPy`:
  1. Target-synchronized geometric & photometric augmentation (`tv_tensors.Image`,
     `tv_tensors.BoundingBoxes`, `tv_tensors.Mask`) proving quantitatively how image-only
     legacy transforms silently destroy box/mask IoU while `transforms.v2` keeps targets aligned.
  2. True 2x2 overlapping-block L2-Hys normalized HOG (fixing the legacy 1x1 cell bug)
     cross-validated against `cv2.HOGDescriptor`, paired with binary `cv2.ORB_create`
     keypoint matching.
  3. Visual Dataset Leakage Detector: 64-bit `dHash` & DCT-based `pHash` (`cv2.dct`) with
     Hamming-distance connected-component clustering and camera-burst group split audit.
"""

from __future__ import annotations

import argparse
import io
import math
import os
from collections import defaultdict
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
from PIL import Image, ImageDraw
from torchvision import tv_tensors
from torchvision.transforms import v2

cv2.setNumThreads(1)
torch.set_num_threads(1)


@dataclass(frozen=True)
class FeatureAugConfig:
    """Deterministic configuration for Track 06 / Station 03."""

    seed: int = 42
    canvas_h: int = 128
    canvas_w: int = 160
    hog_size: int = 64
    phash_threshold: int = 10


def _mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = mask_a.astype(bool)
    b = mask_b.astype(bool)
    inter = int(np.sum(a & b))
    union = int(np.sum(a | b))
    return float(inter / union) if union > 0 else 1.0


def _box_iou_xyxy(box_a: np.ndarray, box_b: np.ndarray) -> float:
    ix1, iy1 = max(float(box_a[0]), float(box_b[0])), max(float(box_a[1]), float(box_b[1]))
    ix2, iy2 = min(float(box_a[2]), float(box_b[2])), min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def _bbox_from_binary_mask(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return np.array([float(xs.min()), float(ys.min()), float(xs.max()) + 1.0, float(ys.max()) + 1.0], dtype=np.float32)


def make_synthetic_detection_sample(
    height: int = 128, width: int = 160
) -> tuple[tv_tensors.Image, tv_tensors.BoundingBoxes, tv_tensors.Mask]:
    """Build a synthetic RGB inspection scene with two asymmetric objects, exact masks, and XYXY boxes."""
    img = np.full((height, width, 3), 232, dtype=np.uint8)
    mask = np.zeros((2, height, width), dtype=np.uint8)

    # Object 0 (asymmetric top-left crimson rectangle)
    x1_a, y1_a, x2_a, y2_a = 14, 18, 56, 66
    img[y1_a:y2_a, x1_a:x2_a] = (224, 34, 38)
    mask[0, y1_a:y2_a, x1_a:x2_a] = 1

    # Object 1 (asymmetric bottom-left-center emerald circle/block)
    x1_b, y1_b, x2_b, y2_b = 26, 78, 72, 114
    img[y1_b:y2_b, x1_b:x2_b] = (28, 176, 76)
    mask[1, y1_b:y2_b, x1_b:x2_b] = 1

    tv_img = tv_tensors.Image(torch.from_numpy(img).permute(2, 0, 1).contiguous())
    tv_boxes = tv_tensors.BoundingBoxes(
        torch.tensor([[x1_a, y1_a, x2_a, y2_a], [x1_b, y1_b, x2_b, y2_b]], dtype=torch.float32),
        format="XYXY",
        canvas_size=(height, width),
    )
    tv_mask = tv_tensors.Mask(torch.from_numpy(mask))
    return tv_img, tv_boxes, tv_mask


def _extract_object_masks_from_rgb(rgb_uint8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Recover object 0 (red) and object 1 (green) masks directly from transformed image pixels."""
    r = rgb_uint8[:, :, 0].astype(np.int16)
    g = rgb_uint8[:, :, 1].astype(np.int16)
    b = rgb_uint8[:, :, 2].astype(np.int16)
    m_red = ((r - g) > 70) & ((r - b) > 70)
    m_green = ((g - r) > 55) & ((g - b) > 35)
    return m_red.astype(np.uint8), m_green.astype(np.uint8)


def benchmark_synchronized_augmentation(seed: int = 42, height: int = 128, width: int = 160) -> dict[str, Any]:
    """Prove image-only legacy transforms corrupt box/mask IoU while torchvision.transforms.v2 preserves alignment."""
    tv_img, tv_boxes, tv_mask = make_synthetic_detection_sample(height=height, width=width)

    # 1. Deterministic Horizontal Flip comparison (legacy image-only bug vs synchronized v2)
    flip_only = v2.RandomHorizontalFlip(p=1.0)
    flipped_img_only = flip_only(tv_img)
    flipped_rgb_only = flipped_img_only.permute(1, 2, 0).numpy()
    true_m0_flip, true_m1_flip = _extract_object_masks_from_rgb(flipped_rgb_only)
    true_b0_flip = _bbox_from_binary_mask(true_m0_flip)
    true_b1_flip = _bbox_from_binary_mask(true_m1_flip)

    stale_boxes = tv_boxes.numpy()
    stale_masks = tv_mask.numpy()
    stale_flip_box_iou = 0.5 * (_box_iou_xyxy(stale_boxes[0], true_b0_flip) + _box_iou_xyxy(stale_boxes[1], true_b1_flip))
    stale_flip_mask_iou = 0.5 * (_mask_iou(stale_masks[0], true_m0_flip) + _mask_iou(stale_masks[1], true_m1_flip))

    sync_img_f, sync_boxes_f, sync_mask_f = flip_only(tv_img, tv_boxes, tv_mask)
    sync_flip_box_iou = 0.5 * (
        _box_iou_xyxy(sync_boxes_f[0].numpy(), true_b0_flip) + _box_iou_xyxy(sync_boxes_f[1].numpy(), true_b1_flip)
    )
    sync_flip_mask_iou = 0.5 * (
        _mask_iou(sync_mask_f[0].numpy(), true_m0_flip) + _mask_iou(sync_mask_f[1].numpy(), true_m1_flip)
    )

    # 2. Full geometric + photometric transforms.v2 pipeline (Flip + Affine + ColorJitter)
    torch.manual_seed(seed)
    joint_pipeline = v2.Compose(
        [
            v2.RandomHorizontalFlip(p=1.0),
            v2.RandomAffine(
                degrees=(-12.0, 12.0),
                translate=(0.06, 0.06),
                scale=(0.92, 1.08),
                fill={tv_tensors.Image: 232, tv_tensors.Mask: 0},
            ),
            v2.ColorJitter(brightness=0.15, contrast=0.15),
        ]
    )
    aug_img, aug_boxes, aug_mask = joint_pipeline(tv_img, tv_boxes, tv_mask)
    aug_rgb = aug_img.permute(1, 2, 0).numpy()
    rec_m0, rec_m1 = _extract_object_masks_from_rgb(aug_rgb)
    rec_b0, rec_b1 = _bbox_from_binary_mask(rec_m0), _bbox_from_binary_mask(rec_m1)

    joint_mask_iou = 0.5 * (_mask_iou(aug_mask[0].numpy(), rec_m0) + _mask_iou(aug_mask[1].numpy(), rec_m1))
    joint_box_iou = 0.5 * (_box_iou_xyxy(aug_boxes[0].numpy(), rec_b0) + _box_iou_xyxy(aug_boxes[1].numpy(), rec_b1))

    # Verify RandomResizedCrop keeps sanitized boxes strictly inside canvas using standard target dict
    torch.manual_seed(seed + 1)
    rrc_pipeline = v2.Compose(
        [
            v2.RandomResizedCrop(size=(height, width), scale=(0.65, 1.0), ratio=(1.0, 1.4), antialias=True),
            v2.SanitizeBoundingBoxes(min_size=1.0),
        ]
    )
    target_dict = {"boxes": tv_boxes, "masks": tv_mask, "labels": torch.tensor([1, 2], dtype=torch.int64)}
    _rrc_img, rrc_target = rrc_pipeline(tv_img, target_dict)
    rrc_boxes_np = rrc_target["boxes"].numpy()
    boxes_in_bounds = bool(
        np.all(rrc_boxes_np[:, 0] >= 0.0)
        and np.all(rrc_boxes_np[:, 1] >= 0.0)
        and np.all(rrc_boxes_np[:, 2] <= float(width))
        and np.all(rrc_boxes_np[:, 3] <= float(height))
    )

    return {
        "stale_flip_box_iou": round(stale_flip_box_iou, 4),
        "stale_flip_mask_iou": round(stale_flip_mask_iou, 4),
        "sync_flip_box_iou": round(sync_flip_box_iou, 4),
        "sync_flip_mask_iou": round(sync_flip_mask_iou, 4),
        "joint_affine_box_iou": round(joint_box_iou, 4),
        "joint_affine_mask_iou": round(joint_mask_iou, 4),
        "rrc_boxes_in_bounds": boxes_in_bounds,
        "rrc_surviving_boxes": int(rrc_boxes_np.shape[0]),
        "orig_rgb": tv_img.permute(1, 2, 0).numpy(),
        "stale_boxes": stale_boxes,
        "aug_rgb": aug_rgb,
        "aug_boxes": aug_boxes.numpy(),
        "aug_mask": aug_mask.numpy(),
        "flipped_rgb_only": flipped_rgb_only,
    }


def compute_hog_l2hys_blocks(
    gray_u8: np.ndarray,
    cell_size: int = 8,
    block_cells: int = 2,
    nbins: int = 9,
    clip_val: float = 0.2,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute true 2x2 overlapping-block L2-Hys normalized HOG descriptor (Dalal-Triggs 2005).

    Fixes the legacy 1x1 isolated cell normalization bug by grouping overlapping 2x2 cell blocks,
    normalizing each 36-D block via L2, clipping at 0.2 (Hys), and renormalizing.
    """
    img = gray_u8.astype(np.float32)
    h, w = img.shape
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=1)
    mag = np.hypot(gx, gy)
    ang = np.mod(np.degrees(np.arctan2(gy, gx)), 180.0)

    n_cells_y = h // cell_size
    n_cells_x = w // cell_size
    cell_hist = np.zeros((n_cells_y, n_cells_x, nbins), dtype=np.float32)

    bin_width = 180.0 / nbins
    bin_float = ang / bin_width
    bin_low = np.floor(bin_float).astype(np.int32) % nbins
    bin_high = (bin_low + 1) % nbins
    w_high = bin_float - np.floor(bin_float)
    w_low = 1.0 - w_high

    for cy in range(n_cells_y):
        y0, y1 = cy * cell_size, (cy + 1) * cell_size
        for cx in range(n_cells_x):
            x0, x1 = cx * cell_size, (cx + 1) * cell_size
            m_cell = mag[y0:y1, x0:x1].ravel()
            bl = bin_low[y0:y1, x0:x1].ravel()
            bh = bin_high[y0:y1, x0:x1].ravel()
            wl = w_low[y0:y1, x0:x1].ravel()
            wh = w_high[y0:y1, x0:x1].ravel()
            np.add.at(cell_hist[cy, cx], bl, m_cell * wl)
            np.add.at(cell_hist[cy, cx], bh, m_cell * wh)

    # Overlapping (block_cells x block_cells) L2-Hys block normalization (stride = 1 cell)
    blocks: list[np.ndarray] = []
    for by in range(n_cells_y - block_cells + 1):
        for bx in range(n_cells_x - block_cells + 1):
            v = cell_hist[by : by + block_cells, bx : bx + block_cells, :].ravel()
            v = v / math.sqrt(float(np.dot(v, v)) + eps * eps)
            v = np.minimum(v, clip_val)
            v = v / math.sqrt(float(np.dot(v, v)) + eps * eps)
            blocks.append(v)
    return np.concatenate(blocks, axis=0), mag


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 1e-12 else 0.0


def _make_pattern_gray(kind: str, size: int = 64) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size]
    if kind == "vertical":
        pat = (((xx // 8) % 2) * 190 + 30).astype(np.uint8)
    elif kind == "horizontal":
        pat = (((yy // 8) % 2) * 190 + 30).astype(np.uint8)
    elif kind == "diagonal":
        pat = ((((xx + yy) // 8) % 2) * 190 + 30).astype(np.uint8)
    else:
        raise ValueError(f"Unknown pattern kind {kind!r}")
    return cv2.GaussianBlur(pat, (3, 3), 0.7)


def benchmark_hog_and_orb(hog_size: int = 64) -> dict[str, Any]:
    """Compare true 2x2 L2-Hys block HOG, cv2.HOGDescriptor, and binary ORB descriptors."""
    vert = _make_pattern_gray("vertical", size=hog_size)
    vert_dim = np.clip(vert.astype(np.float32) * 0.62, 0, 255).astype(np.uint8)
    horiz = _make_pattern_gray("horizontal", size=hog_size)
    diag = _make_pattern_gray("diagonal", size=hog_size)

    # Custom 2x2 L2-Hys block HOG
    h_vert, mag_vert = compute_hog_l2hys_blocks(vert)
    h_vert_dim, _ = compute_hog_l2hys_blocks(vert_dim)
    h_horiz, _ = compute_hog_l2hys_blocks(horiz)
    h_diag, _ = compute_hog_l2hys_blocks(diag)

    # OpenCV production HOGDescriptor with identical (64,64) window, (16,16) 2x2 block, (8,8) stride, (8,8) cell, 9 bins
    cv_hog = cv2.HOGDescriptor((hog_size, hog_size), (16, 16), (8, 8), (8, 8), 9)
    cv_vert = cv_hog.compute(vert).ravel()
    cv_vert_dim = cv_hog.compute(vert_dim).ravel()
    cv_horiz = cv_hog.compute(horiz).ravel()

    # Binary ORB descriptors on a textured scene vs brightness-shifted copy
    tex = np.zeros((160, 160), dtype=np.uint8)
    pil_t = Image.fromarray(tex)
    dr = ImageDraw.Draw(pil_t)
    for r in range(6):
        for c in range(6):
            x0, y0 = 14 + c * 22, 14 + r * 22
            if (r + c) % 2 == 0:
                dr.rectangle([x0, y0, x0 + 14, y0 + 14], fill=220)
            else:
                dr.polygon([(x0 + 7, y0), (x0 + 15, y0 + 14), (x0, y0 + 14)], fill=185)
    tex_a = np.asarray(pil_t, dtype=np.uint8)
    tex_b = np.clip(tex_a.astype(np.float32) * 0.72 + 18.0, 0, 255).astype(np.uint8)

    orb = cv2.ORB_create(nfeatures=400, fastThreshold=10)
    kp_a, des_a = orb.detectAndCompute(tex_a, None)
    kp_b, des_b = orb.detectAndCompute(tex_b, None)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    orb_matches = sorted(matcher.match(des_a, des_b), key=lambda m: m.distance)
    top_k = orb_matches[: min(40, len(orb_matches))]
    mean_hamming_top = float(np.mean([m.distance for m in top_k])) if top_k else 256.0

    return {
        "custom_hog_dim": int(h_vert.shape[0]),
        "cv2_hog_dim": int(cv_vert.shape[0]),
        "custom_cos_same_dimmed": round(_cosine_similarity(h_vert, h_vert_dim), 4),
        "custom_cos_vert_vs_horiz": round(_cosine_similarity(h_vert, h_horiz), 4),
        "custom_cos_vert_vs_diag": round(_cosine_similarity(h_vert, h_diag), 4),
        "cv2_cos_same_dimmed": round(_cosine_similarity(cv_vert, cv_vert_dim), 4),
        "cv2_cos_vert_vs_horiz": round(_cosine_similarity(cv_vert, cv_horiz), 4),
        "orb_keypoints_count": len(kp_a),
        "orb_descriptor_bytes": int(des_a.shape[1]) if des_a is not None else 0,
        "orb_matched_count": len(orb_matches),
        "orb_top_mean_hamming": round(mean_hamming_top, 2),
        "hog_grad_mag": mag_vert,
    }


def compute_dhash(img_rgb_or_gray: np.ndarray, hash_size: int = 8) -> np.ndarray:
    """Compute a 64-bit difference hash (dHash) via horizontal adjacent-pixel comparisons."""
    gray = cv2.cvtColor(img_rgb_or_gray, cv2.COLOR_RGB2GRAY) if img_rgb_or_gray.ndim == 3 else img_rgb_or_gray
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    return (resized[:, 1:] > resized[:, :-1]).ravel()


def compute_phash(img_rgb_or_gray: np.ndarray, dct_size: int = 32, hash_size: int = 8) -> np.ndarray:
    """Compute a 64-bit perceptual hash (pHash) using 2D DCT low-frequency AC coefficients (`cv2.dct`)."""
    gray = cv2.cvtColor(img_rgb_or_gray, cv2.COLOR_RGB2GRAY) if img_rgb_or_gray.ndim == 3 else img_rgb_or_gray
    small = cv2.resize(gray, (dct_size, dct_size), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct_mat = cv2.dct(small)
    low_freq = dct_mat[:hash_size, :hash_size].ravel()
    # Exclude DC component [0] when computing median so brightness offsets don't flip bits
    med = float(np.median(low_freq[1:]))
    return low_freq > med


def hamming_distance(bits_a: np.ndarray, bits_b: np.ndarray) -> int:
    """Exact bit-level Hamming distance between two boolean hash arrays."""
    return int(np.count_nonzero(bits_a != bits_b))


def _make_distinct_base_scene(scene_id: int, size: int = 128) -> np.ndarray:
    """Synthesize 4 visually distinct natural-like scenes with rich non-degenerate DCT spectra."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / float(size)
    v = yy / float(size)
    img = np.zeros((size, size, 3), dtype=np.float32)
    if scene_id == 0:
        # Horizon sunset gradient + dark foreground hill + left building block
        lum = 130.0 + 70.0 * np.cos(2.1 * math.pi * u + 0.4) * np.sin(1.4 * math.pi * v) + 45.0 * (1.0 - v)
        img[:, :, 0] = lum + 25.0
        img[:, :, 1] = lum - 5.0
        img[:, :, 2] = lum - 30.0
        img[72:, 12:58] = (34, 42, 68)
    elif scene_id == 1:
        # Radial spotlight centered bottom-left + bright top-right diagonal ridge
        dist = np.hypot(u - 0.30, v - 0.68)
        lum = 55.0 + 165.0 * np.exp(-((dist / 0.34) ** 2)) + 45.0 * np.sin(3.0 * math.pi * (u + v))
        img[:, :, 0] = lum - 10.0
        img[:, :, 1] = lum + 15.0
        img[:, :, 2] = lum + 25.0
        img[12:48, 76:118] = (210, 62, 58)
    elif scene_id == 2:
        # Diagonal wave ridges + central bright pillar + dark top-left corner
        lum = 120.0 + 68.0 * np.sin(2.6 * math.pi * u - 1.9 * math.pi * v) + 40.0 * np.cos(3.4 * math.pi * v)
        img[:, :, 0] = lum
        img[:, :, 1] = lum + 12.0
        img[:, :, 2] = lum - 18.0
        img[10:52, 10:56] = (28, 34, 44)
        img[36:118, 86:114] = (232, 224, 190)
    else:
        # Asymmetric twin-lobe Gaussian blobs + vertical warm gradient
        b1 = np.exp(-(((u - 0.72) ** 2 + (v - 0.28) ** 2) / 0.08))
        b2 = np.exp(-(((u - 0.25) ** 2 + (v - 0.75) ** 2) / 0.09))
        lum = 48.0 + 175.0 * b1 + 140.0 * b2 + 35.0 * np.cos(2.3 * math.pi * (u - 0.5 * v))
        img[:, :, 0] = lum + 20.0
        img[:, :, 1] = lum - 12.0
        img[:, :, 2] = lum + 10.0
        img[54:74, 24:108] = (32, 86, 48)
    return np.clip(img, 0, 255).astype(np.uint8)


def _make_near_duplicate_variants(base_rgb: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Produce realistic camera-burst / preprocessing near-duplicates (orig, JPEG q=65, 4% crop, brightness)."""
    h, w = base_rgb.shape[:2]

    # Variant 1: JPEG re-compression at quality 65
    buf = io.BytesIO()
    Image.fromarray(base_rgb).save(buf, format="JPEG", quality=65)
    jpg_var = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"), dtype=np.uint8)

    # Variant 2: 4% border crop & resize back
    dy, dx = max(2, int(h * 0.04)), max(2, int(w * 0.04))
    crop_var = cv2.resize(base_rgb[dy : h - dy, dx : w - dx], (w, h), interpolation=cv2.INTER_LINEAR)

    # Variant 3: Photometric brightness/contrast jitter
    bright_var = np.clip(base_rgb.astype(np.float32) * 1.15 + 12.0, 0, 255).astype(np.uint8)

    return [
        ("orig", base_rgb),
        ("jpeg65", jpg_var),
        ("crop4pct", crop_var),
        ("bright15pct", bright_var),
    ]


def benchmark_visual_leakage_detector(phash_threshold: int = 10, seed: int = 42) -> dict[str, Any]:
    """Catch near-duplicate train/val camera-burst leakage via DCT pHash + dHash clustering."""
    images: list[np.ndarray] = []
    group_ids: list[int] = []
    labels: list[str] = []

    for gid in range(4):
        base = _make_distinct_base_scene(gid, size=128)
        for vname, var_img in _make_near_duplicate_variants(base):
            images.append(var_img)
            group_ids.append(gid)
            labels.append(f"G{gid}_{vname}")

    n = len(images)
    phashes = [compute_phash(im) for im in images]
    dhashes = [compute_dhash(im) for im in images]

    p_dist = np.zeros((n, n), dtype=np.int32)
    d_dist = np.zeros((n, n), dtype=np.int32)
    same_group_p: list[int] = []
    diff_group_p: list[int] = []
    same_group_d: list[int] = []
    diff_group_d: list[int] = []

    for i in range(n):
        for j in range(i + 1, n):
            dp = hamming_distance(phashes[i], phashes[j])
            dd = hamming_distance(dhashes[i], dhashes[j])
            p_dist[i, j] = p_dist[j, i] = dp
            d_dist[i, j] = d_dist[j, i] = dd
            if group_ids[i] == group_ids[j]:
                same_group_p.append(dp)
                same_group_d.append(dd)
            else:
                diff_group_p.append(dp)
                diff_group_d.append(dd)

    # Evaluate binary duplicate-detection precision & recall at phash_threshold
    tp = sum(1 for d in same_group_p if d <= phash_threshold)
    fn = sum(1 for d in same_group_p if d > phash_threshold)
    fp = sum(1 for d in diff_group_p if d <= phash_threshold)
    precision = float(tp / max(tp + fp, 1))
    recall = float(tp / max(tp + fn, 1))

    # Connected-component clustering via Union-Find on pHash <= phash_threshold
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            if p_dist[i, j] <= phash_threshold:
                ra, rb = _find(i), _find(j)
                if ra != rb:
                    parent[rb] = ra

    clusters: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        clusters[_find(i)].append(i)

    # Naive random 75/25 split vs cluster-grouped 75/25 split
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    naive_train, naive_val = set(perm[:12].tolist()), set(perm[12:].tolist())
    naive_leak_pairs = sum(
        1 for i in naive_train for j in naive_val if group_ids[i] == group_ids[j]
    )

    cluster_list = sorted(clusters.values(), key=lambda c: c[0])
    grouped_train = {idx for c in cluster_list[:3] for idx in c}
    grouped_val = {idx for c in cluster_list[3:] for idx in c}
    grouped_leak_pairs = sum(
        1 for i in grouped_train for j in grouped_val if group_ids[i] == group_ids[j]
    )

    return {
        "total_images": n,
        "true_burst_groups": 4,
        "discovered_phash_clusters": len(clusters),
        "phash_threshold": phash_threshold,
        "max_intra_group_phash": max(same_group_p),
        "min_inter_group_phash": min(diff_group_p),
        "max_intra_group_dhash": max(same_group_d),
        "min_inter_group_dhash": min(diff_group_d),
        "phash_precision": round(precision, 4),
        "phash_recall": round(recall, 4),
        "naive_split_leak_pairs": naive_leak_pairs,
        "grouped_split_leak_pairs": grouped_leak_pairs,
        "phash_dist_matrix": p_dist,
        "labels": labels,
    }


def run_features_augmentation_lab(config: FeatureAugConfig | None = None) -> dict[str, Any]:
    """Run all Station 03 augmentation, HOG/ORB, and perceptual-hash leakage benchmarks."""
    cfg = config or FeatureAugConfig()
    aug = benchmark_synchronized_augmentation(seed=cfg.seed, height=cfg.canvas_h, width=cfg.canvas_w)
    hog_orb = benchmark_hog_and_orb(hog_size=cfg.hog_size)
    leakage = benchmark_visual_leakage_detector(phash_threshold=cfg.phash_threshold, seed=cfg.seed)
    return {
        "config": cfg,
        "augmentation": aug,
        "hog_orb": hog_orb,
        "leakage": leakage,
    }


def plot_feature_augmentation_diagnostics(report: dict[str, Any], out_path: Path | None = None):
    """Render a 1x3 visual diagnostic grid: transforms.v2 sync overlay, HOG gradients, pHash matrix."""
    if out_path is not None:
        matplotlib.use("Agg", force=False)
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    aug = report["augmentation"]
    hog = report["hog_orb"]
    lk = report["leakage"]

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4), dpi=110)

    # 1. Synchronized transforms.v2 overlay (Image + Mask tint + BoundingBoxes) vs stale box
    vis = aug["aug_rgb"].astype(np.float32)
    mask_union = (aug["aug_mask"][0] > 0) | (aug["aug_mask"][1] > 0)
    vis[mask_union] = 0.65 * vis[mask_union] + 0.35 * np.array([255.0, 255.0, 0.0])
    axes[0].imshow(np.clip(vis, 0, 255).astype(np.uint8))
    for bx1, by1, bx2, by2 in aug["aug_boxes"]:
        axes[0].add_patch(
            patches.Rectangle((bx1, by1), bx2 - bx1, by2 - by1, lw=2.2, edgecolor="lime", facecolor="none")
        )
    for bx1, by1, bx2, by2 in aug["stale_boxes"]:
        axes[0].add_patch(
            patches.Rectangle(
                (bx1, by1), bx2 - bx1, by2 - by1, lw=1.4, edgecolor="red", facecolor="none", linestyle="--"
            )
        )
    axes[0].set_title(
        f"1. transforms.v2 Sync (green, IoU={aug['joint_affine_mask_iou']:.2f})\nvs Stale Legacy Box (red dashed)"
    )
    axes[0].axis("off")

    # 2. HOG gradient magnitude map + cosine invariance summary
    im_hog = axes[1].imshow(hog["hog_grad_mag"], cmap="inferno")
    axes[1].set_title(
        f"2. 2x2 L2-Hys HOG ({hog['custom_hog_dim']}-D)\n"
        f"Dimmed cos={hog['custom_cos_same_dimmed']:.3f} vs Horiz={hog['custom_cos_vert_vs_horiz']:.3f}"
    )
    axes[1].axis("off")
    fig.colorbar(im_hog, ax=axes[1], fraction=0.046, pad=0.04)

    # 3. 16x16 pHash Hamming distance matrix showing 4 camera-burst blocks
    im_mat = axes[2].imshow(lk["phash_dist_matrix"], cmap="viridis", vmin=0, vmax=32)
    axes[2].set_title(
        f"3. DCT pHash Hamming Matrix (16x16)\n"
        f"Intra<={lk['max_intra_group_phash']} vs Inter>={lk['min_inter_group_phash']} (Leak: {lk['naive_split_leak_pairs']}->0)"
    )
    axes[2].set_xticks([1.5, 5.5, 9.5, 13.5])
    axes[2].set_xticklabels(["G0", "G1", "G2", "G3"])
    axes[2].set_yticks([1.5, 5.5, 9.5, 13.5])
    axes[2].set_yticklabels(["G0", "G1", "G2", "G3"])
    fig.colorbar(im_mat, ax=axes[2], fraction=0.046, pad=0.04)

    fig.suptitle(
        "Track 06 / Station 03 — transforms.v2 Synchronization, 2x2 L2-Hys HOG & pHash Leakage Audit", fontsize=12
    )
    fig.tight_layout()

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, format="png", bbox_inches="tight")
        plt.close(fig)
    return fig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Track 06 / Station 03 features & augmentation lab.")
    parser.add_argument("--out", type=Path, default=None, help="Optional PNG path to save diagnostic grid.")
    args = parser.parse_args(argv)

    report = run_features_augmentation_lab()
    aug = report["augmentation"]
    hog = report["hog_orb"]
    lk = report["leakage"]

    print("=== Track 06 / Station 03: Feature Extraction & Augmentation ===")
    print(
        f"transforms.v2 Sync: Stale flip IoU={aug['stale_flip_box_iou']:.3f} -> "
        f"Sync flip IoU={aug['sync_flip_box_iou']:.3f}; "
        f"Full Affine+Jitter mask IoU={aug['joint_affine_mask_iou']:.3f}, RRC in-bounds={aug['rrc_boxes_in_bounds']}"
    )
    print(
        f"2x2 L2-Hys HOG ({hog['custom_hog_dim']}-D == cv2 {hog['cv2_hog_dim']}-D): "
        f"dimmed cos={hog['custom_cos_same_dimmed']:.4f}, vert-vs-horiz={hog['custom_cos_vert_vs_horiz']:.4f}; "
        f"ORB matches={hog['orb_matched_count']} (top mean Hamming={hog['orb_top_mean_hamming']:.1f})"
    )
    print(
        f"pHash Leakage Audit: clusters={lk['discovered_phash_clusters']}/{lk['true_burst_groups']}, "
        f"intra<={lk['max_intra_group_phash']} vs inter>={lk['min_inter_group_phash']}, "
        f"P={lk['phash_precision']:.2f}/R={lk['phash_recall']:.2f}, "
        f"split leak pairs {lk['naive_split_leak_pairs']} -> {lk['grouped_split_leak_pairs']}"
    )

    if args.out is not None:
        plot_feature_augmentation_diagnostics(report, out_path=args.out)
        print(f"Saved diagnostic PNG to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
