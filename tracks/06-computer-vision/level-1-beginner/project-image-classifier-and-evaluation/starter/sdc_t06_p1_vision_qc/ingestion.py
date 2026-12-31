"""EXIF-safe ingestion, debiased RGB inspection dataset, anti-shortcut & DCT pHash leakage gates."""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import cv2
import numpy as np
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .schemas import ExifAuditResult, LeakageAuditReport

cv2.setNumThreads(1)

CLASS_NAMES: tuple[str, ...] = ("ok_ring", "crack_slash", "pin_grid", "notch_frame")


def load_exif_safe_rgb(source: Path | bytes | io.BytesIO) -> np.ndarray:
    """Load an image via Pillow with ``ImageOps.exif_transpose`` and return RGB ``uint8`` array."""
    buf: Any = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source
    with Image.open(buf) as raw_img:
        fixed = ImageOps.exif_transpose(raw_img).convert("RGB")
        return np.asarray(fixed, dtype=np.uint8)


def verify_exif_tag6_roundtrip() -> ExifAuditResult:
    """Synthesize an in-memory JPEG with EXIF Orientation Tag 6 (90 deg CW) and verify transpose fix."""
    # Non-square 48x32 stored canvas whose true upright geometry is 32x48 after Tag-6 transpose
    stored = np.zeros((32, 48, 3), dtype=np.uint8)
    stored[:, :16, 0] = 220
    stored[:, 16:32, 1] = 200
    stored[:, 32:, 2] = 230

    pil_img = Image.fromarray(stored)
    exif = pil_img.getexif()
    exif[274] = 6  # Orientation = Rotate 90 CW
    stream = io.BytesIO()
    pil_img.save(stream, format="JPEG", quality=92, exif=exif.tobytes())
    jpeg_bytes = stream.getvalue()

    with Image.open(io.BytesIO(jpeg_bytes)) as raw_open:
        raw_arr = np.asarray(raw_open.convert("RGB"), dtype=np.uint8)
    fixed_arr = load_exif_safe_rgb(jpeg_bytes)

    return ExifAuditResult(
        raw_shape=(int(raw_arr.shape[0]), int(raw_arr.shape[1])),
        transposed_shape=(int(fixed_arr.shape[0]), int(fixed_arr.shape[1])),
        exif_tag6_fixed=(raw_arr.shape[:2] == (32, 48) and fixed_arr.shape[:2] == (48, 32)),
    )


def _render_debiased_qc_part(
    class_idx: int,
    rng: np.random.Generator,
    image_size: int = 48,
) -> tuple[np.ndarray, np.ndarray]:
    """Render a 48x48 RGB inspection part with strictly class-independent illumination & color tint.

    Unlike the legacy starter (which mapped each class to a fixed RGB color), both the
    background RGB tint, illumination gradient, and foreground material shade are sampled
    from identical distributions across all 4 classes — leaving pure geometry as the signal!
    """
    h = w = image_size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Strictly class-independent RGB background palette + directional lighting gradient
    bg_rgb = rng.uniform(45.0, 130.0, size=(1, 1, 3)).astype(np.float32)
    gx = rng.uniform(-24.0, 24.0) * (xx / w - 0.5)
    gy = rng.uniform(-24.0, 24.0) * (yy / h - 0.5)
    # Add low-frequency randomized texture waves so distinct samples never share identical pHash
    phase_x = float(rng.uniform(0.0, 2.0 * np.pi))
    phase_y = float(rng.uniform(0.0, 2.0 * np.pi))
    freq_x = float(rng.uniform(1.0, 3.0))
    freq_y = float(rng.uniform(1.0, 3.0))
    tex = 10.0 * np.sin(2.0 * np.pi * freq_x * xx / w + phase_x) * np.cos(2.0 * np.pi * freq_y * yy / h + phase_y)
    canvas = np.clip(bg_rgb + (gx + gy + tex)[..., None], 15.0, 215.0).astype(np.uint8)

    fg_mask = np.zeros((h, w), dtype=np.uint8)
    cx = w // 2 + int(rng.integers(-5, 6))
    cy = h // 2 + int(rng.integers(-5, 6))
    scale = float(rng.uniform(0.84, 1.12))

    # High-contrast class-independent metallic foreground shade (background RGB stays fully randomized)
    fg_arr = rng.uniform(195.0, 245.0, size=3)
    fg_col = (int(fg_arr[0]), int(fg_arr[1]), int(fg_arr[2]))
    bg_center = tuple(int(np.clip(v * 0.6, 15, 95)) for v in canvas[cy, cx])

    if class_idx == 0:
        # ok_ring: circular washer with hollow interior
        r_out = int(round(13 * scale))
        r_in = int(round(7 * scale))
        cv2.circle(canvas, (cx, cy), r_out, fg_col, -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), r_in, bg_center, -1, lineType=cv2.LINE_AA)
        cv2.circle(fg_mask, (cx, cy), r_out, 1, -1)
    elif class_idx == 1:
        # crack_slash: sharp diagonal fracture bar across inspection zone
        half = int(round(14 * scale))
        flip = 1 if int(rng.integers(0, 2)) == 0 else -1
        p1 = (cx - half, cy - flip * half)
        p2 = (cx + half, cy + flip * half)
        cv2.line(canvas, p1, p2, fg_col, thickness=5, lineType=cv2.LINE_AA)
        cv2.line(fg_mask, p1, p2, 1, thickness=7)
    elif class_idx == 2:
        # pin_grid: 2x2 symmetric IC pin array (4 distinct circular pads)
        off = int(round(7 * scale))
        pr = max(3, int(round(4.0 * scale)))
        for dx in (-off, off):
            for dy in (-off, off):
                cv2.circle(canvas, (cx + dx, cy + dy), pr, fg_col, -1, lineType=cv2.LINE_AA)
                cv2.circle(fg_mask, (cx + dx, cy + dy), pr + 1, 1, -1)
    else:
        # notch_frame: rectangular hollow frame with a top-right corner notch
        half = int(round(12 * scale))
        cv2.rectangle(canvas, (cx - half, cy - half), (cx + half, cy + half), fg_col, thickness=4, lineType=cv2.LINE_AA)
        cv2.rectangle(canvas, (cx + 2, cy - half - 2), (cx + half + 2, cy - 2), bg_center, thickness=-1)
        cv2.rectangle(fg_mask, (cx - half, cy - half), (cx + half, cy + half), 1, thickness=-1)

    noise = rng.normal(0.0, 6.0, size=canvas.shape).astype(np.float32)
    rgb = np.clip(canvas.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)
    return rgb, fg_mask


def generate_debiased_inspection_dataset(
    n_train_per_class: int = 48,
    n_val_per_class: int = 20,
    n_test_per_class: int = 24,
    *,
    image_size: int = 48,
    seed: int = 42,
) -> dict[str, dict[str, np.ndarray]]:
    """Generate group-isolated train/val/test RGB inspection splits with zero color shortcut."""
    splits: dict[str, dict[str, np.ndarray]] = {}
    spec = (
        ("train", n_train_per_class, seed + 1),
        ("val", n_val_per_class, seed + 201),
        ("test", n_test_per_class, seed + 401),
    )
    for split_name, n_per, sp_seed in spec:
        rng = np.random.default_rng(sp_seed)
        imgs: list[np.ndarray] = []
        masks: list[np.ndarray] = []
        labels: list[int] = []
        for cls_idx in range(len(CLASS_NAMES)):
            for _ in range(n_per):
                rgb, fg = _render_debiased_qc_part(cls_idx, rng, image_size=image_size)
                imgs.append(rgb)
                masks.append(fg)
                labels.append(cls_idx)
        perm = rng.permutation(len(labels))
        splits[split_name] = {
            "images": np.stack(imgs, axis=0)[perm],
            "fg_masks": np.stack(masks, axis=0)[perm],
            "labels": np.asarray(labels, dtype=np.int64)[perm],
        }
    return splits


def compute_phash_64(rgb_uint8: np.ndarray) -> np.ndarray:
    """Compute a 64-bit DCT perceptual hash (``pHash``) via ``cv2.dct`` excluding the DC component."""
    gray = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct_full = cv2.dct(resized)
    low_freq = dct_full[:8, :8].ravel()
    # Exclude DC coefficient at index 0 when computing threshold median
    median_val = float(np.median(low_freq[1:]))
    return (low_freq > median_val).astype(np.uint8)


def detect_cross_split_phash_leaks(
    train_images: np.ndarray,
    test_images: np.ndarray,
    threshold: int = 8,
) -> list[tuple[int, int, int]]:
    """Return all ``(train_idx, test_idx, hamming_dist)`` pairs with ``dist <= threshold``."""
    h_tr = np.stack([compute_phash_64(im) for im in train_images], axis=0)
    h_te = np.stack([compute_phash_64(im) for im in test_images], axis=0)
    # Vectorized pairwise Hamming distance matrix (N_tr, N_te)
    dist_mat = np.abs(h_tr[:, None, :] - h_te[None, :, :]).sum(axis=2)
    tr_idx, te_idx = np.where(dist_mat <= threshold)
    return [(int(i), int(j), int(dist_mat[i, j])) for i, j in zip(tr_idx, te_idx, strict=True)]


def verify_no_color_luminance_shortcut(
    train_split: dict[str, np.ndarray],
    test_split: dict[str, np.ndarray],
    *,
    phash_threshold: int = 8,
    max_color_probe_acc: float = 0.42,
) -> LeakageAuditReport:
    """Audit both (1) color/luminance shortcut leakage and (2) DCT pHash burst leakage."""
    def _color_features(imgs: np.ndarray) -> np.ndarray:
        rgb_f = imgs.astype(np.float32)
        mean_rgb = rgb_f.mean(axis=(1, 2))  # (N, 3)
        lum = 0.299 * mean_rgb[:, 0:1] + 0.587 * mean_rgb[:, 1:2] + 0.114 * mean_rgb[:, 2:3]
        return np.concatenate([mean_rgb, lum], axis=1)

    x_tr_c = _color_features(train_split["images"])
    x_te_c = _color_features(test_split["images"])
    y_tr = train_split["labels"]
    y_te = test_split["labels"]

    class_lums: dict[str, float] = {}
    for c_idx, cname in enumerate(CLASS_NAMES):
        class_lums[cname] = round(float(x_tr_c[y_tr == c_idx, 3].mean()), 2)
    lum_spread = round(max(class_lums.values()) - min(class_lums.values()), 2)

    probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, random_state=42))
    probe.fit(x_tr_c, y_tr)
    probe_acc = round(float(probe.score(x_te_c, y_te)), 4)
    color_ok = (probe_acc <= max_color_probe_acc) and (lum_spread < 15.0)

    # Audit real train-vs-test split for pHash leaks
    real_leaks = detect_cross_split_phash_leaks(
        train_split["images"], test_split["images"], threshold=phash_threshold
    )

    # Self-test the pHash gate on 4 injected JPEG-recompressed + brightness-jittered burst copies
    injected_bursts: list[np.ndarray] = []
    for k in range(4):
        src_img = train_split["images"][k]
        buf = io.BytesIO()
        Image.fromarray(src_img).save(buf, format="JPEG", quality=70)
        recompressed = load_exif_safe_rgb(buf.getvalue())
        bright = np.clip(recompressed.astype(np.float32) * 0.92 + 6.0, 0, 255).astype(np.uint8)
        injected_bursts.append(bright)
    caught = detect_cross_split_phash_leaks(
        train_split["images"][:8], np.stack(injected_bursts, axis=0), threshold=phash_threshold
    )
    caught_test_ids = {j for _, j, _ in caught}

    return LeakageAuditReport(
        class_mean_luminance=class_lums,
        luminance_spread=lum_spread,
        color_luminance_probe_acc=probe_acc,
        color_shortcut_free=color_ok,
        train_test_phash_leaks=len(real_leaks),
        burst_detector_caught_injected=len(caught_test_ids),
        burst_detector_recall=round(len(caught_test_ids) / 4.0, 4),
        phash_leakage_free=(len(real_leaks) == 0 and len(caught_test_ids) == 4),
    )
