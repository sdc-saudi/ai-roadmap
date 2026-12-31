"""Track 06 / Station 02: OpenCV Filtering, Separable Kernels, Morphology & RANSAC Homography.

Real headless OpenCV (`cv2`), NumPy, SciPy, and Pillow image-processing engineering:
  1. 2D Discrete Convolution & Rank-1 Separable Kernel SVD Speedup (`cv2.sepFilter2D`
     vs `cv2.filter2D`, numerical parity < 1e-5, O(k^2) -> O(2k)).
  2. Gaussian vs Edge-Preserving Bilateral Filtering (`cv2.bilateralFilter`), Sobel/Scharr
     gradients, and multi-stage Canny edge detection (`cv2.Canny`).
  3. Morphological Surface/Document Defect Inspection (`cv2.morphologyEx` top-hat + opening)
     and `cv2.connectedComponentsWithStats` in milliseconds on CPU.
  4. Projective Geometry, `cv2.ORB_create` + `BFMatcher`, `cv2.findHomography(..., cv2.RANSAC)`
     under 25% injected outlier matches, `cv2.warpPerspective` rectification, and anti-aliasing
     comparison across `INTER_NEAREST`, `INTER_LINEAR`, `INTER_CUBIC`, `INTER_AREA`.
"""

from __future__ import annotations

import argparse
import math
import os
import time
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
from PIL import Image, ImageDraw
from scipy import linalg, ndimage

cv2.setNumThreads(1)


@dataclass(frozen=True)
class OpenCVProcessingConfig:
    """Deterministic parameters for Track 06 / Station 02 lab."""

    seed: int = 42
    separable_ksize: int = 15
    separable_sigma: float = 3.0
    noise_sigma: float = 12.0
    outlier_fraction: float = 0.25


def make_gaussian_kernel_2d(ksize: int = 15, sigma: float = 3.0) -> np.ndarray:
    """Build a normalized 2D isotropic Gaussian convolution kernel."""
    if ksize % 2 == 0 or ksize < 3:
        raise ValueError(f"ksize must be an odd integer >= 3, got {ksize}")
    half = ksize // 2
    ax = np.arange(-half, half + 1, dtype=np.float64)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    kernel /= float(kernel.sum())
    return kernel.astype(np.float32)


def benchmark_separable_convolution(
    ksize: int = 15, sigma: float = 3.0, seed: int = 42
) -> dict[str, Any]:
    """Decompose a rank-1 Gaussian kernel via SVD and benchmark cv2.sepFilter2D vs cv2.filter2D."""
    rng = np.random.default_rng(seed)
    img = rng.uniform(0.0, 255.0, size=(256, 256)).astype(np.float32)
    kernel_2d = make_gaussian_kernel_2d(ksize=ksize, sigma=sigma)

    # Rank-1 SVD check: K = u @ v^T
    u_mat, s_vals, vt_mat = linalg.svd(kernel_2d.astype(np.float64))
    rank_ratio = float(s_vals[1] / s_vals[0])
    k_y = (math.sqrt(s_vals[0]) * u_mat[:, 0]).astype(np.float32)
    k_x = (math.sqrt(s_vals[0]) * vt_mat[0, :]).astype(np.float32)
    if k_y.sum() < 0:
        k_y, k_x = -k_y, -k_x

    # Warm-up and timed runs
    out_2d = cv2.filter2D(img, ddepth=cv2.CV_32F, kernel=kernel_2d, borderType=cv2.BORDER_REFLECT_101)
    out_sep = cv2.sepFilter2D(img, ddepth=cv2.CV_32F, kernelX=k_x, kernelY=k_y, borderType=cv2.BORDER_REFLECT_101)

    repeats = 12
    t0 = time.perf_counter()
    for _ in range(repeats):
        out_2d = cv2.filter2D(img, ddepth=cv2.CV_32F, kernel=kernel_2d, borderType=cv2.BORDER_REFLECT_101)
    ms_2d = (time.perf_counter() - t0) * 1000.0 / repeats

    t1 = time.perf_counter()
    for _ in range(repeats):
        out_sep = cv2.sepFilter2D(img, ddepth=cv2.CV_32F, kernelX=k_x, kernelY=k_y, borderType=cv2.BORDER_REFLECT_101)
    ms_sep = (time.perf_counter() - t1) * 1000.0 / repeats

    max_abs_diff = float(np.max(np.abs(out_2d - out_sep)))

    # Cross-check interior against scipy.ndimage.convolve on a 48x48 patch
    patch = img[:48, :48]
    scipy_ref = ndimage.convolve(patch, kernel_2d, mode="mirror")
    cv_patch = cv2.filter2D(patch, ddepth=cv2.CV_32F, kernel=kernel_2d, borderType=cv2.BORDER_REFLECT_101)
    interior_pad = ksize // 2
    scipy_interior_diff = float(
        np.max(
            np.abs(
                scipy_ref[interior_pad:-interior_pad, interior_pad:-interior_pad]
                - cv_patch[interior_pad:-interior_pad, interior_pad:-interior_pad]
            )
        )
    )

    return {
        "ksize": ksize,
        "sigma": sigma,
        "svd_sigma2_over_sigma1": rank_ratio,
        "theoretical_flop_speedup": round((ksize * ksize) / (2.0 * ksize), 2),
        "filter2d_ms": round(ms_2d, 4),
        "sepfilter2d_ms": round(ms_sep, 4),
        "measured_speedup": round(ms_2d / max(ms_sep, 1e-6), 2),
        "max_abs_diff": max_abs_diff,
        "scipy_interior_max_diff": scipy_interior_diff,
    }


def _psnr_uint8(ref: np.ndarray, test: np.ndarray) -> float:
    mse = float(np.mean((ref.astype(np.float64) - test.astype(np.float64)) ** 2))
    return 10.0 * math.log10((255.0**2) / max(mse, 1e-12))


def benchmark_bilateral_and_canny(noise_sigma: float = 12.0, seed: int = 42) -> dict[str, Any]:
    """Compare Gaussian vs Bilateral edge-preserving denoising, Scharr gradients, and Canny edges."""
    rng = np.random.default_rng(seed)
    h, w = 160, 220
    clean = np.full((h, w), 48, dtype=np.uint8)
    clean[24:136, 28:112] = 212
    clean[52:108, 126:194] = 176
    cv2.circle(clean, (160, 80), 16, 62, thickness=-1)

    noisy = np.clip(clean.astype(np.float32) + rng.normal(0.0, noise_sigma, size=(h, w)), 0, 255).astype(np.uint8)

    gauss = cv2.GaussianBlur(noisy, (5, 5), sigmaX=1.4)
    bilat = cv2.bilateralFilter(noisy, d=9, sigmaColor=55.0, sigmaSpace=5.0)

    # Measure PSNR globally and edge sharpness retention along ground-truth step edges
    gx_clean = cv2.Scharr(clean, cv2.CV_32F, 1, 0)
    gy_clean = cv2.Scharr(clean, cv2.CV_32F, 0, 1)
    mag_clean = cv2.magnitude(gx_clean, gy_clean)
    edge_mask = mag_clean > 300.0

    def _edge_gradient_strength(img: np.ndarray) -> float:
        gx = cv2.Scharr(img, cv2.CV_32F, 1, 0)
        gy = cv2.Scharr(img, cv2.CV_32F, 0, 1)
        return float(np.mean(cv2.magnitude(gx, gy)[edge_mask]))

    clean_edge_str = _edge_gradient_strength(clean)
    gauss_edge_ratio = _edge_gradient_strength(gauss) / max(clean_edge_str, 1e-6)
    bilat_edge_ratio = _edge_gradient_strength(bilat) / max(clean_edge_str, 1e-6)

    # Sobel vs Scharr angular accuracy on clean phantom + Canny on bilateral output
    sobel_x = cv2.Sobel(bilat, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(bilat, cv2.CV_32F, 0, 1, ksize=3)
    sobel_mag = cv2.magnitude(sobel_x, sobel_y)

    edges_canny = cv2.Canny(bilat, threshold1=50, threshold2=140)
    # Dilate GT edge mask by 1px to allow subpixel localization tolerance
    gt_dilated = cv2.dilate(edge_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    canny_bool = edges_canny > 0
    tp = int(np.sum(canny_bool & gt_dilated))
    canny_precision = float(tp / max(int(np.sum(canny_bool)), 1))
    canny_recall = float(np.sum(cv2.dilate(canny_bool.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0 & edge_mask) / max(int(np.sum(edge_mask)), 1))
    # Cleaner recall: fraction of GT edge pixels within 1px of a Canny edge
    canny_dilated = cv2.dilate(canny_bool.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    canny_recall = float(np.sum(edge_mask & canny_dilated) / max(int(np.sum(edge_mask)), 1))

    # Compute flat-region noise std to prove both filters denoise flat patches while Bilateral protects edges
    flat_mask = np.zeros((h, w), dtype=bool)
    flat_mask[36:124, 40:100] = True
    noisy_flat_std = float(np.std(noisy[flat_mask]))
    gauss_flat_std = float(np.std(gauss[flat_mask]))
    bilat_flat_std = float(np.std(bilat[flat_mask]))

    return {
        "noisy_psnr_db": round(_psnr_uint8(clean, noisy), 2),
        "gaussian_psnr_db": round(_psnr_uint8(clean, gauss), 2),
        "bilateral_psnr_db": round(_psnr_uint8(clean, bilat), 2),
        "noisy_flat_std": round(noisy_flat_std, 2),
        "gaussian_flat_std": round(gauss_flat_std, 2),
        "bilateral_flat_std": round(bilat_flat_std, 2),
        "gaussian_edge_retention": round(gauss_edge_ratio, 4),
        "bilateral_edge_retention": round(bilat_edge_ratio, 4),
        "sobel_max_grad": round(float(sobel_mag.max()), 2),
        "canny_edge_pixels": int(np.sum(canny_bool)),
        "canny_precision": round(canny_precision, 4),
        "canny_recall": round(canny_recall, 4),
        "clean": clean,
        "noisy": noisy,
        "gaussian": gauss,
        "bilateral": bilat,
        "canny": edges_canny,
    }


def benchmark_morphological_defect_inspection(seed: int = 42) -> dict[str, Any]:
    """Detect 4 surface defects under severe illumination gradient using Top-Hat + Opening + Connected Components."""
    rng = np.random.default_rng(seed)
    h, w = 180, 240
    yy, xx = np.mgrid[0:h, 0:w]
    # Smooth uneven lighting: dark on left (~45), bright on right (~175)
    surface = (45.0 + 130.0 * (xx / float(w - 1)) + 15.0 * np.sin(yy / 40.0)).astype(np.float32)

    true_defects = [
        (48, 42, 6),   # (cx, cy, radius)
        (110, 128, 7),
        (172, 54, 6),
        (206, 138, 7),
    ]
    for cx, cy, rad in true_defects:
        cv2.circle(surface, (cx, cy), rad, float(surface[cy, cx] + 72.0), thickness=-1)

    # Inject 6 isolated 1x1 bright salt speckles that Opening must purge
    for sx, sy in [(22, 150), (85, 25), (140, 95), (155, 160), (220, 30), (60, 110)]:
        surface[sy, sx] = min(255.0, surface[sy, sx] + 120.0)

    surface_u8 = np.clip(surface + rng.normal(0.0, 2.0, size=(h, w)), 0, 255).astype(np.uint8)

    t0 = time.perf_counter()
    # 1. Global Otsu fails under illumination gradient (segments entire bright right half!)
    _, naive_otsu = cv2.threshold(surface_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    naive_fg_ratio = float(np.mean(naive_otsu > 0))

    # 2. Top-Hat removes smooth illumination background; Otsu isolates bright defects; Opening removes 1px speckles
    bg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    tophat = cv2.morphologyEx(surface_u8, cv2.MORPH_TOPHAT, bg_kernel)
    _, tophat_bin = cv2.threshold(tophat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned_mask = cv2.morphologyEx(tophat_bin, cv2.MORPH_OPEN, open_kernel)

    num_labels, _labels, stats, centroids = cv2.connectedComponentsWithStats(cleaned_mask, connectivity=8)
    runtime_ms = (time.perf_counter() - t0) * 1000.0

    detected_boxes: list[tuple[int, int, int, int]] = []
    detected_centroids: list[tuple[float, float]] = []
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area >= 20:
            x = int(stats[lbl, cv2.CC_STAT_LEFT])
            y = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            detected_boxes.append((x, y, x + bw, y + bh))
            detected_centroids.append((float(centroids[lbl][0]), float(centroids[lbl][1])))

    # Compute max nearest-centroid localization error against the 4 ground-truth defects
    centroid_errors: list[float] = []
    for tcx, tcy, _ in true_defects:
        if detected_centroids:
            dists = [math.hypot(tcx - dcx, tcy - dcy) for dcx, dcy in detected_centroids]
            centroid_errors.append(min(dists))
        else:
            centroid_errors.append(999.0)

    return {
        "true_defect_count": len(true_defects),
        "detected_defect_count": len(detected_boxes),
        "naive_otsu_fg_ratio": round(naive_fg_ratio, 4),
        "cleaned_fg_ratio": round(float(np.mean(cleaned_mask > 0)), 4),
        "max_centroid_err_px": round(max(centroid_errors), 3),
        "runtime_ms": round(runtime_ms, 3),
        "detected_boxes": detected_boxes,
        "surface_u8": surface_u8,
        "tophat": tophat,
        "cleaned_mask": cleaned_mask,
    }


def _make_rich_inspection_card(height: int = 180, width: int = 260) -> np.ndarray:
    """Generate a non-repetitive high-corner-density inspection card for unambiguous ORB keypoints."""
    rng = np.random.default_rng(123)
    img = Image.new("RGB", (width, height), (242, 244, 248))
    draw = ImageDraw.Draw(img)
    draw.rectangle([4, 4, width - 5, height - 5], outline=(24, 34, 58), width=4)

    # Distinct asymmetric corner fiducials (different shapes & orientations)
    draw.rectangle([14, 14, 48, 48], fill=(22, 48, 96))
    draw.polygon([(20, 20), (42, 24), (24, 42)], fill=(230, 56, 48))
    draw.ellipse([width - 52, 14, width - 16, 50], fill=(32, 128, 72))
    draw.rectangle([width - 42, 24, width - 26, 40], fill=(242, 244, 248))

    # Unique non-repeating geometric tokens (varied sizes, angles, and contrast) to avoid ambiguous ORB matches
    for idx in range(42):
        cx = int(rng.integers(24, width - 24))
        cy = int(rng.integers(24, height - 24))
        rad = int(rng.integers(6, 15))
        col = tuple(int(v) for v in rng.integers(15, 165, size=3))
        shape_kind = idx % 4
        if shape_kind == 0:
            draw.polygon([(cx, cy - rad), (cx + rad, cy + rad), (cx - rad + 2, cy + rad - 3)], fill=col)
        elif shape_kind == 1:
            draw.rectangle([cx - rad, cy - rad // 2, cx + rad, cy + rad // 2], fill=col, outline=(250, 250, 250), width=1)
        elif shape_kind == 2:
            draw.polygon(
                [(cx - rad, cy), (cx, cy - rad), (cx + rad, cy + 2), (cx - 2, cy + rad)],
                fill=col,
            )
        else:
            draw.line([(cx - rad, cy - rad), (cx + rad, cy + rad)], fill=col, width=3)
            draw.line([(cx - rad, cy + rad), (cx + rad, cy - rad)], fill=(20, 20, 20), width=2)

    return np.asarray(img, dtype=np.uint8)


def benchmark_orb_ransac_homography_and_interpolation(
    outlier_fraction: float = 0.25, seed: int = 42
) -> dict[str, Any]:
    """Warp a synthetic card via projective H, match ORB + 25% outliers, recover via RANSAC, and test interpolation."""
    rng = np.random.default_rng(seed)
    card_rgb = _make_rich_inspection_card(height=180, width=260)
    card_h, card_w = card_rgb.shape[:2]
    canvas_w, canvas_h = 340, 260

    # Define known projective warp from card corners to tilted perspective quad inside canvas
    src_corners = np.array(
        [[0, 0], [card_w - 1, 0], [card_w - 1, card_h - 1], [0, card_h - 1]], dtype=np.float32
    )
    dst_corners = np.array(
        [[46, 28], [296, 44], [312, 224], [26, 206]], dtype=np.float32
    )
    h_true = cv2.getPerspectiveTransform(src_corners, dst_corners)
    warped_rgb = cv2.warpPerspective(
        card_rgb, h_true, (canvas_w, canvas_h), flags=cv2.INTER_LINEAR, borderValue=(30, 34, 42)
    )

    # Extract ORB keypoints & descriptors
    orb = cv2.ORB_create(nfeatures=900, fastThreshold=10)
    kp_src, des_src = orb.detectAndCompute(cv2.cvtColor(card_rgb, cv2.COLOR_RGB2GRAY), None)
    kp_dst, des_dst = orb.detectAndCompute(cv2.cvtColor(warped_rgb, cv2.COLOR_RGB2GRAY), None)

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(matcher.match(des_src, des_dst), key=lambda m: m.distance)
    top_matches = matches[: min(160, len(matches))]

    pts_src = np.float32([kp_src[m.queryIdx].pt for m in top_matches]).reshape(-1, 1, 2)
    pts_dst = np.float32([kp_dst[m.trainIdx].pt for m in top_matches]).reshape(-1, 1, 2)

    # Inject deliberate outlier correspondences (25% random mismatched coordinates)
    n_outliers = max(8, int(len(top_matches) * outlier_fraction))
    outlier_src = np.column_stack(
        [rng.uniform(0, card_w - 1, n_outliers), rng.uniform(0, card_h - 1, n_outliers)]
    ).astype(np.float32).reshape(-1, 1, 2)
    outlier_dst = np.column_stack(
        [rng.uniform(0, canvas_w - 1, n_outliers), rng.uniform(0, canvas_h - 1, n_outliers)]
    ).astype(np.float32).reshape(-1, 1, 2)

    corrupted_src = np.concatenate([pts_src, outlier_src], axis=0)
    corrupted_dst = np.concatenate([pts_dst, outlier_dst], axis=0)

    # Unrobust least-squares vs RANSAC
    h_ls, _ = cv2.findHomography(corrupted_src, corrupted_dst, method=0)
    h_ransac, inlier_mask = cv2.findHomography(
        corrupted_src, corrupted_dst, method=cv2.RANSAC, ransacReprojThreshold=3.0
    )

    def _corner_reproj_err(h_est: np.ndarray) -> float:
        proj = cv2.perspectiveTransform(src_corners.reshape(-1, 1, 2), h_est).reshape(-1, 2)
        return float(np.mean(np.linalg.norm(proj - dst_corners, axis=1)))

    ls_corner_err = _corner_reproj_err(h_ls)
    ransac_corner_err = _corner_reproj_err(h_ransac)
    inlier_ratio = float(np.mean(inlier_mask.ravel() > 0))

    # Rectify warped card back to canonical frame using inverse RANSAC homography
    h_inv = np.linalg.inv(h_ransac)
    rectified_rgb = cv2.warpPerspective(warped_rgb, h_inv, (card_w, card_h), flags=cv2.INTER_CUBIC)
    rectified_psnr = _psnr_uint8(card_rgb[8:-8, 8:-8], rectified_rgb[8:-8, 8:-8])

    # Downsampling anti-aliasing comparison on a high-frequency pattern (non-integer 128 -> 31 shrink)
    yy, xx = np.mgrid[0:128, 0:128]
    # 1-px checkerboard + 2-px vertical stripes both have true area-averaged luminance = 127.5
    checker = (((xx + yy) % 2) * 255).astype(np.uint8)
    stripes = (((xx // 2) % 2) * 255).astype(np.uint8)
    interp_aliasing_mae: dict[str, float] = {}
    for name, flag in (
        ("INTER_NEAREST", cv2.INTER_NEAREST),
        ("INTER_LINEAR", cv2.INTER_LINEAR),
        ("INTER_CUBIC", cv2.INTER_CUBIC),
        ("INTER_AREA", cv2.INTER_AREA),
    ):
        down_c = cv2.resize(checker, (31, 31), interpolation=flag).astype(np.float32)
        down_s = cv2.resize(stripes, (31, 31), interpolation=flag).astype(np.float32)
        # True downsampled spatial average is flat gray (127.5); MAE measures both moire ripple & DC bias
        mae = 0.5 * (float(np.mean(np.abs(down_c - 127.5))) + float(np.mean(np.abs(down_s - 127.5))))
        interp_aliasing_mae[name] = round(mae, 3)

    return {
        "orb_good_matches": len(top_matches),
        "injected_outliers": n_outliers,
        "ransac_inlier_ratio": round(inlier_ratio, 4),
        "ls_corner_reproj_err_px": round(ls_corner_err, 3),
        "ransac_corner_reproj_err_px": round(ransac_corner_err, 3),
        "rectified_psnr_db": round(rectified_psnr, 2),
        "downsample_aliasing_mae": interp_aliasing_mae,
        "card_rgb": card_rgb,
        "warped_rgb": warped_rgb,
        "rectified_rgb": rectified_rgb,
    }


def run_opencv_processing_lab(config: OpenCVProcessingConfig | None = None) -> dict[str, Any]:
    """Run all Station 02 OpenCV filtering, morphology, and projective geometry benchmarks."""
    cfg = config or OpenCVProcessingConfig()
    sep = benchmark_separable_convolution(ksize=cfg.separable_ksize, sigma=cfg.separable_sigma, seed=cfg.seed)
    denoise = benchmark_bilateral_and_canny(noise_sigma=cfg.noise_sigma, seed=cfg.seed)
    morph = benchmark_morphological_defect_inspection(seed=cfg.seed)
    homog = benchmark_orb_ransac_homography_and_interpolation(
        outlier_fraction=cfg.outlier_fraction, seed=cfg.seed
    )
    return {
        "config": cfg,
        "separable": sep,
        "denoise": denoise,
        "morphology": morph,
        "homography": homog,
    }


def plot_opencv_processing_diagnostics(report: dict[str, Any], out_path: Path | None = None):
    """Render a 2x3 visual diagnostic grid for Bilateral+Canny, Morphology, and RANSAC Homography."""
    if out_path is not None:
        matplotlib.use("Agg", force=False)
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    dn = report["denoise"]
    mo = report["morphology"]
    hm = report["homography"]

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6), dpi=110)

    axes[0, 0].imshow(dn["gaussian"], cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title(
        f"1. Gaussian Blur (PSNR={dn['gaussian_psnr_db']}dB, Edge={dn['gaussian_edge_retention']:.2f})"
    )
    axes[0, 0].axis("off")

    axes[0, 1].imshow(dn["bilateral"], cmap="gray", vmin=0, vmax=255)
    axes[0, 1].set_title(
        f"2. Bilateral Filter (PSNR={dn['bilateral_psnr_db']}dB, Edge={dn['bilateral_edge_retention']:.2f})"
    )
    axes[0, 1].axis("off")

    axes[0, 2].imshow(dn["canny"], cmap="gray")
    axes[0, 2].set_title(
        f"3. Canny Edges (Prec={dn['canny_precision']:.2f}, Rec={dn['canny_recall']:.2f})"
    )
    axes[0, 2].axis("off")

    axes[1, 0].imshow(mo["surface_u8"], cmap="gray", vmin=0, vmax=255)
    for x1, y1, x2, y2 in mo["detected_boxes"]:
        axes[1, 0].add_patch(
            patches.Rectangle((x1 - 2, y1 - 2), (x2 - x1) + 4, (y2 - y1) + 4, lw=2, edgecolor="lime", facecolor="none")
        )
    axes[1, 0].set_title(
        f"4. Top-Hat + Opening Defects ({mo['detected_defect_count']}/{mo['true_defect_count']} in {mo['runtime_ms']:.1f}ms)"
    )
    axes[1, 0].axis("off")

    axes[1, 1].imshow(hm["warped_rgb"])
    axes[1, 1].set_title(
        f"5. Perspective Warped Card (ORB+RANSAC Err={hm['ransac_corner_reproj_err_px']:.2f}px)"
    )
    axes[1, 1].axis("off")

    axes[1, 2].imshow(hm["rectified_rgb"])
    axes[1, 2].set_title(
        f"6. Rectified Card (PSNR={hm['rectified_psnr_db']}dB vs LS Err={hm['ls_corner_reproj_err_px']:.1f}px)"
    )
    axes[1, 2].axis("off")

    fig.suptitle("Track 06 / Station 02 — OpenCV Filters, Morphological Inspection & RANSAC Homography", fontsize=12)
    fig.tight_layout()

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, format="png", bbox_inches="tight")
        plt.close(fig)
    return fig


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Track 06 / Station 02 OpenCV & image processing lab.")
    parser.add_argument("--out", type=Path, default=None, help="Optional PNG path to save diagnostic grid.")
    args = parser.parse_args()

    report = run_opencv_processing_lab()
    sep = report["separable"]
    dn = report["denoise"]
    mo = report["morphology"]
    hm = report["homography"]

    print("=== Track 06 / Station 02: OpenCV & Image Processing ===")
    print(
        f"Separable Conv (k={sep['ksize']}): rank-1 ratio={sep['svd_sigma2_over_sigma1']:.2e}, "
        f"diff={sep['max_abs_diff']:.2e}, 2D={sep['filter2d_ms']:.3f}ms vs sep={sep['sepfilter2d_ms']:.3f}ms "
        f"(measured={sep['measured_speedup']:.2f}x, theory={sep['theoretical_flop_speedup']:.1f}x)"
    )
    print(
        f"Denoising & Canny: Gaussian PSNR={dn['gaussian_psnr_db']}dB (edge={dn['gaussian_edge_retention']:.2f}) "
        f"vs Bilateral PSNR={dn['bilateral_psnr_db']}dB (edge={dn['bilateral_edge_retention']:.2f}); "
        f"Canny P={dn['canny_precision']:.2f}/R={dn['canny_recall']:.2f}"
    )
    print(
        f"Morphology Inspection: detected {mo['detected_defect_count']}/{mo['true_defect_count']} defects, "
        f"max centroid err={mo['max_centroid_err_px']:.2f}px, runtime={mo['runtime_ms']:.2f}ms"
    )
    print(
        f"ORB + RANSAC Homography: inlier_ratio={hm['ransac_inlier_ratio']:.2f}, "
        f"LS err={hm['ls_corner_reproj_err_px']:.2f}px -> RANSAC err={hm['ransac_corner_reproj_err_px']:.2f}px, "
        f"rectified PSNR={hm['rectified_psnr_db']}dB"
    )

    if args.out is not None:
        plot_opencv_processing_diagnostics(report, out_path=args.out)
        print(f"Saved diagnostic PNG to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
