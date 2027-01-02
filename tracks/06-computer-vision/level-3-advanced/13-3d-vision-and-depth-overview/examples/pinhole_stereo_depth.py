"""3D Vision, Epipolar Triangulation, Dense StereoSGBM Disparity & PyTorch SILog Depth Lab.

Track 06 — Level 3 — Station 13: 3D Vision & Depth Overview.
Implements:
1. Calibrated stereo pinhole projection with radial/tangential distortion (`cv2.projectPoints`),
   undistortion (`cv2.undistortPoints`), RANSAC Fundamental & Essential matrix estimation under
   injected outliers (`cv2.findFundamentalMat`, `cv2.findEssentialMat`, `cv2.recoverPose`), and
   3D point triangulation (`cv2.triangulatePoints`) verified to sub-pixel reprojection error.
2. Dense rectified stereo RGB pair synthesis (`64x96`) with known metric depth map, real
   `cv2.StereoSGBM_create` disparity estimation -> metric depth `Z = f * B / d`.
3. Eigen's Scale-Invariant Log (`SILog`) depth loss in PyTorch with exact scale-invariance
   proof, plus an offline `GroupNorm` monocular depth CNN trained with `SILogLoss`.
"""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

cv2.setNumThreads(1)
torch.set_num_threads(1)


@dataclass(frozen=True)
class Vision3DDepthConfig:
    """Deterministic configuration for offline 3D Epipolar, StereoSGBM & SILog Depth lab."""

    seed: int = 42
    n_3d_points: int = 72
    outlier_fraction: float = 0.15
    stereo_h: int = 64
    stereo_w: int = 96
    mono_h: int = 48
    mono_w: int = 64
    n_mono_train: int = 16
    n_mono_test: int = 8
    mono_epochs: int = 24


def set_deterministic_seed(seed: int) -> None:
    """Seed NumPy and PyTorch deterministically."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epipolar_triangulation_lab(
    cfg: Vision3DDepthConfig,
) -> dict[str, Any]:
    """Project 3D scene with lens distortion, reject outliers via RANSAC F/E, and triangulate 3D."""
    rng = np.random.default_rng(cfg.seed)

    # Calibrated pinhole intrinsics K & Brown-Conrady distortion [k1, k2, p1, p2, k3]
    fx = fy = 320.0
    cx, cy = 160.0, 120.0
    k_mat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist_coeffs = np.array([-0.18, 0.04, 0.002, -0.001, 0.0], dtype=np.float64)

    # Camera 1 at origin; Camera 2 translated along X (baseline B = 0.28m) with mild yaw
    rvec1 = np.zeros((3, 1), dtype=np.float64)
    tvec1 = np.zeros((3, 1), dtype=np.float64)
    r1 = np.eye(3, dtype=np.float64)

    yaw = math.radians(-5.0)
    r2 = np.array(
        [
            [math.cos(yaw), 0.0, math.sin(yaw)],
            [0.0, 1.0, 0.0],
            [-math.sin(yaw), 0.0, math.cos(yaw)],
        ],
        dtype=np.float64,
    )
    rvec2, _ = cv2.Rodrigues(r2)
    tvec2 = np.array([[-0.28], [0.02], [0.04]], dtype=np.float64)

    # Structured 3D point cloud inside shared camera frustum
    pts_3d = np.column_stack(
        [
            rng.uniform(-1.1, 1.1, size=cfg.n_3d_points),
            rng.uniform(-0.75, 0.75, size=cfg.n_3d_points),
            rng.uniform(2.2, 6.2, size=cfg.n_3d_points),
        ]
    ).astype(np.float64)

    proj1_raw, _ = cv2.projectPoints(pts_3d, rvec1, tvec1, k_mat, dist_coeffs)
    proj2_raw, _ = cv2.projectPoints(pts_3d, rvec2, tvec2, k_mat, dist_coeffs)
    obs1 = proj1_raw.reshape(-1, 2) + rng.normal(0.0, 0.12, size=(cfg.n_3d_points, 2))
    obs2 = proj2_raw.reshape(-1, 2) + rng.normal(0.0, 0.12, size=(cfg.n_3d_points, 2))

    # Undistort observed pixel coordinates back to ideal pinhole camera plane
    und1 = cv2.undistortPoints(obs1.reshape(-1, 1, 2), k_mat, dist_coeffs, P=k_mat).reshape(-1, 2)
    und2 = cv2.undistortPoints(obs2.reshape(-1, 1, 2), k_mat, dist_coeffs, P=k_mat).reshape(-1, 2)

    # Inject gross correspondence outliers into camera 2 to stress-test RANSAC
    n_outliers = max(4, int(round(cfg.n_3d_points * cfg.outlier_fraction)))
    outlier_mask_gt = np.zeros(cfg.n_3d_points, dtype=bool)
    outlier_mask_gt[:n_outliers] = True
    und2_corrupted = und2.copy()
    und2_corrupted[:n_outliers] += rng.choice([-1.0, 1.0], size=(n_outliers, 2)) * rng.uniform(
        28.0, 55.0, size=(n_outliers, 2)
    )

    f_mat, f_mask = cv2.findFundamentalMat(
        und1,
        und2_corrupted,
        method=cv2.FM_RANSAC,
        ransacReprojThreshold=1.5,
        confidence=0.999,
    )
    e_mat, e_mask = cv2.findEssentialMat(
        und1,
        und2_corrupted,
        cameraMatrix=k_mat,
        method=cv2.RANSAC,
        prob=0.999,
        threshold=1.5,
    )
    _, r_est, t_est, pose_mask = cv2.recoverPose(e_mat, und1, und2_corrupted, k_mat, mask=e_mask)

    # Geometric point-to-epipolar-line distance (pixels): |x2^T F x1| / sqrt((F x1)_0^2 + (F x1)_1^2)
    ones = np.ones((cfg.n_3d_points, 1), dtype=np.float64)
    x1_h = np.hstack([und1, ones])
    x2_h = np.hstack([und2_corrupted, ones])
    fx1 = x1_h @ f_mat.T
    alg_err = np.abs(np.sum(x2_h * fx1, axis=1))
    line_norm = np.sqrt(fx1[:, 0] ** 2 + fx1[:, 1] ** 2) + 1e-12
    epipolar_residuals = alg_err / line_norm
    inlier_epi_mean = float(epipolar_residuals[~outlier_mask_gt].mean())
    outlier_epi_mean = float(epipolar_residuals[outlier_mask_gt].mean())

    inlier_pred = (f_mask.reshape(-1) > 0) if f_mask is not None else np.zeros(cfg.n_3d_points, dtype=bool)
    ransac_inlier_recall = float(inlier_pred[~outlier_mask_gt].mean())
    ransac_outlier_rejection = float((~inlier_pred[outlier_mask_gt]).mean())

    # Rotation angle error (degrees) and translation direction cosine
    r_diff = r_est @ r2.T
    trace_val = float(np.clip((np.trace(r_diff) - 1.0) / 2.0, -1.0, 1.0))
    rotation_error_deg = float(math.degrees(math.acos(trace_val)))
    t_gt_unit = (tvec2 / np.linalg.norm(tvec2)).reshape(-1)
    t_est_unit = (t_est / np.linalg.norm(t_est)).reshape(-1)
    translation_dir_cosine = float(abs(np.dot(t_gt_unit, t_est_unit)))

    # Metric 3D triangulation on RANSAC inliers using calibrated projection matrices P1, P2
    p1 = k_mat @ np.hstack([r1, tvec1])
    p2 = k_mat @ np.hstack([r2, tvec2])
    clean_idx = np.where(~outlier_mask_gt & (pose_mask.reshape(-1) > 0))[0]
    pts_4d = cv2.triangulatePoints(p1, p2, und1[clean_idx].T, und2_corrupted[clean_idx].T)
    pts_3d_est = (pts_4d[:3] / pts_4d[3:4]).T

    # Reproject triangulated 3D points back into camera 1 & 2 and measure sub-pixel error
    reproj1, _ = cv2.projectPoints(pts_3d_est, rvec1, tvec1, k_mat, np.zeros(5))
    reproj2, _ = cv2.projectPoints(pts_3d_est, rvec2, tvec2, k_mat, np.zeros(5))
    err1 = np.linalg.norm(reproj1.reshape(-1, 2) - und1[clean_idx], axis=1)
    err2 = np.linalg.norm(reproj2.reshape(-1, 2) - und2_corrupted[clean_idx], axis=1)
    mean_reproj_err_px = float(0.5 * (err1.mean() + err2.mean()))

    err_3d = np.linalg.norm(pts_3d_est - pts_3d[clean_idx], axis=1)
    median_3d_err_m = float(np.median(err_3d))

    return {
        "n_points": cfg.n_3d_points,
        "n_outliers": n_outliers,
        "inlier_epipolar_mean": inlier_epi_mean,
        "outlier_epipolar_mean": outlier_epi_mean,
        "ransac_inlier_recall": ransac_inlier_recall,
        "ransac_outlier_rejection": ransac_outlier_rejection,
        "rotation_error_deg": rotation_error_deg,
        "translation_dir_cosine": translation_dir_cosine,
        "mean_reproj_err_px": mean_reproj_err_px,
        "median_3d_err_m": median_3d_err_m,
        "pts_3d_gt": pts_3d[clean_idx],
        "pts_3d_est": pts_3d_est,
    }


def run_dense_stereo_sgbm_lab(
    cfg: Vision3DDepthConfig,
) -> dict[str, Any]:
    """Synthesize textured rectified stereo pair (`64x96`), run StereoSGBM, and recover metric Z."""
    rng = np.random.default_rng(cfg.seed + 50)
    h, w = cfg.stereo_h, cfg.stereo_w
    fx = 120.0
    baseline = 0.25  # meters -> f * B = 30.0 px*m

    # Ground-truth metric depth map: slanted background wall (5.0 -> 4.0m) + 2 foreground boxes
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, h), np.linspace(0.0, 1.0, w), indexing="ij")
    gt_depth = (4.8 - 0.8 * yy).astype(np.float32)  # 4.8m top -> 4.0m bottom
    gt_depth[16:48, 22:46] = 2.0  # near left block -> disparity = 15.0 px
    gt_depth[22:52, 58:82] = 3.0  # mid right block -> disparity = 10.0 px
    gt_disp = (fx * baseline) / gt_depth

    # Rich high-frequency multi-band texture so SGBM block matching locks accurately
    raw_noise = rng.uniform(0.0, 255.0, size=(h, w, 3)).astype(np.float32)
    tex_fine = cv2.GaussianBlur(raw_noise, (3, 3), sigmaX=0.7)
    tex_mid = cv2.GaussianBlur(raw_noise, (7, 7), sigmaX=1.8)
    pattern = 32.0 * np.sin(2.0 * np.pi * (xx * 7.0 + yy * 5.0))[:, :, None]
    left_rgb = np.clip(0.55 * tex_fine + 0.45 * tex_mid + pattern, 15.0, 240.0).astype(np.uint8)

    # Render rectified right image via forward z-buffered splatting (nearest surface wins occlusions)
    right_rgb = np.zeros_like(left_rgb)
    right_zbuf = np.full((h, w), np.inf, dtype=np.float32)
    for r in range(h):
        for c in range(w):
            d = gt_disp[r, c]
            c_r = int(round(c - d))
            if 0 <= c_r < w and gt_depth[r, c] < right_zbuf[r, c_r]:
                right_zbuf[r, c_r] = gt_depth[r, c]
                right_rgb[r, c_r] = left_rgb[r, c]

    # Fill narrow disoccluded strips smoothly with background texture
    empty = np.isinf(right_zbuf)
    if np.any(empty):
        right_rgb[empty] = left_rgb[empty]

    left_gray = cv2.cvtColor(left_rgb, cv2.COLOR_RGB2GRAY)
    right_gray = cv2.cvtColor(right_rgb, cv2.COLOR_RGB2GRAY)

    block_size = 5
    sgbm = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=32,
        blockSize=block_size,
        P1=8 * block_size * block_size,
        P2=32 * block_size * block_size,
        disp12MaxDiff=2,
        uniquenessRatio=8,
        speckleWindowSize=35,
        speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    disp_fixed = sgbm.compute(left_gray, right_gray)
    pred_disp = disp_fixed.astype(np.float32) / 16.0

    # Evaluate inside valid interior region (excluding left border of width numDisparities)
    interior = np.zeros((h, w), dtype=bool)
    interior[4 : h - 4, 20 : w - 4] = True
    valid = interior & (pred_disp > 1.5)
    pred_depth = np.zeros_like(gt_depth)
    pred_depth[valid] = (fx * baseline) / pred_disp[valid]

    valid_coverage = float(valid.sum() / max(int(interior.sum()), 1))
    gt_v = gt_depth[valid]
    pr_v = pred_depth[valid]
    abs_rel = float(np.mean(np.abs(pr_v - gt_v) / gt_v))
    ratio = np.maximum(pr_v / gt_v, gt_v / pr_v)
    delta1 = float(np.mean(ratio < 1.25))

    return {
        "fx": fx,
        "baseline_m": baseline,
        "valid_coverage": valid_coverage,
        "stereo_abs_rel": abs_rel,
        "stereo_delta1": delta1,
        "left_rgb": left_rgb.astype(np.float32) / 255.0,
        "gt_depth": gt_depth,
        "pred_depth": np.where(pred_disp > 1.5, (fx * baseline) / np.maximum(pred_disp, 1.5), np.nan),
    }


class ScaleInvariantLogLoss(nn.Module):
    """Eigen et al. Scale-Invariant Log (SILog) Depth Loss."""

    def __init__(self, lam: float = 0.85, eps: float = 1e-4) -> None:
        super().__init__()
        self.lam = lam
        self.eps = eps

    def forward(self, pred_depth: torch.Tensor, target_depth: torch.Tensor) -> torch.Tensor:
        d = torch.log(pred_depth.clamp_min(self.eps)) - torch.log(target_depth.clamp_min(self.eps))
        d_flat = d.reshape(d.shape[0], -1)
        mean_sq = (d_flat**2).mean(dim=1)
        sq_mean = (d_flat.mean(dim=1)) ** 2
        return (mean_sq - self.lam * sq_mean).mean()


class CompactMonocularDepthNet(nn.Module):
    """Cross-CPU deterministic GroupNorm encoder-decoder CNN for monocular depth prediction."""

    def __init__(self) -> None:
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(3, 12, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, 12),
            nn.ReLU(inplace=True),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(12, 24, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, 24),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 24, kernel_size=3, padding=1),
            nn.GroupNorm(4, 24),
            nn.ReLU(inplace=True),
        )
        self.dec1 = nn.Sequential(
            nn.Conv2d(36, 16, kernel_size=3, padding=1),
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Conv2d(16, 12, kernel_size=3, padding=1),
            nn.GroupNorm(4, 12),
            nn.ReLU(inplace=True),
            nn.Conv2d(12, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        u1 = F.interpolate(e2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))
        u0 = F.interpolate(d1, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return F.softplus(self.head(u0)) + 0.5


def _generate_monocular_depth_scenes(
    n_scenes: int,
    h: int,
    w: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize monocular RGB scenes with atmospheric haze, floor perspective, and box depth cues."""
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, h), np.linspace(0.0, 1.0, w), indexing="ij")
    imgs: list[np.ndarray] = []
    depths: list[np.ndarray] = []

    for _ in range(n_scenes):
        slope = float(rng.uniform(3.2, 4.2))
        depth = (5.5 - slope * yy).astype(np.float32)  # far top (~5.5m) -> near bottom (~1.7m)

        # Place 1-2 foreground blocks at random positions/depths
        n_boxes = int(rng.integers(1, 3))
        box_mask = np.zeros((h, w), dtype=np.float32)
        for _ in range(n_boxes):
            bw = int(rng.integers(10, 18))
            bh = int(rng.integers(10, 18))
            x0 = int(rng.integers(4, w - bw - 4))
            y0 = int(rng.integers(6, h - bh - 4))
            z_obj = float(rng.uniform(1.2, 2.6))
            depth[y0 : y0 + bh, x0 : x0 + bw] = np.minimum(depth[y0 : y0 + bh, x0 : x0 + bw], z_obj)
            box_mask[y0 : y0 + bh, x0 : x0 + bw] = 1.0

        # Render physically inspired monocular RGB cues (aerial haze + inverse-depth shading + edges)
        inv_d = np.clip((6.0 - depth) / 5.0, 0.0, 1.0)
        haze = np.clip((depth - 1.0) / 5.0, 0.0, 1.0)
        stripe = 0.06 * np.sin(14.0 * xx + 10.0 * yy)
        r = np.clip(0.18 + 0.68 * inv_d + 0.14 * box_mask + stripe, 0.0, 1.0)
        g = np.clip(0.22 + 0.45 * inv_d + 0.18 * haze + stripe, 0.0, 1.0)
        b = np.clip(0.25 + 0.60 * haze + 0.12 * (1.0 - box_mask), 0.0, 1.0)
        rgb = np.stack([r, g, b], axis=-1).astype(np.float32)
        rgb = np.clip(rgb + rng.normal(0.0, 0.015, size=rgb.shape).astype(np.float32), 0.0, 1.0)
        imgs.append(rgb)
        depths.append(depth)

    return np.stack(imgs, axis=0), np.stack(depths, axis=0)


def run_monocular_silog_depth_lab(
    cfg: Vision3DDepthConfig,
) -> dict[str, Any]:
    """Verify exact SILog scale-invariance and train offline GroupNorm monocular depth CNN."""
    set_deterministic_seed(cfg.seed + 100)
    rng = np.random.default_rng(cfg.seed + 101)

    # 1. Mathematical proof of exact scale-invariance at lambda=1.0
    silog_pure = ScaleInvariantLogLoss(lam=1.0)
    z_gt_demo = torch.tensor([[[[1.5, 2.5, 4.0], [2.0, 3.0, 5.0]]]], dtype=torch.float32)
    z_pr_demo = torch.tensor([[[[1.7, 2.2, 4.4], [1.9, 3.3, 4.6]]]], dtype=torch.float32)
    base_silog = float(silog_pure(z_pr_demo, z_gt_demo).item())
    scaled_silog_2x = float(silog_pure(z_pr_demo * 2.75, z_gt_demo).item())
    scaled_silog_10x = float(silog_pure(z_pr_demo * 10.0, z_gt_demo).item())
    scale_invariance_max_diff = max(
        abs(base_silog - scaled_silog_2x),
        abs(base_silog - scaled_silog_10x),
    )
    l1_base = float(F.l1_loss(z_pr_demo, z_gt_demo).item())
    l1_scaled_10x = float(F.l1_loss(z_pr_demo * 10.0, z_gt_demo).item())

    # 2. Train compact GroupNorm monocular depth CNN with SILogLoss(lam=0.85)
    tr_imgs, tr_depths = _generate_monocular_depth_scenes(cfg.n_mono_train, cfg.mono_h, cfg.mono_w, rng)
    te_imgs, te_depths = _generate_monocular_depth_scenes(cfg.n_mono_test, cfg.mono_h, cfg.mono_w, rng)

    x_tr = torch.from_numpy(np.ascontiguousarray(tr_imgs.transpose(0, 3, 1, 2))).float()
    y_tr = torch.from_numpy(tr_depths[:, None, :, :]).float()
    x_te = torch.from_numpy(np.ascontiguousarray(te_imgs.transpose(0, 3, 1, 2))).float()

    model = CompactMonocularDepthNet()
    criterion = ScaleInvariantLogLoss(lam=0.85)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-2, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.mono_epochs)

    loss_hist: list[float] = []
    model.train()
    for _ in range(cfg.mono_epochs):
        opt.zero_grad()
        pred = model(x_tr)
        loss = criterion(pred, y_tr)
        loss.backward()
        opt.step()
        sched.step()
        loss_hist.append(float(loss.item()))

    model.eval()
    with torch.no_grad():
        te_pred = model(x_te).squeeze(1).numpy()

    # Standard median-scale alignment for monocular relative depth evaluation
    aligned_preds = np.empty_like(te_pred)
    for i in range(len(te_pred)):
        scale_factor = float(np.median(te_depths[i]) / max(float(np.median(te_pred[i])), 1e-6))
        aligned_preds[i] = te_pred[i] * scale_factor

    mono_abs_rel = float(np.mean(np.abs(aligned_preds - te_depths) / te_depths))
    ratio = np.maximum(aligned_preds / te_depths, te_depths / aligned_preds)
    mono_delta1 = float(np.mean(ratio < 1.25))

    return {
        "scale_invariance_max_diff": scale_invariance_max_diff,
        "l1_explosion_ratio_10x": l1_scaled_10x / max(l1_base, 1e-6),
        "initial_silog_loss": loss_hist[0],
        "final_silog_loss": loss_hist[-1],
        "silog_loss_history": loss_hist,
        "mono_abs_rel": mono_abs_rel,
        "mono_delta1": mono_delta1,
        "demo_rgb": te_imgs[0],
        "demo_gt_depth": te_depths[0],
        "demo_pred_depth": aligned_preds[0],
    }


def run_3d_vision_depth_lab(
    config: Vision3DDepthConfig | None = None,
) -> dict[str, Any]:
    """Execute complete 3D Epipolar Triangulation, Dense StereoSGBM, and Monocular SILog lab."""
    cfg = config or Vision3DDepthConfig()
    epipolar = run_epipolar_triangulation_lab(cfg)
    stereo = run_dense_stereo_sgbm_lab(cfg)
    mono = run_monocular_silog_depth_lab(cfg)
    return {
        "config": cfg,
        "epipolar": epipolar,
        "stereo_sgbm": stereo,
        "monocular_silog": mono,
    }


def plot_3d_vision_depth_diagnostics(
    report: dict[str, Any],
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Render 3-panel grid: StereoSGBM Depth, 3D Triangulated Cloud, and Monocular SILog Depth."""
    epi = report["epipolar"]
    st = report["stereo_sgbm"]
    mo = report["monocular_silog"]

    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.4), dpi=120)

    # Panel 1: StereoSGBM Predicted Metric Depth vs GT
    im1 = axes[0].imshow(np.nan_to_num(st["pred_depth"], nan=5.0), cmap="plasma_r", vmin=1.5, vmax=5.2)
    axes[0].set_title(
        f"StereoSGBM Metric Depth (Z=fB/d)\n"
        f"AbsRel={st['stereo_abs_rel']:.3f} | delta1={st['stereo_delta1']:.2f}",
        fontsize=9.5,
    )
    axes[0].axis("off")
    fig.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04, label="Depth (m)")

    # Panel 2: Top-down XZ 3D Triangulated vs Ground-Truth Point Cloud
    gt_p = epi["pts_3d_gt"]
    est_p = epi["pts_3d_est"]
    axes[1].scatter(gt_p[:, 0], gt_p[:, 2], c="#2563eb", s=26, label="GT 3D Points", alpha=0.85)
    axes[1].scatter(est_p[:, 0], est_p[:, 2], facecolors="none", edgecolors="#ef4444", s=46, linewidths=1.3, label="Triangulated")
    axes[1].scatter([0.0, 0.28], [0.0, -0.04], c="black", marker="^", s=55, label="Stereo Cams")
    axes[1].set_xlabel("X (m)", fontsize=8.5)
    axes[1].set_ylabel("Z Depth (m)", fontsize=8.5)
    axes[1].legend(fontsize=7.5, loc="lower right")
    axes[1].grid(linestyle="--", alpha=0.35)
    axes[1].set_title(
        f"RANSAC Epipolar + 3D Triangulation\n"
        f"Reproj={epi['mean_reproj_err_px']:.2f}px | Med3D={epi['median_3d_err_m']:.3f}m",
        fontsize=9.5,
    )

    # Panel 3: Monocular SILog CNN Predicted Depth + Inset Loss Curve
    im3 = axes[2].imshow(mo["demo_pred_depth"], cmap="viridis_r", vmin=1.0, vmax=5.6)
    axes[2].set_title(
        f"Monocular SILog CNN Depth\n"
        f"AbsRel={mo['mono_abs_rel']:.3f} | delta1={mo['mono_delta1']:.2f}",
        fontsize=9.5,
    )
    axes[2].axis("off")
    inset = axes[2].inset_axes([0.52, 0.06, 0.45, 0.36])
    inset.plot(mo["silog_loss_history"], color="#fde047", linewidth=1.8)
    inset.set_facecolor("#111827")
    inset.set_xticks([])
    inset.set_yticks([])
    inset.set_title("SILog Loss", color="white", fontsize=7.5, pad=2)
    fig.colorbar(im3, ax=axes[2], fraction=0.046, pad=0.04, label="Depth (m)")

    fig.tight_layout()
    if out_path is not None:
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_file, dpi=120, bbox_inches="tight")
    return fig


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Track 06 / Station 13 3D Vision, StereoSGBM & SILog Depth lab."""
    parser = argparse.ArgumentParser(
        description="3D Epipolar Triangulation, Dense StereoSGBM & PyTorch SILog Depth Lab."
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument("--epochs", type=int, default=24, help="Monocular SILog CNN epochs.")
    parser.add_argument("--fast", action="store_true", help="Fast smoke mode for quick CLI rendering.")
    parser.add_argument("--out", type=str, default=None, help="Optional PNG output path.")
    args = parser.parse_args(argv)

    cfg = Vision3DDepthConfig(
        seed=args.seed,
        n_mono_train=8 if args.fast else 16,
        n_mono_test=4 if args.fast else 8,
        mono_epochs=8 if args.fast else args.epochs,
    )
    report = run_3d_vision_depth_lab(cfg)

    epi = report["epipolar"]
    st = report["stereo_sgbm"]
    mo = report["monocular_silog"]

    print(
        f"[Epipolar] RANSAC recall={epi['ransac_inlier_recall']:.2f} "
        f"reject={epi['ransac_outlier_rejection']:.2f} | "
        f"rot_err={epi['rotation_error_deg']:.2f}deg | "
        f"reproj={epi['mean_reproj_err_px']:.3f}px | med_3D={epi['median_3d_err_m']:.3f}m"
    )
    print(
        f"[StereoSGBM] coverage={st['valid_coverage']:.2f} | "
        f"AbsRel={st['stereo_abs_rel']:.3f} | delta1={st['stereo_delta1']:.3f}"
    )
    print(
        f"[MonocularSILog] scale_inv_diff={mo['scale_invariance_max_diff']:.2e} "
        f"(L1_10x={mo['l1_explosion_ratio_10x']:.1f}x) | "
        f"loss {mo['initial_silog_loss']:.4f} -> {mo['final_silog_loss']:.4f} | "
        f"AbsRel={mo['mono_abs_rel']:.3f} | delta1={mo['mono_delta1']:.3f}"
    )

    if args.out is not None:
        fig = plot_3d_vision_depth_diagnostics(report, out_path=args.out)
        plt.close(fig)
        print(f"Saved diagnostic plot to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
