"""Optical Flow, 2D Gaussian-Heatmap Pose Estimation, and Factorized (2+1)D Action Recognition Lab.

Track 06 — Level 3 — Station 12: Pose Estimation & Action Recognition.
Implements:
1. Procedural articulated 2D human/robotic RGB video clips (`64x64`, `T=12`, actions:
   squat / reach / wave) with exact ground-truth 6-keypoint trajectories.
2. Brightness-constancy Optical Flow via OpenCV (`cv2.calcOpticalFlowFarneback` dense flow
   + `cv2.calcOpticalFlowPyrLK` sparse tracks) verified against ground-truth limb motion.
3. Compact `GroupNorm` PyTorch Hourglass/CNN 2D Gaussian-heatmap keypoint estimator with
   spatial soft-argmax decoding, evaluated via exact `PCK@0.15` and COCO `OKS`.
4. Factorized `(2+1)D` Spatio-Temporal Action Classifier (`Conv2d` spatial + `Conv1d` temporal
   with `GroupNorm`), uniform vs. motion-guided clip sampling, same-video temporal split
   leakage audit vs. video-grouped splits, and bounded `deque(maxlen=W)` streaming memory audit.
"""

from __future__ import annotations

import argparse
import math
import os
from collections import deque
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

ACTION_NAMES = ("squat", "reach", "wave")
KEYPOINT_NAMES = ("head", "shoulder", "elbow", "wrist", "hip", "knee")
SKELETON_EDGES = ((0, 1), (1, 2), (2, 3), (1, 4), (4, 5))
OKS_SIGMAS = np.array([0.055, 0.079, 0.072, 0.062, 0.107, 0.087], dtype=np.float32)


@dataclass(frozen=True)
class PoseActionConfig:
    """Deterministic configuration for offline Optical Flow, Pose & (2+1)D Action lab."""

    seed: int = 42
    frame_size: int = 48
    heatmap_size: int = 24
    clip_len: int = 12
    n_train_videos_per_class: int = 6
    n_test_videos_per_class: int = 4
    pose_epochs: int = 24
    action_epochs: int = 24
    ring_buffer_window: int = 8
    stream_frames: int = 140


def set_deterministic_seed(seed: int) -> None:
    """Seed NumPy and PyTorch deterministically."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def _action_keypoint_sequence(
    action_id: int,
    clip_len: int,
    cx: float,
    base_y: float,
    scale: float,
    burst_start: int,
    burst_len: int,
) -> np.ndarray:
    """Compute realistic 6-keypoint trajectories [T, 6, 2] with an active motion burst window."""
    seq = np.zeros((clip_len, 6, 2), dtype=np.float32)
    for t in range(clip_len):
        # Smooth bell-shaped phase inside [burst_start, burst_start + burst_len)
        if burst_start <= t < burst_start + burst_len:
            u = (t - burst_start + 0.5) / float(burst_len)
            phase = math.sin(math.pi * u)
        else:
            phase = 0.0

        if action_id == 0:  # squat: vertical drop + knee forward bend
            drop = 10.5 * scale * phase
            hip = np.array([cx, base_y + 2.0 * scale + drop])
            knee = np.array([cx + 9.5 * scale * phase + 2.0 * scale, base_y + 13.0 * scale + 0.35 * drop])
            shoulder = np.array([cx + 1.5 * scale * phase, hip[1] - 13.5 * scale])
            head = np.array([shoulder[0], shoulder[1] - 7.5 * scale])
            elbow = np.array([shoulder[0] + 7.5 * scale, shoulder[1] + 4.5 * scale - 2.0 * scale * phase])
            wrist = np.array([elbow[0] + 7.0 * scale, elbow[1] - 1.5 * scale * phase])
        elif action_id == 1:  # reach: horizontal arm extension forward
            hip = np.array([cx - 3.0 * scale, base_y + 3.0 * scale])
            knee = np.array([cx - 1.5 * scale, base_y + 15.0 * scale])
            shoulder = np.array([cx - 2.5 * scale + 2.5 * scale * phase, hip[1] - 14.0 * scale])
            head = np.array([shoulder[0], shoulder[1] - 7.5 * scale])
            elbow = np.array(
                [shoulder[0] + (5.5 + 6.5 * phase) * scale, shoulder[1] + (4.0 - 4.0 * phase) * scale]
            )
            wrist = np.array(
                [elbow[0] + (5.0 + 7.5 * phase) * scale, elbow[1] + (1.5 - 3.0 * phase) * scale]
            )
        else:  # wave: elevated arm oscillating side-to-side overhead
            hip = np.array([cx, base_y + 3.0 * scale])
            knee = np.array([cx + 1.5 * scale, base_y + 15.0 * scale])
            shoulder = np.array([cx, hip[1] - 14.0 * scale])
            head = np.array([shoulder[0], shoulder[1] - 7.5 * scale])
            osc = math.sin(2.0 * math.pi * phase) * phase
            elbow = np.array(
                [shoulder[0] + (7.5 + 2.0 * phase) * scale, shoulder[1] - (1.0 + 6.0 * phase) * scale]
            )
            wrist = np.array(
                [elbow[0] + (2.5 + 7.5 * osc) * scale, elbow[1] - (5.0 + 5.5 * phase) * scale]
            )

        seq[t] = np.stack([head, shoulder, elbow, wrist, hip, knee], axis=0)
    return seq


def _render_skeleton_frame(
    keypoints: np.ndarray,
    frame_size: int,
    bg_tint: np.ndarray,
    limb_color: tuple[float, float, float],
    rng: np.random.Generator,
) -> np.ndarray:
    """Render an articulated RGB frame (`frame_size x frame_size x 3`) in float32 [0, 1]."""
    grid = np.linspace(0.0, 1.0, frame_size, dtype=np.float32)
    yy, xx = np.meshgrid(grid, grid, indexing="ij")
    bg = np.zeros((frame_size, frame_size, 3), dtype=np.float32)
    tex = 0.04 * np.sin(8.0 * xx + 6.0 * yy)
    for c in range(3):
        bg[:, :, c] = np.clip(bg_tint[c] + 0.06 * yy + tex, 0.04, 0.92)

    img_u8 = np.clip(bg * 255.0, 0, 255).astype(np.uint8)
    col_limb = tuple(int(round(v * 255.0)) for v in limb_color)
    col_torso = (
        min(255, int(col_limb[0] * 0.85 + 25)),
        min(255, int(col_limb[1] * 0.85 + 25)),
        min(255, int(col_limb[2] * 0.85 + 25)),
    )

    pts = [(int(round(float(x))), int(round(float(y)))) for x, y in keypoints]
    # Draw limbs & torso with distinct joints so optical flow and heatmap CNN see rich gradients
    cv2.line(img_u8, pts[1], pts[4], col_torso, thickness=5, lineType=cv2.LINE_AA)  # torso
    cv2.line(img_u8, pts[4], pts[5], col_limb, thickness=4, lineType=cv2.LINE_AA)  # upper leg
    cv2.line(img_u8, pts[1], pts[2], col_limb, thickness=4, lineType=cv2.LINE_AA)  # upper arm
    cv2.line(img_u8, pts[2], pts[3], (240, 200, 70), thickness=3, lineType=cv2.LINE_AA)  # forearm
    # Distinct anatomical joint markers (MoCap-style visual landmarks)
    cv2.circle(img_u8, pts[0], 5, (245, 220, 175), thickness=-1, lineType=cv2.LINE_AA)  # head
    cv2.circle(img_u8, pts[1], 2, (235, 245, 255), thickness=-1, lineType=cv2.LINE_AA)  # shoulder
    cv2.circle(img_u8, pts[2], 2, (255, 165, 65), thickness=-1, lineType=cv2.LINE_AA)  # elbow
    cv2.circle(img_u8, pts[3], 3, (250, 85, 85), thickness=-1, lineType=cv2.LINE_AA)  # wrist
    cv2.circle(img_u8, pts[4], 2, (195, 130, 255), thickness=-1, lineType=cv2.LINE_AA)  # hip
    cv2.circle(img_u8, pts[5], 3, (80, 225, 130), thickness=-1, lineType=cv2.LINE_AA)  # knee

    img_f = img_u8.astype(np.float32) / 255.0
    img_f = cv2.GaussianBlur(img_f, (3, 3), sigmaX=0.45)
    noise = rng.normal(0.0, 0.008, size=img_f.shape).astype(np.float32)
    return np.clip(img_f + noise, 0.0, 1.0)


def generate_video_action_dataset(
    cfg: PoseActionConfig,
) -> dict[str, Any]:
    """Generate video-grouped train/test RGB clips [N, T, H, W, 3] and GT keypoints [N, T, 6, 2]."""
    rng = np.random.default_rng(cfg.seed)

    def _make_split(n_per_class: int, start_vid_id: int) -> dict[str, Any]:
        clips: list[np.ndarray] = []
        kpts_all: list[np.ndarray] = []
        labels: list[int] = []
        video_ids: list[int] = []
        burst_windows: list[tuple[int, int]] = []
        vid_id = start_vid_id

        for action_id in range(len(ACTION_NAMES)):
            for _ in range(n_per_class):
                scale_ratio = cfg.frame_size / 64.0
                cx = float(rng.uniform(25.0, 34.0)) * scale_ratio
                base_y = float(rng.uniform(34.0, 39.0)) * scale_ratio
                scale = float(rng.uniform(0.92, 1.08)) * scale_ratio
                burst_len = 6
                burst_start = int(rng.integers(2, cfg.clip_len - burst_len - 1))
                bg_tint = rng.uniform(0.12, 0.24, size=3).astype(np.float32)
                limb_color = (
                    float(rng.uniform(0.20, 0.35)),
                    float(rng.uniform(0.55, 0.80)),
                    float(rng.uniform(0.75, 0.95)),
                )
                seq_kp = _action_keypoint_sequence(
                    action_id=action_id,
                    clip_len=cfg.clip_len,
                    cx=cx,
                    base_y=base_y,
                    scale=scale,
                    burst_start=burst_start,
                    burst_len=burst_len,
                )
                seq_kp = np.clip(seq_kp, 4.0, float(cfg.frame_size - 5))
                frames = np.stack(
                    [
                        _render_skeleton_frame(seq_kp[t], cfg.frame_size, bg_tint, limb_color, rng)
                        for t in range(cfg.clip_len)
                    ],
                    axis=0,
                )
                clips.append(frames)
                kpts_all.append(seq_kp)
                labels.append(action_id)
                video_ids.append(vid_id)
                burst_windows.append((burst_start, burst_start + burst_len))
                vid_id += 1

        return {
            "clips": np.stack(clips, axis=0),  # [N, T, H, W, 3]
            "keypoints": np.stack(kpts_all, axis=0),  # [N, T, 6, 2]
            "labels": np.asarray(labels, dtype=np.int64),
            "video_ids": np.asarray(video_ids, dtype=np.int64),
            "burst_windows": burst_windows,
        }

    train_split = _make_split(cfg.n_train_videos_per_class, start_vid_id=0)
    test_split = _make_split(cfg.n_test_videos_per_class, start_vid_id=1000)
    return {"train": train_split, "test": test_split}


def compute_clip_optical_flow(
    clip_rgb: np.ndarray,
    gt_keypoints: np.ndarray,
) -> dict[str, Any]:
    """Compute dense Farneback optical flow + sparse PyrLK tracks and verify against GT motion."""
    grays = [
        cv2.cvtColor(np.clip(frame * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        for frame in clip_rgb
    ]
    t_len = len(grays)
    flow_fields: list[np.ndarray] = []
    frame_energies = np.zeros(t_len, dtype=np.float32)

    for t in range(t_len - 1):
        flow = cv2.calcOpticalFlowFarneback(
            grays[t],
            grays[t + 1],
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=9,
            iterations=3,
            poly_n=5,
            poly_sigma=1.1,
            flags=0,
        )
        flow_fields.append(flow)
        mag = np.sqrt(flow[:, :, 0] ** 2 + flow[:, :, 1] ** 2)
        energy = float(mag.mean())
        frame_energies[t] = max(frame_energies[t], energy)
        frame_energies[t + 1] = max(frame_energies[t + 1], energy)

    # Identify peak-motion frame pair for quantitative direction verification & PyrLK tracks
    peak_t = int(np.argmax([float(np.linalg.norm(f, axis=-1).mean()) for f in flow_fields]))
    peak_flow = flow_fields[peak_t]

    # Sparse Lucas-Kanade tracking initialized on keypoints at peak_t
    p0 = gt_keypoints[peak_t].reshape(-1, 1, 2).astype(np.float32)
    p1, status, _ = cv2.calcOpticalFlowPyrLK(
        grays[peak_t],
        grays[peak_t + 1],
        p0,
        None,
        winSize=(13, 13),
        maxLevel=2,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
    )

    gt_disp = gt_keypoints[peak_t + 1] - gt_keypoints[peak_t]  # [6, 2]
    lk_disp = (p1.reshape(-1, 2) - p0.reshape(-1, 2)) if p1 is not None else np.zeros_like(gt_disp)

    # Sample local 5x5 Farneback displacement around moving keypoints (norm > 0.8 px)
    fb_cosines: list[float] = []
    lk_cosines: list[float] = []
    lk_epes: list[float] = []
    h, w = grays[0].shape
    for k_idx in range(gt_disp.shape[0]):
        gt_v = gt_disp[k_idx]
        gt_norm = float(np.linalg.norm(gt_v))
        if gt_norm < 0.8:
            continue
        x0 = int(np.clip(round(float(gt_keypoints[peak_t, k_idx, 0])), 2, w - 3))
        y0 = int(np.clip(round(float(gt_keypoints[peak_t, k_idx, 1])), 2, h - 3))
        patch_flow = peak_flow[y0 - 2 : y0 + 3, x0 - 2 : x0 + 3].reshape(-1, 2)
        # Pick top-magnitude vectors inside the limb patch (background pixels have 0 flow)
        norms = np.linalg.norm(patch_flow, axis=-1)
        top_k = patch_flow[np.argsort(norms)[-5:]]
        fb_v = top_k.mean(axis=0)
        fb_norm = float(np.linalg.norm(fb_v))
        if fb_norm > 1e-4:
            fb_cosines.append(float(np.dot(fb_v, gt_v) / (fb_norm * gt_norm)))
        if status is not None and int(status[k_idx, 0]) == 1:
            lk_v = lk_disp[k_idx]
            lk_norm = float(np.linalg.norm(lk_v))
            if lk_norm > 1e-4:
                lk_cosines.append(float(np.dot(lk_v, gt_v) / (lk_norm * gt_norm)))
            lk_epes.append(float(np.linalg.norm(lk_v - gt_v)))

    # HSV optical flow visualization for Panel 1
    mag, ang = cv2.cartToPolar(peak_flow[:, :, 0], peak_flow[:, :, 1])
    hsv = np.zeros((h, w, 3), dtype=np.uint8)
    hsv[:, :, 0] = np.clip(ang * 180.0 / np.pi / 2.0, 0, 179).astype(np.uint8)
    hsv[:, :, 1] = 255
    hsv[:, :, 2] = np.clip(mag / (float(mag.max()) + 1e-6) * 255.0, 0, 255).astype(np.uint8)
    flow_rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0

    active_energy = float(frame_energies[peak_t])
    idle_energy = float(min(frame_energies[0], frame_energies[-1]))

    return {
        "frame_energies": frame_energies,
        "peak_t": peak_t,
        "peak_flow_rgb": flow_rgb,
        "lk_p0": p0.reshape(-1, 2),
        "lk_p1": p1.reshape(-1, 2) if p1 is not None else p0.reshape(-1, 2),
        "farneback_dir_cosine": float(np.mean(fb_cosines)) if fb_cosines else 0.0,
        "pyrlk_dir_cosine": float(np.mean(lk_cosines)) if lk_cosines else 0.0,
        "pyrlk_mean_epe_px": float(np.mean(lk_epes)) if lk_epes else 0.0,
        "active_vs_idle_energy_ratio": active_energy / max(idle_energy, 1e-4),
    }


def render_gaussian_heatmaps(
    keypoints: np.ndarray,
    frame_size: int,
    heatmap_size: int,
    sigma: float = 1.8,
) -> np.ndarray:
    """Create [N, K, H_m, W_m] 2D Gaussian target heatmaps for continuous keypoint supervision."""
    n, k_count, _ = keypoints.shape
    scale = heatmap_size / float(frame_size)
    coords = np.arange(heatmap_size, dtype=np.float32)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    heatmaps = np.zeros((n, k_count, heatmap_size, heatmap_size), dtype=np.float32)
    inv_2s2 = 1.0 / (2.0 * sigma * sigma)
    for i in range(n):
        for k in range(k_count):
            kx = keypoints[i, k, 0] * scale
            ky = keypoints[i, k, 1] * scale
            heatmaps[i, k] = np.exp(-((xx - kx) ** 2 + (yy - ky) ** 2) * inv_2s2)
    return heatmaps


def soft_argmax_2d(
    heatmaps: torch.Tensor,
    frame_size: int,
    beta: float = 16.0,
) -> torch.Tensor:
    """Differentiable 2D spatial soft-argmax decoding [B, K, H_m, W_m] -> [B, K, 2] in pixel coords."""
    b, k_count, hm_h, hm_w = heatmaps.shape
    probs = F.softmax(heatmaps.reshape(b, k_count, -1) * beta, dim=-1).reshape(b, k_count, hm_h, hm_w)
    scale = float(frame_size) / float(hm_w)
    xs = torch.arange(hm_w, device=heatmaps.device, dtype=heatmaps.dtype) * scale
    ys = torch.arange(hm_h, device=heatmaps.device, dtype=heatmaps.dtype) * scale
    exp_x = (probs.sum(dim=2) * xs.view(1, 1, hm_w)).sum(dim=-1)
    exp_y = (probs.sum(dim=3) * ys.view(1, 1, hm_h)).sum(dim=-1)
    return torch.stack([exp_x, exp_y], dim=-1)


def decode_heatmap_peaks(
    heatmaps: torch.Tensor,
    frame_size: int,
) -> np.ndarray:
    """Decode subpixel 2D coordinates via argmax peak + 3x3 local center-of-mass refinement."""
    hm = heatmaps.detach().cpu().numpy()
    b, k_count, hm_h, hm_w = hm.shape
    scale_x = float(frame_size) / float(hm_w)
    scale_y = float(frame_size) / float(hm_h)
    coords = np.zeros((b, k_count, 2), dtype=np.float32)
    for i in range(b):
        for k in range(k_count):
            plane = hm[i, k]
            flat_idx = int(np.argmax(plane))
            py, px = divmod(flat_idx, hm_w)
            y0, y1 = max(0, py - 1), min(hm_h, py + 2)
            x0, x1 = max(0, px - 1), min(hm_w, px + 2)
            patch = np.maximum(plane[y0:y1, x0:x1], 0.0)
            w_sum = float(patch.sum())
            if w_sum > 1e-6:
                gy, gx = np.meshgrid(
                    np.arange(y0, y1, dtype=np.float32),
                    np.arange(x0, x1, dtype=np.float32),
                    indexing="ij",
                )
                rx = float((patch * gx).sum() / w_sum)
                ry = float((patch * gy).sum() / w_sum)
            else:
                rx, ry = float(px), float(py)
            coords[i, k, 0] = rx * scale_x
            coords[i, k, 1] = ry * scale_y
    return coords


class CompactHeatmapPoseNet(nn.Module):
    """Cross-CPU deterministic GroupNorm Hourglass/U-Net CNN predicting K=6 2D Gaussian heatmaps."""

    def __init__(self, num_keypoints: int = 6) -> None:
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(3, 12, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, 12),
            nn.GELU(),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(12, 20, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, 20),
            nn.GELU(),
        )
        self.bottleneck = nn.Sequential(
            nn.Conv2d(20, 24, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, 24),
            nn.GELU(),
            nn.Conv2d(24, 20, kernel_size=3, padding=1),
            nn.GroupNorm(4, 20),
            nn.GELU(),
        )
        self.dec2 = nn.Sequential(
            nn.Conv2d(40, 16, kernel_size=3, padding=1),
            nn.GroupNorm(4, 16),
            nn.GELU(),
        )
        self.dec1 = nn.Sequential(
            nn.Conv2d(28, 12, kernel_size=3, padding=1),
            nn.GroupNorm(4, 12),
            nn.GELU(),
            nn.Conv2d(12, num_keypoints, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)  # 24x24
        e2 = self.enc2(e1)  # 12x12
        b = self.bottleneck(e2)  # 6x6
        u2 = F.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        return self.dec1(torch.cat([u1, e1], dim=1))  # [B, K, 24, 24]


def evaluate_pck_and_oks(
    pred_kpts: np.ndarray,
    gt_kpts: np.ndarray,
    alpha: float = 0.15,
    frame_size: float = 64.0,
) -> dict[str, float]:
    """Compute exact PCK@alpha (normalized by torso/person scale) and COCO Object Keypoint Similarity."""
    dists = np.linalg.norm(pred_kpts - gt_kpts, axis=-1)  # [N, K]
    # Person reference scale: max(torso length * 2.5, bounding-box sqrt area, 24.0)
    torso = np.linalg.norm(gt_kpts[:, 1, :] - gt_kpts[:, 4, :], axis=-1)  # [N]
    norm_scale = np.maximum(torso * 2.4, frame_size * 0.45)  # [N]

    pck = float((dists <= alpha * norm_scale[:, None]).mean())

    # COCO OKS: exp(-d_i^2 / (2 * s^2 * kappa_i^2)), where kappa_i = 2 * sigma_i
    kappas = 2.0 * OKS_SIGMAS[None, :]
    s_scale = norm_scale[:, None] * 1.15
    oks_per_kp = np.exp(-(dists**2) / (2.0 * (s_scale**2) * (kappas**2)))
    mean_oks = float(oks_per_kp.mean())
    mean_px_err = float(dists.mean())
    return {
        "pck_at_015": pck,
        "mean_oks": mean_oks,
        "mean_keypoint_error_px": mean_px_err,
    }


def train_and_evaluate_heatmap_pose(
    dataset: dict[str, Any],
    cfg: PoseActionConfig,
) -> dict[str, Any]:
    """Train GroupNorm 2D Gaussian-heatmap pose estimator and evaluate PCK@0.15 & OKS on unseen videos."""
    set_deterministic_seed(cfg.seed + 100)
    # Sample 4 frames per video (stride 3) for fast, diverse training
    tr_frames = dataset["train"]["clips"][:, ::3].reshape(-1, cfg.frame_size, cfg.frame_size, 3)
    tr_kpts = dataset["train"]["keypoints"][:, ::3].reshape(-1, 6, 2)
    te_frames = dataset["test"]["clips"][:, ::3].reshape(-1, cfg.frame_size, cfg.frame_size, 3)
    te_kpts = dataset["test"]["keypoints"][:, ::3].reshape(-1, 6, 2)

    tr_hm = render_gaussian_heatmaps(tr_kpts, cfg.frame_size, cfg.heatmap_size, sigma=1.6)
    x_tr = torch.from_numpy(np.ascontiguousarray(tr_frames.transpose(0, 3, 1, 2))).float()
    y_tr = torch.from_numpy(tr_hm).float()
    k_tr = torch.from_numpy(tr_kpts).float()
    x_te = torch.from_numpy(np.ascontiguousarray(te_frames.transpose(0, 3, 1, 2))).float()

    model = CompactHeatmapPoseNet(num_keypoints=6)
    opt = torch.optim.AdamW(model.parameters(), lr=6.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.pose_epochs)

    batch_size = 16
    loss_hist: list[float] = []
    model.train()
    for _epoch in range(cfg.pose_epochs):
        perm = torch.randperm(x_tr.shape[0])
        ep_loss = 0.0
        n_batches = 0
        for i in range(0, x_tr.shape[0], batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            pred_hm = model(x_tr[idx])
            fg_weight = 1.0 + 12.0 * y_tr[idx]
            hm_loss = (fg_weight * (pred_hm - y_tr[idx]) ** 2).mean()
            coord_pred = soft_argmax_2d(pred_hm, frame_size=cfg.frame_size, beta=8.0)
            coord_loss = F.smooth_l1_loss(coord_pred, k_tr[idx]) * 0.008
            (hm_loss + coord_loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt.step()
            ep_loss += float(hm_loss.item())
            n_batches += 1
        sched.step()
        loss_hist.append(ep_loss / max(n_batches, 1))

    model.eval()
    with torch.no_grad():
        te_hm_pred = model(x_te)
        te_kpts_pred = decode_heatmap_peaks(te_hm_pred, frame_size=cfg.frame_size)

    metrics = evaluate_pck_and_oks(te_kpts_pred, te_kpts, alpha=0.15, frame_size=float(cfg.frame_size))

    # Pick an active test frame for Panel 2 visualization
    demo_idx = 2
    return {
        "model": model,
        "initial_hm_mse": loss_hist[0],
        "final_hm_mse": loss_hist[-1],
        "pck_at_015": metrics["pck_at_015"],
        "mean_oks": metrics["mean_oks"],
        "mean_keypoint_error_px": metrics["mean_keypoint_error_px"],
        "demo_frame": te_frames[demo_idx],
        "demo_gt_kpts": te_kpts[demo_idx],
        "demo_pred_kpts": te_kpts_pred[demo_idx],
        "demo_pred_heatmap_sum": te_hm_pred[demo_idx].clamp_min(0.0).sum(dim=0).numpy(),
    }


class Factorized2Plus1DActionNet(nn.Module):
    """Factorized (2+1)D Spatio-Temporal Action Classifier (Spatial Conv2d + Temporal Conv1d + GroupNorm)."""

    def __init__(self, in_channels: int = 3, num_classes: int = 3) -> None:
        super().__init__()
        # Spatial 2D block applied independently per frame
        self.spatial = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 24, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, 24),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.spatial_proj = nn.Sequential(
            nn.Linear(24 * 16, 32),
            nn.GroupNorm(4, 32),
            nn.ReLU(inplace=True),
        )
        # Temporal 1D convolutions across clip frames T
        self.temporal = nn.Sequential(
            nn.Conv1d(32, 32, kernel_size=3, padding=1),
            nn.GroupNorm(4, 32),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 32, kernel_size=3, padding=1),
            nn.GroupNorm(4, 32),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(32, num_classes)

    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        # clips: [B, T, C, H, W]
        b, t_len, c, h, w = clips.shape
        x = clips.reshape(b * t_len, c, h, w)
        s = self.spatial(x).reshape(b * t_len, -1)
        s = self.spatial_proj(s).reshape(b, t_len, 32).transpose(1, 2)  # [B, 32, T]
        tmp = self.temporal(s)  # [B, 32, T]
        pooled = tmp.mean(dim=-1)
        return self.classifier(pooled)


def select_clip_indices(
    frame_energies: np.ndarray,
    k_frames: int,
    strategy: str,
) -> np.ndarray:
    """Sample k frame indices uniformly or guided by Farneback optical-flow energy."""
    t_len = frame_energies.shape[0]
    if strategy == "uniform":
        return np.linspace(0, t_len - 1, k_frames).round().astype(np.int64)
    if strategy == "motion_guided":
        # Pick top-k highest-energy frames and preserve chronological order
        top_idx = np.argsort(frame_energies)[-k_frames:]
        return np.sort(top_idx).astype(np.int64)
    raise ValueError(f"Unsupported sampling strategy: {strategy!r}")


def _downsample_clips_32(clips: np.ndarray) -> np.ndarray:
    """Downsample [N, T, H, W, 3] clips to 32x32 for fast CPU (2+1)D training."""
    n, t_len, _, _, c = clips.shape
    out = np.empty((n, t_len, 32, 32, c), dtype=np.float32)
    for i in range(n):
        for t in range(t_len):
            out[i, t] = cv2.resize(clips[i, t], (32, 32), interpolation=cv2.INTER_AREA)
    return out


def _train_2plus1d_classifier(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    epochs: int,
    seed: int,
) -> float:
    """Train Factorized2Plus1DActionNet on RGB + temporal delta channels and return test accuracy."""
    set_deterministic_seed(seed)

    def _to_rgb_plus_delta(arr: np.ndarray) -> torch.Tensor:
        t_rgb = torch.from_numpy(np.ascontiguousarray(arr.transpose(0, 1, 4, 2, 3))).float()
        t_delta = t_rgb - t_rgb[:, :1]  # motion relative to clip start removes static room tint
        return torch.cat([t_rgb, t_delta], dim=2)  # [B, T, 6, 32, 32]

    tr_t = _to_rgb_plus_delta(x_tr)
    te_t = _to_rgb_plus_delta(x_te)
    y_tr_t = torch.from_numpy(y_tr).long()

    model = Factorized2Plus1DActionNet(in_channels=6, num_classes=3)
    opt = torch.optim.AdamW(model.parameters(), lr=8.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        logits = model(tr_t)
        loss = F.cross_entropy(logits, y_tr_t)
        loss.backward()
        opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        preds = model(te_t).argmax(dim=-1).numpy()
    return float((preds == y_te).mean())


def _clip_farneback_energies(clips_32: np.ndarray) -> np.ndarray:
    """Fast per-frame Farneback optical flow energy [N, T] on 32x32 clips."""
    n, t_len = clips_32.shape[:2]
    energies = np.zeros((n, t_len), dtype=np.float32)
    for i in range(n):
        grays = [
            cv2.cvtColor(np.clip(clips_32[i, t] * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
            for t in range(t_len)
        ]
        for t in range(t_len - 1):
            flow = cv2.calcOpticalFlowFarneback(
                grays[t], grays[t + 1], None, 0.5, 2, 7, 2, 5, 1.1, 0
            )
            e = float(np.sqrt(flow[:, :, 0] ** 2 + flow[:, :, 1] ** 2).mean())
            energies[i, t] = max(energies[i, t], e)
            energies[i, t + 1] = max(energies[i, t + 1], e)
    return energies


def run_sampling_and_leakage_audit(
    dataset: dict[str, Any],
    cfg: PoseActionConfig,
) -> dict[str, Any]:
    """Compare uniform vs motion-guided sampling & audit same-video temporal split leakage."""
    tr_clips = dataset["train"]["clips"]
    tr_labels = dataset["train"]["labels"]
    te_clips = dataset["test"]["clips"]
    te_labels = dataset["test"]["labels"]

    k_sub = 4
    tr_small = _downsample_clips_32(tr_clips)
    te_small = _downsample_clips_32(te_clips)
    tr_energies = _clip_farneback_energies(tr_small)
    te_energies = _clip_farneback_energies(te_small)

    def _gather_subclips(small: np.ndarray, energies: np.ndarray, strat: str) -> tuple[np.ndarray, float]:
        sub_list: list[np.ndarray] = []
        captured: list[float] = []
        for i in range(len(small)):
            idx = select_clip_indices(energies[i], k_sub, strat)
            sub_list.append(small[i, idx])
            captured.append(float(energies[i, idx].sum() / max(float(energies[i].sum()), 1e-6)))
        return np.stack(sub_list, axis=0), float(np.mean(captured))

    tr_unif, unif_energy_frac = _gather_subclips(tr_small, tr_energies, "uniform")
    te_unif, _ = _gather_subclips(te_small, te_energies, "uniform")
    tr_mot, mot_energy_frac = _gather_subclips(tr_small, tr_energies, "motion_guided")
    te_mot, _ = _gather_subclips(te_small, te_energies, "motion_guided")

    acc_uniform = _train_2plus1d_classifier(tr_unif, tr_labels, te_unif, te_labels, cfg.action_epochs, cfg.seed + 200)
    acc_motion = _train_2plus1d_classifier(tr_mot, tr_labels, te_mot, te_labels, cfg.action_epochs, cfg.seed + 201)

    # Same-video frame-split leakage audit:
    # Build 18 fixed-camera videos where each video has a unique 8-D room background signature
    # (classic fixed-camera confound) + weak noisy action signal, and compare:
    # (a) leaky random frame split vs. (b) honest video-grouped split!
    rng = np.random.default_rng(cfg.seed + 300)
    n_vids = 18
    frames_per_vid = 12
    room_frames: list[np.ndarray] = []
    room_labels: list[int] = []
    room_vids: list[int] = []
    for vid in range(n_vids):
        cls_id = vid % 3
        room_sig = rng.normal(0.0, 1.4, size=8).astype(np.float32)
        for _ in range(frames_per_vid):
            feat = np.concatenate(
                [
                    room_sig + rng.normal(0.0, 0.08, size=8),
                    np.eye(3, dtype=np.float32)[cls_id] * 0.25 + rng.normal(0.0, 0.55, size=3),
                ]
            ).astype(np.float32)
            room_frames.append(feat)
            room_labels.append(cls_id)
            room_vids.append(vid)

    x_room = np.stack(room_frames, axis=0)
    y_room = np.asarray(room_labels, dtype=np.int64)
    v_room = np.asarray(room_vids, dtype=np.int64)

    def _fit_eval_mlp(tr_mask: np.ndarray, te_mask: np.ndarray, s: int) -> float:
        set_deterministic_seed(s)
        net = nn.Sequential(nn.Linear(11, 32), nn.ReLU(), nn.Linear(32, 3))
        opt = torch.optim.AdamW(net.parameters(), lr=2.5e-2, weight_decay=1e-4)
        xt = torch.from_numpy(x_room[tr_mask]).float()
        yt = torch.from_numpy(y_room[tr_mask]).long()
        xv = torch.from_numpy(x_room[te_mask]).float()
        yv = y_room[te_mask]
        for _ in range(60):
            opt.zero_grad()
            F.cross_entropy(net(xt), yt).backward()
            opt.step()
        with torch.no_grad():
            return float((net(xv).argmax(dim=-1).numpy() == yv).mean())

    # (a) Leaky random frame split (frames from ALL 18 videos land in both train and val!)
    perm_idx = rng.permutation(len(x_room))
    leaky_tr = np.zeros(len(x_room), dtype=bool)
    leaky_tr[perm_idx[: int(0.75 * len(x_room))]] = True
    leaky_val_acc = _fit_eval_mlp(leaky_tr, ~leaky_tr, cfg.seed + 310)

    # (b) Honest video-grouped split (6 unseen videos held out completely)
    grouped_tr = v_room < 12
    grouped_val_acc = _fit_eval_mlp(grouped_tr, ~grouped_tr, cfg.seed + 311)

    return {
        "uniform_energy_fraction": unif_energy_frac,
        "motion_guided_energy_fraction": mot_energy_frac,
        "uniform_2plus1d_acc": acc_uniform,
        "motion_guided_2plus1d_acc": acc_motion,
        "leaky_same_video_val_acc": leaky_val_acc,
        "grouped_video_val_acc": grouped_val_acc,
        "leakage_inflation_gap": leaky_val_acc - grouped_val_acc,
    }


def audit_bounded_ring_buffer_streaming(
    window_size: int = 8,
    total_frames: int = 140,
    frame_shape: tuple[int, int, int] = (64, 64, 3),
) -> dict[str, Any]:
    """Verify constant O(W) RAM via collections.deque(maxlen=W) vs linear O(T) unbounded list."""
    ring: deque[np.ndarray] = deque(maxlen=window_size)
    frame_bytes = int(np.prod(frame_shape)) * 4  # float32
    max_ring_len = 0
    ring_bytes_trace: list[int] = []
    unbounded_bytes_trace: list[int] = []

    for step in range(1, total_frames + 1):
        frame = np.empty(frame_shape, dtype=np.float32)
        ring.append(frame)
        max_ring_len = max(max_ring_len, len(ring))
        ring_bytes_trace.append(len(ring) * frame_bytes)
        unbounded_bytes_trace.append(step * frame_bytes)

    return {
        "window_size": window_size,
        "total_frames": total_frames,
        "max_ring_len": max_ring_len,
        "final_ring_bytes": ring_bytes_trace[-1],
        "final_unbounded_bytes": unbounded_bytes_trace[-1],
        "memory_savings_ratio": float(unbounded_bytes_trace[-1] / max(ring_bytes_trace[-1], 1)),
    }


def run_pose_action_lab(
    config: PoseActionConfig | None = None,
) -> dict[str, Any]:
    """Run complete offline Optical Flow, 2D Heatmap Pose, (2+1)D Action, and Ring-Buffer lab."""
    cfg = config or PoseActionConfig()
    dataset = generate_video_action_dataset(cfg)

    # Evaluate optical flow on a reach clip (clean horizontal limb motion)
    demo_clip_idx = cfg.n_test_videos_per_class  # first "reach" test video
    flow_report = compute_clip_optical_flow(
        dataset["test"]["clips"][demo_clip_idx],
        dataset["test"]["keypoints"][demo_clip_idx],
    )
    pose_report = train_and_evaluate_heatmap_pose(dataset, cfg)
    action_report = run_sampling_and_leakage_audit(dataset, cfg)
    stream_report = audit_bounded_ring_buffer_streaming(
        window_size=cfg.ring_buffer_window,
        total_frames=cfg.stream_frames,
        frame_shape=(cfg.frame_size, cfg.frame_size, 3),
    )
    return {
        "config": cfg,
        "optical_flow": flow_report,
        "pose": pose_report,
        "action": action_report,
        "streaming": stream_report,
    }


def plot_pose_action_diagnostics(
    report: dict[str, Any],
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Render 3-panel diagnostic grid: Optical Flow + PyrLK, Heatmap Skeleton, Sampling & Leakage."""
    flow = report["optical_flow"]
    pose = report["pose"]
    act = report["action"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=120)

    # Panel 1: Dense Farneback HSV Optical Flow + Sparse PyrLK arrows
    axes[0].imshow(flow["peak_flow_rgb"])
    p0 = flow["lk_p0"]
    p1 = flow["lk_p1"]
    for i in range(len(p0)):
        axes[0].arrow(
            float(p0[i, 0]),
            float(p0[i, 1]),
            float(p1[i, 0] - p0[i, 0]) * 1.8,
            float(p1[i, 1] - p0[i, 1]) * 1.8,
            color="white",
            head_width=1.8,
            linewidth=1.4,
            length_includes_head=True,
        )
    axes[0].set_title(
        f"Farneback HSV Flow + PyrLK Tracks\n"
        f"Dir cos: FB={flow['farneback_dir_cosine']:.2f} | LK={flow['pyrlk_dir_cosine']:.2f}",
        fontsize=9.5,
    )
    axes[0].axis("off")

    # Panel 2: Predicted 2D Gaussian Heatmaps + Decoded Skeleton Overlay
    axes[1].imshow(np.clip(pose["demo_frame"], 0.0, 1.0))
    hm_up = cv2.resize(
        pose["demo_pred_heatmap_sum"].astype(np.float32),
        (pose["demo_frame"].shape[1], pose["demo_frame"].shape[0]),
        interpolation=cv2.INTER_CUBIC,
    )
    hm_up = (hm_up - hm_up.min()) / (float(hm_up.max() - hm_up.min()) + 1e-8)
    axes[1].imshow(hm_up, cmap="inferno", alpha=0.40)
    pred_kp = pose["demo_pred_kpts"]
    for u, v in SKELETON_EDGES:
        axes[1].plot(
            [pred_kp[u, 0], pred_kp[v, 0]],
            [pred_kp[u, 1], pred_kp[v, 1]],
            color="#38bdf8",
            linewidth=2.0,
        )
    axes[1].scatter(pred_kp[:, 0], pred_kp[:, 1], c="#fde047", s=26, edgecolors="black", zorder=5)
    axes[1].set_title(
        f"2D Heatmap Pose (GroupNorm CNN)\n"
        f"PCK@0.15={pose['pck_at_015']:.2f} | OKS={pose['mean_oks']:.2f}",
        fontsize=9.5,
    )
    axes[1].axis("off")

    # Panel 3: Motion-Guided vs Uniform Energy/Acc + Same-Video Leakage Gap
    labels = ["Unif\nEnergy", "Motion\nEnergy", "(2+1)D\nMotion", "Leaky\nSplit", "Grouped\nSplit"]
    vals = [
        act["uniform_energy_fraction"],
        act["motion_guided_energy_fraction"],
        act["motion_guided_2plus1d_acc"],
        act["leaky_same_video_val_acc"],
        act["grouped_video_val_acc"],
    ]
    colors = ["#94a3b8", "#10b981", "#2563eb", "#ef4444", "#f59e0b"]
    bars = axes[2].bar(labels, vals, color=colors, width=0.62)
    axes[2].set_ylim(0.0, 1.15)
    axes[2].set_ylabel("Ratio / Accuracy", fontsize=9)
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)
    for bar, v in zip(bars, vals, strict=True):
        axes[2].text(bar.get_x() + bar.get_width() / 2.0, v + 0.03, f"{v:.2f}", ha="center", fontsize=8.5)
    axes[2].set_title(
        f"Motion Sampling & Split Leakage Audit\n"
        f"Leakage Gap = +{act['leakage_inflation_gap']:.2f}",
        fontsize=9.5,
    )

    fig.tight_layout()
    if out_path is not None:
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_file, dpi=120, bbox_inches="tight")
    return fig


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Track 06 / Station 12 Pose Estimation & Action Recognition lab."""
    parser = argparse.ArgumentParser(
        description="Optical Flow, 2D Heatmap Pose & Factorized (2+1)D Action Recognition Lab."
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument("--epochs", type=int, default=26, help="Training epochs for Pose & Action nets.")
    parser.add_argument("--fast", action="store_true", help="Fast smoke mode for quick CLI rendering.")
    parser.add_argument("--out", type=str, default=None, help="Optional PNG output path.")
    args = parser.parse_args(argv)

    cfg = PoseActionConfig(
        seed=args.seed,
        n_train_videos_per_class=4 if args.fast else 8,
        n_test_videos_per_class=2 if args.fast else 4,
        pose_epochs=10 if args.fast else args.epochs,
        action_epochs=10 if args.fast else min(args.epochs, 24),
    )
    report = run_pose_action_lab(cfg)

    fl = report["optical_flow"]
    po = report["pose"]
    ac = report["action"]
    st = report["streaming"]

    print(
        f"[OpticalFlow] FB_dir_cos={fl['farneback_dir_cosine']:.3f} | "
        f"PyrLK_dir_cos={fl['pyrlk_dir_cosine']:.3f} | PyrLK_EPE={fl['pyrlk_mean_epe_px']:.2f}px"
    )
    print(
        f"[PoseHeatmap] HM_MSE {po['initial_hm_mse']:.4f} -> {po['final_hm_mse']:.4f} | "
        f"PCK@0.15={po['pck_at_015']:.3f} | OKS={po['mean_oks']:.3f}"
    )
    print(
        f"[Action(2+1)D] energy_frac: unif={ac['uniform_energy_fraction']:.2f} vs "
        f"motion={ac['motion_guided_energy_fraction']:.2f} | "
        f"acc_motion={ac['motion_guided_2plus1d_acc']:.3f} | "
        f"leakage: leaky={ac['leaky_same_video_val_acc']:.2f} vs grouped={ac['grouped_video_val_acc']:.2f}"
    )
    print(
        f"[RingBuffer] maxlen={st['window_size']} | max_len={st['max_ring_len']} | "
        f"savings={st['memory_savings_ratio']:.1f}x across {st['total_frames']} frames"
    )

    if args.out is not None:
        fig = plot_pose_action_diagnostics(report, out_path=args.out)
        plt.close(fig)
        print(f"Saved diagnostic plot to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
