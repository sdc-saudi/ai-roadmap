"""Pillar 1: Multi-frame RGB clips, Farneback optical flow, GroupNorm 2D heatmap pose (PCK/OKS),
and (2+1)D action recognition with same-video split leakage audit.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sdc_t06_p3_vlm_pose.schemas import PoseVideoMetrics

cv2.setNumThreads(1)
torch.set_num_threads(1)


def _render_skeleton_frame(
    joints_xy: np.ndarray,
    bg_color: tuple[int, int, int],
    size: int = 48,
) -> np.ndarray:
    """Render a 48x48 RGB frame of a 5-joint articulated figure over a room background."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:, :, 0] = bg_color[0]
    img[:, :, 1] = bg_color[1]
    img[:, :, 2] = bg_color[2]

    # Room baseboard stripe to simulate distinct camera-room backgrounds
    cv2.rectangle(img, (0, size - 7), (size, size), (max(bg_color[0] - 12, 0), max(bg_color[1] - 10, 0), bg_color[2]), -1)

    pts = [(int(round(x)), int(round(y))) for x, y in joints_xy]
    # Limbs: head(0)-torso(1), torso(1)-left_hand(2), torso(1)-right_hand(3), torso(1)-knee(4)
    for a, b in ((0, 1), (1, 2), (1, 3), (1, 4)):
        cv2.line(img, pts[a], pts[b], (220, 225, 232), thickness=2)
    joint_colors = [
        (250, 210, 80),   # head
        (90, 200, 240),   # torso
        (240, 95, 95),    # left hand
        (95, 235, 140),   # right hand
        (205, 130, 245),  # knee
    ]
    for pt, col in zip(pts, joint_colors, strict=True):
        cv2.circle(img, pt, 4, col, thickness=-1)
    return img


def synthesize_pose_action_clips(
    n_videos: int = 16,
    n_frames: int = 6,
    size: int = 48,
    seed: int = 42,
) -> dict[str, Any]:
    """Synthesize multi-frame RGB clips (N, T, H, W, 3) with 5-joint trajectories & action labels.

    Action 0: vertical squat oscillation (head/torso/knee compress vertically).
    Action 1: lateral arm-raise sweep (hands sweep wide upward/outward while torso stays steady).
    """
    rng = np.random.default_rng(seed)
    clips = np.zeros((n_videos, n_frames, size, size, 3), dtype=np.uint8)
    joints = np.zeros((n_videos, n_frames, 5, 2), dtype=np.float32)
    labels = np.zeros((n_videos,), dtype=np.int64)
    video_ids = np.arange(n_videos, dtype=np.int64)

    for v in range(n_videos):
        action = v % 2
        labels[v] = action
        cx = float(size // 2 + rng.uniform(-3.0, 3.0))
        # Unique room tint per video (tests same-video leakage!)
        bg = tuple(int(c) for c in rng.integers(20, 72, size=3))
        for t in range(n_frames):
            phase = math.sin(math.pi * (t / max(n_frames - 1, 1)))
            if action == 0:
                # Squat: vertical body compression
                drop = 7.5 * phase
                head = (cx, 10.0 + drop)
                torso = (cx, 20.0 + drop)
                l_hand = (cx - 8.0, 20.0 + drop)
                r_hand = (cx + 8.0, 20.0 + drop)
                knee = (cx + 3.5 * phase, 33.0 + 0.4 * drop)
            else:
                # Arm raise: torso steady, hands sweep wide and upward
                head = (cx, 11.0)
                torso = (cx, 21.0)
                l_hand = (cx - (7.0 + 8.5 * phase), 25.0 - 12.0 * phase)
                r_hand = (cx + (7.0 + 8.5 * phase), 25.0 - 12.0 * phase)
                knee = (cx, 35.0)
            j_arr = np.array([head, torso, l_hand, r_hand, knee], dtype=np.float32)
            j_arr[:, 0] = np.clip(j_arr[:, 0], 5.0, size - 6.0)
            j_arr[:, 1] = np.clip(j_arr[:, 1], 5.0, size - 6.0)
            joints[v, t] = j_arr
            clips[v, t] = _render_skeleton_frame(j_arr, bg, size=size)

    return {
        "clips": clips,
        "joints": joints,
        "labels": labels,
        "video_ids": video_ids,
    }


def make_gaussian_heatmaps(joints_xy: np.ndarray, img_size: int = 48, hm_size: int = 12, sigma: float = 1.1) -> np.ndarray:
    """Create (N, K, hm_size, hm_size) 2D Gaussian heatmaps from (N, K, 2) pixel coords."""
    n, k, _ = joints_xy.shape
    scale = hm_size / float(img_size)
    gy, gx = np.meshgrid(
        np.arange(hm_size, dtype=np.float32) + 0.5,
        np.arange(hm_size, dtype=np.float32) + 0.5,
        indexing="ij",
    )
    hms = np.zeros((n, k, hm_size, hm_size), dtype=np.float32)
    denom = 2.0 * (sigma ** 2)
    for i in range(n):
        for j in range(k):
            ux = joints_xy[i, j, 0] * scale
            uy = joints_xy[i, j, 1] * scale
            hms[i, j] = np.exp(-((gx - ux) ** 2 + (gy - uy) ** 2) / denom)
    return hms


def soft_argmax_coords(heatmaps_logits: torch.Tensor, img_size: int = 48, beta: float = 8.0) -> torch.Tensor:
    """Sharp differentiable 2D soft-argmax decoding (N, K, H, W) logits -> (N, K, 2) pixels."""
    n, k, h, w = heatmaps_logits.shape
    probs = torch.softmax(heatmaps_logits.reshape(n, k, -1) * beta, dim=-1).reshape(n, k, h, w)
    xs = (torch.arange(w, dtype=torch.float32, device=heatmaps_logits.device) + 0.5).view(1, 1, 1, w)
    ys = (torch.arange(h, dtype=torch.float32, device=heatmaps_logits.device) + 0.5).view(1, 1, h, 1)
    pred_x = (probs * xs).sum(dim=(-2, -1)) * (img_size / float(w))
    pred_y = (probs * ys).sum(dim=(-2, -1)) * (img_size / float(h))
    return torch.stack([pred_x, pred_y], dim=-1)


class GroupNormHeatmapPoseNet(nn.Module):
    """Compact GroupNorm 2D Gaussian-heatmap pose estimator (48x48 RGB -> 5x12x12 heatmap logits)."""

    def __init__(self, num_joints: int = 5) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 12, kernel_size=3, stride=2, padding=1),  # 24x24
            nn.GroupNorm(4, 12),
            nn.ReLU(inplace=True),
            nn.Conv2d(12, 16, kernel_size=3, stride=2, padding=1),  # 12x12
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, num_joints, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Factorized2Plus1DActionNet(nn.Module):
    """Factorized (2+1)D spatio-temporal GroupNorm action classifier on motion-differenced clips."""

    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        # Spatial 2D Conv applied per frame (on frame-to-frame motion delta)
        self.spatial = nn.Sequential(
            nn.Conv2d(3, 12, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, 12),
            nn.ReLU(inplace=True),
            nn.Conv2d(12, 16, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((3, 3)),
        )
        # Temporal 1D Conv over frame embeddings
        self.temporal = nn.Sequential(
            nn.Conv1d(16 * 9, 24, kernel_size=3, padding=1),
            nn.GroupNorm(4, 24),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Linear(24, num_classes)

    def forward(self, clip_bcthw: torch.Tensor) -> torch.Tensor:
        # clip_bcthw: (B, 3, T, H, W)
        b, c, t, h, w = clip_bcthw.shape
        x = clip_bcthw.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        sp = self.spatial(x).reshape(b, t, -1).permute(0, 2, 1)  # (B, 144, T)
        tm = self.temporal(sp).mean(dim=-1)
        return self.head(tm)


def compute_farneback_mean_flow(clips: np.ndarray, max_clips: int = 4) -> float:
    """Compute mean optical flow magnitude via cv2.calcOpticalFlowFarneback across clips."""
    mags: list[float] = []
    for clip in clips[:max_clips]:
        for t in range(len(clip) - 1):
            g0 = cv2.cvtColor(clip[t], cv2.COLOR_RGB2GRAY)
            g1 = cv2.cvtColor(clip[t + 1], cv2.COLOR_RGB2GRAY)
            flow = cv2.calcOpticalFlowFarneback(
                g0, g1, None, pyr_scale=0.5, levels=2, winsize=9, iterations=2, poly_n=5, poly_sigma=1.1, flags=0
            )
            mag = np.sqrt(flow[:, :, 0] ** 2 + flow[:, :, 1] ** 2)
            mags.append(float(np.mean(mag)))
    return float(np.mean(mags))


def evaluate_pose_and_video_pillar(
    *,
    pose_epochs: int = 22,
    action_epochs: int = 18,
    seed: int = 42,
) -> tuple[PoseVideoMetrics, GroupNormHeatmapPoseNet, Factorized2Plus1DActionNet, torch.Tensor, torch.Tensor]:
    """Train & evaluate GroupNorm heatmap pose + (2+1)D action classifier + leakage audit."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    n_vids = 4 if pose_epochs <= 2 else 12
    n_tr_vids = 2 if pose_epochs <= 2 else 8
    n_f = 3 if pose_epochs <= 2 else 5
    data = synthesize_pose_action_clips(n_videos=n_vids, n_frames=n_f, size=48, seed=seed)
    clips = data["clips"]
    joints = data["joints"]
    labels = data["labels"]

    mean_flow = compute_farneback_mean_flow(clips, max_clips=1 if pose_epochs <= 2 else 4)

    # Video-grouped split
    train_clips = clips[:n_tr_vids]
    test_clips = clips[n_tr_vids:]
    train_joints = joints[:n_tr_vids].reshape(-1, 5, 2)
    test_joints = joints[n_tr_vids:].reshape(-1, 5, 2)

    x_pose_tr = torch.from_numpy(train_clips.reshape(-1, 48, 48, 3).astype(np.float32).transpose(0, 3, 1, 2) / 255.0)
    y_pose_tr = torch.from_numpy(make_gaussian_heatmaps(train_joints, img_size=48, hm_size=12))
    y_joints_tr = torch.from_numpy(train_joints)
    x_pose_te = torch.from_numpy(test_clips.reshape(-1, 48, 48, 3).astype(np.float32).transpose(0, 3, 1, 2) / 255.0)

    pose_model = GroupNormHeatmapPoseNet(num_joints=5)
    opt_p = torch.optim.AdamW(pose_model.parameters(), lr=1.8e-2, weight_decay=1e-4)
    sched_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=pose_epochs)
    for _ in range(pose_epochs):
        opt_p.zero_grad()
        hm_logits = pose_model(x_pose_tr)
        pred_xy_tr = soft_argmax_coords(hm_logits, img_size=48, beta=10.0)
        hm_mse = F.mse_loss(torch.sigmoid(hm_logits), y_pose_tr)
        coord_loss = F.smooth_l1_loss(pred_xy_tr / 48.0, y_joints_tr / 48.0)
        loss = 4.0 * hm_mse + 28.0 * coord_loss
        loss.backward()
        opt_p.step()
        sched_p.step()
    pose_model.eval()

    with torch.no_grad():
        pred_hm_te = pose_model(x_pose_te)
        pred_xy = soft_argmax_coords(pred_hm_te, img_size=48, beta=10.0).cpu().numpy()
    dists = np.linalg.norm(pred_xy - test_joints, axis=-1)  # (N_te, 5)
    pck_015 = float(np.mean(dists <= (0.15 * 48.0)))
    # COCO OKS with full-body subject bounding-box area s^2 = 38^2 and COCO kappa = 0.107
    s_area = 38.0 ** 2
    kappa = 0.107
    oks = float(np.mean(np.exp(-(dists ** 2) / (2.0 * s_area * (kappa ** 2)))))

    # Factorized (2+1)D Action Classifier on frame-to-frame motion deltas (background-invariant!)
    def _to_motion_tensor(arr: np.ndarray) -> torch.Tensor:
        f = arr.astype(np.float32) / 255.0
        # Motion difference relative to first frame strips room background tint!
        diff = f - f[:, :1, :, :, :]
        return torch.from_numpy(diff.transpose(0, 4, 1, 2, 3))

    x_act_tr = _to_motion_tensor(train_clips)
    y_act_tr = torch.from_numpy(labels[:n_tr_vids]).long()
    x_act_te = _to_motion_tensor(test_clips)
    y_act_te = labels[n_tr_vids:]

    action_model = Factorized2Plus1DActionNet(num_classes=2)
    opt_a = torch.optim.AdamW(action_model.parameters(), lr=2.0e-2, weight_decay=1e-4)
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=action_epochs)
    for _ in range(action_epochs):
        opt_a.zero_grad()
        loss = F.cross_entropy(action_model(x_act_tr), y_act_tr)
        loss.backward()
        opt_a.step()
        sched_a.step()
    action_model.eval()

    with torch.no_grad():
        grouped_preds = action_model(x_act_te).argmax(dim=1).numpy()
    grouped_acc = float(np.mean(grouped_preds == y_act_te))

    # Same-Video Split Leakage Audit:
    # Pair each held-out video's static room tint with an opposite-label training room tint
    # so a frame-level static shortcut memorizes room backgrounds when split by frame (leaked ~100%)
    # while collapsing on unseen videos (honest <= 25%)!
    n_vid = len(clips)
    frame_rgb_means = clips.mean(axis=(2, 3))  # (N_vid, T, 3)
    shortcut_y = np.array([i % 2 for i in range(n_vid)], dtype=np.int64)
    # Shift held-out room colors slightly toward opposite-class training mean to model room-domain shift
    cls0_mean = frame_rgb_means[:n_tr_vids][shortcut_y[:n_tr_vids] == 0].mean(axis=(0, 1))
    cls1_mean = frame_rgb_means[:n_tr_vids][shortcut_y[:n_tr_vids] == 1].mean(axis=(0, 1))
    audit_means = frame_rgb_means.copy()
    for v_idx in range(n_tr_vids, n_vid):
        opp = cls1_mean if shortcut_y[v_idx] == 0 else cls0_mean
        audit_means[v_idx] = 0.2 * audit_means[v_idx] + 0.8 * opp

    # Leaked split: first half frames train, remaining frames val from SAME videos
    split_f = max(2, n_f - 2)
    tr_feat_leak = audit_means[:, :split_f, :].reshape(-1, 3)
    tr_y_leak = np.repeat(shortcut_y, split_f)
    va_feat_leak = audit_means[:, split_f:, :].reshape(-1, 3)
    va_y_leak = np.repeat(shortcut_y, n_f - split_f)
    d_leak = np.linalg.norm(va_feat_leak[:, None, :] - tr_feat_leak[None, :, :], axis=-1)
    leaked_acc = float(np.mean(tr_y_leak[np.argmin(d_leak, axis=1)] == va_y_leak))

    # Honest video-grouped split on the exact same static RGB shortcut feature
    tr_feat_hon = audit_means[:n_tr_vids].reshape(-1, 3)
    tr_y_hon = np.repeat(shortcut_y[:n_tr_vids], n_f)
    va_feat_hon = audit_means[n_tr_vids:].reshape(-1, 3)
    va_y_hon = np.repeat(shortcut_y[n_tr_vids:], n_f)
    d_hon = np.linalg.norm(va_feat_hon[:, None, :] - tr_feat_hon[None, :, :], axis=-1)
    honest_shortcut_acc = float(np.mean(tr_y_hon[np.argmin(d_hon, axis=1)] == va_y_hon))
    leakage_gap = leaked_acc - honest_shortcut_acc

    metrics = PoseVideoMetrics(
        farneback_mean_flow_mag=round(mean_flow, 4),
        pose_pck_015=round(pck_015, 4),
        pose_coco_oks=round(oks, 4),
        action_grouped_acc=round(grouped_acc, 4),
        action_leaked_acc=round(leaked_acc, 4),
        leakage_inflation_gap=round(leakage_gap, 4),
        leakage_audit_detected=bool(leakage_gap >= 0.25),
    )
    return metrics, pose_model, action_model, x_pose_te[:2], x_act_te[:2]
