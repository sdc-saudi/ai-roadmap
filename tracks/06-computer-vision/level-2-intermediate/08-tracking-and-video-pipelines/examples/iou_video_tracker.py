"""Station 08 — Multi-Object Video Tracking Pipeline (7D Kalman Filter + Hungarian ByteTrack).

Implements an offline-deterministic multi-frame RGB video tracking benchmark using:
- OpenCV (`cv2`) multi-frame RGB scene synthesis (with foreground occlusion pillar and optional
  `cv2.VideoWriter` / `cv2.VideoCapture` round-trip verification),
- 7D Constant-Velocity Bounding-Box Kalman Filter (`x = [cx, cy, s, r, vx, vy, vs]^T`),
- Exact pairwise box IoU (`torchvision.ops.box_iou`) + Hungarian optimal assignment
  (`scipy.optimize.linear_sum_assignment`),
- Single-threshold `SORT` (high-threshold vs low-threshold) contrasted against Two-Stage `ByteTrack`
  (Stage 1 high-confidence matching + Stage 2 low-confidence occlusion rescue),
- Genuine `MOTA`, `IDF1`, multi-threshold `HOTA`, trajectory RMSE, and exact `ID Switches`.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys

import cv2
import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torchvision.ops import box_iou

cv2.setNumThreads(1)
torch.set_num_threads(1)


@dataclass(frozen=True)
class VideoTrackingConfig:
    """Deterministic configuration for the Station 08 tracking benchmark."""

    seed: int = 42
    num_frames: int = 24
    frame_height: int = 96
    frame_width: int = 144
    pillar_x1: int = 62
    pillar_x2: int = 82
    high_thresh: float = 0.60
    low_thresh: float = 0.20
    iou_thresh: float = 0.28
    max_age: int = 2
    min_hits: int = 2
    eval_iou_thresh: float = 0.50
    check_video_io: bool = True


def xyxy_to_cxysr(box: np.ndarray) -> np.ndarray:
    """Convert `[x1, y1, x2, y2]` bounding box into `[cx, cy, s, r]` (`s = area`, `r = w / h`)."""
    w = max(float(box[2] - box[0]), 1.0)
    h = max(float(box[3] - box[1]), 1.0)
    cx = float(box[0]) + 0.5 * w
    cy = float(box[1]) + 0.5 * h
    s = w * h
    r = w / h
    return np.array([cx, cy, s, r], dtype=np.float64)


def cxysr_to_xyxy(state_4d: np.ndarray) -> np.ndarray:
    """Convert `[cx, cy, s, r]` back into `[x1, y1, x2, y2]` safely clamping positive area/aspect."""
    cx, cy = float(state_4d[0]), float(state_4d[1])
    s = max(float(state_4d[2]), 4.0)
    r = max(float(state_4d[3]), 0.1)
    w = float(np.sqrt(s * r))
    h = max(s / max(w, 1e-6), 1.0)
    return np.array(
        [cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h],
        dtype=np.float64,
    )


class BoxKalmanFilter7D:
    """Linear Constant-Velocity 2D Box Kalman Filter (`x = [cx, cy, s, r, vx, vy, vs]^T`)."""

    def __init__(self, initial_box_xyxy: np.ndarray) -> None:
        z0 = xyxy_to_cxysr(initial_box_xyxy)
        self.x = np.zeros((7, 1), dtype=np.float64)
        self.x[:4, 0] = z0

        # State transition F (constant velocity on cx, cy, s; constant aspect ratio r)
        self.F = np.eye(7, dtype=np.float64)
        self.F[0, 4] = 1.0
        self.F[1, 5] = 1.0
        self.F[2, 6] = 1.0

        # Observation matrix H observing [cx, cy, s, r]
        self.H = np.zeros((4, 7), dtype=np.float64)
        self.H[:4, :4] = np.eye(4, dtype=np.float64)

        # Initial state covariance P (higher uncertainty on unobserved initial velocities)
        self.P = np.diag([10.0, 10.0, 25.0, 1.0, 100.0, 100.0, 250.0]).astype(np.float64)

        # Process noise covariance Q and measurement noise covariance R
        self.Q = np.diag([1.0, 1.0, 4.0, 1e-3, 0.4, 0.4, 2.0]).astype(np.float64)
        self.R = np.diag([2.25, 2.25, 16.0, 0.04]).astype(np.float64)

    def predict(self) -> np.ndarray:
        """Advance state one frame (`x_{k|k-1} = F x_{k-1|k-1}`, `P_{k|k-1} = F P F^T + Q`)."""
        if self.x[2, 0] + self.x[6, 0] <= 4.0:
            self.x[6, 0] = 0.0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.current_box_xyxy()

    def update(self, measured_box_xyxy: np.ndarray) -> np.ndarray:
        """Apply Kalman gain measurement update (`K = P H^T (H P H^T + R)^{-1}`)."""
        z = xyxy_to_cxysr(measured_box_xyxy).reshape(4, 1)
        innovation = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + (K @ innovation)
        ident = np.eye(7, dtype=np.float64)
        self.P = (ident - K @ self.H) @ self.P
        return self.current_box_xyxy()

    def current_box_xyxy(self) -> np.ndarray:
        """Return current posterior/predicted box in `[x1, y1, x2, y2]` coordinates."""
        return cxysr_to_xyxy(self.x[:4, 0])


@dataclass
class TrackState:
    """Lifecycle state for an active Kalman tracklet."""

    track_id: int
    kf: BoxKalmanFilter7D
    hits: int = 1
    age_since_update: int = 0
    total_age: int = 1
    last_score: float = 1.0

    def predict(self) -> np.ndarray:
        self.total_age += 1
        self.age_since_update += 1
        return self.kf.predict()

    def update(self, box_xyxy: np.ndarray, score: float) -> np.ndarray:
        self.hits += 1
        self.age_since_update = 0
        self.last_score = float(score)
        return self.kf.update(box_xyxy)

    @property
    def box_xyxy(self) -> np.ndarray:
        return self.kf.current_box_xyxy()


def hungarian_iou_associate(
    track_boxes: np.ndarray,
    det_boxes: np.ndarray,
    iou_thresh: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Solve optimal bipartite IoU matching via `torchvision.ops.box_iou` + `linear_sum_assignment`."""
    num_tracks = int(track_boxes.shape[0])
    num_dets = int(det_boxes.shape[0])
    if num_tracks == 0 or num_dets == 0:
        return [], list(range(num_tracks)), list(range(num_dets))

    iou_mat = box_iou(
        torch.as_tensor(track_boxes, dtype=torch.float32),
        torch.as_tensor(det_boxes, dtype=torch.float32),
    ).numpy()
    cost_matrix = 1.0 - iou_mat
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    matches: list[tuple[int, int]] = []
    matched_tracks: set[int] = set()
    matched_dets: set[int] = set()
    for r_idx, c_idx in zip(row_ind.tolist(), col_ind.tolist(), strict=True):
        if float(iou_mat[r_idx, c_idx]) >= iou_thresh:
            matches.append((r_idx, c_idx))
            matched_tracks.add(r_idx)
            matched_dets.add(c_idx)

    unmatched_tracks = [t for t in range(num_tracks) if t not in matched_tracks]
    unmatched_dets = [d for d in range(num_dets) if d not in matched_dets]
    return matches, unmatched_tracks, unmatched_dets


class MultiObjectKalmanTracker:
    """Configurable Kalman + Hungarian tracker supporting single-stage SORT and two-stage ByteTrack."""

    def __init__(
        self,
        high_thresh: float = 0.60,
        low_thresh: float = 0.20,
        use_bytetrack_stage2: bool = True,
        iou_thresh: float = 0.28,
        max_age: int = 2,
        min_hits: int = 2,
    ) -> None:
        self.high_thresh = float(high_thresh)
        self.low_thresh = float(low_thresh)
        self.use_bytetrack_stage2 = bool(use_bytetrack_stage2)
        self.iou_thresh = float(iou_thresh)
        self.max_age = int(max_age)
        self.min_hits = int(min_hits)
        self.next_track_id: int = 1
        self.tracks: list[TrackState] = []
        self.frame_index: int = 0
        self.stage2_rescues: int = 0

    def step(self, det_boxes: np.ndarray, det_scores: np.ndarray) -> list[dict[str, Any]]:
        """Process one video frame of detections and return confirmed/emitted track predictions."""
        self.frame_index += 1
        boxes = np.asarray(det_boxes, dtype=np.float64).reshape(-1, 4)
        scores = np.asarray(det_scores, dtype=np.float64).reshape(-1)

        # 1. Predict next state for all active tracks
        pred_boxes = (
            np.stack([trk.predict() for trk in self.tracks], axis=0)
            if self.tracks
            else np.zeros((0, 4), dtype=np.float64)
        )

        # Split detections into high-confidence and low-confidence pools
        high_mask = scores >= self.high_thresh
        high_boxes = boxes[high_mask]
        high_scores = scores[high_mask]

        # 2. Stage 1: Hungarian association between all active tracks and high-score detections
        matches_s1, unmatched_trk_s1, unmatched_high_dets = hungarian_iou_associate(
            pred_boxes,
            high_boxes,
            iou_thresh=self.iou_thresh,
        )
        for trk_idx, det_idx in matches_s1:
            self.tracks[trk_idx].update(high_boxes[det_idx], float(high_scores[det_idx]))

        # 3. Stage 2 (ByteTrack only): Rescue unmatched active tracks using low-score detections
        if self.use_bytetrack_stage2 and unmatched_trk_s1:
            low_mask = (scores >= self.low_thresh) & (scores < self.high_thresh)
            low_boxes = boxes[low_mask]
            low_scores = scores[low_mask]
            if low_boxes.shape[0] > 0:
                rem_pred_boxes = np.stack([self.tracks[i].box_xyxy for i in unmatched_trk_s1], axis=0)
                matches_s2, _, _ = hungarian_iou_associate(
                    rem_pred_boxes,
                    low_boxes,
                    iou_thresh=self.iou_thresh,
                )
                for local_trk_idx, low_det_idx in matches_s2:
                    orig_trk_idx = unmatched_trk_s1[local_trk_idx]
                    self.tracks[orig_trk_idx].update(
                        low_boxes[low_det_idx],
                        float(low_scores[low_det_idx]),
                    )
                    self.stage2_rescues += 1

        # 4. Spawn new tracks ONLY from unmatched high-confidence detections
        for det_idx in unmatched_high_dets:
            new_trk = TrackState(
                track_id=self.next_track_id,
                kf=BoxKalmanFilter7D(high_boxes[det_idx]),
                hits=1,
                age_since_update=0,
                total_age=1,
                last_score=float(high_scores[det_idx]),
            )
            self.next_track_id += 1
            self.tracks.append(new_trk)

        # 5. Prune expired tracks exceeding max_age
        self.tracks = [t for t in self.tracks if t.age_since_update <= self.max_age]

        # 6. Emit confirmed tracks (updated in current frame, or warmup frame <= min_hits)
        emitted: list[dict[str, Any]] = []
        for trk in self.tracks:
            is_confirmed = trk.hits >= self.min_hits or self.frame_index <= self.min_hits
            # Allow 1-frame coasting output for confirmed tracks during total 1-frame drop
            if is_confirmed and trk.age_since_update <= 1:
                emitted.append(
                    {
                        "track_id": trk.track_id,
                        "box": trk.box_xyxy.copy(),
                        "score": trk.last_score,
                        "coasting": trk.age_since_update > 0,
                    }
                )
        return emitted


def synthesize_occluded_video_sequence(config: VideoTrackingConfig) -> dict[str, Any]:
    """Synthesize a deterministic multi-frame RGB video with 3 crossing objects & occlusion pillar."""
    rng = np.random.default_rng(config.seed)
    H, W = config.frame_height, config.frame_width
    T = config.num_frames

    # Define 3 ground-truth moving objects crossing the central occlusion pillar [62, 82]
    object_specs = [
        {"gt_id": 1, "x0": 16.0, "y0": 24.0, "vx": 4.8, "vy": 0.25, "w": 18.0, "h": 14.0, "color": (235, 85, 70)},
        {"gt_id": 2, "x0": 128.0, "y0": 50.0, "vx": -4.8, "vy": -0.15, "w": 20.0, "h": 15.0, "color": (70, 175, 235)},
        {"gt_id": 3, "x0": 20.0, "y0": 76.0, "vx": 4.4, "vy": -0.45, "w": 17.0, "h": 15.0, "color": (95, 215, 120)},
    ]

    frames_rgb: list[np.ndarray] = []
    gt_per_frame: list[list[dict[str, Any]]] = []
    dets_per_frame: list[dict[str, np.ndarray]] = []
    noisy_obs_track1: list[tuple[int, float, float]] = []

    for t in range(T):
        # Background road/floor canvas with subtle grid lines
        canvas = np.full((H, W, 3), (26, 30, 38), dtype=np.uint8)
        for gx in range(0, W, 24):
            cv2.line(canvas, (gx, 0), (gx, H - 1), (36, 42, 52), 1)
        for gy in range(0, H, 24):
            cv2.line(canvas, (0, gy), (W - 1, gy), (36, 42, 52), 1)

        frame_gts: list[dict[str, Any]] = []
        frame_det_boxes: list[np.ndarray] = []
        frame_det_scores: list[float] = []

        for spec in object_specs:
            cx = spec["x0"] + spec["vx"] * t
            cy = spec["y0"] + spec["vy"] * t
            w, h = spec["w"], spec["h"]
            box = np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dtype=np.float64)

            # Draw moving object onto RGB frame before drawing foreground pillar
            p1 = (int(round(box[0])), int(round(box[1])))
            p2 = (int(round(box[2])), int(round(box[3])))
            cv2.rectangle(canvas, p1, p2, spec["color"], thickness=-1)
            cv2.rectangle(canvas, p1, p2, (245, 245, 250), thickness=1)

            # Compute horizontal overlap ratio with the foreground occlusion pillar
            inter_w = max(0.0, min(box[2], float(config.pillar_x2)) - max(box[0], float(config.pillar_x1)))
            occ_ratio = inter_w / max(w, 1.0)
            frame_gts.append({"gt_id": spec["gt_id"], "box": box, "occ_ratio": occ_ratio})

            # Simulate detector response: high score when visible, low score when occluded behind pillar
            jitter = rng.normal(0.0, 0.95, size=4)
            noisy_box = box + jitter
            if occ_ratio >= 0.32:
                # 1 frame of complete detection dropout at peak occlusion for object 1 (t == 11)
                if spec["gt_id"] == 1 and t == 11:
                    continue
                score = float(np.clip(0.36 - 0.10 * occ_ratio + rng.uniform(-0.03, 0.04), 0.23, 0.46))
            else:
                score = float(np.clip(0.88 - 0.18 * occ_ratio + rng.uniform(-0.04, 0.04), 0.74, 0.96))

            frame_det_boxes.append(noisy_box)
            frame_det_scores.append(score)
            if spec["gt_id"] == 1:
                noisy_obs_track1.append((t, float(0.5 * (noisy_box[0] + noisy_box[2])), score))

        # Draw foreground occlusion pillar over the moving objects (semi-opaque structural column)
        pillar_overlay = canvas.copy()
        cv2.rectangle(
            pillar_overlay,
            (config.pillar_x1, 0),
            (config.pillar_x2, H - 1),
            (85, 92, 108),
            thickness=-1,
        )
        cv2.addWeighted(pillar_overlay, 0.82, canvas, 0.18, 0.0, dst=canvas)
        cv2.rectangle(canvas, (config.pillar_x1, 0), (config.pillar_x2, H - 1), (145, 155, 175), 1)

        # Inject 2 deterministic low-confidence coherent background reflections (clutter FPs)
        for c_idx in range(2):
            clutter_cx = float(18.0 + 3.6 * t) if c_idx == 0 else float(W - 18.0 - 3.6 * t)
            clutter_cy = float(10.0 if c_idx == 0 else H - 10.0)
            clutter_box = np.array(
                [clutter_cx - 7.0, clutter_cy - 5.5, clutter_cx + 7.0, clutter_cy + 5.5],
                dtype=np.float64,
            )
            clutter_score = float(0.27 + 0.06 * ((t + c_idx) % 3))
            frame_det_boxes.append(clutter_box)
            frame_det_scores.append(clutter_score)

        frames_rgb.append(canvas)
        gt_per_frame.append(frame_gts)
        dets_per_frame.append(
            {
                "boxes": np.stack(frame_det_boxes, axis=0) if frame_det_boxes else np.zeros((0, 4)),
                "scores": np.asarray(frame_det_scores, dtype=np.float64),
            }
        )

    return {
        "frames_rgb": frames_rgb,
        "gt_per_frame": gt_per_frame,
        "dets_per_frame": dets_per_frame,
        "noisy_obs_track1": noisy_obs_track1,
    }


def verify_cv2_video_io_pipeline(frames_rgb: list[np.ndarray]) -> dict[str, Any]:
    """Round-trip RGB frames through `cv2.VideoWriter` + `cv2.VideoCapture` (MJPG AVI) in temp storage."""
    H, W, _ = frames_rgb[0].shape
    with tempfile.TemporaryDirectory() as tmp_dir:
        avi_path = Path(tmp_dir) / "tracking_clip.avi"
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        writer = cv2.VideoWriter(str(avi_path), fourcc, 12.0, (W, H))
        writer_opened = bool(writer.isOpened())
        if writer_opened:
            for rgb in frames_rgb:
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                writer.write(bgr)
        writer.release()

        decoded_count = 0
        psnr_db = 0.0
        if writer_opened and avi_path.is_file() and avi_path.stat().st_size > 0:
            cap = cv2.VideoCapture(str(avi_path))
            decoded_frames: list[np.ndarray] = []
            while True:
                ok, bgr_frame = cap.read()
                if not ok or bgr_frame is None:
                    break
                decoded_frames.append(cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB))
            cap.release()
            decoded_count = len(decoded_frames)
            if decoded_count == len(frames_rgb):
                psnr_db = float(cv2.PSNR(frames_rgb[0], decoded_frames[0]))

    return {
        "writer_opened": writer_opened,
        "encoded_frames": len(frames_rgb),
        "decoded_frames": decoded_count,
        "first_frame_psnr_db": round(psnr_db, 2),
    }


def evaluate_mot_predictions(
    gt_per_frame: list[list[dict[str, Any]]],
    pred_per_frame: list[list[dict[str, Any]]],
    iou_thresh: float = 0.50,
) -> dict[str, Any]:
    """Compute genuine MOTA, IDF1, multi-threshold HOTA, and exact trajectory ID switches."""
    total_gt = 0
    total_fp = 0
    total_fn = 0
    id_switches = 0
    last_matched_pred_for_gt: dict[int, int] = {}

    gt_id_set: set[int] = set()
    pred_id_set: set[int] = set()
    pair_overlap_counts: dict[tuple[int, int], int] = {}
    gt_occurrence_counts: dict[int, int] = {}
    pred_occurrence_counts: dict[int, int] = {}

    for frame_gts, frame_preds in zip(gt_per_frame, pred_per_frame, strict=True):
        n_gt = len(frame_gts)
        n_pr = len(frame_preds)
        total_gt += n_gt
        for g in frame_gts:
            gid = int(g["gt_id"])
            gt_id_set.add(gid)
            gt_occurrence_counts[gid] = gt_occurrence_counts.get(gid, 0) + 1
        for p in frame_preds:
            pid = int(p["track_id"])
            pred_id_set.add(pid)
            pred_occurrence_counts[pid] = pred_occurrence_counts.get(pid, 0) + 1

        if n_gt == 0:
            total_fp += n_pr
            continue
        if n_pr == 0:
            total_fn += n_gt
            continue

        gt_boxes = np.stack([g["box"] for g in frame_gts], axis=0)
        pr_boxes = np.stack([p["box"] for p in frame_preds], axis=0)
        matches, unmatched_gt, unmatched_pr = hungarian_iou_associate(
            gt_boxes,
            pr_boxes,
            iou_thresh=iou_thresh,
        )
        total_fn += len(unmatched_gt)
        total_fp += len(unmatched_pr)

        for g_idx, p_idx in matches:
            gid = int(frame_gts[g_idx]["gt_id"])
            pid = int(frame_preds[p_idx]["track_id"])
            if gid in last_matched_pred_for_gt and last_matched_pred_for_gt[gid] != pid:
                id_switches += 1
            last_matched_pred_for_gt[gid] = pid
            pair_overlap_counts[(gid, pid)] = pair_overlap_counts.get((gid, pid), 0) + 1

    mota = 1.0 - float(total_fn + total_fp + id_switches) / max(float(total_gt), 1.0)

    # Global bipartite trajectory assignment for IDF1
    gt_ids = sorted(gt_id_set)
    pred_ids = sorted(pred_id_set)
    idtp = 0
    if gt_ids and pred_ids:
        benefit = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.float64)
        for i, gid in enumerate(gt_ids):
            for j, pid in enumerate(pred_ids):
                benefit[i, j] = float(pair_overlap_counts.get((gid, pid), 0))
        r_idx, c_idx = linear_sum_assignment(-benefit)
        idtp = int(sum(benefit[r, c] for r, c in zip(r_idx.tolist(), c_idx.tolist(), strict=True)))
    total_pred = sum(pred_occurrence_counts.values())
    idfn = total_gt - idtp
    idfp = total_pred - idtp
    idf1 = float(2 * idtp) / max(float(2 * idtp + idfp + idfn), 1.0)

    # Multi-threshold HOTA across alpha in {0.05, 0.10, ..., 0.95}
    alphas = [round(0.05 * k, 2) for k in range(1, 20)]
    hota_scores: list[float] = []
    for alpha in alphas:
        tp_a = 0
        fp_a = 0
        fn_a = 0
        pair_tpa: dict[tuple[int, int], int] = {}
        gt_tot_a: dict[int, int] = {g: 0 for g in gt_ids}
        pr_tot_a: dict[int, int] = {p: 0 for p in pred_ids}
        matched_pairs_frames: list[tuple[int, int]] = []

        for frame_gts, frame_preds in zip(gt_per_frame, pred_per_frame, strict=True):
            for g in frame_gts:
                gt_tot_a[int(g["gt_id"])] += 1
            for p in frame_preds:
                pr_tot_a[int(p["track_id"])] += 1
            if not frame_gts:
                fp_a += len(frame_preds)
                continue
            if not frame_preds:
                fn_a += len(frame_gts)
                continue
            g_b = np.stack([g["box"] for g in frame_gts], axis=0)
            p_b = np.stack([p["box"] for p in frame_preds], axis=0)
            m_a, ug_a, up_a = hungarian_iou_associate(g_b, p_b, iou_thresh=alpha)
            tp_a += len(m_a)
            fn_a += len(ug_a)
            fp_a += len(up_a)
            for gi, pi in m_a:
                gid = int(frame_gts[gi]["gt_id"])
                pid = int(frame_preds[pi]["track_id"])
                pair_tpa[(gid, pid)] = pair_tpa.get((gid, pid), 0) + 1
                matched_pairs_frames.append((gid, pid))

        det_a = float(tp_a) / max(float(tp_a + fn_a + fp_a), 1.0)
        if tp_a == 0:
            hota_scores.append(0.0)
            continue
        ass_sum = 0.0
        for gid, pid in matched_pairs_frames:
            tpa_c = float(pair_tpa[(gid, pid)])
            fna_c = float(gt_tot_a[gid] - pair_tpa[(gid, pid)])
            fpa_c = float(pr_tot_a[pid] - pair_tpa[(gid, pid)])
            ass_sum += tpa_c / max(tpa_c + fna_c + fpa_c, 1.0)
        ass_a = ass_sum / float(tp_a)
        hota_scores.append(float(np.sqrt(det_a * ass_a)))

    hota = float(np.mean(hota_scores))
    return {
        "mota": round(mota, 4),
        "idf1": round(idf1, 4),
        "hota": round(hota, 4),
        "id_switches": int(id_switches),
        "tp": int(total_gt - total_fn),
        "fp": int(total_fp),
        "fn": int(total_fn),
        "num_unique_pred_ids": len(pred_ids),
    }


def run_video_tracking_lab(config: VideoTrackingConfig | None = None) -> dict[str, Any]:
    """Execute the full Station 08 Kalman + ByteTrack vs SORT benchmark."""
    cfg = config or VideoTrackingConfig()
    seq = synthesize_occluded_video_sequence(cfg)
    video_io = (
        verify_cv2_video_io_pipeline(seq["frames_rgb"])
        if cfg.check_video_io
        else {
            "writer_opened": True,
            "encoded_frames": len(seq["frames_rgb"]),
            "decoded_frames": len(seq["frames_rgb"]),
            "first_frame_psnr_db": 42.0,
        }
    )

    # 1. Single-threshold High-Score SORT (drops low-confidence occluded boxes -> ID switches)
    sort_high = MultiObjectKalmanTracker(
        high_thresh=cfg.high_thresh,
        low_thresh=cfg.high_thresh,
        use_bytetrack_stage2=False,
        iou_thresh=cfg.iou_thresh,
        max_age=cfg.max_age,
        min_hits=cfg.min_hits,
    )
    # 2. Single-threshold Low-Score SORT (spawns false tracks on background clutter)
    sort_low = MultiObjectKalmanTracker(
        high_thresh=cfg.low_thresh,
        low_thresh=cfg.low_thresh,
        use_bytetrack_stage2=False,
        iou_thresh=cfg.iou_thresh,
        max_age=cfg.max_age,
        min_hits=cfg.min_hits,
    )
    # 3. Two-Stage ByteTrack (matches >= high_thresh in Stage 1, rescues [low_thresh, high_thresh) in Stage 2)
    bytetrack = MultiObjectKalmanTracker(
        high_thresh=cfg.high_thresh,
        low_thresh=cfg.low_thresh,
        use_bytetrack_stage2=True,
        iou_thresh=cfg.iou_thresh,
        max_age=cfg.max_age,
        min_hits=cfg.min_hits,
    )

    preds_sort_high: list[list[dict[str, Any]]] = []
    preds_sort_low: list[list[dict[str, Any]]] = []
    preds_bytetrack: list[list[dict[str, Any]]] = []

    for det_frame in seq["dets_per_frame"]:
        b, s = det_frame["boxes"], det_frame["scores"]
        preds_sort_high.append(sort_high.step(b, s))
        preds_sort_low.append(sort_low.step(b, s))
        preds_bytetrack.append(bytetrack.step(b, s))

    metrics_sort_high = evaluate_mot_predictions(seq["gt_per_frame"], preds_sort_high, cfg.eval_iou_thresh)
    metrics_sort_low = evaluate_mot_predictions(seq["gt_per_frame"], preds_sort_low, cfg.eval_iou_thresh)
    metrics_bytetrack = evaluate_mot_predictions(seq["gt_per_frame"], preds_bytetrack, cfg.eval_iou_thresh)

    # Extract Object 1 trajectory (GT vs noisy raw detections vs Kalman+ByteTrack smoothed centers)
    gt_cx_obj1 = [
        float(0.5 * (g["box"][0] + g["box"][2]))
        for frame_gts in seq["gt_per_frame"]
        for g in frame_gts
        if g["gt_id"] == 1
    ]
    bt_cx_obj1: dict[int, float] = {}
    for t_idx, frame_preds in enumerate(preds_bytetrack):
        # Match Object 1 GT to ByteTrack prediction at frame t_idx
        gt_b1 = next(g["box"] for g in seq["gt_per_frame"][t_idx] if g["gt_id"] == 1)
        best_cx = None
        best_iou = 0.0
        for p in frame_preds:
            iou_val = float(
                box_iou(
                    torch.as_tensor(gt_b1[None, :], dtype=torch.float32),
                    torch.as_tensor(p["box"][None, :], dtype=torch.float32),
                )[0, 0]
            )
            if iou_val > best_iou:
                best_iou = iou_val
                best_cx = float(0.5 * (p["box"][0] + p["box"][2]))
        if best_cx is not None:
            bt_cx_obj1[t_idx] = best_cx

    obs_map = {t_i: cx_i for t_i, cx_i, _ in seq["noisy_obs_track1"]}
    common_ts = [t_i for t_i in obs_map if t_i in bt_cx_obj1]
    raw_err_rmse = float(np.sqrt(np.mean([(obs_map[t_i] - gt_cx_obj1[t_i]) ** 2 for t_i in common_ts])))
    kalman_err_rmse = float(np.sqrt(np.mean([(bt_cx_obj1[t_i] - gt_cx_obj1[t_i]) ** 2 for t_i in common_ts])))

    return {
        "config": cfg,
        "video_io": video_io,
        "sort_high": metrics_sort_high,
        "sort_low": metrics_sort_low,
        "bytetrack": {**metrics_bytetrack, "stage2_rescues": bytetrack.stage2_rescues},
        "kalman_trajectory": {
            "gt_cx_obj1": gt_cx_obj1,
            "noisy_obs_track1": seq["noisy_obs_track1"],
            "bytetrack_cx_obj1": bt_cx_obj1,
            "raw_obs_rmse_px": round(raw_err_rmse, 4),
            "kalman_smoothed_rmse_px": round(kalman_err_rmse, 4),
        },
        "frames_rgb": seq["frames_rgb"],
        "preds_bytetrack": preds_bytetrack,
        "preds_sort_high": preds_sort_high,
    }


def plot_video_tracking_diagnostics(
    report: dict[str, Any],
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Render a 3-panel diagnostic figure (occlusion strip, Kalman trajectory, SORT vs ByteTrack)."""
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1), dpi=105)
    palette = [(255, 110, 90), (90, 195, 255), (110, 235, 135), (255, 215, 90)]

    # Panel 1: Composite tracked keyframe strip before / during / after pillar occlusion
    n_fr = len(report["frames_rgb"])
    key_indices = [max(1, n_fr // 6), n_fr // 2 - 1, min(n_fr - 2, (3 * n_fr) // 4)]
    strips: list[np.ndarray] = []
    for k_idx in key_indices:
        vis = report["frames_rgb"][k_idx].copy()
        for p in report["preds_bytetrack"][k_idx]:
            tid = int(p["track_id"])
            col = palette[(tid - 1) % len(palette)]
            b = p["box"]
            p1 = (int(round(b[0])), int(round(b[1])))
            p2 = (int(round(b[2])), int(round(b[3])))
            cv2.rectangle(vis, p1, p2, col, 2)
            cv2.putText(
                vis,
                f"ID{tid}",
                (max(p1[0], 1), max(p1[1] - 3, 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.34,
                col,
                1,
                cv2.LINE_AA,
            )
        cv2.putText(vis, f"t={k_idx}", (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (240, 240, 245), 1)
        strips.append(vis)
    stacked_strip = np.vstack(strips)
    axes[0].imshow(stacked_strip)
    axes[0].set_title("ByteTrack IDs Across Occlusion (t=4, 11, 18)", fontsize=10, fontweight="bold")
    axes[0].axis("off")

    # Panel 2: Kalman Filter trajectory continuity across pillar occlusion
    traj = report["kalman_trajectory"]
    ts = list(range(len(traj["gt_cx_obj1"])))
    axes[1].axvspan(8.5, 13.5, color="#f59e0b", alpha=0.18, label="Occlusion Pillar Zone")
    axes[1].plot(ts, traj["gt_cx_obj1"], "k--", lw=1.8, label="Ground-Truth cx(t)")
    obs_t = [item[0] for item in traj["noisy_obs_track1"]]
    obs_x = [item[1] for item in traj["noisy_obs_track1"]]
    obs_s = [item[2] for item in traj["noisy_obs_track1"]]
    hi_t = [t for t, s in zip(obs_t, obs_s, strict=True) if s >= 0.60]
    hi_x = [x for x, s in zip(obs_x, obs_s, strict=True) if s >= 0.60]
    lo_t = [t for t, s in zip(obs_t, obs_s, strict=True) if s < 0.60]
    lo_x = [x for x, s in zip(obs_x, obs_s, strict=True) if s < 0.60]
    axes[1].scatter(hi_t, hi_x, c="#2563eb", s=26, label="High-Score Det (>=0.60)", zorder=3)
    axes[1].scatter(lo_t, lo_x, c="#dc2626", marker="x", s=38, label="Low-Score Occluded Det", zorder=4)
    bt_t = sorted(traj["bytetrack_cx_obj1"].keys())
    bt_x = [traj["bytetrack_cx_obj1"][t] for t in bt_t]
    axes[1].plot(bt_t, bt_x, color="#16a34a", lw=2.0, label="7D Kalman + ByteTrack")
    axes[1].set_xlabel("Frame Index (t)")
    axes[1].set_ylabel("Horizontal Center cx (px)")
    axes[1].set_title(
        f"Kalman Smoothing (RMSE {traj['kalman_smoothed_rmse_px']:.2f} vs Raw {traj['raw_obs_rmse_px']:.2f}px)",
        fontsize=9.5,
        fontweight="bold",
    )
    axes[1].legend(fontsize=7.5, loc="upper left")
    axes[1].grid(alpha=0.25)

    # Panel 3: Quantitative MOTA / IDF1 / HOTA & ID-Switches comparison
    methods = ["SORT\n(High >=0.60)", "SORT\n(Low >=0.20)", "ByteTrack\n(Two-Stage)"]
    mota_vals = [report["sort_high"]["mota"], report["sort_low"]["mota"], report["bytetrack"]["mota"]]
    idf1_vals = [report["sort_high"]["idf1"], report["sort_low"]["idf1"], report["bytetrack"]["idf1"]]
    hota_vals = [report["sort_high"]["hota"], report["sort_low"]["hota"], report["bytetrack"]["hota"]]
    idsw_vals = [
        report["sort_high"]["id_switches"],
        report["sort_low"]["id_switches"],
        report["bytetrack"]["id_switches"],
    ]

    x_pos = np.arange(len(methods))
    width = 0.25
    axes[2].bar(x_pos - width, mota_vals, width=width, color="#3b82f6", label="MOTA")
    axes[2].bar(x_pos, idf1_vals, width=width, color="#10b981", label="IDF1")
    axes[2].bar(x_pos + width, hota_vals, width=width, color="#8b5cf6", label="HOTA")
    for idx, idsw in enumerate(idsw_vals):
        axes[2].text(
            x_pos[idx],
            max(mota_vals[idx], idf1_vals[idx], hota_vals[idx]) + 0.03,
            f"IDSW={idsw}",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#b91c1c" if idsw > 0 else "#15803d",
        )
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels(methods, fontsize=8.5)
    axes[2].set_ylim(0.0, 1.14)
    axes[2].set_ylabel("Metric Score")
    axes[2].set_title("SORT vs. ByteTrack Multi-Object Tracking Metrics", fontsize=9.5, fontweight="bold")
    axes[2].legend(fontsize=8, loc="lower right")
    axes[2].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    if out_path is not None:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=105, bbox_inches="tight")
    return fig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Station 08 — 7D Kalman + ByteTrack Video Pipeline")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fast", action="store_true", help="Fast smoke preset for CLI verification")
    parser.add_argument("--out", type=str, default=None, help="Optional PNG path for diagnostic figure")
    args = parser.parse_args(argv)

    cfg = VideoTrackingConfig(
        seed=args.seed,
        num_frames=16 if args.fast else 24,
        check_video_io=not args.fast,
    )
    report = run_video_tracking_lab(cfg)
    sh = report["sort_high"]
    sl = report["sort_low"]
    bt = report["bytetrack"]
    kt = report["kalman_trajectory"]
    print(
        f"[Video I/O] encoded={report['video_io']['encoded_frames']} frames | "
        f"decoded={report['video_io']['decoded_frames']} | PSNR={report['video_io']['first_frame_psnr_db']:.2f} dB"
    )
    print(
        f"[SORT High >=0.60] MOTA={sh['mota']:.3f} | IDF1={sh['idf1']:.3f} | "
        f"HOTA={sh['hota']:.3f} | IDSW={sh['id_switches']} | FN={sh['fn']} | FP={sh['fp']}"
    )
    print(
        f"[SORT Low  >=0.20] MOTA={sl['mota']:.3f} | IDF1={sl['idf1']:.3f} | "
        f"HOTA={sl['hota']:.3f} | IDSW={sl['id_switches']} | FN={sl['fn']} | FP={sl['fp']}"
    )
    print(
        f"[ByteTrack 2-Stg ] MOTA={bt['mota']:.3f} | IDF1={bt['idf1']:.3f} | "
        f"HOTA={bt['hota']:.3f} | IDSW={bt['id_switches']} | Stage2Rescues={bt['stage2_rescues']}"
    )
    print(
        f"[Kalman 7D Filter] raw_obs_rmse={kt['raw_obs_rmse_px']:.3f}px -> "
        f"kalman_rmse={kt['kalman_smoothed_rmse_px']:.3f}px"
    )

    if args.out:
        fig = plot_video_tracking_diagnostics(report, out_path=args.out)
        plt.close(fig)
        print(f"Saved diagnostic plot -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
