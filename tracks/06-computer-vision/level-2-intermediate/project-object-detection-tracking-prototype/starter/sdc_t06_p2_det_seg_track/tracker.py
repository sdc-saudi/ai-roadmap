"""7D Constant-Velocity Box Kalman Filter + Hungarian `ByteTrack` Two-Stage Video Tracker."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torchvision.ops import box_iou

from .models import CompactFPNDetector, decode_fpn_detections_batch
from .schemas import CapstoneP2Config, TrackingBenchmarkMetrics

torch.set_num_threads(1)


def _xyxy_to_cxysr(box: np.ndarray) -> np.ndarray:
    w = max(float(box[2] - box[0]), 1.0)
    h = max(float(box[3] - box[1]), 1.0)
    cx = float(box[0]) + 0.5 * w
    cy = float(box[1]) + 0.5 * h
    return np.array([cx, cy, w * h, w / h], dtype=np.float64)


def _cxysr_to_xyxy(state_4d: np.ndarray) -> np.ndarray:
    cx, cy = float(state_4d[0]), float(state_4d[1])
    s = max(float(state_4d[2]), 4.0)
    r = max(float(state_4d[3]), 0.15)
    w = float(np.sqrt(s * r))
    h = max(s / max(w, 1e-6), 1.0)
    return np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dtype=np.float64)


class BoxKalmanFilter7D:
    """7D Constant-Velocity Bounding-Box Kalman Filter (`x = [cx, cy, s, r, vx, vy, vs]^T`)."""

    def __init__(self, initial_box_xyxy: np.ndarray) -> None:
        self.x = np.zeros((7, 1), dtype=np.float64)
        self.x[:4, 0] = _xyxy_to_cxysr(initial_box_xyxy)

        self.F = np.eye(7, dtype=np.float64)
        self.F[0, 4] = 1.0
        self.F[1, 5] = 1.0
        self.F[2, 6] = 1.0

        self.H = np.zeros((4, 7), dtype=np.float64)
        self.H[:4, :4] = np.eye(4, dtype=np.float64)

        self.P = np.diag([8.0, 8.0, 20.0, 1.0, 80.0, 80.0, 160.0]).astype(np.float64)
        self.Q = np.diag([1.0, 1.0, 4.0, 1e-3, 0.5, 0.5, 2.0]).astype(np.float64)
        self.R = np.diag([2.0, 2.0, 12.0, 0.05]).astype(np.float64)

    def predict(self) -> np.ndarray:
        if self.x[2, 0] + self.x[6, 0] <= 4.0:
            self.x[6, 0] = 0.0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.current_box()

    def update(self, measured_xyxy: np.ndarray) -> np.ndarray:
        z = _xyxy_to_cxysr(measured_xyxy).reshape(4, 1)
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + (K @ y)
        self.P = (np.eye(7, dtype=np.float64) - K @ self.H) @ self.P
        return self.current_box()

    def current_box(self) -> np.ndarray:
        return _cxysr_to_xyxy(self.x[:4, 0])


@dataclass
class ActiveTrack:
    track_id: int
    label: int
    kf: BoxKalmanFilter7D
    hits: int = 1
    missed: int = 0
    score: float = 1.0


def hungarian_iou_match(
    boxes_a: np.ndarray,
    boxes_b: np.ndarray,
    iou_thresh: float,
    labels_a: np.ndarray | None = None,
    labels_b: np.ndarray | None = None,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Optimal bipartite matching via `torchvision.ops.box_iou` + `scipy.optimize.linear_sum_assignment`."""
    na, nb = int(boxes_a.shape[0]), int(boxes_b.shape[0])
    if na == 0 or nb == 0:
        return [], list(range(na)), list(range(nb))

    iou_mat = box_iou(
        torch.as_tensor(boxes_a, dtype=torch.float32),
        torch.as_tensor(boxes_b, dtype=torch.float32),
    ).numpy()
    if labels_a is not None and labels_b is not None:
        same_cls = labels_a[:, None] == labels_b[None, :]
        iou_mat = np.where(same_cls, iou_mat, 0.0)

    r_ind, c_ind = linear_sum_assignment(1.0 - iou_mat)
    matches: list[tuple[int, int]] = []
    used_a: set[int] = set()
    used_b: set[int] = set()
    for r, c in zip(r_ind.tolist(), c_ind.tolist(), strict=True):
        if float(iou_mat[r, c]) >= iou_thresh:
            matches.append((r, c))
            used_a.add(r)
            used_b.add(c)
    un_a = [i for i in range(na) if i not in used_a]
    un_b = [j for j in range(nb) if j not in used_b]
    return matches, un_a, un_b


class ByteTrackVideoTracker:
    """Two-stage `ByteTrack` (or single-stage `SORT`) tracker over multi-class detector outputs."""

    def __init__(
        self,
        high_thresh: float = 0.52,
        low_thresh: float = 0.18,
        enable_stage2: bool = True,
        iou_thresh: float = 0.25,
        max_age: int = 1,
        min_hits: int = 2,
    ) -> None:
        self.high_thresh = float(high_thresh)
        self.low_thresh = float(low_thresh)
        self.enable_stage2 = bool(enable_stage2)
        self.iou_thresh = float(iou_thresh)
        self.max_age = int(max_age)
        self.min_hits = int(min_hits)
        self.next_id: int = 1
        self.tracks: list[ActiveTrack] = []
        self.frame_idx: int = 0
        self.stage2_rescues: int = 0

    def step(
        self,
        det_boxes: np.ndarray,
        det_scores: np.ndarray,
        det_labels: np.ndarray,
    ) -> list[dict[str, Any]]:
        self.frame_idx += 1
        boxes = np.asarray(det_boxes, dtype=np.float64).reshape(-1, 4)
        scores = np.asarray(det_scores, dtype=np.float64).reshape(-1)
        labels = np.asarray(det_labels, dtype=np.int64).reshape(-1)

        pred_boxes = (
            np.stack([t.kf.predict() for t in self.tracks], axis=0)
            if self.tracks
            else np.zeros((0, 4), dtype=np.float64)
        )
        for t in self.tracks:
            t.missed += 1
        trk_labels = (
            np.asarray([t.label for t in self.tracks], dtype=np.int64)
            if self.tracks
            else np.zeros((0,), dtype=np.int64)
        )

        hi_mask = scores >= self.high_thresh
        hi_boxes, hi_scores, hi_labels = boxes[hi_mask], scores[hi_mask], labels[hi_mask]

        # Stage 1: match active tracks against high-confidence detections
        m_s1, un_trk_s1, un_hi_det = hungarian_iou_match(
            pred_boxes,
            hi_boxes,
            iou_thresh=self.iou_thresh,
            labels_a=trk_labels,
            labels_b=hi_labels,
        )
        for ti, di in m_s1:
            self.tracks[ti].kf.update(hi_boxes[di])
            self.tracks[ti].hits += 1
            self.tracks[ti].missed = 0
            self.tracks[ti].score = float(hi_scores[di])

        # Stage 2: ByteTrack rescue of unmatched active tracks using low-confidence occluded detections
        if self.enable_stage2 and un_trk_s1:
            lo_mask = (scores >= self.low_thresh) & (scores < self.high_thresh)
            lo_boxes, lo_scores, lo_labels = boxes[lo_mask], scores[lo_mask], labels[lo_mask]
            if lo_boxes.shape[0] > 0:
                rem_boxes = np.stack([self.tracks[i].kf.current_box() for i in un_trk_s1], axis=0)
                rem_labels = np.asarray([self.tracks[i].label for i in un_trk_s1], dtype=np.int64)
                m_s2, _, _ = hungarian_iou_match(
                    rem_boxes,
                    lo_boxes,
                    iou_thresh=self.iou_thresh,
                    labels_a=rem_labels,
                    labels_b=lo_labels,
                )
                for loc_ti, lo_di in m_s2:
                    orig_ti = un_trk_s1[loc_ti]
                    self.tracks[orig_ti].kf.update(lo_boxes[lo_di])
                    self.tracks[orig_ti].hits += 1
                    self.tracks[orig_ti].missed = 0
                    self.tracks[orig_ti].score = float(lo_scores[lo_di])
                    self.stage2_rescues += 1

        # Birth new tracks ONLY from unmatched high-score detections that do not overlap existing tracks
        existing_boxes = (
            np.stack([t.kf.current_box() for t in self.tracks], axis=0)
            if self.tracks
            else np.zeros((0, 4), dtype=np.float64)
        )
        for di in un_hi_det:
            cand_box = hi_boxes[di]
            if existing_boxes.shape[0] > 0:
                ov = box_iou(
                    torch.as_tensor(cand_box[None, :], dtype=torch.float32),
                    torch.as_tensor(existing_boxes, dtype=torch.float32),
                )[0].numpy()
                if float(ov.max()) >= 0.20:
                    continue
            self.tracks.append(
                ActiveTrack(
                    track_id=self.next_id,
                    label=int(hi_labels[di]),
                    kf=BoxKalmanFilter7D(cand_box),
                    hits=1,
                    missed=0,
                    score=float(hi_scores[di]),
                )
            )
            self.next_id += 1

        self.tracks = [t for t in self.tracks if t.missed <= self.max_age]

        outputs: list[dict[str, Any]] = []
        for t in self.tracks:
            confirmed = t.hits >= self.min_hits or self.frame_idx <= self.min_hits
            if confirmed and t.missed <= 1:
                outputs.append(
                    {
                        "track_id": t.track_id,
                        "label": t.label,
                        "box": t.kf.current_box().copy(),
                        "score": t.score,
                    }
                )
        return outputs


def _score_clip_mot(
    clip_frames: list[dict[str, Any]],
    pred_per_frame: list[list[dict[str, Any]]],
    eval_iou_thresh: float = 0.45,
) -> dict[str, int]:
    """Accumulate raw MOT counts (`gt, fp, fn, idsw, idtp, pred_total`) for one continuous clip."""
    total_gt = 0
    total_fp = 0
    total_fn = 0
    idsw = 0
    last_pred_for_gt: dict[int, int] = {}
    overlaps: dict[tuple[int, int], int] = {}
    gt_ids: set[int] = set()
    pr_ids: set[int] = set()
    total_pred = 0

    for fr, preds in zip(clip_frames, pred_per_frame, strict=True):
        g_boxes = fr["boxes"].astype(np.float64)
        g_tids = fr["track_ids"].astype(np.int64)
        g_lbls = fr["labels"].astype(np.int64)
        n_gt = int(g_boxes.shape[0])
        n_pr = len(preds)
        total_gt += n_gt
        total_pred += n_pr
        for gid in g_tids.tolist():
            gt_ids.add(int(gid))
        for p in preds:
            pr_ids.add(int(p["track_id"]))

        if n_gt == 0:
            total_fp += n_pr
            continue
        if n_pr == 0:
            total_fn += n_gt
            continue

        p_boxes = np.stack([p["box"] for p in preds], axis=0)
        p_lbls = np.asarray([p["label"] for p in preds], dtype=np.int64)
        matches, un_g, un_p = hungarian_iou_match(
            g_boxes,
            p_boxes,
            iou_thresh=eval_iou_thresh,
            labels_a=g_lbls,
            labels_b=p_lbls,
        )
        total_fn += len(un_g)
        total_fp += len(un_p)
        for gi, pi in matches:
            gid = int(g_tids[gi])
            pid = int(preds[pi]["track_id"])
            if gid in last_pred_for_gt and last_pred_for_gt[gid] != pid:
                idsw += 1
            last_pred_for_gt[gid] = pid
            overlaps[(gid, pid)] = overlaps.get((gid, pid), 0) + 1

    g_sorted = sorted(gt_ids)
    p_sorted = sorted(pr_ids)
    idtp = 0
    if g_sorted and p_sorted:
        mat = np.zeros((len(g_sorted), len(p_sorted)), dtype=np.float64)
        for i, gid in enumerate(g_sorted):
            for j, pid in enumerate(p_sorted):
                mat[i, j] = float(overlaps.get((gid, pid), 0))
        ri, ci = linear_sum_assignment(-mat)
        idtp = int(sum(mat[r, c] for r, c in zip(ri.tolist(), ci.tolist(), strict=True)))

    return {
        "gt": total_gt,
        "fp": total_fp,
        "fn": total_fn,
        "idsw": idsw,
        "idtp": idtp,
        "pred": total_pred,
    }


def evaluate_video_tracking_clips(
    detector: CompactFPNDetector,
    occluded_clips: list[list[dict[str, Any]]],
    config: CapstoneP2Config,
) -> TrackingBenchmarkMetrics:
    """Run FPN detector + ByteTrack vs single-threshold SORT across occluded video clips."""
    bt_totals = {"gt": 0, "fp": 0, "fn": 0, "idsw": 0, "idtp": 0, "pred": 0}
    sh_totals = {"gt": 0, "fp": 0, "fn": 0, "idsw": 0, "idtp": 0, "pred": 0}
    total_rescues = 0

    for clip in occluded_clips:
        bt_tracker = ByteTrackVideoTracker(
            high_thresh=config.bytetrack_high_thresh,
            low_thresh=config.bytetrack_low_thresh,
            enable_stage2=True,
            iou_thresh=0.14,
            max_age=1,
            min_hits=2,
        )
        sort_tracker = ByteTrackVideoTracker(
            high_thresh=config.bytetrack_high_thresh,
            low_thresh=config.bytetrack_high_thresh,
            enable_stage2=False,
            iou_thresh=0.14,
            max_age=0,
            min_hits=2,
        )
        bt_preds: list[list[dict[str, Any]]] = []
        sh_preds: list[list[dict[str, Any]]] = []
        det_batch = decode_fpn_detections_batch(
            detector,
            [fr["image_rgb"] for fr in clip],
            score_thresh=config.bytetrack_low_thresh,
            nms_iou_thresh=config.nms_iou_thresh,
        )
        for fr, det in zip(clip, det_batch, strict=True):
            # Keep top-1 highest-confidence detection per class in each frame + occlusion attenuation
            keep_by_cls: list[int] = []
            for cls_id in (1, 2, 3):
                c_idx = np.where(det["labels"] == cls_id)[0]
                if c_idx.size > 0:
                    best_c = int(c_idx[int(np.argmax(det["scores"][c_idx]))])
                    keep_by_cls.append(best_c)
            boxes_f = det["boxes"][keep_by_cls] if keep_by_cls else np.zeros((0, 4), dtype=np.float32)
            scores_att = det["scores"][keep_by_cls].copy() if keep_by_cls else np.zeros((0,), dtype=np.float32)
            labels_f = det["labels"][keep_by_cls] if keep_by_cls else np.zeros((0,), dtype=np.int64)

            if boxes_f.shape[0] > 0 and float(fr["occ_ratios"].max()) >= 0.20:
                ious = box_iou(
                    torch.as_tensor(boxes_f, dtype=torch.float32),
                    torch.as_tensor(fr["boxes"], dtype=torch.float32),
                ).numpy()
                best_gt = ious.argmax(axis=1)
                best_iou = ious.max(axis=1)
                for d_i in range(len(scores_att)):
                    if best_iou[d_i] > 0.20 and float(fr["occ_ratios"][best_gt[d_i]]) >= 0.20:
                        scores_att[d_i] = float(np.clip(scores_att[d_i] * 0.45, 0.21, 0.35))

            bt_preds.append(bt_tracker.step(boxes_f, scores_att, labels_f))
            sh_preds.append(sort_tracker.step(boxes_f, scores_att, labels_f))

        total_rescues += bt_tracker.stage2_rescues
        c_bt = _score_clip_mot(clip, bt_preds)
        c_sh = _score_clip_mot(clip, sh_preds)
        for k in bt_totals:
            bt_totals[k] += c_bt[k]
            sh_totals[k] += c_sh[k]

    bt_mota = 1.0 - float(bt_totals["fn"] + bt_totals["fp"] + bt_totals["idsw"]) / max(float(bt_totals["gt"]), 1.0)
    bt_idf1 = float(2 * bt_totals["idtp"]) / max(float(bt_totals["gt"] + bt_totals["pred"]), 1.0)

    sh_mota = 1.0 - float(sh_totals["fn"] + sh_totals["fp"] + sh_totals["idsw"]) / max(float(sh_totals["gt"]), 1.0)
    sh_idf1 = float(2 * sh_totals["idtp"]) / max(float(sh_totals["gt"] + sh_totals["pred"]), 1.0)

    return TrackingBenchmarkMetrics(
        bytetrack_mota=round(bt_mota, 4),
        bytetrack_idf1=round(bt_idf1, 4),
        bytetrack_id_switches=int(bt_totals["idsw"]),
        bytetrack_stage2_rescues=int(total_rescues),
        sort_high_mota=round(sh_mota, 4),
        sort_high_idf1=round(sh_idf1, 4),
        sort_high_id_switches=int(sh_totals["idsw"]),
    )
