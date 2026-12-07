#!/usr/bin/env python3
"""Starter implementation for Level 2 Capstone: Object Detection & Tracking Prototype."""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass

Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class Detection:
    cls: str
    score: float
    box: Box


@dataclass
class Track:
    track_id: int
    cls: str
    box: tuple[float, float, float, float]
    vx: float = 0.0
    vy: float = 0.0
    missed: int = 0

    def predict(self) -> tuple[float, float, float, float]:
        self.box = (self.box[0] + self.vx, self.box[1] + self.vy, self.box[2] + self.vx, self.box[3] + self.vy)
        return self.box

    def update(self, det_box: Box) -> None:
        cx0 = 0.5 * (self.box[0] + self.box[2])
        cy0 = 0.5 * (self.box[1] + self.box[3])
        cx1 = 0.5 * (det_box[0] + det_box[2])
        cy1 = 0.5 * (det_box[1] + det_box[3])
        self.vx = 0.5 * self.vx + 0.5 * (cx1 - cx0)
        self.vy = 0.5 * self.vy + 0.5 * (cy1 - cy0)
        self.box = tuple(float(v) for v in det_box)  # type: ignore[assignment]
        self.missed = 0


TEMPLATES: dict[str, list[list[float]]] = {
    "box": [[1.0] * 5 for _ in range(5)],
    "cross": [
        [0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0],
    ],
}


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ub = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = ua + ub - inter
    return inter / union if union > 0.0 else 0.0


def render_video_sequence(num_frames: int = 8, size: int = 28, seed: int = 42) -> tuple[list[list[list[float]]], list[dict[str, Box]]]:
    rng = random.Random(seed)
    frames: list[list[list[float]]] = []
    gt_seq: list[dict[str, Box]] = []
    for t in range(num_frames):
        img = [[rng.uniform(0.02, 0.10) for _ in range(size)] for _ in range(size)]
        box_pos = (2 + t * 2, 4 + t, 7 + t * 2, 9 + t)
        cross_pos = (20 - t * 2, 18, 25 - t * 2, 23)
        gt_seq.append({"box": box_pos, "cross": cross_pos})

        # Simulate brief occlusion of 'box' at frame t == 4
        visible = [("cross", cross_pos)] if t == 4 else [("box", box_pos), ("cross", cross_pos)]
        for cls_name, (x1, y1, _, _) in visible:
            tmpl = TEMPLATES[cls_name]
            for dy in range(5):
                for dx in range(5):
                    if tmpl[dy][dx] > 0.5:
                        img[y1 + dy][x1 + dx] = 0.90 + rng.uniform(-0.04, 0.04)
        frames.append(img)
    return frames, gt_seq


def detect_and_nms(img: list[list[float]], score_thresh: float = 0.72, iou_thresh: float = 0.25) -> list[Detection]:
    h, w = len(img), len(img[0])
    proposals: list[Detection] = []
    for cls_name, tmpl in TEMPLATES.items():
        for y in range(h - 4):
            for x in range(w - 4):
                err = sum(abs(img[y + dy][x + dx] - tmpl[dy][dx]) for dy in range(5) for dx in range(5)) / 25.0
                score = 1.0 - err
                if score >= score_thresh:
                    proposals.append(Detection(cls_name, round(score, 4), (x, y, x + 5, y + 5)))
    kept: list[Detection] = []
    for cls_name in TEMPLATES:
        cands = sorted([d for d in proposals if d.cls == cls_name], key=lambda d: d.score, reverse=True)
        while cands:
            best = cands.pop(0)
            kept.append(best)
            cands = [d for d in cands if box_iou(best.box, d.box) < iou_thresh]
    return kept


def main() -> int:
    frames, gt_seq = render_video_sequence(num_frames=8, size=28, seed=42)
    tracks: list[Track] = []
    next_id = 1
    ious: list[float] = []

    t0 = time.perf_counter()
    for f_idx, frame in enumerate(frames):
        dets = detect_and_nms(frame)
        preds = [tr.predict() for tr in tracks]
        pairs = []
        for ti, pbox in enumerate(preds):
            for di, det in enumerate(dets):
                if tracks[ti].cls == det.cls:
                    iou = box_iou(pbox, det.box)
                    if iou >= 0.20:
                        pairs.append((iou, ti, di))
        pairs.sort(reverse=True)
        mt, md = set(), set()
        for _, ti, di in pairs:
            if ti not in mt and di not in md:
                mt.add(ti)
                md.add(di)
                tracks[ti].update(dets[di].box)
        for ti, tr in enumerate(tracks):
            if ti not in mt:
                tr.missed += 1
        tracks = [tr for tr in tracks if tr.missed <= 2]
        for di, det in enumerate(dets):
            if di not in md:
                tracks.append(Track(next_id, det.cls, tuple(float(v) for v in det.box)))  # type: ignore[arg-type]
                next_id += 1
        for tr in tracks:
            if tr.cls in gt_seq[f_idx] and tr.missed == 0:
                ious.append(box_iou(tr.box, gt_seq[f_idx][tr.cls]))

    elapsed = max(1e-6, time.perf_counter() - t0)
    summary = {
        "frames_processed": len(frames),
        "final_active_tracks": [(t.track_id, t.cls) for t in tracks],
        "total_ids_created": next_id - 1,
        "id_switches": (next_id - 1) - 2,
        "mean_iou": round(sum(ious) / len(ious), 4),
        "fps": round(len(frames) / elapsed, 1),
    }
    print("Level 2 Vision Capstone Report:")
    print(json.dumps(summary, indent=2))

    assert summary["total_ids_created"] == 2
    assert summary["id_switches"] == 0
    assert summary["mean_iou"] >= 0.90
    print("Starter Level 2 detection & tracking checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
