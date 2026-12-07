#!/usr/bin/env python3
"""Starter implementation for Level 4 Capstone: Real-Time Production Vision Application."""

from __future__ import annotations

import json
import math
import random
import time
from collections import deque
from dataclasses import dataclass

Box = tuple[int, int, int, int]
RGBFrame = list[list[tuple[int, int, int]]]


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


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ub = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = ua + ub - inter
    return inter / union if union > 0.0 else 0.0


def quantize_luminance_int8(frame: RGBFrame) -> tuple[list[list[int]], float]:
    """Convert RGB frame to luminance and symmetrically quantize to INT8 [0..127]."""
    scale = 255.0 / 127.0
    q_grid = [
        [max(0, min(127, int(round((0.299 * r + 0.587 * g + 0.114 * b) / scale)))) for (r, g, b) in row]
        for row in frame
    ]
    return q_grid, scale


def detect_int8_nms(q_grid: list[list[int]], scale: float, thresh: float = 0.80) -> list[Detection]:
    h, w = len(q_grid), len(q_grid[0])
    q_thresh = thresh * 255.0 / scale
    props: list[Detection] = []
    for y in range(h - 4):
        for x in range(w - 4):
            q_mean = sum(q_grid[y + dy][x + dx] for dy in range(5) for dx in range(5)) / 25.0
            if q_mean >= q_thresh:
                props.append(Detection("target", round(q_mean / 127.0, 4), (x, y, x + 5, y + 5)))
    kept: list[Detection] = []
    cands = sorted(props, key=lambda d: d.score, reverse=True)
    while cands:
        best = cands.pop(0)
        kept.append(best)
        cands = [d for d in cands if box_iou(best.box, d.box) < 0.25]
    return kept


def pixelate_pii(frame: RGBFrame, pii_boxes: list[Box], block_size: int = 6) -> RGBFrame:
    out = [row[:] for row in frame]
    for x1, y1, x2, y2 in pii_boxes:
        for by in range(y1, y2, block_size):
            for bx in range(x1, x2, block_size):
                by2, bx2 = min(y2, by + block_size), min(x2, bx + block_size)
                pts = [out[y][x] for y in range(by, by2) for x in range(bx, bx2)]
                avg = (sum(p[0] for p in pts) // len(pts), sum(p[1] for p in pts) // len(pts), sum(p[2] for p in pts) // len(pts))
                for y in range(by, by2):
                    for x in range(bx, bx2):
                        out[y][x] = avg
    return out


def generate_stream(num_frames: int = 10, size: int = 26, seed: int = 42) -> list[tuple[int, RGBFrame, list[Box]]]:
    rng = random.Random(seed)
    stream = []
    for t in range(num_frames):
        frame: RGBFrame = [[(25 + rng.randint(-3, 3), 40, 65) for _ in range(size)] for _ in range(size)]
        tx = 2 + t * 2
        for dy in range(5):
            for dx in range(5):
                frame[16 + dy][tx + dx] = (235, 230, 225)
        face_box: Box = (4, 3, 10, 9)
        for dy in range(6):
            for dx in range(6):
                frame[3 + dy][4 + dx] = (210, 175, 145)
        frame[5][5] = (20, 20, 20)
        frame[5][8] = (20, 20, 20)
        stream.append((t, frame, [face_box]))
    return stream


class RealtimeVisionApp:
    def __init__(self, max_queue_size: int = 2, slo_p95_ms: float = 33.33) -> None:
        self.queue: deque[tuple[int, RGBFrame, list[Box]]] = deque()
        self.max_queue_size = max_queue_size
        self.slo_p95_ms = slo_p95_ms
        self.tracks: list[Track] = []
        self._next_id = 1
        self.latencies_ms: list[float] = []
        self.max_pii_contrast = 0
        self.skipped = 0

    def ingest_frame(self, pkt: tuple[int, RGBFrame, list[Box]]) -> None:
        if len(self.queue) >= self.max_queue_size:
            self.queue.popleft()
            self.skipped += 1
        self.queue.append(pkt)

    def step_worker(self) -> None:
        if not self.queue:
            return
        _, frame, pii_boxes = self.queue.popleft()
        t0 = time.perf_counter()
        q_grid, scale = quantize_luminance_int8(frame)
        dets = detect_int8_nms(q_grid, scale)

        for tr in self.tracks:
            tr.box = (tr.box[0] + tr.vx, tr.box[1] + tr.vy, tr.box[2] + tr.vx, tr.box[3] + tr.vy)
        mt, md = set(), set()
        for ti, tr in enumerate(self.tracks):
            for di, det in enumerate(dets):
                if di not in md and box_iou(tr.box, det.box) >= 0.20:
                    mt.add(ti)
                    md.add(di)
                    cx0, cy0 = 0.5 * (tr.box[0] + tr.box[2]), 0.5 * (tr.box[1] + tr.box[3])
                    cx1, cy1 = 0.5 * (det.box[0] + det.box[2]), 0.5 * (det.box[1] + det.box[3])
                    tr.vx = 0.5 * tr.vx + 0.5 * (cx1 - cx0)
                    tr.vy = 0.5 * tr.vy + 0.5 * (cy1 - cy0)
                    tr.box = tuple(float(v) for v in det.box)  # type: ignore[assignment]
                    tr.missed = 0
                    break
        for ti, tr in enumerate(self.tracks):
            if ti not in mt:
                tr.missed += 1
        self.tracks = [tr for tr in self.tracks if tr.missed <= 2]
        for di, det in enumerate(dets):
            if di not in md:
                self.tracks.append(Track(self._next_id, det.cls, tuple(float(v) for v in det.box)))  # type: ignore[arg-type]
                self._next_id += 1

        safe = pixelate_pii(frame, pii_boxes, block_size=6)
        for x1, y1, x2, y2 in pii_boxes:
            lums = [int(0.299 * safe[y][x][0] + 0.587 * safe[y][x][1] + 0.114 * safe[y][x][2])
                    for y in range(y1, y2) for x in range(x1, x2)]
            self.max_pii_contrast = max(self.max_pii_contrast, max(lums) - min(lums))

        self.latencies_ms.append(round((time.perf_counter() - t0) * 1000.0, 3))

    def run_stream(self, stream: list[tuple[int, RGBFrame, list[Box]]]) -> dict:
        for idx, pkt in enumerate(stream):
            self.ingest_frame(pkt)
            # Simulate camera burst on frame 3..5 where producer outpaces worker briefly
            if idx in (3, 4):
                continue
            while self.queue:
                self.step_worker()
        s = sorted(self.latencies_ms)
        p50 = s[min(len(s) - 1, int(math.ceil(0.50 * len(s))) - 1)]
        p95 = s[min(len(s) - 1, int(math.ceil(0.95 * len(s))) - 1)]
        fps = round(1000.0 / max(1e-6, sum(s) / len(s)), 1)
        approved = (self.max_pii_contrast <= 35) and (p95 <= self.slo_p95_ms)
        return {
            "frames_received": len(stream),
            "frames_processed": len(s),
            "queue_skips": self.skipped,
            "unique_track_ids": self._next_id - 1,
            "max_pii_contrast": self.max_pii_contrast,
            "p50_ms": p50,
            "p95_ms": p95,
            "fps": fps,
            "release_status": "APPROVED" if approved else "BLOCKED",
        }


def main() -> int:
    app = RealtimeVisionApp(max_queue_size=2, slo_p95_ms=33.33)
    report = app.run_stream(generate_stream(num_frames=10, size=26, seed=42))
    print("Level 4 Real-Time Vision Application Report:")
    print(json.dumps(report, indent=2))

    assert report["frames_received"] == 10
    assert report["queue_skips"] == 1
    assert report["frames_processed"] == 9
    assert report["unique_track_ids"] == 1
    assert report["max_pii_contrast"] == 0
    assert report["release_status"] == "APPROVED"
    print("Starter Level 4 real-time vision app checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
