#!/usr/bin/env python3
"""Station 20 Example: Production vision system."""

from __future__ import annotations

import math
import random
import time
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


def render_production_frames(num_frames: int = 6, size: int = 24, seed: int = 42) -> list[tuple[RGBFrame, list[Box]]]:
    """Generate 6 RGB video frames with a moving bright vehicle and a high-contrast PII face patch."""
    rng = random.Random(seed)
    seq: list[tuple[RGBFrame, list[Box]]] = []
    for t in range(num_frames):
        frame: RGBFrame = [[(30 + rng.randint(-4, 4), 45, 70) for _ in range(size)] for _ in range(size)]
        vx0 = 2 + t * 2
        # Bright vehicle target (5x5)
        for dy in range(5):
            for dx in range(5):
                frame[14 + dy][vx0 + dx] = (230, 225, 220)
        # Sensitive face PII box (6x6) moving slowly near top
        fx0 = 14 - t
        face_box: Box = (fx0, 3, fx0 + 6, 9)
        for dy in range(6):
            for dx in range(6):
                frame[3 + dy][fx0 + dx] = (210, 170, 140)
        frame[5][fx0 + 1] = (20, 20, 25)
        frame[5][fx0 + 4] = (20, 20, 25)
        seq.append((frame, [face_box]))
    return seq


def preprocess_luminance(frame: RGBFrame) -> list[list[float]]:
    """BT.601 RGB-to-normalized-luminance [0, 1]."""
    return [
        [(0.299 * r + 0.587 * g + 0.114 * b) / 255.0 for (r, g, b) in row]
        for row in frame
    ]


def detect_vehicles_nms(gray: list[list[float]], thresh: float = 0.80, iou_thresh: float = 0.25) -> list[Detection]:
    """Fast 5x5 bright-vehicle detector with Greedy NMS."""
    h, w = len(gray), len(gray[0])
    props: list[Detection] = []
    for y in range(h - 4):
        for x in range(w - 4):
            mean_val = sum(gray[y + dy][x + dx] for dy in range(5) for dx in range(5)) / 25.0
            if mean_val >= thresh:
                props.append(Detection("vehicle", round(mean_val, 4), (x, y, x + 5, y + 5)))
    kept: list[Detection] = []
    cands = sorted(props, key=lambda d: d.score, reverse=True)
    while cands:
        best = cands.pop(0)
        kept.append(best)
        cands = [d for d in cands if box_iou(best.box, d.box) < iou_thresh]
    return kept


def redact_pii_regions(frame: RGBFrame, pii_boxes: list[Box], block_size: int = 6) -> RGBFrame:
    """Apply irreversible block pixelation over every sensitive PII bounding box."""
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


class ProductionVisionSystem:
    """End-to-end production pipeline: Preprocess -> Detect+NMS -> Track -> Privacy Redact -> Telemetry."""

    def __init__(self, slo_budget_ms: float = 33.33) -> None:
        self.slo_budget_ms = slo_budget_ms
        self.tracks: list[Track] = []
        self._next_id = 1
        self.latencies_ms: list[float] = []
        self.redacted_contrasts: list[int] = []

    def process_frame(self, frame: RGBFrame, pii_boxes: list[Box]) -> dict:
        t0 = time.perf_counter()
        gray = preprocess_luminance(frame)
        dets = detect_vehicles_nms(gray)

        # Predict & match tracks
        for tr in self.tracks:
            tr.box = (tr.box[0] + tr.vx, tr.box[1] + tr.vy, tr.box[2] + tr.vx, tr.box[3] + tr.vy)
        matched_t, matched_d = set(), set()
        for ti, tr in enumerate(self.tracks):
            for di, det in enumerate(dets):
                if di not in matched_d and box_iou(tr.box, det.box) >= 0.20:
                    matched_t.add(ti)
                    matched_d.add(di)
                    cx0, cy0 = 0.5 * (tr.box[0] + tr.box[2]), 0.5 * (tr.box[1] + tr.box[3])
                    cx1, cy1 = 0.5 * (det.box[0] + det.box[2]), 0.5 * (det.box[1] + det.box[3])
                    tr.vx = 0.5 * tr.vx + 0.5 * (cx1 - cx0)
                    tr.vy = 0.5 * tr.vy + 0.5 * (cy1 - cy0)
                    tr.box = tuple(float(v) for v in det.box)  # type: ignore[assignment]
                    tr.missed = 0
                    break
        for ti, tr in enumerate(self.tracks):
            if ti not in matched_t:
                tr.missed += 1
        self.tracks = [tr for tr in self.tracks if tr.missed <= 2]
        for di, det in enumerate(dets):
            if di not in matched_d:
                self.tracks.append(Track(self._next_id, det.cls, tuple(float(v) for v in det.box)))  # type: ignore[arg-type]
                self._next_id += 1

        # Mandatory PDPL edge redaction
        safe_frame = redact_pii_regions(frame, pii_boxes, block_size=6)
        for x1, y1, x2, y2 in pii_boxes:
            lums = [int(0.299 * safe_frame[y][x][0] + 0.587 * safe_frame[y][x][1] + 0.114 * safe_frame[y][x][2])
                    for y in range(y1, y2) for x in range(x1, x2)]
            self.redacted_contrasts.append(max(lums) - min(lums))

        lat_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        self.latencies_ms.append(lat_ms)
        return {"tracks": [(t.track_id, t.cls) for t in self.tracks], "latency_ms": lat_ms}

    def release_summary(self) -> dict:
        s_lats = sorted(self.latencies_ms)
        p95 = s_lats[min(len(s_lats) - 1, int(math.ceil(0.95 * len(s_lats))) - 1)]
        fps = round(1000.0 / max(1e-6, sum(s_lats) / len(s_lats)), 1)
        privacy_ok = all(c <= 35 for c in self.redacted_contrasts)
        slo_ok = p95 <= self.slo_budget_ms
        return {
            "frames": len(s_lats),
            "unique_track_ids": self._next_id - 1,
            "p95_ms": p95,
            "fps": fps,
            "max_pii_contrast_after_redaction": max(self.redacted_contrasts),
            "release_status": "APPROVED" if (privacy_ok and slo_ok) else "BLOCKED",
        }


def main() -> int:
    frames = render_production_frames(num_frames=6, size=24, seed=42)
    system = ProductionVisionSystem(slo_budget_ms=33.33)

    for idx, (frame, pii_boxes) in enumerate(frames):
        res = system.process_frame(frame, pii_boxes)
        print(f"Frame {idx}: active_tracks={res['tracks']} | latency={res['latency_ms']} ms")

    summary = system.release_summary()
    print("Production Vision System Release Summary:", summary)

    assert summary["frames"] == 6
    assert summary["unique_track_ids"] == 1
    assert summary["max_pii_contrast_after_redaction"] == 0
    assert summary["release_status"] == "APPROVED"
    print("Station 20 Notebook: All self-checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
