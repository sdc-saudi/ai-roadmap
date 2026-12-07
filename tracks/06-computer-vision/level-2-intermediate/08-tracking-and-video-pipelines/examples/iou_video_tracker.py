#!/usr/bin/env python3
"""Station 08 Example: Tracking and video pipelines."""

from __future__ import annotations

from dataclasses import dataclass, field

Box = tuple[float, float, float, float]


def box_iou(a: Box, b: Box) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def shift_box(box: Box, vx: float, vy: float) -> Box:
    return (box[0] + vx, box[1] + vy, box[2] + vx, box[3] + vy)


@dataclass
class Track:
    track_id: int
    box: Box
    vx: float = 0.0
    vy: float = 0.0
    missed: int = 0
    hits: int = 1
    history: list[Box] = field(default_factory=list)

    def predict(self) -> Box:
        """Constant-velocity linear motion prediction."""
        self.box = shift_box(self.box, self.vx, self.vy)
        return self.box

    def update(self, det_box: Box) -> None:
        cx_old = 0.5 * (self.box[0] + self.box[2])
        cy_old = 0.5 * (self.box[1] + self.box[3])
        cx_new = 0.5 * (det_box[0] + det_box[2])
        cy_new = 0.5 * (det_box[1] + det_box[3])
        self.vx = 0.5 * self.vx + 0.5 * (cx_new - cx_old)
        self.vy = 0.5 * self.vy + 0.5 * (cy_new - cy_old)
        self.box = det_box
        self.missed = 0
        self.hits += 1
        self.history.append(det_box)


class IoUMotionTracker:
    """Multi-object video tracker with IoU Hungarian-lite matching & velocity prediction."""

    def __init__(self, iou_thresh: float = 0.25, max_missed: int = 2) -> None:
        self.iou_thresh = iou_thresh
        self.max_missed = max_missed
        self.tracks: list[Track] = []
        self._next_id = 1

    def step(self, detections: list[Box]) -> list[tuple[int, Box]]:
        predicted = [t.predict() for t in self.tracks]
        # Greedy max-IoU bipartite association (Hungarian-lite)
        pairs: list[tuple[float, int, int]] = []
        for ti, pbox in enumerate(predicted):
            for di, dbox in enumerate(detections):
                iou = box_iou(pbox, dbox)
                if iou >= self.iou_thresh:
                    pairs.append((iou, ti, di))
        pairs.sort(key=lambda x: x[0], reverse=True)

        matched_t: set[int] = set()
        matched_d: set[int] = set()
        for _, ti, di in pairs:
            if ti not in matched_t and di not in matched_d:
                matched_t.add(ti)
                matched_d.add(di)
                self.tracks[ti].update(detections[di])

        for ti, t in enumerate(self.tracks):
            if ti not in matched_t:
                t.missed += 1

        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]

        for di, dbox in enumerate(detections):
            if di not in matched_d:
                nt = Track(self._next_id, dbox, history=[dbox])
                self._next_id += 1
                self.tracks.append(nt)

        return [(t.track_id, t.box) for t in self.tracks]


def main() -> int:
    # 6 frames with 2 moving objects; Object 1 briefly drops in Frame 3 (occlusion test)
    frames: list[list[Box]] = [
        [(4.0, 4.0, 14.0, 14.0), (40.0, 30.0, 50.0, 40.0)],
        [(7.0, 5.0, 17.0, 15.0), (37.0, 30.0, 47.0, 40.0)],
        [(10.0, 6.0, 20.0, 16.0), (34.0, 30.0, 44.0, 40.0)],
        [(31.0, 30.0, 41.0, 40.0)],  # Frame 3: Object 1 occluded!
        [(16.0, 8.0, 26.0, 18.0), (28.0, 30.0, 38.0, 40.0)],  # Object 1 reappears
        [(19.0, 9.0, 29.0, 19.0), (25.0, 30.0, 35.0, 40.0)],
    ]

    tracker = IoUMotionTracker(iou_thresh=0.25, max_missed=2)
    frame_logs: list[list[tuple[int, Box]]] = []
    for f_idx, dets in enumerate(frames):
        active = tracker.step(dets)
        frame_logs.append(active)
        summary = ", ".join(f"ID={tid}@({b[0]:.1f},{b[1]:.1f})" for tid, b in active)
        print(f"Frame {f_idx}: {summary}")

    final_ids = sorted(tid for tid, _ in frame_logs[-1])
    print(f"Final Persistent Track IDs: {final_ids} | Next unused ID: {tracker._next_id}")

    assert final_ids == [1, 2], f"Expected stable IDs [1, 2] across occlusion, got {final_ids}"
    assert tracker._next_id == 3, "Zero ID switches expected when motion prediction bridges 1-frame drop"
    assert len(frame_logs[3]) == 2
    print("Station 08 Notebook: All self-checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
