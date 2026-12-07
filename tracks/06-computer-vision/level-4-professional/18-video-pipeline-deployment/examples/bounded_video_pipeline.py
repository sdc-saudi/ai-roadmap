#!/usr/bin/env python3
"""Station 18 Example: Video pipeline deployment."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class VideoFramePacket:
    frame_id: int
    arrival_ms: float


def simulate_video_queue_policy(
    num_frames: int = 24,
    arrival_interval_ms: float = 20.0,   # 50 FPS camera stream
    process_time_ms: float = 32.0,       # 31.25 FPS worker throughput
    max_queue_size: int | None = 2,
    drop_oldest: bool = True,
) -> dict:
    """Compare unbounded FIFO vs bounded drop-oldest video pipeline under camera backpressure."""
    q: deque[VideoFramePacket] = deque()
    arrivals = [VideoFramePacket(i, i * arrival_interval_ms) for i in range(num_frames)]
    next_arrival_idx = 0
    worker_free_at = 0.0

    lags_ms: list[float] = []
    processed_ids: list[int] = []
    dropped_skips = 0
    max_observed_depth = 0

    while next_arrival_idx < num_frames or q:
        # Advance clock to next event (arrival or worker completion)
        if next_arrival_idx < num_frames and (not q or arrivals[next_arrival_idx].arrival_ms <= worker_free_at):
            pkt = arrivals[next_arrival_idx]
            next_arrival_idx += 1
            if max_queue_size is not None and len(q) >= max_queue_size:
                if drop_oldest:
                    q.popleft()
                    dropped_skips += 1
                else:
                    dropped_skips += 1
                    continue
            q.append(pkt)
            max_observed_depth = max(max_observed_depth, len(q))
        else:
            pkt = q.popleft()
            start_ms = max(worker_free_at, pkt.arrival_ms)
            finish_ms = start_ms + process_time_ms
            worker_free_at = finish_ms
            lags_ms.append(round(finish_ms - pkt.arrival_ms, 2))
            processed_ids.append(pkt.frame_id)

    policy_mode = "drop_oldest" if drop_oldest else "drop_newest"
    return {
        "policy": "unbounded_fifo" if max_queue_size is None else f"bounded_{max_queue_size}_{policy_mode}",
        "produced": num_frames,
        "processed": len(processed_ids),
        "skipped_frames": dropped_skips,
        "max_queue_depth": max_observed_depth,
        "max_e2e_lag_ms": max(lags_ms),
        "final_frame_lag_ms": lags_ms[-1],
    }


def main() -> int:
    unbounded = simulate_video_queue_policy(num_frames=30, max_queue_size=None)
    bounded = simulate_video_queue_policy(num_frames=30, max_queue_size=2, drop_oldest=True)

    print("=== Unbounded FIFO Video Queue (Stale Frame Buildup) ===")
    print(" ", unbounded)
    print("=== Bounded Drop-Oldest Queue (Backpressure Freshness) ===")
    print(" ", bounded)

    assert unbounded["skipped_frames"] == 0
    assert unbounded["max_e2e_lag_ms"] > 200.0
    assert bounded["max_queue_depth"] <= 2
    assert bounded["max_e2e_lag_ms"] < 120.0
    assert bounded["final_frame_lag_ms"] < unbounded["final_frame_lag_ms"]
    print("Station 18 Notebook: All self-checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
