#!/usr/bin/env python3
"""Station 17 Example: Real-time performance profiling."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class FrameTiming:
    frame_id: int
    preprocess_ms: float
    infer_ms: float
    postprocess_ms: float

    @property
    def total_ms(self) -> float:
        return round(self.preprocess_ms + self.infer_ms + self.postprocess_ms, 3)


def percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(math.ceil((pct / 100.0) * len(sorted_vals))) - 1)
    return round(sorted_vals[max(0, idx)], 3)


def simulate_vision_stream_timings(num_frames: int = 50, infer_speedup: float = 1.0, seed: int = 42) -> list[FrameTiming]:
    """Generate deterministic per-stage frame latencies (preprocess, infer, postprocess)."""
    rng = random.Random(seed)
    timings: list[FrameTiming] = []
    for i in range(num_frames):
        pre = round(4.0 + rng.uniform(0.0, 1.5), 3)
        # Baseline inference ~26-31 ms with occasional GC/thermal tail spikes
        spike = 8.0 if i in (12, 27, 41) else 0.0
        inf = round((26.5 + rng.uniform(0.0, 3.5) + spike) / infer_speedup, 3)
        post = round(3.0 + rng.uniform(0.0, 1.2), 3)
        timings.append(FrameTiming(i, pre, inf, post))
    return timings


def profile_slo(timings: list[FrameTiming], target_fps: float = 30.0, max_drop_rate: float = 0.05) -> dict:
    """Summarize stage averages, p50/p95 latencies, achievable FPS, and SLO budget compliance."""
    budget_ms = round(1000.0 / target_fps, 2)
    totals = sorted(t.total_ms for t in timings)
    mean_pre = round(sum(t.preprocess_ms for t in timings) / len(timings), 2)
    mean_inf = round(sum(t.infer_ms for t in timings) / len(timings), 2)
    mean_post = round(sum(t.postprocess_ms for t in timings) / len(timings), 2)
    mean_total = round(sum(totals) / len(totals), 2)

    p50 = percentile(totals, 50.0)
    p95 = percentile(totals, 95.0)
    breaches = sum(1 for v in totals if v > budget_ms)
    drop_rate = round(breaches / len(totals), 4)
    fps = round(1000.0 / max(1e-6, mean_total), 2)

    bottleneck = max(
        [("preprocess", mean_pre), ("infer", mean_inf), ("postprocess", mean_post)],
        key=lambda x: x[1],
    )[0]
    slo_ok = (p95 <= budget_ms) and (drop_rate <= max_drop_rate)
    return {
        "budget_ms": budget_ms,
        "mean_stages_ms": {"preprocess": mean_pre, "infer": mean_inf, "postprocess": mean_post},
        "bottleneck_stage": bottleneck,
        "p50_ms": p50,
        "p95_ms": p95,
        "achieved_fps": fps,
        "slo_breaches": breaches,
        "drop_rate": drop_rate,
        "slo_status": "PASS" if slo_ok else "SLO_VIOLATION",
    }


def main() -> int:
    baseline_timings = simulate_vision_stream_timings(num_frames=50, infer_speedup=1.0, seed=42)
    base_report = profile_slo(baseline_timings, target_fps=30.0, max_drop_rate=0.05)

    # Apply INT8 + smaller input resolution optimization (2.2x inference speedup)
    opt_timings = simulate_vision_stream_timings(num_frames=50, infer_speedup=2.2, seed=42)
    opt_report = profile_slo(opt_timings, target_fps=30.0, max_drop_rate=0.05)

    print("=== Baseline FP32 Pipeline (Target >= 30 FPS / <= 33.33 ms) ===")
    print(f"  Stages={base_report['mean_stages_ms']} | Bottleneck={base_report['bottleneck_stage']}")
    print(f"  p50={base_report['p50_ms']}ms | p95={base_report['p95_ms']}ms | FPS={base_report['achieved_fps']} | Status={base_report['slo_status']}")

    print("=== Optimized INT8 Pipeline (2.2x Inference Speedup) ===")
    print(f"  Stages={opt_report['mean_stages_ms']} | Bottleneck={opt_report['bottleneck_stage']}")
    print(f"  p50={opt_report['p50_ms']}ms | p95={opt_report['p95_ms']}ms | FPS={opt_report['achieved_fps']} | Status={opt_report['slo_status']}")

    assert base_report["bottleneck_stage"] == "infer"
    assert base_report["slo_status"] == "SLO_VIOLATION"
    assert opt_report["slo_status"] == "PASS"
    assert opt_report["p95_ms"] <= 33.33 and opt_report["achieved_fps"] >= 30.0
    print("Station 17 Notebook: All self-checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
