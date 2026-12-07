#!/usr/bin/env python3
"""Station 16 Example: Dynamic Micro-Batching & HPA-Style Replica Autoscaler Simulator."""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class MicroBatcher:
    """Group queued inference requests up to max_batch_size within max_wait_ms."""

    max_batch_size: int = 8
    max_wait_ms: float = 12.0
    base_dispatch_ms: float = 28.0
    per_item_ms: float = 4.5

    def process_window(self, rps: int, replicas: int, replica_rps_cap: int = 40) -> dict[str, float]:
        """Estimate batch efficiency, queue wait, and window p95 latency."""
        total_cap = max(1, replicas * replica_rps_cap)
        utilization = rps / total_cap
        load_per_replica = rps / max(1, replicas)

        # Larger incoming rates fill micro-batches closer to max_batch_size
        effective_batch = min(self.max_batch_size, max(1, round(load_per_replica / 4.0)))
        wait_ms = self.max_wait_ms if effective_batch < self.max_batch_size else round(self.max_wait_ms * 0.55, 2)
        queue_penalty_ms = max(0.0, (utilization - 0.75) * 260.0)
        batch_exec_ms = self.base_dispatch_ms + (effective_batch * self.per_item_ms)
        p95_ms = round(wait_ms + batch_exec_ms + queue_penalty_ms, 2)
        queue_depth = max(0, rps - total_cap)
        return {
            "utilization": round(utilization, 3),
            "effective_batch": float(effective_batch),
            "queue_depth": float(queue_depth),
            "p95_ms": p95_ms,
        }


@dataclass
class HPAAutoscaler:
    """Kubernetes HPA-style controller with scale-down cooldown stability."""

    min_replicas: int = 2
    max_replicas: int = 12
    target_utilization: float = 0.70
    scale_down_cooldown_steps: int = 3
    replicas: int = 2
    cooldown_remaining: int = 0
    history: list[dict[str, object]] = field(default_factory=list)

    def step(self, step_idx: int, rps: int, batcher: MicroBatcher, slo_p95_ms: float = 160.0) -> dict[str, object]:
        metrics = batcher.process_window(rps=rps, replicas=self.replicas)
        util = float(metrics["utilization"])
        queue_pressure = float(metrics["queue_depth"]) / 40.0
        effective_ratio = (util + queue_pressure * 0.5) / self.target_utilization
        desired = math.ceil(self.replicas * effective_ratio)
        desired = max(self.min_replicas, min(self.max_replicas, desired))

        action = "HOLD"
        if desired > self.replicas:
            self.replicas = desired
            self.cooldown_remaining = self.scale_down_cooldown_steps
            action = "SCALE_UP"
        elif desired < self.replicas:
            if self.cooldown_remaining == 0:
                self.replicas = desired
                self.cooldown_remaining = self.scale_down_cooldown_steps
                action = "SCALE_DOWN"
            else:
                self.cooldown_remaining -= 1
                action = "COOLDOWN_HOLD"
        elif self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1

        # Re-evaluate steady latency after immediate scale-up for this step
        post_metrics = batcher.process_window(rps=rps, replicas=self.replicas)
        record = {
            "step": step_idx,
            "rps": rps,
            "action": action,
            "replicas": self.replicas,
            "utilization": post_metrics["utilization"],
            "batch_size": int(post_metrics["effective_batch"]),
            "p95_ms": post_metrics["p95_ms"],
            "slo_met": float(post_metrics["p95_ms"]) <= slo_p95_ms,
        }
        self.history.append(record)
        return record


def main() -> int:
    batcher = MicroBatcher()
    hpa = HPAAutoscaler(min_replicas=2, max_replicas=12, target_utilization=0.70, scale_down_cooldown_steps=2)
    traffic_wave = [45, 55, 110, 190, 270, 290, 260, 140, 80, 60, 50]

    for idx, rps in enumerate(traffic_wave):
        rec = hpa.step(idx, rps, batcher)
        print(
            f"t={idx:02d} rps={rps:3d} action={rec['action']:13s} "
            f"replicas={rec['replicas']:2d} batch={rec['batch_size']} "
            f"p95={rec['p95_ms']:6.2f}ms slo={rec['slo_met']}"
        )

    peak_replicas = max(int(r["replicas"]) for r in hpa.history)
    final_replicas = int(hpa.history[-1]["replicas"])
    slo_pass_count = sum(1 for r in hpa.history if r["slo_met"])
    print(f"Peak Replicas: {peak_replicas} | Final Replicas: {final_replicas} | SLO Met Steps: {slo_pass_count}/{len(traffic_wave)}")

    assert peak_replicas >= 9
    assert final_replicas < peak_replicas
    assert slo_pass_count == len(traffic_wave)
    print("Station 16 autoscaling & micro-batching checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
