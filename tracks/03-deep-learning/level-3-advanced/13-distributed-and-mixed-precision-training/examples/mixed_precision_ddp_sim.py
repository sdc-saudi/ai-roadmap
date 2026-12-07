#!/usr/bin/env python3
"""Station 13 Example: Gradient accumulation, FP16/BF16 precision & GradScaler dynamic loss scaling, DDP averaging."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


def quantize_fp16_sim(val: float) -> float:
    """Simulate IEEE FP16 dynamic range (~6e-5 subnormal limit, max 65504, 10-bit mantissa)."""
    if abs(val) > 65504.0:
        return math.copysign(float("inf"), val)
    if abs(val) < 6.1e-5:
        return 0.0  # FP16 underflow!
    return round(val, 4)


def quantize_bf16_sim(val: float) -> float:
    """Simulate BFloat16 range (same 8-bit exponent as FP32 -> no underflow at 1e-6, 7-bit mantissa)."""
    if abs(val) < 1e-38:
        return 0.0
    exp = math.floor(math.log2(abs(val))) if val != 0.0 else 0
    step = 2.0 ** (exp - 7)
    return round(val / step) * step if val != 0.0 else 0.0


@dataclass
class DynamicGradScaler:
    scale: float = 1024.0
    growth_factor: float = 2.0
    backoff_factor: float = 0.5
    growth_interval: int = 4
    good_steps: int = 0

    def step_check(self, scaled_grads: list[float]) -> tuple[bool, list[float]]:
        if any(not math.isfinite(g) for g in scaled_grads):
            self.scale = max(1.0, self.scale * self.backoff_factor)
            self.good_steps = 0
            return False, []
        unscaled = [g / self.scale for g in scaled_grads]
        self.good_steps += 1
        if self.good_steps >= self.growth_interval:
            self.scale *= self.growth_factor
            self.good_steps = 0
        return True, unscaled


def ddp_allreduce_mean(worker_grads: list[list[float]]) -> list[float]:
    n_workers = len(worker_grads)
    dim = len(worker_grads[0])
    return [sum(worker_grads[w][i] for w in range(n_workers)) / n_workers for i in range(dim)]


def main() -> int:
    # 1. FP16 Underflow vs BF16 vs GradScaler rescue
    tiny_grad = 1.5e-5
    fp16_raw = quantize_fp16_sim(tiny_grad)
    bf16_raw = quantize_bf16_sim(tiny_grad)
    scaler = DynamicGradScaler(scale=512.0)
    fp16_scaled = quantize_fp16_sim(tiny_grad * scaler.scale)
    ok, unscaled = scaler.step_check([fp16_scaled])
    print(f"Tiny grad={tiny_grad:.1e} -> FP16 raw={fp16_raw} (underflow!) | BF16={bf16_raw:.2e} | FP16+GradScaler={unscaled[0]:.2e}")
    assert fp16_raw == 0.0 and bf16_raw > 0.0 and ok and abs(unscaled[0] - tiny_grad) < 1e-6

    # Overflow backoff demo
    ok_ov, _ = scaler.step_check([float("inf")])
    print(f"Overflow encountered -> step_applied={ok_ov}, backed-off scale={scaler.scale}")
    assert not ok_ov and scaler.scale == 256.0

    # 2. Gradient Accumulation Equivalence with Full-Batch
    rng = random.Random(42)
    samples = [(rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)) for _ in range(8)]
    full_batch_grad = sum(2.0 * (x - y) * x for x, y in samples) / len(samples)
    accum = 0.0
    micro_size = 2
    accum_steps = len(samples) // micro_size
    for i in range(0, len(samples), micro_size):
        mb = samples[i : i + micro_size]
        mb_grad = sum(2.0 * (x - y) * x for x, y in mb) / len(mb)
        accum += mb_grad / accum_steps
    print(f"Full-batch grad={full_batch_grad:.6f} vs Micro-batch Accum(4x)={accum:.6f}")
    assert abs(full_batch_grad - accum) < 1e-12

    # 3. DDP AllReduce Sync across 4 GPUs
    synced = ddp_allreduce_mean([[1.0, -2.0], [1.4, -1.6], [0.8, -2.4], [0.8, -2.0]])
    print(f"DDP 4-GPU AllReduce Mean Grads: {synced}")
    assert synced == [1.0, -2.0]
    print("All Station 13 distributed & mixed precision checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
