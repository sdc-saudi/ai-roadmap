#!/usr/bin/env python3
"""Station 17 Example: Async load generator measuring p50/p95/p99, RPS, error rate, and SLO compliance."""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class SLOConfig:
    max_p95_ms: float
    max_error_rate: float
    min_rps: float


@dataclass(frozen=True)
class LoadReport:
    total_requests: int
    errors: int
    error_rate: float
    rps: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    slo_passed: bool


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, math.ceil((p / 100.0) * len(sorted_vals)) - 1))
    return round(sorted_vals[idx], 2)


async def simulated_endpoint(req_idx: int, sem: asyncio.Semaphore, inject_fail_every: int = 0) -> tuple[bool, float]:
    t0 = time.perf_counter()
    async with sem:
        # Simulate mild jitter + occasional tail delay
        delay = 0.03 if (req_idx % 10 == 0) else 0.012
        await asyncio.sleep(delay)
        ok = not (inject_fail_every > 0 and req_idx % inject_fail_every == 0)
        return ok, (time.perf_counter() - t0) * 1000


async def run_load_test(
    total_requests: int,
    concurrency: int,
    slo: SLOConfig,
    inject_fail_every: int = 0,
) -> LoadReport:
    sem = asyncio.Semaphore(concurrency)
    t_start = time.perf_counter()
    results = await asyncio.gather(
        *(simulated_endpoint(i + 1, sem, inject_fail_every=inject_fail_every) for i in range(total_requests))
    )
    wall_sec = max(time.perf_counter() - t_start, 1e-6)

    latencies = sorted(lat for _, lat in results)
    errors = sum(1 for ok, _ in results if not ok)
    err_rate = round(errors / total_requests, 4)
    rps = round(total_requests / wall_sec, 2)
    p50 = percentile(latencies, 50)
    p95 = percentile(latencies, 95)
    p99 = percentile(latencies, 99)

    passed = (p95 <= slo.max_p95_ms) and (err_rate <= slo.max_error_rate) and (rps >= slo.min_rps)
    return LoadReport(total_requests, errors, err_rate, rps, p50, p95, p99, passed)


def main() -> int:
    slo = SLOConfig(max_p95_ms=150.0, max_error_rate=0.02, min_rps=50.0)

    healthy = asyncio.run(run_load_test(total_requests=40, concurrency=8, slo=slo, inject_fail_every=0))
    degraded = asyncio.run(run_load_test(total_requests=40, concurrency=8, slo=slo, inject_fail_every=10))

    print("Healthy Load Report :", healthy)
    print("Degraded Load Report:", degraded)

    assert healthy.slo_passed is True and healthy.errors == 0
    assert degraded.slo_passed is False and degraded.error_rate == 0.1
    print("All reliability, percentile & SLO verification checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
