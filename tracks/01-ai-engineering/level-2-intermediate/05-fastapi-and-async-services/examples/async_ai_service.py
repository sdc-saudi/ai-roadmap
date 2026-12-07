#!/usr/bin/env python3
"""Station 05 Example: Async batch AI service with Semaphore concurrency control and timeouts."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class InferenceRequest:
    request_id: str
    prompt: str


@dataclass(frozen=True)
class InferenceResponse:
    request_id: str
    status: str
    output: str
    latency_ms: float


# Reference FastAPI endpoint signature (for production deployment with fastapi + uvicorn):
# @app.post("/v1/batch-infer")
# async def batch_infer(items: list[InferenceRequest]) -> list[InferenceResponse]:
#     return await run_async_batch(items, max_concurrency=4, timeout_sec=1.5)


def sync_infer_one(req: InferenceRequest, delay_sec: float = 0.04) -> InferenceResponse:
    """Blocking call simulation."""
    t0 = time.perf_counter()
    time.sleep(delay_sec)
    return InferenceResponse(req.request_id, "ok", f"Processed: {req.prompt[:25]}", round((time.perf_counter() - t0) * 1000, 2))


async def async_infer_one(
    req: InferenceRequest,
    sem: asyncio.Semaphore,
    timeout_sec: float = 0.5,
    delay_sec: float = 0.04,
) -> InferenceResponse:
    """Non-blocking AI service call bounded by a Semaphore and timeout."""
    t0 = time.perf_counter()
    async with sem:
        try:
            async def _call() -> str:
                await asyncio.sleep(delay_sec)
                return f"Processed: {req.prompt[:25]}"

            out = await asyncio.wait_for(_call(), timeout=timeout_sec)
            return InferenceResponse(req.request_id, "ok", out, round((time.perf_counter() - t0) * 1000, 2))
        except asyncio.TimeoutError:
            return InferenceResponse(req.request_id, "timeout", "", round((time.perf_counter() - t0) * 1000, 2))


async def run_async_batch(
    requests: list[InferenceRequest],
    max_concurrency: int = 3,
    timeout_sec: float = 0.5,
) -> list[InferenceResponse]:
    sem = asyncio.Semaphore(max_concurrency)
    tasks = [async_infer_one(req, sem, timeout_sec=timeout_sec) for req in requests]
    return await asyncio.gather(*tasks)


def main() -> int:
    batch = [InferenceRequest(f"R-{i:02d}", f"Summarize AI engineering topic #{i}") for i in range(1, 7)]

    t_sync_0 = time.perf_counter()
    sync_results = [sync_infer_one(r) for r in batch]
    sync_ms = (time.perf_counter() - t_sync_0) * 1000

    t_async_0 = time.perf_counter()
    async_results = asyncio.run(run_async_batch(batch, max_concurrency=3))
    async_ms = (time.perf_counter() - t_async_0) * 1000

    speedup = sync_ms / async_ms
    print(f"Sequential (6 requests)      : {sync_ms:.1f} ms")
    print(f"Async Semaphore(3) (6 reqs)  : {async_ms:.1f} ms (speedup: {speedup:.2f}x)")
    assert len(sync_results) == len(async_results) == 6
    assert all(r.status == "ok" for r in async_results)
    assert async_ms < sync_ms * 0.75

    # Verify timeout guard works cleanly
    timed_out = asyncio.run(run_async_batch([batch[0]], max_concurrency=1, timeout_sec=0.005))
    assert timed_out[0].status == "timeout"
    print("Timeout guard verified cleanly -> status=", timed_out[0].status)
    print("All FastAPI/Async concurrency checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
