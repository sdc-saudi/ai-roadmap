#!/usr/bin/env python3
"""Station 15 Example: Token-bucket rate limiter and bounded async worker pool with load shedding."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass


@dataclass
class TokenBucket:
    capacity: float
    refill_per_sec: float
    tokens: float | None = None
    last_ts: float | None = None

    def __post_init__(self) -> None:
        if self.tokens is None:
            self.tokens = self.capacity
        if self.last_ts is None:
            self.last_ts = time.monotonic()

    def allow(self, cost: float = 1.0) -> bool:
        now = time.monotonic()
        assert self.last_ts is not None and self.tokens is not None
        elapsed = now - self.last_ts
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_per_sec)
        self.last_ts = now
        if self.tokens >= cost:
            self.tokens -= cost
            return True
        return False


async def simulate_spike(
    total_requests: int,
    bucket_capacity: int,
    queue_maxsize: int,
    workers: int,
) -> dict[str, int]:
    bucket = TokenBucket(capacity=float(bucket_capacity), refill_per_sec=10.0)
    queue: asyncio.Queue[int] = asyncio.Queue(maxsize=queue_maxsize)
    stats = {"accepted": 0, "rate_limited_429": 0, "load_shed_503": 0, "completed": 0}

    async def worker() -> None:
        while True:
            item = await queue.get()
            if item == -1:
                queue.task_done()
                break
            await asyncio.sleep(0.015)
            stats["completed"] += 1
            queue.task_done()

    worker_tasks = [asyncio.create_task(worker()) for _ in range(workers)]

    for req_id in range(total_requests):
        if not bucket.allow():
            stats["rate_limited_429"] += 1
            continue
        try:
            queue.put_nowait(req_id)
            stats["accepted"] += 1
        except asyncio.QueueFull:
            stats["load_shed_503"] += 1

    await queue.join()
    for _ in range(workers):
        await queue.put(-1)
    await asyncio.gather(*worker_tasks)
    return stats


def main() -> int:
    steady = asyncio.run(simulate_spike(total_requests=8, bucket_capacity=10, queue_maxsize=10, workers=4))
    spike = asyncio.run(simulate_spike(total_requests=25, bucket_capacity=12, queue_maxsize=5, workers=2))

    print("Steady wave:", steady)
    print("Traffic spike (bounded protection):", spike)

    assert steady["completed"] == 8 and steady["rate_limited_429"] == 0
    assert spike["accepted"] == spike["completed"]
    assert (spike["rate_limited_429"] + spike["load_shed_503"]) > 0
    assert spike["accepted"] + spike["rate_limited_429"] + spike["load_shed_503"] == 25
    print("All scalability, token-bucket & load-shedding checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
