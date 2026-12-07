#!/usr/bin/env python3
"""Station 16: Production Orchestrator with Circuit Breaker, Jitter Retry & Idempotency Cache."""

from __future__ import annotations

import asyncio
import concurrent.futures
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Coroutine, TypeVar

T = TypeVar("T")


def run_coro(coro: Coroutine[Any, Any, T]) -> T:
    """Safely run an async coroutine whether or not an event loop is already running (e.g., Colab)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


class CircuitBreaker:
    """Finite-state circuit breaker: CLOSED -> OPEN -> HALF_OPEN -> CLOSED."""

    def __init__(self, failure_threshold: int = 3, cooldown_ticks: int = 2) -> None:
        self.failure_threshold = failure_threshold
        self.cooldown_ticks = cooldown_ticks
        self.state = "CLOSED"
        self.failures = 0
        self.ticks_open = 0

    def allow_request(self) -> bool:
        if self.state == "CLOSED":
            return True
        if self.state == "OPEN":
            self.ticks_open += 1
            if self.ticks_open >= self.cooldown_ticks:
                self.state = "HALF_OPEN"
                return True
            return False
        return True  # HALF_OPEN probe

    def record_success(self) -> None:
        self.failures = 0
        self.ticks_open = 0
        self.state = "CLOSED"

    def record_failure(self) -> None:
        self.failures += 1
        if self.state == "HALF_OPEN" or self.failures >= self.failure_threshold:
            self.state = "OPEN"
            self.ticks_open = 0


class ReliableAgentOrchestrator:
    """Combines idempotency deduplication, bounded jitter retries, and circuit breaker."""

    def __init__(self, breaker: CircuitBreaker, seed: int = 42) -> None:
        self.breaker = breaker
        self.rng = random.Random(seed)
        self.idem_cache: dict[str, dict[str, Any]] = {}
        self.retry_delays: list[float] = []

    async def call_with_resilience(
        self,
        idempotency_key: str,
        fn: Callable[[], dict[str, Any]],
        max_retries: int = 2,
    ) -> dict[str, Any]:
        if idempotency_key in self.idem_cache:
            return {**self.idem_cache[idempotency_key], "cached": True}

        if not self.breaker.allow_request():
            return {"status": "circuit_open_fallback", "breaker_state": self.breaker.state}

        last_err = ""
        for attempt in range(max_retries + 1):
            try:
                out = fn()
                self.breaker.record_success()
                res = {"status": "ok", "output": out, "attempts": attempt + 1, "cached": False}
                self.idem_cache[idempotency_key] = res
                return res
            except RuntimeError as exc:
                last_err = str(exc)
                self.breaker.record_failure()
                if self.breaker.state == "OPEN" or attempt == max_retries:
                    break
                delay = round((0.02 * (2 ** attempt)) + self.rng.uniform(0.0, 0.015), 4)
                self.retry_delays.append(delay)
                await asyncio.sleep(0.001)  # Simulated deterministic non-blocking wait

        return {
            "status": "failed_after_retries",
            "error": last_err,
            "breaker_state": self.breaker.state,
        }


def main() -> int:
    breaker = CircuitBreaker(failure_threshold=2, cooldown_ticks=2)
    orch = ReliableAgentOrchestrator(breaker, seed=42)

    # 1) Transient failure then recovery on attempt 2
    flaky_calls = 0

    def flaky_tool() -> dict[str, str]:
        nonlocal flaky_calls
        flaky_calls += 1
        if flaky_calls == 1:
            raise RuntimeError("Upstream 503 transient")
        return {"ticket": "TCK-900"}

    r1 = run_coro(orch.call_with_resilience("key-1", flaky_tool, max_retries=2))
    r1_cached = run_coro(orch.call_with_resilience("key-1", flaky_tool, max_retries=2))

    # 2) Repeated outage trips breaker OPEN, then cooldown transitions HALF_OPEN -> CLOSED
    def always_fail() -> dict[str, str]:
        raise RuntimeError("Upstream down")

    f1 = run_coro(orch.call_with_resilience("key-fail", always_fail, max_retries=2))
    state_after_outage = breaker.state
    blocked = run_coro(orch.call_with_resilience("key-blk", lambda: {"ok": 1}))
    probe_ok = run_coro(orch.call_with_resilience("key-rec", lambda: {"recovered": True}))

    print("Recovered call :", r1)
    print("Idempotent hit :", r1_cached)
    print("Outage result  :", f1, "| state:", state_after_outage)
    print("Fast-fail open :", blocked)
    print("Half-open probe:", probe_ok, "| final breaker:", breaker.state)

    assert r1["status"] == "ok" and r1["attempts"] == 2
    assert r1_cached["cached"] is True and flaky_calls == 2
    assert state_after_outage == "OPEN"
    assert blocked["status"] == "circuit_open_fallback"
    assert probe_ok["status"] == "ok" and breaker.state == "CLOSED"
    print("\nStation 16 checks passed: Circuit breaker, jitter retries & idempotency verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
