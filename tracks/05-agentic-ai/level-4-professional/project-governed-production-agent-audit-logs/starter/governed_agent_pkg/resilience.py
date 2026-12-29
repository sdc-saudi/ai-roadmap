"""Level 4 Capstone: Injectable-Clock CircuitBreaker FSM, Async Bulkhead & Tenacity Retry/Failover."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Literal, TypeVar
from collections.abc import Awaitable, Callable

from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt, wait_exponential

T = TypeVar("T")
CircuitState = Literal["CLOSED", "OPEN", "HALF_OPEN"]


class DeterministicClock:
    """Controllable monotonic clock for zero-sleep deterministic tests."""

    def __init__(self, start_seconds: float = 10_000.0) -> None:
        self._now = float(start_seconds)

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> float:
        if seconds < 0:
            raise ValueError("Clock advance must be non-negative")
        self._now += float(seconds)
        return self._now


class CircuitOpenError(RuntimeError):
    """Raised immediately when an upstream dependency's circuit breaker is OPEN."""

    def __init__(self, dependency: str, retry_after_s: float) -> None:
        super().__init__(
            f"[CIRCUIT_OPEN] Dependency {dependency!r} circuit is OPEN (retry_after={retry_after_s:.1f}s)"
        )
        self.code = "CIRCUIT_OPEN"
        self.dependency = dependency
        self.retry_after_s = retry_after_s


class BulkheadRejectedError(RuntimeError):
    """Raised when a per-dependency concurrency bulkhead is saturated."""

    def __init__(self, dependency: str, max_concurrent: int) -> None:
        super().__init__(
            f"[BULKHEAD_SATURATED] Dependency {dependency!r} reached concurrency cap ({max_concurrent})"
        )
        self.code = "BULKHEAD_SATURATED"
        self.dependency = dependency
        self.max_concurrent = max_concurrent


class TransientUpstreamError(RuntimeError):
    """Retryable upstream failure (e.g., HTTP 429/503 or brief connection reset)."""


class CircuitBreaker:
    """Deterministic `CLOSED -> OPEN -> HALF_OPEN -> CLOSED` circuit breaker using injectable clock."""

    def __init__(
        self,
        name: str,
        *,
        failure_threshold: int = 3,
        recovery_timeout_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout_s = recovery_timeout_s
        self.clock = clock
        self._state: CircuitState = "CLOSED"
        self._failure_count = 0
        self._opened_at: float | None = None

    @property
    def state(self) -> CircuitState:
        if (
            self._state == "OPEN"
            and self._opened_at is not None
            and (self.clock() - self._opened_at) >= self.recovery_timeout_s
        ):
            return "HALF_OPEN"
        return self._state

    def before_call(self) -> None:
        cur = self.state
        if cur == "OPEN":
            assert self._opened_at is not None
            remaining = max(0.0, self.recovery_timeout_s - (self.clock() - self._opened_at))
            raise CircuitOpenError(self.name, remaining)
        if cur == "HALF_OPEN":
            self._state = "HALF_OPEN"

    def record_success(self) -> None:
        self._failure_count = 0
        self._opened_at = None
        self._state = "CLOSED"

    def record_failure(self) -> None:
        self._failure_count += 1
        if self._state == "HALF_OPEN" or self._failure_count >= self.failure_threshold:
            self._state = "OPEN"
            self._opened_at = self.clock()


class DependencyBulkhead:
    """Per-dependency `asyncio.Semaphore` bulkhead preventing slow-lane saturation."""

    def __init__(self, name: str, max_concurrent: int = 4) -> None:
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1")
        self.name = name
        self.max_concurrent = max_concurrent
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self.active_count = 0

    async def acquire_nowait_or_reject(self) -> None:
        if self._semaphore.locked():
            raise BulkheadRejectedError(self.name, self.max_concurrent)
        await self._semaphore.acquire()
        self.active_count += 1

    def release(self) -> None:
        self.active_count = max(0, self.active_count - 1)
        self._semaphore.release()


async def execute_with_resilience(
    *,
    breaker: CircuitBreaker,
    bulkhead: DependencyBulkhead,
    operation: Callable[[], Awaitable[T]],
    fallback: Callable[[], Awaitable[T]] | None = None,
    max_attempts: int = 3,
    sleep_fn: Callable[[float], Awaitable[Any]] = asyncio.sleep,
) -> tuple[T, bool]:
    """Run an async operation protected by Bulkhead + CircuitBreaker + `tenacity` retries.

    Returns `(result, used_fallback)`. Pass a zero-delay `sleep_fn` in tests for zero wall-clock wait.
    """
    await bulkhead.acquire_nowait_or_reject()
    try:
        try:
            breaker.before_call()
        except CircuitOpenError:
            if fallback is not None:
                return await fallback(), True
            raise

        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(max_attempts),
                wait=wait_exponential(multiplier=0.05, min=0.05, max=0.5),
                retry=retry_if_exception_type(TransientUpstreamError),
                sleep=sleep_fn,
                reraise=True,
            ):
                with attempt:
                    result = await operation()
            breaker.record_success()
            return result, False
        except Exception:
            breaker.record_failure()
            if fallback is not None:
                return await fallback(), True
            raise
    finally:
        bulkhead.release()
