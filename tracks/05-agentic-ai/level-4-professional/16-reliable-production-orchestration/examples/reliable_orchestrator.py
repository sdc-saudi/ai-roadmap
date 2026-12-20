#!/usr/bin/env python3
"""Station 16: Production Resilience Orchestrator with httpx, respx, Pydantic v2 & tenacity.

Implements five production resilience layers for agentic tool & upstream HTTP calls:
1. Circuit Breaker FSM (`CLOSED -> OPEN -> HALF_OPEN -> CLOSED`) with an injectable monotonic
   clock (`clock: Callable[[], float] = time.monotonic`) and zero blocking delays.
2. Per-attempt deadline enforcement via `asyncio.timeout`, classifying `TimeoutError` as a
   transient failure eligible for bounded retry.
3. Per-dependency Bulkhead isolation via `asyncio.Semaphore` (`dependency_limits`) so a slow
   upstream pool (e.g., `billing` capped at 2) fails fast with `BULKHEAD_SATURATED` without
   starving healthy dependencies (e.g., `search`).
4. Canonical SHA-256 Idempotency-Key response caching preventing duplicate side effects across
   retries and rejecting conflicting payloads on reused explicit keys (`IDEMPOTENCY_CONFLICT`).
5. Real `httpx.AsyncClient` HTTP status classification paired with `tenacity.AsyncRetrying`:
   - `429` Too Many Requests: parses numeric `Retry-After` header (capped & respected via an
     injectable async sleep hook).
   - `502`, `503`, `504` & transport/timeout errors: retried with deterministic Full Jitter
     exponential backoff `uniform(0, min(cap, base * 2**attempt))`.
   - `400`, `401`, `403`, `404`, `422`: terminal fail-fast (`TERMINAL_CLIENT_ERROR`, 1 attempt,
     never retried, does not trip the circuit breaker).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import copy
import hashlib
import json
import random
import re
import time
from collections.abc import Awaitable, Callable, Coroutine
from typing import Any, Literal, TypeVar

import httpx
import respx
from pydantic import BaseModel, ConfigDict, Field, model_validator
from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception,
    stop_after_attempt,
)
from tenacity.wait import wait_base

T = TypeVar("T")

BreakerState = Literal["CLOSED", "OPEN", "HALF_OPEN"]
HttpMethod = Literal["GET", "POST", "PUT", "PATCH", "DELETE"]
OrchestratorStatus = Literal[
    "OK",
    "CIRCUIT_OPEN",
    "BULKHEAD_SATURATED",
    "TERMINAL_CLIENT_ERROR",
    "IDEMPOTENCY_CONFLICT",
    "RETRY_EXHAUSTED",
    "TIMEOUT_EXHAUSTED",
]

TRANSIENT_HTTP_STATUSES: frozenset[int] = frozenset({429, 502, 503, 504})
TERMINAL_CLIENT_STATUSES: frozenset[int] = frozenset({400, 401, 403, 404, 422})

# Hex-safe boundaries preserve 32-hex trace_ids and 64-hex SHA-256 digests in error telemetry.
_SECRET_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:sk-proj-[A-Za-z0-9_-]{12,}|sk-ant-[A-Za-z0-9_-]{12,}|"
    r"sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{16,})(?![A-Za-z0-9_])"
)
_SAUDI_IBAN_RE = re.compile(r"(?<![A-Za-z0-9_])SA\d{22}(?![A-Za-z0-9_])")
_SAUDI_MOBILE_RE = re.compile(r"(?<![A-Za-z0-9_])(?:\+966|0)5\d{8}(?![A-Za-z0-9_])")
_SAUDI_ID_RE = re.compile(r"(?<![A-Za-z0-9_])[12]\d{9}(?![A-Za-z0-9_])")


# ---------------------------------------------------------------------------
# 1. Colab-Safe Event Loop Runner, Strict Schema Helper & Hex-Safe Redactor
# ---------------------------------------------------------------------------


def run_coro(coro: Coroutine[Any, Any, T]) -> T:
    """Safely run an async coroutine whether or not an event loop is already running (Colab/Jupyter)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _enforce_openai_strict_node(node: Any) -> Any:
    if isinstance(node, list):
        return [_enforce_openai_strict_node(item) for item in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        return {"$ref": node["$ref"]}
    out: dict[str, Any] = {}
    for key, val in node.items():
        if key == "default":
            continue
        out[key] = _enforce_openai_strict_node(val)
    if out.get("type") == "object" or "properties" in out:
        props = out.get("properties", {})
        out["type"] = "object"
        out["additionalProperties"] = False
        out["required"] = list(props.keys())
    return out


def enforce_openai_strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Recursively enforce OpenAI strict=True invariants on a JSON Schema."""
    return _enforce_openai_strict_node(copy.deepcopy(schema))


def redact_orchestrator_error(text: str) -> tuple[str, int]:
    """Redact API keys and Saudi PII from error logs while keeping hex hashes/trace IDs intact."""
    hits = 0

    def _sub(pat: re.Pattern[str], token: str, src: str) -> str:
        nonlocal hits
        cleaned, cnt = pat.subn(token, src)
        hits += cnt
        return cleaned

    out = text
    out = _sub(_SECRET_RE, "[REDACTED_SECRET]", out)
    out = _sub(_SAUDI_IBAN_RE, "[REDACTED_IBAN]", out)
    out = _sub(_SAUDI_MOBILE_RE, "[REDACTED_PHONE]", out)
    out = _sub(_SAUDI_ID_RE, "[REDACTED_NATIONAL_ID]", out)
    return out, hits


# ---------------------------------------------------------------------------
# 2. Pydantic v2 Contracts (extra="forbid")
# ---------------------------------------------------------------------------


class RetryPolicy(BaseModel):
    """Bounded retry & Full Jitter configuration for transient upstream failures."""

    model_config = ConfigDict(extra="forbid")

    max_attempts: int = Field(default=3, ge=1, le=10)
    base_delay_s: float = Field(default=0.25, gt=0.0, le=30.0)
    max_delay_s: float = Field(default=5.0, gt=0.0, le=120.0)
    max_retry_after_s: float = Field(default=10.0, gt=0.0, le=300.0)
    seed: int = Field(default=42)

    @model_validator(mode="after")
    def _validate_bounds(self) -> RetryPolicy:
        if self.max_delay_s < self.base_delay_s:
            raise ValueError("max_delay_s must be >= base_delay_s")
        return self


class CircuitBreakerConfig(BaseModel):
    """Circuit breaker FSM thresholds using an injectable monotonic clock."""

    model_config = ConfigDict(extra="forbid")

    failure_threshold: int = Field(default=3, ge=1, le=50)
    recovery_timeout_s: float = Field(default=30.0, gt=0.0, le=600.0)
    half_open_max_probes: int = Field(default=1, ge=1, le=5)


class BulkheadStats(BaseModel):
    """Live concurrency counters for a single dependency bulkhead pool."""

    model_config = ConfigDict(extra="forbid")

    dependency: str
    limit: int = Field(ge=1)
    active: int = Field(ge=0)
    peak_active: int = Field(ge=0)
    accepted: int = Field(ge=0)
    rejected: int = Field(ge=0)


class OrchestratorRequest(BaseModel):
    """Structured outbound HTTP call governed by the production resilience orchestrator."""

    model_config = ConfigDict(extra="forbid")

    dependency: str = Field(min_length=1, max_length=64)
    method: HttpMethod = "POST"
    url: str = Field(min_length=8)
    payload: dict[str, Any] | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)
    timeout_s: float = Field(default=2.0, gt=0.0, le=120.0)


class OrchestratorResult(BaseModel):
    """Structured outcome returned by ReliableAgentOrchestrator.execute()."""

    model_config = ConfigDict(extra="forbid")

    status: OrchestratorStatus
    dependency: str
    idempotency_digest: str
    http_status: int | None = None
    attempts: int = Field(default=0, ge=0)
    cached: bool = False
    breaker_state: BreakerState
    backoff_delays_s: list[float] = Field(default_factory=list)
    body: dict[str, Any] | None = None
    error: str | None = None


class OrchestratorReport(BaseModel):
    """Strict-schema summary report across executed requests and dependency bulkheads."""

    model_config = ConfigDict(extra="forbid")

    total_requests: int = Field(ge=0)
    succeeded: int = Field(ge=0)
    cache_hits: int = Field(ge=0)
    bulkhead_rejections: int = Field(ge=0)
    circuit_open_rejections: int = Field(ge=0)
    terminal_client_errors: int = Field(ge=0)
    retry_delays_recorded: int = Field(ge=0)
    bulkheads: list[BulkheadStats]


# ---------------------------------------------------------------------------
# 3. HTTP Classification Exceptions & Retry-After Parser
# ---------------------------------------------------------------------------


class TransientHTTPStatusError(Exception):
    """Retriable upstream HTTP error (429 / 502 / 503 / 504)."""

    def __init__(
        self,
        status_code: int,
        message: str,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after_s = retry_after_s


class TerminalClientError(Exception):
    """Non-retriable 4xx client error (400 / 401 / 403 / 404 / 422)."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


def parse_retry_after_seconds(raw_value: str | None, max_cap_s: float) -> float | None:
    """Parse a numeric Retry-After header in seconds, clamped to [0.0, max_cap_s]."""
    if raw_value is None:
        return None
    cleaned = raw_value.strip()
    if not cleaned:
        return None
    try:
        parsed = float(cleaned)
    except ValueError:
        return None
    if parsed < 0.0:
        return 0.0
    return min(parsed, max_cap_s)


# ---------------------------------------------------------------------------
# 4. Injectable-Clock Circuit Breaker FSM
# ---------------------------------------------------------------------------


class FakeClock:
    """Deterministic monotonic clock for zero-delay testing and demonstrations."""

    def __init__(self, start: float = 1000.0) -> None:
        self._now = float(start)

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> float:
        if seconds < 0.0:
            raise ValueError("Monotonic clock cannot move backwards")
        self._now += seconds
        return self._now


class CircuitBreaker:
    """Finite-state circuit breaker: CLOSED -> OPEN -> HALF_OPEN -> CLOSED.

    Uses an injectable monotonic clock so recovery timeouts are 100% deterministic with zero
    wall-clock waiting.
    """

    def __init__(
        self,
        config: CircuitBreakerConfig | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config or CircuitBreakerConfig()
        self._clock = clock
        self._state: BreakerState = "CLOSED"
        self.consecutive_failures: int = 0
        self.opened_at: float | None = None
        self._half_open_in_flight: int = 0

    @property
    def state(self) -> BreakerState:
        """Inspect current logical state without mutating half-open probe slots."""
        if (
            self._state == "OPEN"
            and self.opened_at is not None
            and (self._clock() - self.opened_at) >= self.config.recovery_timeout_s
        ):
            return "HALF_OPEN"
        return self._state

    def allow_request(self) -> bool:
        """Check whether an upstream attempt is permitted, transitioning OPEN -> HALF_OPEN when due."""
        if self._state == "CLOSED":
            return True
        if self._state == "OPEN":
            if (
                self.opened_at is not None
                and (self._clock() - self.opened_at) >= self.config.recovery_timeout_s
            ):
                self._state = "HALF_OPEN"
                self._half_open_in_flight = 1
                return True
            return False
        # HALF_OPEN: allow only bounded probe concurrency
        if self._half_open_in_flight < self.config.half_open_max_probes:
            self._half_open_in_flight += 1
            return True
        return False

    def record_success(self) -> None:
        """Reset failure counters and close the circuit."""
        self.consecutive_failures = 0
        self.opened_at = None
        self._half_open_in_flight = 0
        self._state = "CLOSED"

    def record_failure(self) -> None:
        """Record a transient upstream failure; trip OPEN on threshold or failed HALF_OPEN probe."""
        self.consecutive_failures += 1
        if self._state == "HALF_OPEN":
            self._state = "OPEN"
            self.opened_at = self._clock()
            self._half_open_in_flight = 0
            return
        if self.consecutive_failures >= self.config.failure_threshold:
            self._state = "OPEN"
            self.opened_at = self._clock()
            self._half_open_in_flight = 0


# ---------------------------------------------------------------------------
# 5. Per-Dependency Bulkhead Concurrency Pools (asyncio.Semaphore)
# ---------------------------------------------------------------------------


class _BulkheadPool:
    def __init__(self, dependency: str, limit: int) -> None:
        self.dependency = dependency
        self.limit = limit
        self.semaphore = asyncio.Semaphore(limit)
        self.active = 0
        self.peak_active = 0
        self.accepted = 0
        self.rejected = 0

    def snapshot(self) -> BulkheadStats:
        return BulkheadStats(
            dependency=self.dependency,
            limit=self.limit,
            active=self.active,
            peak_active=self.peak_active,
            accepted=self.accepted,
            rejected=self.rejected,
        )


class DependencyBulkhead:
    """Per-dependency `asyncio.Semaphore` isolation preventing slow dependencies from starving others."""

    def __init__(
        self,
        dependency_limits: dict[str, int] | None = None,
        *,
        default_limit: int = 4,
        bulkhead_timeout_s: float = 0.0,
    ) -> None:
        if default_limit < 1:
            raise ValueError("default_limit must be >= 1")
        if bulkhead_timeout_s < 0.0:
            raise ValueError("bulkhead_timeout_s must be >= 0")
        self._default_limit = default_limit
        self._timeout_s = bulkhead_timeout_s
        self._pools: dict[str, _BulkheadPool] = {
            dep: _BulkheadPool(dep, lim)
            for dep, lim in (dependency_limits or {}).items()
        }

    def _pool_for(self, dependency: str) -> _BulkheadPool:
        if dependency not in self._pools:
            self._pools[dependency] = _BulkheadPool(dependency, self._default_limit)
        return self._pools[dependency]

    async def acquire(self, dependency: str) -> bool:
        """Acquire a concurrency slot for `dependency`, failing fast on saturation."""
        pool = self._pool_for(dependency)
        if self._timeout_s == 0.0:
            if pool.semaphore.locked():
                pool.rejected += 1
                return False
            await pool.semaphore.acquire()
        else:
            try:
                async with asyncio.timeout(self._timeout_s):
                    await pool.semaphore.acquire()
            except TimeoutError:
                pool.rejected += 1
                return False
        pool.active += 1
        pool.accepted += 1
        if pool.active > pool.peak_active:
            pool.peak_active = pool.active
        return True

    def release(self, dependency: str) -> None:
        """Release a previously acquired concurrency slot."""
        pool = self._pool_for(dependency)
        pool.active = max(0, pool.active - 1)
        pool.semaphore.release()

    def stats(self, dependency: str | None = None) -> list[BulkheadStats]:
        if dependency is not None:
            return [self._pool_for(dependency).snapshot()]
        return [pool.snapshot() for pool in self._pools.values()]


# ---------------------------------------------------------------------------
# 6. Canonical SHA-256 Idempotency Store
# ---------------------------------------------------------------------------


def compute_idempotency_digest(
    dependency: str,
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
) -> str:
    """Compute a deterministic 64-hex SHA-256 digest over canonical request parameters."""
    canonical = json.dumps(
        {
            "dependency": dependency,
            "method": method.upper(),
            "url": url,
            "payload": payload,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class IdempotencyStore:
    """In-memory SHA-256 idempotency response cache with payload-conflict detection."""

    def __init__(self) -> None:
        self._entries: dict[str, tuple[str, OrchestratorResult]] = {}

    def lookup(
        self,
        key: str,
        payload_digest: str,
    ) -> tuple[Literal["MISS", "HIT", "CONFLICT"], OrchestratorResult | None]:
        entry = self._entries.get(key)
        if entry is None:
            return "MISS", None
        stored_digest, stored_result = entry
        if stored_digest != payload_digest:
            return "CONFLICT", None
        return "HIT", stored_result

    def store(self, key: str, payload_digest: str, result: OrchestratorResult) -> None:
        self._entries[key] = (payload_digest, result)

    def __len__(self) -> int:
        return len(self._entries)


# ---------------------------------------------------------------------------
# 7. Tenacity Full-Jitter + Retry-After Wait Strategy
# ---------------------------------------------------------------------------


class FullJitterWithRetryAfterWait(wait_base):
    """Tenacity wait strategy combining Retry-After overrides with AWS Full Jitter backoff.

    Full Jitter formula for attempt `k >= 1`:
        delay = uniform(0, min(max_delay_s, base_delay_s * 2^(k - 1)))
    """

    def __init__(self, policy: RetryPolicy, rng: random.Random) -> None:
        self._policy = policy
        self._rng = rng

    def __call__(self, retry_state: RetryCallState) -> float:
        outcome = retry_state.outcome
        if outcome is not None and outcome.failed:
            exc = outcome.exception()
            if isinstance(exc, TransientHTTPStatusError) and exc.retry_after_s is not None:
                return min(exc.retry_after_s, self._policy.max_retry_after_s)
        attempt_idx = max(1, retry_state.attempt_number)
        exp_cap = min(
            self._policy.max_delay_s,
            self._policy.base_delay_s * (2 ** (attempt_idx - 1)),
        )
        return round(self._rng.uniform(0.0, exp_cap), 6)


async def _noop_async_sleep(_seconds: float) -> None:
    """Default zero-delay async sleep hook for deterministic offline execution."""
    return None


# ---------------------------------------------------------------------------
# 8. Production Resilience Orchestrator
# ---------------------------------------------------------------------------


class ReliableAgentOrchestrator:
    """Production async HTTP orchestrator combining idempotency, bulkheads, breakers & tenacity."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        retry_policy: RetryPolicy | None = None,
        breaker_config: CircuitBreakerConfig | None = None,
        dependency_limits: dict[str, int] | None = None,
        default_bulkhead_limit: int = 4,
        bulkhead_timeout_s: float = 0.0,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], Awaitable[None]] = _noop_async_sleep,
    ) -> None:
        self.client = client
        self.retry_policy = retry_policy or RetryPolicy()
        self._breaker_config = breaker_config or CircuitBreakerConfig()
        self._clock = clock
        self._sleep_fn = sleep_fn
        self._rng = random.Random(self.retry_policy.seed)
        self.bulkhead = DependencyBulkhead(
            dependency_limits,
            default_limit=default_bulkhead_limit,
            bulkhead_timeout_s=bulkhead_timeout_s,
        )
        self.idempotency = IdempotencyStore()
        self._breakers: dict[str, CircuitBreaker] = {}
        self.recorded_delays_s: list[float] = []
        self._history: list[OrchestratorResult] = []

    def breaker_for(self, dependency: str) -> CircuitBreaker:
        if dependency not in self._breakers:
            self._breakers[dependency] = CircuitBreaker(
                self._breaker_config,
                clock=self._clock,
            )
        return self._breakers[dependency]

    def _record_result(self, result: OrchestratorResult) -> OrchestratorResult:
        self._history.append(result)
        return result

    async def _send_once(
        self,
        request: OrchestratorRequest,
        idempotency_digest: str,
    ) -> tuple[int, dict[str, Any]]:
        headers = {
            **request.headers,
            "Idempotency-Key": request.idempotency_key or idempotency_digest,
        }
        async with asyncio.timeout(request.timeout_s):
            response = await self.client.request(
                method=request.method,
                url=request.url,
                json=request.payload,
                headers=headers,
            )

        status = response.status_code
        if status in TERMINAL_CLIENT_STATUSES:
            redacted_body, _ = redact_orchestrator_error(response.text[:300])
            raise TerminalClientError(
                status_code=status,
                message=f"HTTP {status} terminal client error: {redacted_body}",
            )

        if status in TRANSIENT_HTTP_STATUSES:
            retry_after = (
                parse_retry_after_seconds(
                    response.headers.get("Retry-After"),
                    self.retry_policy.max_retry_after_s,
                )
                if status == 429
                else None
            )
            redacted_body, _ = redact_orchestrator_error(response.text[:300])
            raise TransientHTTPStatusError(
                status_code=status,
                message=f"HTTP {status} transient error: {redacted_body}",
                retry_after_s=retry_after,
            )

        if status >= 500:
            redacted_body, _ = redact_orchestrator_error(response.text[:300])
            raise TransientHTTPStatusError(
                status_code=status,
                message=f"HTTP {status} upstream server error: {redacted_body}",
            )

        if status >= 400:
            redacted_body, _ = redact_orchestrator_error(response.text[:300])
            raise TerminalClientError(
                status_code=status,
                message=f"HTTP {status} client error: {redacted_body}",
            )

        try:
            body_json = response.json()
            if not isinstance(body_json, dict):
                body_json = {"data": body_json}
        except ValueError:
            body_json = {"text": response.text}
        return status, body_json

    async def execute(self, request: OrchestratorRequest) -> OrchestratorResult:
        """Execute an outbound HTTP call with idempotency, bulkhead, breaker, timeout & tenacity."""
        digest = compute_idempotency_digest(
            request.dependency,
            request.method,
            request.url,
            request.payload,
        )
        effective_key = request.idempotency_key or digest
        breaker = self.breaker_for(request.dependency)

        # 1. SHA-256 Idempotency check (zero upstream side effects on replay)
        cache_state, cached_res = self.idempotency.lookup(effective_key, digest)
        if cache_state == "CONFLICT":
            return self._record_result(
                OrchestratorResult(
                    status="IDEMPOTENCY_CONFLICT",
                    dependency=request.dependency,
                    idempotency_digest=digest,
                    attempts=0,
                    cached=False,
                    breaker_state=breaker.state,
                    error=(
                        f"Idempotency key '{effective_key}' was previously bound to a "
                        "different canonical SHA-256 payload digest."
                    ),
                )
            )
        if cache_state == "HIT" and cached_res is not None:
            replay = cached_res.model_copy(
                update={
                    "cached": True,
                    "attempts": 0,
                    "breaker_state": breaker.state,
                    "backoff_delays_s": [],
                }
            )
            return self._record_result(replay)

        # 2. Circuit Breaker fast-fail gate
        if not breaker.allow_request():
            return self._record_result(
                OrchestratorResult(
                    status="CIRCUIT_OPEN",
                    dependency=request.dependency,
                    idempotency_digest=digest,
                    attempts=0,
                    cached=False,
                    breaker_state=breaker.state,
                    error=f"Circuit breaker OPEN for dependency '{request.dependency}'.",
                )
            )

        # 3. Per-dependency Bulkhead concurrency isolation
        acquired = await self.bulkhead.acquire(request.dependency)
        if not acquired:
            return self._record_result(
                OrchestratorResult(
                    status="BULKHEAD_SATURATED",
                    dependency=request.dependency,
                    idempotency_digest=digest,
                    attempts=0,
                    cached=False,
                    breaker_state=breaker.state,
                    error=f"Bulkhead pool saturated for dependency '{request.dependency}'.",
                )
            )

        call_delays: list[float] = []
        attempts = 0
        last_exc: BaseException | None = None

        async def _sleep_hook(delay_s: float) -> None:
            rounded = round(delay_s, 6)
            call_delays.append(rounded)
            self.recorded_delays_s.append(rounded)
            await self._sleep_fn(delay_s)

        def _should_retry(exc: BaseException) -> bool:
            if isinstance(exc, TerminalClientError):
                return False
            is_transient = isinstance(
                exc,
                (TransientHTTPStatusError, TimeoutError, httpx.TransportError),
            )
            return is_transient and breaker.state != "OPEN"

        retrying = AsyncRetrying(
            stop=stop_after_attempt(self.retry_policy.max_attempts),
            wait=FullJitterWithRetryAfterWait(self.retry_policy, self._rng),
            retry=retry_if_exception(_should_retry),
            sleep=_sleep_hook,
            reraise=True,
        )

        try:
            async for attempt in retrying:
                with attempt:
                    attempts += 1
                    try:
                        http_status, body_json = await self._send_once(request, digest)
                    except TerminalClientError:
                        # Client 4xx errors do NOT trip the circuit breaker and are NEVER retried.
                        raise
                    except (TransientHTTPStatusError, TimeoutError, httpx.TransportError) as exc:
                        last_exc = exc
                        breaker.record_failure()
                        raise
                    else:
                        breaker.record_success()
                        ok_result = OrchestratorResult(
                            status="OK",
                            dependency=request.dependency,
                            idempotency_digest=digest,
                            http_status=http_status,
                            attempts=attempts,
                            cached=False,
                            breaker_state=breaker.state,
                            backoff_delays_s=call_delays,
                            body=body_json,
                        )
                        self.idempotency.store(effective_key, digest, ok_result)
                        return self._record_result(ok_result)
        except TerminalClientError as exc:
            redacted_msg, _ = redact_orchestrator_error(str(exc))
            return self._record_result(
                OrchestratorResult(
                    status="TERMINAL_CLIENT_ERROR",
                    dependency=request.dependency,
                    idempotency_digest=digest,
                    http_status=exc.status_code,
                    attempts=attempts,
                    cached=False,
                    breaker_state=breaker.state,
                    backoff_delays_s=call_delays,
                    error=redacted_msg,
                )
            )
        except TimeoutError:
            return self._record_result(
                OrchestratorResult(
                    status="TIMEOUT_EXHAUSTED",
                    dependency=request.dependency,
                    idempotency_digest=digest,
                    attempts=attempts,
                    cached=False,
                    breaker_state=breaker.state,
                    backoff_delays_s=call_delays,
                    error=f"Upstream '{request.dependency}' exceeded {request.timeout_s}s timeout.",
                )
            )
        except (TransientHTTPStatusError, httpx.TransportError) as exc:
            last_exc = exc
            redacted_msg, _ = redact_orchestrator_error(str(exc))
            http_code = exc.status_code if isinstance(exc, TransientHTTPStatusError) else None
            return self._record_result(
                OrchestratorResult(
                    status="RETRY_EXHAUSTED",
                    dependency=request.dependency,
                    idempotency_digest=digest,
                    http_status=http_code,
                    attempts=attempts,
                    cached=False,
                    breaker_state=breaker.state,
                    backoff_delays_s=call_delays,
                    error=redacted_msg,
                )
            )
        finally:
            self.bulkhead.release(request.dependency)

        # Defensive fallback (unreachable under normal AsyncRetrying termination)
        return self._record_result(
            OrchestratorResult(
                status="RETRY_EXHAUSTED",
                dependency=request.dependency,
                idempotency_digest=digest,
                attempts=attempts,
                cached=False,
                breaker_state=breaker.state,
                backoff_delays_s=call_delays,
                error=str(last_exc) if last_exc else "Unknown failure",
            )
        )

    def build_report(self) -> OrchestratorReport:
        """Build a strict-schema telemetry report of all orchestrator executions."""
        return OrchestratorReport(
            total_requests=len(self._history),
            succeeded=sum(1 for r in self._history if r.status == "OK"),
            cache_hits=sum(1 for r in self._history if r.cached),
            bulkhead_rejections=sum(1 for r in self._history if r.status == "BULKHEAD_SATURATED"),
            circuit_open_rejections=sum(1 for r in self._history if r.status == "CIRCUIT_OPEN"),
            terminal_client_errors=sum(
                1 for r in self._history if r.status == "TERMINAL_CLIENT_ERROR"
            ),
            retry_delays_recorded=len(self.recorded_delays_s),
            bulkheads=self.bulkhead.stats(),
        )


# ---------------------------------------------------------------------------
# 9. Runnable Production Verification Demo (respx + httpx.AsyncClient)
# ---------------------------------------------------------------------------


async def _run_demo() -> OrchestratorReport:
    clock = FakeClock(start=1000.0)
    billing_gate = asyncio.Event()
    billing_in_flight = 0
    billing_saturated_event = asyncio.Event()

    async def _slow_billing_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal billing_in_flight
        billing_in_flight += 1
        if billing_in_flight >= 2:
            billing_saturated_event.set()
        await billing_gate.wait()
        return httpx.Response(200, json={"charged": True})

    with respx.mock(assert_all_called=False) as router:
        # 1) Transient 503 -> 503 -> 200 recovery
        router.post("https://api.sdc.sa/v1/tickets").mock(
            side_effect=[
                httpx.Response(503, text="Upstream overloaded"),
                httpx.Response(503, text="Still overloaded"),
                httpx.Response(200, json={"ticket_id": "TCK-901"}),
            ]
        )
        # 2) HTTP 429 with numeric Retry-After -> 200
        router.post("https://api.sdc.sa/v1/embeddings").mock(
            side_effect=[
                httpx.Response(429, headers={"Retry-After": "3"}, text="Rate limited"),
                httpx.Response(200, json={"dims": 1536}),
            ]
        )
        # 3) Terminal 400 Bad Request with accidental secret + hex trace_id
        router.post("https://api.sdc.sa/v1/validate").mock(
            return_value=httpx.Response(
                400,
                text="Invalid payload for trace 4bf92f3577b34da6a3ce929d0e0e4736 key sk-proj-DemoSecretKey99887766",
            )
        )
        # 4) Slow billing pool (limit=2) vs healthy search pool
        router.post("https://billing.sdc.sa/v1/charge").mock(side_effect=_slow_billing_handler)
        router.get("https://search.sdc.sa/v1/docs").mock(
            return_value=httpx.Response(200, json={"hits": 4})
        )
        # 5) Outage endpoint for Circuit Breaker FSM CLOSED -> OPEN -> HALF_OPEN -> CLOSED
        router.post("https://crm.sdc.sa/v1/sync").mock(
            side_effect=[
                httpx.Response(502, text="Bad gateway"),
                httpx.Response(502, text="Bad gateway"),
                httpx.Response(502, text="Bad gateway"),
                httpx.Response(200, json={"synced": True}),
            ]
        )

        async with httpx.AsyncClient() as client:
            orch = ReliableAgentOrchestrator(
                client,
                retry_policy=RetryPolicy(max_attempts=3, base_delay_s=0.2, max_delay_s=2.0, seed=7),
                breaker_config=CircuitBreakerConfig(failure_threshold=3, recovery_timeout_s=30.0),
                dependency_limits={"billing": 2, "search": 4},
                clock=clock,
            )

            # Demo 1: Transient 503 recovery + SHA-256 idempotency hit
            ticket_req = OrchestratorRequest(
                dependency="tickets",
                method="POST",
                url="https://api.sdc.sa/v1/tickets",
                payload={"issue": "p95 latency spike", "severity": "high"},
            )
            r_503 = await orch.execute(ticket_req)
            r_idem = await orch.execute(ticket_req)

            # Demo 2: 429 Retry-After respected via injectable sleep hook
            r_429 = await orch.execute(
                OrchestratorRequest(
                    dependency="embeddings",
                    method="POST",
                    url="https://api.sdc.sa/v1/embeddings",
                    payload={"text": "riyadh cloud"},
                )
            )

            # Demo 3: 400 terminal fail-fast (1 attempt, breaker remains CLOSED, secret redacted)
            r_400 = await orch.execute(
                OrchestratorRequest(
                    dependency="validator",
                    method="POST",
                    url="https://api.sdc.sa/v1/validate",
                    payload={"bad": True},
                )
            )

            # Demo 4: Bulkhead isolation — saturate billing (limit 2), search succeeds unblocked
            b1 = asyncio.create_task(
                orch.execute(
                    OrchestratorRequest(
                        dependency="billing",
                        method="POST",
                        url="https://billing.sdc.sa/v1/charge",
                        payload={"order": 1},
                    )
                )
            )
            b2 = asyncio.create_task(
                orch.execute(
                    OrchestratorRequest(
                        dependency="billing",
                        method="POST",
                        url="https://billing.sdc.sa/v1/charge",
                        payload={"order": 2},
                    )
                )
            )
            await billing_saturated_event.wait()
            b3_rejected = await orch.execute(
                OrchestratorRequest(
                    dependency="billing",
                    method="POST",
                    url="https://billing.sdc.sa/v1/charge",
                    payload={"order": 3},
                )
            )
            search_ok = await orch.execute(
                OrchestratorRequest(
                    dependency="search",
                    method="GET",
                    url="https://search.sdc.sa/v1/docs",
                )
            )
            billing_gate.set()
            b1_res, b2_res = await asyncio.gather(b1, b2)

            # Demo 5: Circuit Breaker FSM CLOSED -> OPEN -> HALF_OPEN -> CLOSED
            crm_fail = await orch.execute(
                OrchestratorRequest(
                    dependency="crm",
                    method="POST",
                    url="https://crm.sdc.sa/v1/sync",
                    payload={"batch": 1},
                )
            )
            crm_open = await orch.execute(
                OrchestratorRequest(
                    dependency="crm",
                    method="POST",
                    url="https://crm.sdc.sa/v1/sync",
                    payload={"batch": 2},
                )
            )
            clock.advance(30.0)
            crm_half_open_state = orch.breaker_for("crm").state
            crm_recovered = await orch.execute(
                OrchestratorRequest(
                    dependency="crm",
                    method="POST",
                    url="https://crm.sdc.sa/v1/sync",
                    payload={"batch": 3},
                )
            )

            print(f"503 recovery      : status={r_503.status} attempts={r_503.attempts} delays={r_503.backoff_delays_s}")
            print(f"SHA-256 cache hit : status={r_idem.status} cached={r_idem.cached} digest={r_idem.idempotency_digest[:16]}...")
            print(f"429 Retry-After   : status={r_429.status} attempts={r_429.attempts} delays={r_429.backoff_delays_s}")
            print(f"400 fail-fast     : status={r_400.status} attempts={r_400.attempts} breaker={r_400.breaker_state}")
            print(f"Bulkhead isolation: billing_3rd={b3_rejected.status} | search={search_ok.status} | billing_1_2={b1_res.status}/{b2_res.status}")
            print(f"Breaker FSM       : after_502={crm_fail.breaker_state} -> blocked={crm_open.status} -> at_+30s={crm_half_open_state} -> recovered={crm_recovered.status}/{crm_recovered.breaker_state}")

            assert r_503.status == "OK" and r_503.attempts == 3 and len(r_503.backoff_delays_s) == 2
            assert r_idem.status == "OK" and r_idem.cached is True and r_idem.attempts == 0
            assert r_429.status == "OK" and r_429.backoff_delays_s == [3.0]
            assert r_400.status == "TERMINAL_CLIENT_ERROR" and r_400.attempts == 1
            assert r_400.error is not None and "[REDACTED_SECRET]" in r_400.error
            assert "4bf92f3577b34da6a3ce929d0e0e4736" in r_400.error
            assert b3_rejected.status == "BULKHEAD_SATURATED" and search_ok.status == "OK"
            assert b1_res.status == "OK" and b2_res.status == "OK"
            assert crm_fail.breaker_state == "OPEN" and crm_open.status == "CIRCUIT_OPEN"
            assert crm_half_open_state == "HALF_OPEN"
            assert crm_recovered.status == "OK" and crm_recovered.breaker_state == "CLOSED"

            return orch.build_report()


def main() -> int:
    report = run_coro(_run_demo())
    strict_schema = enforce_openai_strict_schema(OrchestratorReport.model_json_schema())
    assert strict_schema["additionalProperties"] is False
    print(
        f"\nStation 16 checks passed: {report.succeeded}/{report.total_requests} succeeded, "
        f"cache_hits={report.cache_hits}, bulkhead_rejects={report.bulkhead_rejections}, "
        f"circuit_open={report.circuit_open_rejections}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
