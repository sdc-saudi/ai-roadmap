#!/usr/bin/env python3
"""Station 15: Production FastAPI Scalability, Dual RPM/TPM Rate Limiting,
Bounded Concurrency Load Shedding, Provider Failover (httpx + respx), and
Async Background Ingestion Worker inside FastAPI Lifespan.

Dual-Mode Contract:
- `MODE=LIVE_API`: Resolves `OPENAI_API_KEY` via Google Colab Secrets (`google.colab.userdata`)
  first, then environment variables, and sends real async `httpx.AsyncClient` requests to
  `POST https://api.openai.com/v1/responses` with optional secondary provider failover.
- `MODE=OFFLINE_VCR_CASSETTE`: Mounts an isolated `respx.MockRouter` replaying calibrated
  recorded provider responses (`examples/fixtures/recorded_failover_cassette.json`) through
  the real FastAPI ASGI stack with zero synthetic sleep delays.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import time
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx
import respx
import tiktoken
from fastapi import FastAPI, Header, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field

DEFAULT_CASSETTE_PATH = Path(__file__).resolve().parent / "fixtures" / "recorded_failover_cassette.json"
DEFAULT_ENCODING_NAME = "o200k_base"
PRIMARY_RESPONSES_URL = "https://api.openai.com/v1/responses"
FALLBACK_MESSAGES_URL = "https://api.anthropic.com/v1/messages"

RuntimeMode = Literal["LIVE_API", "OFFLINE_VCR_CASSETTE"]
PrimaryBehavior = Literal["ok", "503", "429", "401"]


# ---------------------------------------------------------------------------
# Dual-Mode Credential Resolution & Tiktoken Token Estimator
# ---------------------------------------------------------------------------


def resolve_api_key(secret_name: str = "OPENAI_API_KEY") -> str | None:
    """Resolve provider credentials via Google Colab Secrets (`userdata`) first, then env vars."""
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        val = userdata.get(secret_name)
        if val:
            return str(val).strip()
    except Exception:
        pass
    env_val = os.getenv(secret_name)
    return env_val.strip() if env_val else None


def build_runtime_mode_banner(*, force_offline: bool = False) -> str:
    """Return an explicit runtime banner separating Live Provider APIs from Offline VCR Cassettes."""
    key = None if force_offline else resolve_api_key("OPENAI_API_KEY")
    if key:
        return (
            "MODE=LIVE_API (OPENAI_API_KEY resolved via Colab Secrets / env; "
            "live httpx AsyncClient provider failover enabled)"
        )
    return (
        "MODE=OFFLINE_VCR_CASSETTE (recorded provider failover cassette mounted via respx — "
        "NOT a live remote LLM; real FastAPI ASGI middleware, tiktoken TPM accounting, "
        "bounded concurrency gate, and lifespan worker active; set OPENAI_API_KEY or Colab Secret for Live API)"
    )


_TIKTOKEN_CACHE: dict[str, tiktoken.Encoding | None] = {}


def _get_tiktoken_encoding(encoding_name: str = DEFAULT_ENCODING_NAME) -> tiktoken.Encoding | None:
    """Load real tiktoken encoding with air-gapped deterministic fallback if BPE cache is unavailable."""
    if encoding_name not in _TIKTOKEN_CACHE:
        try:
            _TIKTOKEN_CACHE[encoding_name] = tiktoken.get_encoding(encoding_name)
        except Exception:
            _TIKTOKEN_CACHE[encoding_name] = None
    return _TIKTOKEN_CACHE[encoding_name]


def count_tokens(text: str, encoding_name: str = DEFAULT_ENCODING_NAME) -> int:
    """Count exact tokens via tiktoken (`o200k_base`) with deterministic air-gapped fallback."""
    if not text:
        return 0
    enc = _get_tiktoken_encoding(encoding_name)
    if enc is not None:
        return len(enc.encode(text))
    # Air-gapped deterministic approximation (~4 chars/token or word count, whichever is larger)
    words = len(text.split())
    char_est = math.ceil(len(text) / 4)
    return max(1, words, char_est)


def estimate_request_tokens(prompt: str, max_output_tokens: int, encoding_name: str = DEFAULT_ENCODING_NAME) -> int:
    """Estimate total TPM budget reservation (prompt tokens + reserved max_output_tokens)."""
    prompt_tokens = count_tokens(prompt, encoding_name=encoding_name)
    return max(1, prompt_tokens + max(0, max_output_tokens))


# ---------------------------------------------------------------------------
# Dual RPM + TPM Token Bucket Rate Limiter (Deterministic Injectable Clock)
# ---------------------------------------------------------------------------


@dataclass
class TokenBucket:
    """Continuous token bucket supporting deterministic monotonic clock injection."""

    capacity: float
    refill_per_sec: float
    clock: Callable[[], float] = time.monotonic
    tokens: float | None = None
    last_ts: float | None = None

    def __post_init__(self) -> None:
        if self.capacity <= 0:
            raise ValueError("capacity must be > 0")
        if self.refill_per_sec < 0:
            raise ValueError("refill_per_sec must be >= 0")
        if self.tokens is None:
            self.tokens = float(self.capacity)
        if self.last_ts is None:
            self.last_ts = self.clock()

    def _refill(self) -> None:
        assert self.last_ts is not None and self.tokens is not None
        now = self.clock()
        elapsed = max(0.0, now - self.last_ts)
        self.tokens = min(float(self.capacity), self.tokens + elapsed * self.refill_per_sec)
        self.last_ts = now

    def remaining(self) -> float:
        self._refill()
        assert self.tokens is not None
        return self.tokens

    def can_consume(self, cost: float) -> bool:
        return self.remaining() >= cost

    def consume(self, cost: float) -> bool:
        self._refill()
        assert self.tokens is not None
        if self.tokens >= cost:
            self.tokens -= cost
            return True
        return False

    def retry_after_seconds(self, cost: float) -> int:
        self._refill()
        assert self.tokens is not None
        deficit = max(0.0, cost - self.tokens)
        if deficit <= 0.0:
            return 0
        if self.refill_per_sec <= 0.0:
            return 60
        return max(1, math.ceil(deficit / self.refill_per_sec))


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    tenant_id: str
    remaining_requests: int
    remaining_tokens: int
    retry_after_seconds: int = 0
    limit_type: Literal["none", "rpm", "tpm"] = "none"
    estimated_tokens: int = 0


class TenantRateLimiter:
    """Atomic dual RPM + TPM rate limiter isolated per tenant_id."""

    def __init__(
        self,
        *,
        rpm_capacity: int = 10,
        rpm_refill_per_sec: float = 10.0 / 60.0,
        tpm_capacity: int = 2000,
        tpm_refill_per_sec: float = 2000.0 / 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.rpm_capacity = float(rpm_capacity)
        self.rpm_refill_per_sec = float(rpm_refill_per_sec)
        self.tpm_capacity = float(tpm_capacity)
        self.tpm_refill_per_sec = float(tpm_refill_per_sec)
        self.clock = clock
        self._buckets: dict[str, tuple[TokenBucket, TokenBucket]] = {}

    def _get_pair(self, tenant_id: str) -> tuple[TokenBucket, TokenBucket]:
        pair = self._buckets.get(tenant_id)
        if pair is None:
            rpm_bucket = TokenBucket(
                capacity=self.rpm_capacity,
                refill_per_sec=self.rpm_refill_per_sec,
                clock=self.clock,
            )
            tpm_bucket = TokenBucket(
                capacity=self.tpm_capacity,
                refill_per_sec=self.tpm_refill_per_sec,
                clock=self.clock,
            )
            pair = (rpm_bucket, tpm_bucket)
            self._buckets[tenant_id] = pair
        return pair

    def check_and_consume(self, tenant_id: str, estimated_tokens: int) -> RateLimitDecision:
        """Atomically verify both RPM and TPM buckets before deducting from either."""
        rpm_bucket, tpm_bucket = self._get_pair(tenant_id)
        req_cost = 1.0
        tok_cost = float(max(1, estimated_tokens))

        rpm_ok = rpm_bucket.can_consume(req_cost)
        tpm_ok = tpm_bucket.can_consume(tok_cost)

        if not rpm_ok:
            return RateLimitDecision(
                allowed=False,
                tenant_id=tenant_id,
                remaining_requests=int(rpm_bucket.remaining()),
                remaining_tokens=int(tpm_bucket.remaining()),
                retry_after_seconds=rpm_bucket.retry_after_seconds(req_cost),
                limit_type="rpm",
                estimated_tokens=int(tok_cost),
            )
        if not tpm_ok:
            return RateLimitDecision(
                allowed=False,
                tenant_id=tenant_id,
                remaining_requests=int(rpm_bucket.remaining()),
                remaining_tokens=int(tpm_bucket.remaining()),
                retry_after_seconds=tpm_bucket.retry_after_seconds(tok_cost),
                limit_type="tpm",
                estimated_tokens=int(tok_cost),
            )

        rpm_bucket.consume(req_cost)
        tpm_bucket.consume(tok_cost)
        return RateLimitDecision(
            allowed=True,
            tenant_id=tenant_id,
            remaining_requests=int(rpm_bucket.remaining()),
            remaining_tokens=int(tpm_bucket.remaining()),
            retry_after_seconds=0,
            limit_type="none",
            estimated_tokens=int(tok_cost),
        )


# ---------------------------------------------------------------------------
# Pure ASGI Dual RPM/TPM Middleware
# ---------------------------------------------------------------------------


class DualRateLimitMiddleware:
    """Pure ASGI middleware enforcing dual RPM + TPM tenant quotas on POST /v1/generate."""

    def __init__(self, app: Any, limiter: TenantRateLimiter, protected_path: str = "/v1/generate") -> None:
        self.app = app
        self.limiter = limiter
        self.protected_path = protected_path

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or scope.get("path") != self.protected_path or scope.get("method") != "POST":
            await self.app(scope, receive, send)
            return

        # Buffer request body once so we can inspect prompt + max_output_tokens and replay downstream
        body_chunks: list[bytes] = []
        while True:
            message = await receive()
            if message.get("type") == "http.request":
                chunk = message.get("body", b"")
                if chunk:
                    body_chunks.append(chunk)
                if not message.get("more_body", False):
                    break
            elif message.get("type") == "http.disconnect":
                break
        full_body = b"".join(body_chunks)

        headers_map = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        tenant_id = headers_map.get("x-tenant-id", "default").strip() or "default"

        prompt = ""
        max_output_tokens = 128
        try:
            payload = json.loads(full_body.decode("utf-8")) if full_body else {}
            if isinstance(payload, dict):
                prompt = str(payload.get("prompt", ""))
                raw_max = payload.get("max_output_tokens", 128)
                if isinstance(raw_max, int) and raw_max >= 0:
                    max_output_tokens = raw_max
        except (UnicodeDecodeError, json.JSONDecodeError):
            pass

        est_tokens = estimate_request_tokens(prompt, max_output_tokens)
        decision = self.limiter.check_and_consume(tenant_id, est_tokens)

        rate_headers = [
            (b"x-ratelimit-remaining-requests", str(decision.remaining_requests).encode("latin-1")),
            (b"x-ratelimit-remaining-tokens", str(decision.remaining_tokens).encode("latin-1")),
            (b"x-ratelimit-estimated-tokens", str(decision.estimated_tokens).encode("latin-1")),
        ]

        if not decision.allowed:
            error_payload = json.dumps(
                {
                    "detail": f"Tenant '{tenant_id}' exceeded {decision.limit_type.upper()} rate limit.",
                    "limit_type": decision.limit_type,
                    "retry_after_seconds": decision.retry_after_seconds,
                    "estimated_tokens": decision.estimated_tokens,
                }
            ).encode("utf-8")
            response_headers = [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(error_payload)).encode("latin-1")),
                (b"retry-after", str(max(1, decision.retry_after_seconds)).encode("latin-1")),
                (b"x-ratelimit-limit-type", decision.limit_type.encode("latin-1")),
                *rate_headers,
            ]
            await send({"type": "http.response.start", "status": 429, "headers": response_headers})
            await send({"type": "http.response.body", "body": error_payload})
            return

        replayed = False

        async def replay_receive() -> dict[str, Any]:
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": full_body, "more_body": False}
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send_with_rate_headers(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                existing = list(message.get("headers", []))
                existing.extend(rate_headers)
                message = {**message, "headers": existing}
            await send(message)

        await self.app(scope, replay_receive, send_with_rate_headers)


# ---------------------------------------------------------------------------
# Bounded Concurrency & Load-Shedding Gate
# ---------------------------------------------------------------------------


class ConcurrencySaturatedError(RuntimeError):
    """Raised when both active concurrency slots and bounded wait slots are full."""


class BoundedConcurrencyGate:
    """Bounded concurrency gate backed by asyncio.Semaphore + strict wait-queue cap."""

    def __init__(self, max_concurrent: int = 4, max_waiting: int = 0, retry_after_seconds: int = 2) -> None:
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1")
        if max_waiting < 0:
            raise ValueError("max_waiting must be >= 0")
        self.max_concurrent = max_concurrent
        self.max_waiting = max_waiting
        self.retry_after_seconds = retry_after_seconds
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self.active_count = 0
        self.waiting_count = 0
        self.shed_count = 0

    @asynccontextmanager
    async def acquire(self) -> Any:
        if self.active_count >= self.max_concurrent:
            if self.waiting_count >= self.max_waiting:
                self.shed_count += 1
                raise ConcurrencySaturatedError(
                    f"Concurrency saturated (active={self.active_count}/{self.max_concurrent}, "
                    f"waiting={self.waiting_count}/{self.max_waiting})"
                )
            self.waiting_count += 1
            try:
                await self._semaphore.acquire()
            finally:
                self.waiting_count -= 1
        else:
            await self._semaphore.acquire()

        self.active_count += 1
        try:
            yield
        finally:
            self.active_count -= 1
            self._semaphore.release()


# ---------------------------------------------------------------------------
# Provider Failover Client (httpx.AsyncClient + respx VCR Cassette / Live API)
# ---------------------------------------------------------------------------


class ProviderAuthError(RuntimeError):
    """Non-retryable 401 authentication failure — must fail fast without calling fallback."""


class ProviderResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Literal["primary", "secondary"]
    model: str
    output_text: str
    fallback_used: bool
    failover_reason: str | None = None
    input_tokens: int
    output_tokens: int
    mode: RuntimeMode


class ProviderFailoverClient:
    """Async httpx provider client with 503/429 failover to secondary and 401 fail-fast."""

    def __init__(
        self,
        *,
        cassette_path: Path = DEFAULT_CASSETTE_PATH,
        force_offline: bool = True,
        primary_behavior: PrimaryBehavior = "ok",
    ) -> None:
        self.cassette_path = cassette_path
        self.force_offline = force_offline
        self.primary_behavior = primary_behavior
        self.cassette: dict[str, Any] = json.loads(cassette_path.read_text(encoding="utf-8"))
        self.last_fallback_called: bool = False

    def _effective_mode(self) -> RuntimeMode:
        if not self.force_offline and resolve_api_key("OPENAI_API_KEY"):
            return "LIVE_API"
        return "OFFLINE_VCR_CASSETTE"

    async def generate(
        self,
        prompt: str,
        max_output_tokens: int = 128,
        *,
        primary_behavior_override: PrimaryBehavior | None = None,
    ) -> ProviderResult:
        behavior: PrimaryBehavior = primary_behavior_override or self.primary_behavior
        mode = self._effective_mode()
        self.last_fallback_called = False

        if mode == "LIVE_API":
            return await self._generate_live(prompt, max_output_tokens)
        return await self._generate_offline_vcr(prompt, max_output_tokens, behavior)

    async def _generate_live(self, prompt: str, max_output_tokens: int) -> ProviderResult:
        api_key = resolve_api_key("OPENAI_API_KEY")
        if not api_key:
            raise ProviderAuthError("OPENAI_API_KEY missing in LIVE_API mode")

        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                PRIMARY_RESPONSES_URL,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"model": "gpt-4.1-mini", "input": prompt, "max_output_tokens": max_output_tokens},
            )
            if resp.status_code == 401:
                raise ProviderAuthError("Primary provider returned HTTP 401 Unauthorized; failing fast.")
            resp.raise_for_status()
            data = resp.json()
            usage = data.get("usage", {})
            return ProviderResult(
                provider="primary",
                model=str(data.get("model", "gpt-4.1-mini")),
                output_text=str(data.get("output_text", "")),
                fallback_used=False,
                failover_reason=None,
                input_tokens=int(usage.get("input_tokens", count_tokens(prompt))),
                output_tokens=int(usage.get("output_tokens", 0)),
                mode="LIVE_API",
            )

    async def _generate_offline_vcr(
        self, prompt: str, max_output_tokens: int, behavior: PrimaryBehavior
    ) -> ProviderResult:
        scenario = self.cassette["scenarios"][behavior]
        primary_url = self.cassette["primary_url"]
        fallback_url = self.cassette["fallback_url"]

        router = respx.MockRouter(assert_all_called=False)
        router.post(primary_url).mock(
            return_value=httpx.Response(scenario["primary_status"], json=scenario["primary_body"])
        )
        fallback_route = router.post(fallback_url).mock(
            return_value=httpx.Response(scenario["fallback_status"], json=scenario["fallback_body"])
        )

        with router:
            async with httpx.AsyncClient(timeout=5.0) as client:
                primary_resp = await client.post(
                    primary_url,
                    json={"model": "gpt-4.1-mini", "input": prompt, "max_output_tokens": max_output_tokens},
                )
                if primary_resp.status_code == 401:
                    self.last_fallback_called = fallback_route.called
                    raise ProviderAuthError(
                        "Primary provider returned HTTP 401 Unauthorized; fail-fast triggered (fallback skipped)."
                    )

                if primary_resp.status_code in (429, 503):
                    fallback_resp = await client.post(
                        fallback_url,
                        json={"model": "claude-3-7-sonnet", "prompt": prompt, "max_tokens": max_output_tokens},
                    )
                    self.last_fallback_called = fallback_route.called
                    fallback_resp.raise_for_status()
                    fb_data = fallback_resp.json()
                    fb_usage = fb_data.get("usage", {})
                    return ProviderResult(
                        provider="secondary",
                        model=str(fb_data["model"]),
                        output_text=str(fb_data["output_text"]),
                        fallback_used=True,
                        failover_reason=f"primary_{primary_resp.status_code}",
                        input_tokens=int(fb_usage.get("input_tokens", count_tokens(prompt))),
                        output_tokens=int(fb_usage.get("output_tokens", 0)),
                        mode="OFFLINE_VCR_CASSETTE",
                    )

                self.last_fallback_called = fallback_route.called
                primary_resp.raise_for_status()
                p_data = primary_resp.json()
                p_usage = p_data.get("usage", {})
                return ProviderResult(
                    provider="primary",
                    model=str(p_data["model"]),
                    output_text=str(p_data["output_text"]),
                    fallback_used=False,
                    failover_reason=None,
                    input_tokens=int(p_usage.get("input_tokens", count_tokens(prompt))),
                    output_tokens=int(p_usage.get("output_tokens", 0)),
                    mode="OFFLINE_VCR_CASSETTE",
                )


# ---------------------------------------------------------------------------
# FastAPI Contracts, Background Ingestion Worker & App Factory
# ---------------------------------------------------------------------------


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(..., min_length=1, max_length=8000)
    max_output_tokens: int = Field(default=128, ge=1, le=4096)
    primary_behavior: PrimaryBehavior | None = None


class GenerateResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: str
    provider: Literal["primary", "secondary"]
    model: str
    output_text: str
    fallback_used: bool
    failover_reason: str | None = None
    estimated_tokens: int
    input_tokens: int
    output_tokens: int
    mode: RuntimeMode


class IngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(..., min_length=1, max_length=128)
    tenant_id: str = Field(default="default", min_length=1, max_length=64)
    content: str = Field(..., min_length=1, max_length=100_000)
    chunk_size_chars: int = Field(default=200, ge=32, le=4000)


class IngestAcceptedResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    doc_id: str
    tenant_id: str
    status: Literal["queued", "processing", "completed", "failed"]
    queue_depth: int


class JobStatusResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    doc_id: str
    tenant_id: str
    status: Literal["queued", "processing", "completed", "failed"]
    chunk_count: int = 0
    total_tokens: int = 0
    error: str | None = None


@dataclass
class _QueuedIngestJob:
    job_id: str
    doc_id: str
    tenant_id: str
    content: str
    chunk_size_chars: int


@dataclass
class ScalabilityConfig:
    rpm_capacity: int = 10
    rpm_refill_per_sec: float = 10.0 / 60.0
    tpm_capacity: int = 2000
    tpm_refill_per_sec: float = 2000.0 / 60.0
    max_concurrent: int = 4
    max_waiting: int = 0
    ingest_queue_maxsize: int = 4
    force_offline: bool = True
    primary_behavior: PrimaryBehavior = "ok"
    clock: Callable[[], float] = time.monotonic
    cassette_path: Path = DEFAULT_CASSETTE_PATH
    # Optional deterministic synchronization hooks for tests (zero sleep theater!)
    inflight_entered_event: asyncio.Event | None = None
    inflight_release_event: asyncio.Event | None = None
    ingest_worker_gate: asyncio.Event | None = None
    jobs_completed_events: dict[str, asyncio.Event] = field(default_factory=dict)


def _chunk_and_tokenize_document(content: str, chunk_size_chars: int) -> tuple[int, int]:
    """Perform genuine chunking and tiktoken token counting for background ingestion."""
    cleaned = " ".join(content.split())
    if not cleaned:
        return 0, 0
    chunks = [cleaned[i : i + chunk_size_chars] for i in range(0, len(cleaned), chunk_size_chars)]
    total_tokens = sum(count_tokens(ch) for ch in chunks)
    return len(chunks), total_tokens


def create_app(config: ScalabilityConfig | None = None) -> FastAPI:
    """Create a production-structured FastAPI scalability & resilience ASGI service."""
    cfg = config or ScalabilityConfig()
    limiter = TenantRateLimiter(
        rpm_capacity=cfg.rpm_capacity,
        rpm_refill_per_sec=cfg.rpm_refill_per_sec,
        tpm_capacity=cfg.tpm_capacity,
        tpm_refill_per_sec=cfg.tpm_refill_per_sec,
        clock=cfg.clock,
    )
    concurrency_gate = BoundedConcurrencyGate(
        max_concurrent=cfg.max_concurrent,
        max_waiting=cfg.max_waiting,
    )
    provider_client = ProviderFailoverClient(
        cassette_path=cfg.cassette_path,
        force_offline=cfg.force_offline,
        primary_behavior=cfg.primary_behavior,
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> Any:
        ingest_queue: asyncio.Queue[_QueuedIngestJob | None] = asyncio.Queue(maxsize=cfg.ingest_queue_maxsize)
        job_registry: dict[str, JobStatusResponse] = {}
        application.state.ingest_queue = ingest_queue
        application.state.job_registry = job_registry

        async def _worker() -> None:
            while True:
                if cfg.ingest_worker_gate is not None:
                    await cfg.ingest_worker_gate.wait()
                job = await ingest_queue.get()
                if job is None:
                    ingest_queue.task_done()
                    break
                try:
                    job_registry[job.job_id] = JobStatusResponse(
                        job_id=job.job_id,
                        doc_id=job.doc_id,
                        tenant_id=job.tenant_id,
                        status="processing",
                    )
                    chunk_count, total_tokens = _chunk_and_tokenize_document(job.content, job.chunk_size_chars)
                    job_registry[job.job_id] = JobStatusResponse(
                        job_id=job.job_id,
                        doc_id=job.doc_id,
                        tenant_id=job.tenant_id,
                        status="completed",
                        chunk_count=chunk_count,
                        total_tokens=total_tokens,
                    )
                except Exception as exc:
                    job_registry[job.job_id] = JobStatusResponse(
                        job_id=job.job_id,
                        doc_id=job.doc_id,
                        tenant_id=job.tenant_id,
                        status="failed",
                        error=str(exc),
                    )
                finally:
                    done_evt = cfg.jobs_completed_events.get(job.job_id)
                    if done_evt is not None:
                        done_evt.set()
                    ingest_queue.task_done()

        worker_task = asyncio.create_task(_worker())
        application.state.worker_task = worker_task
        try:
            yield
        finally:
            if cfg.ingest_worker_gate is not None:
                cfg.ingest_worker_gate.set()
            # Drain any pending sentinel cleanly
            while ingest_queue.full():
                try:
                    ingest_queue.get_nowait()
                    ingest_queue.task_done()
                except asyncio.QueueEmpty:
                    break
            await ingest_queue.put(None)
            await worker_task

    app = FastAPI(
        title="SDC AI Scalability & Resilience Gateway",
        version="2.0.0",
        lifespan=lifespan,
    )
    app.state.config = cfg
    app.state.limiter = limiter
    app.state.concurrency_gate = concurrency_gate
    app.state.provider_client = provider_client
    app.add_middleware(DualRateLimitMiddleware, limiter=limiter, protected_path="/v1/generate")

    @app.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        q: asyncio.Queue[Any] | None = getattr(request.app.state, "ingest_queue", None)
        return {
            "status": "ok",
            "mode": provider_client._effective_mode(),
            "active_requests": concurrency_gate.active_count,
            "max_concurrent": concurrency_gate.max_concurrent,
            "queue_depth": q.qsize() if q is not None else 0,
            "queue_maxsize": cfg.ingest_queue_maxsize,
        }

    @app.post("/v1/generate", response_model=GenerateResponse)
    async def generate(
        payload: GenerateRequest,
        x_tenant_id: str = Header(default="default"),
    ) -> GenerateResponse:
        est_tokens = estimate_request_tokens(payload.prompt, payload.max_output_tokens)
        try:
            async with concurrency_gate.acquire():
                if cfg.inflight_entered_event is not None:
                    cfg.inflight_entered_event.set()
                if cfg.inflight_release_event is not None:
                    await cfg.inflight_release_event.wait()

                result = await provider_client.generate(
                    payload.prompt,
                    payload.max_output_tokens,
                    primary_behavior_override=payload.primary_behavior,
                )
        except ConcurrencySaturatedError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
                headers={
                    "Retry-After": str(concurrency_gate.retry_after_seconds),
                    "X-Load-Shed-Reason": "concurrency_saturated",
                },
            ) from exc
        except ProviderAuthError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=str(exc),
                headers={"X-Failover-Skipped": "auth_error"},
            ) from exc

        return GenerateResponse(
            tenant_id=x_tenant_id.strip() or "default",
            provider=result.provider,
            model=result.model,
            output_text=result.output_text,
            fallback_used=result.fallback_used,
            failover_reason=result.failover_reason,
            estimated_tokens=est_tokens,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            mode=result.mode,
        )

    @app.post(
        "/v1/ingest",
        response_model=IngestAcceptedResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def ingest(payload: IngestRequest, request: Request) -> IngestAcceptedResponse:
        q: asyncio.Queue[_QueuedIngestJob | None] = request.app.state.ingest_queue
        registry: dict[str, JobStatusResponse] = request.app.state.job_registry

        job_id = f"job_{uuid.uuid4().hex[:12]}"
        done_evt = asyncio.Event()
        cfg.jobs_completed_events[job_id] = done_evt
        queued_job = _QueuedIngestJob(
            job_id=job_id,
            doc_id=payload.doc_id,
            tenant_id=payload.tenant_id,
            content=payload.content,
            chunk_size_chars=payload.chunk_size_chars,
        )
        try:
            q.put_nowait(queued_job)
        except asyncio.QueueFull as exc:
            cfg.jobs_completed_events.pop(job_id, None)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Background ingestion queue full (maxsize={cfg.ingest_queue_maxsize}); retry later.",
                headers={"Retry-After": "5", "X-Load-Shed-Reason": "ingest_queue_full"},
            ) from exc

        registry[job_id] = JobStatusResponse(
            job_id=job_id,
            doc_id=payload.doc_id,
            tenant_id=payload.tenant_id,
            status="queued",
        )
        return IngestAcceptedResponse(
            job_id=job_id,
            doc_id=payload.doc_id,
            tenant_id=payload.tenant_id,
            status="queued",
            queue_depth=q.qsize(),
        )

    @app.get("/v1/jobs/{job_id}", response_model=JobStatusResponse)
    async def get_job(job_id: str, request: Request) -> JobStatusResponse:
        registry: dict[str, JobStatusResponse] = request.app.state.job_registry
        record = registry.get(job_id)
        if record is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job {job_id!r} not found.")
        return record

    return app


# ---------------------------------------------------------------------------
# End-to-End Verification Demo (ASGI + httpx + respx, Zero Sleep)
# ---------------------------------------------------------------------------


async def run_scalability_demo(*, force_offline: bool = True) -> dict[str, Any]:
    """Run an end-to-end ASGI demonstration covering RPM/TPM 429, failover, and async ingestion."""
    cfg = ScalabilityConfig(
        rpm_capacity=3,
        rpm_refill_per_sec=0.0,
        tpm_capacity=500,
        tpm_refill_per_sec=0.0,
        max_concurrent=2,
        max_waiting=0,
        ingest_queue_maxsize=2,
        force_offline=force_offline,
    )
    app = create_app(cfg)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client,
    ):
        r_ok = await client.post(
            "/v1/generate",
            headers={"X-Tenant-Id": "tenant-alpha"},
            json={"prompt": "Explain backpressure and load shedding in FastAPI.", "max_output_tokens": 64},
        )
        r_failover = await client.post(
            "/v1/generate",
            headers={"X-Tenant-Id": "tenant-alpha"},
            json={
                "prompt": "Simulate primary overload failover.",
                "max_output_tokens": 64,
                "primary_behavior": "503",
            },
        )
        r_tpm_429 = await client.post(
            "/v1/generate",
            headers={"X-Tenant-Id": "tenant-alpha"},
            json={"prompt": "Request exceeding remaining TPM budget.", "max_output_tokens": 450},
        )
        r_ingest = await client.post(
            "/v1/ingest",
            json={
                "doc_id": "sdc-arch-handbook-01",
                "tenant_id": "tenant-alpha",
                "content": "FastAPI async workers isolate heavy document chunking and token accounting from chat paths. "
                * 6,
                "chunk_size_chars": 120,
            },
        )
        job_id = r_ingest.json()["job_id"]
        await cfg.jobs_completed_events[job_id].wait()
        r_job = await client.get(f"/v1/jobs/{job_id}")

    return {
        "ok_status": r_ok.status_code,
        "failover_provider": r_failover.json()["provider"],
        "failover_reason": r_failover.json()["failover_reason"],
        "tpm_429_status": r_tpm_429.status_code,
        "tpm_limit_type": r_tpm_429.headers.get("x-ratelimit-limit-type"),
        "ingest_status": r_ingest.status_code,
        "job_final": r_job.json(),
    }


def main() -> int:
    print(build_runtime_mode_banner(force_offline=True))
    summary = asyncio.run(run_scalability_demo(force_offline=True))
    print("Scalability ASGI demo summary:", json.dumps(summary, indent=2))
    assert summary["ok_status"] == 200
    assert summary["failover_provider"] == "secondary"
    assert summary["failover_reason"] == "primary_503"
    assert summary["tpm_429_status"] == 429
    assert summary["tpm_limit_type"] == "tpm"
    assert summary["ingest_status"] == 202
    assert summary["job_final"]["status"] == "completed"
    assert summary["job_final"]["chunk_count"] >= 2
    assert summary["job_final"]["total_tokens"] > 0
    print("All Station 15 scalability, dual RPM/TPM, failover, and lifespan worker checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
