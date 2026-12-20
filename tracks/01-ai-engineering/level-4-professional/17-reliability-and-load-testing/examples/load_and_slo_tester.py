#!/usr/bin/env python3
"""Station 17: Real Async HTTP/SSE Load Testing Harness, StreamingASGITransport
for Exact TTFT/TPOT Measurement, Cache-Hit vs Cache-Busting Quantification,
and Google SRE Multi-Window SLO Error-Budget Burn-Rate Alerting.

Supports two execution targets with zero synthetic sleep delays:
- Offline ASGI target (`StreamingASGITransport` over a real local FastAPI SSE app)
  that streams `text/event-stream` chunks incrementally so TTFT and TPOT are genuinely
  measured without full-body ASGI buffering.
- Live HTTP target (`base_url="http://..."` or `LOAD_TEST_BASE_URL`) sending real
  concurrent SSE requests via `httpx.AsyncClient`.
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import json
import os
import time
from collections.abc import AsyncIterator
from typing import Any, Literal

import httpx
import numpy as np
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

FaultMode = Literal["none", "rate_limit_429", "upstream_503", "partial_stream_error"]
AlertSeverity = Literal["OK", "SEV2_TICKET", "SEV1_PAGE"]

CACHE_HIT_COST_USD = 0.0001
CACHE_MISS_COST_USD = 0.0020


# ---------------------------------------------------------------------------
# Dual-Mode Helper (Offline Streaming ASGI vs Live HTTP Target)
# ---------------------------------------------------------------------------


def resolve_target_base_url(*, force_offline: bool = False) -> str | None:
    """Resolve optional live HTTP target URL via Colab userdata first, then env var."""
    if force_offline:
        return None
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        val = userdata.get("LOAD_TEST_BASE_URL")
        if val:
            return str(val).strip().rstrip("/")
    except Exception:
        pass
    env_val = os.getenv("LOAD_TEST_BASE_URL")
    return env_val.strip().rstrip("/") if env_val else None


def build_runtime_mode_banner(*, force_offline: bool = False) -> str:
    """Return an explicit runtime banner separating Live HTTP targets from Offline Streaming ASGI."""
    live_url = resolve_target_base_url(force_offline=force_offline)
    if live_url:
        return f"MODE=LIVE_HTTP_TARGET (sending real concurrent SSE load via httpx to {live_url})"
    return (
        "MODE=OFFLINE_STREAMING_ASGI (local FastAPI text/event-stream service driven over "
        "incremental StreamingASGITransport — real TTFT/TPOT/numpy percentiles with zero sleep; "
        "set LOAD_TEST_BASE_URL or Colab Secret to target a live remote server)"
    )


# ---------------------------------------------------------------------------
# True Incremental StreamingASGITransport (Prevents Full-Body Buffering)
# ---------------------------------------------------------------------------


class _QueuedASGIByteStream(httpx.AsyncByteStream):
    """Yields ASGI `http.response.body` chunks incrementally as the FastAPI app emits them."""

    def __init__(self, queue: asyncio.Queue[bytes | None], app_task: asyncio.Task[None]) -> None:
        self._queue = queue
        self._app_task = app_task

    async def __aiter__(self) -> AsyncIterator[bytes]:
        try:
            while True:
                chunk = await self._queue.get()
                if chunk is None:
                    break
                yield chunk
        finally:
            if not self._app_task.done():
                self._app_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._app_task

    async def aclose(self) -> None:
        if not self._app_task.done():
            self._app_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._app_task


class StreamingASGITransport(httpx.AsyncBaseTransport):
    """ASGI transport that streams response chunks incrementally for true TTFT & TPOT measurement."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        body_bytes = await request.aread()
        headers = [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in request.headers.items()]
        scope: dict[str, Any] = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": request.method,
            "scheme": request.url.scheme or "http",
            "path": request.url.path,
            "raw_path": request.url.raw_path,
            "query_string": request.url.query,
            "headers": headers,
            "client": ("127.0.0.1", 0),
            "server": (request.url.host or "testserver", request.url.port or 80),
        }

        request_sent = False
        disconnect_event = asyncio.Event()

        async def receive() -> dict[str, Any]:
            nonlocal request_sent
            if not request_sent:
                request_sent = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            await disconnect_event.wait()
            return {"type": "http.disconnect"}

        start_event = asyncio.Event()
        status_holder: dict[str, Any] = {"status": 500, "headers": []}
        chunk_queue: asyncio.Queue[bytes | None] = asyncio.Queue()

        async def send(message: dict[str, Any]) -> None:
            msg_type = message.get("type")
            if msg_type == "http.response.start":
                status_holder["status"] = int(message["status"])
                status_holder["headers"] = list(message.get("headers", []))
                start_event.set()
            elif msg_type == "http.response.body":
                chunk = message.get("body", b"")
                if chunk:
                    await chunk_queue.put(chunk)
                if not message.get("more_body", False):
                    disconnect_event.set()
                    await chunk_queue.put(None)

        async def _run_app() -> None:
            try:
                await self.app(scope, receive, send)
            finally:
                disconnect_event.set()
                if not start_event.is_set():
                    start_event.set()
                await chunk_queue.put(None)

        app_task = asyncio.create_task(_run_app())
        await start_event.wait()

        return httpx.Response(
            status_code=status_holder["status"],
            headers=status_holder["headers"],
            stream=_QueuedASGIByteStream(chunk_queue, app_task),
            request=request,
        )


# ---------------------------------------------------------------------------
# FastAPI SSE Streaming Service (Cache-Hit vs Cache-Busting + Fault Injection)
# ---------------------------------------------------------------------------


class StreamRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(..., min_length=1, max_length=4000)
    max_tokens: int = Field(default=12, ge=2, le=64)
    cache_bust: bool = False
    fault_mode: FaultMode = "none"


def _deterministic_prefill_compute(seed: int, dim: int = 72) -> float:
    """Genuine lightweight NumPy matrix workload modeling prompt KV-prefill (zero sleep)."""
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((dim, dim), dtype=np.float32)
    b = rng.standard_normal((dim, dim), dtype=np.float32)
    return float(np.sum(a @ b))


def _deterministic_decode_step(step: int, dim: int = 28) -> float:
    """Genuine lightweight NumPy decode step per emitted token (zero sleep)."""
    rng = np.random.default_rng(step + 17)
    v = rng.standard_normal((dim, dim), dtype=np.float32)
    return float(np.trace(v @ v))


def create_streaming_app(
    *,
    prefill_dim: int = 72,
    decode_dim: int = 28,
    fault_indices: set[int] | None = None,
    default_fault_mode: FaultMode = "none",
) -> FastAPI:
    """Create a real FastAPI Server-Sent Events (`text/event-stream`) AI streaming service."""
    app = FastAPI(title="SDC Streaming SSE AI Service", version="2.0.0")
    app.state.cache: dict[str, list[str]] = {}
    app.state.fault_indices = set(fault_indices or set())
    app.state.default_fault_mode = default_fault_mode

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "cache_entries": len(app.state.cache)}

    @app.post("/v1/stream")
    async def stream_completion(payload: StreamRequest, request: Request) -> StreamingResponse:
        req_idx_hdr = request.headers.get("x-request-index")
        req_idx = int(req_idx_hdr) if (req_idx_hdr and req_idx_hdr.isdigit()) else -1

        effective_fault: FaultMode = payload.fault_mode
        if effective_fault == "none" and req_idx in app.state.fault_indices:
            effective_fault = app.state.default_fault_mode if app.state.default_fault_mode != "none" else "upstream_503"

        if effective_fault == "rate_limit_429":
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Upstream provider rate limit exceeded.",
                headers={"Retry-After": "2"},
            )
        if effective_fault == "upstream_503":
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Upstream inference cluster temporarily unavailable.",
                headers={"Retry-After": "1"},
            )

        cache_key = payload.prompt.strip().lower()
        cached_tokens = None if payload.cache_bust else app.state.cache.get(cache_key)
        is_hit = cached_tokens is not None

        async def event_generator() -> AsyncIterator[bytes]:
            if is_hit and cached_tokens is not None:
                tokens = cached_tokens[: payload.max_tokens]
                for idx, tok in enumerate(tokens):
                    frame = json.dumps({"event": "token", "index": idx, "token": tok, "cached": True})
                    yield f"data: {frame}\n\n".encode()
                done_frame = json.dumps(
                    {
                        "event": "done",
                        "total_tokens": len(tokens),
                        "cached": True,
                        "estimated_cost_usd": CACHE_HIT_COST_USD,
                    }
                )
                yield f"data: {done_frame}\n\n".encode()
                return

            # Cache miss: perform genuine NumPy prefill computation before first token
            _deterministic_prefill_compute(seed=abs(hash(cache_key)) % 10_000, dim=prefill_dim)
            emitted: list[str] = []
            for idx in range(payload.max_tokens):
                if effective_fault == "partial_stream_error" and idx == 2:
                    err_frame = json.dumps({"event": "error", "detail": "upstream_stream_reset"})
                    yield f"data: {err_frame}\n\n".encode()
                    return
                _deterministic_decode_step(step=idx, dim=decode_dim)
                tok = f"tok_{idx}"
                emitted.append(tok)
                frame = json.dumps({"event": "token", "index": idx, "token": tok, "cached": False})
                yield f"data: {frame}\n\n".encode()

            if not payload.cache_bust:
                app.state.cache[cache_key] = emitted

            done_frame = json.dumps(
                {
                    "event": "done",
                    "total_tokens": len(emitted),
                    "cached": False,
                    "estimated_cost_usd": CACHE_MISS_COST_USD,
                }
            )
            yield f"data: {done_frame}\n\n".encode()

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Cache-Status": "HIT" if is_hit else "MISS",
            },
        )

    return app


# ---------------------------------------------------------------------------
# Async SSE Load Harness & Exact NumPy Percentile Metrics
# ---------------------------------------------------------------------------


class SLOConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_ttft_p95_ms: float = Field(default=250.0, gt=0.0)
    max_e2e_p95_ms: float = Field(default=600.0, gt=0.0)
    max_error_rate: float = Field(default=0.02, ge=0.0, le=1.0)
    min_throughput_tok_per_sec: float = Field(default=50.0, ge=0.0)


class RequestSample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_index: int
    status_code: int
    ok: bool
    cached: bool
    ttft_ms: float
    e2e_ms: float
    tpot_ms: float
    tokens_received: int
    cost_usd: float
    error_reason: str | None = None


class LoadTestReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_requests: int
    concurrency: int
    errors: int
    error_rate: float
    cache_hit_rate: float
    rps: float
    throughput_tok_per_sec: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    e2e_p50_ms: float
    e2e_p95_ms: float
    e2e_p99_ms: float
    tpot_p50_ms: float
    tpot_p95_ms: float
    total_cost_usd: float
    cost_per_1k_requests_usd: float
    slo_passed: bool
    slo_violations: list[str]


class CacheImpactReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cached_profile: LoadTestReport
    cache_busting_profile: LoadTestReport
    ttft_p95_inflation_ratio: float
    e2e_p95_inflation_ratio: float
    cost_multiplier: float


def compute_percentiles(values: list[float]) -> tuple[float, float, float]:
    """Compute exact (p50, p95, p99) via numpy.percentile."""
    if not values:
        return (0.0, 0.0, 0.0)
    arr = np.asarray(values, dtype=np.float64)
    p50, p95, p99 = np.percentile(arr, [50.0, 95.0, 99.0])
    return (round(float(p50), 3), round(float(p95), 3), round(float(p99), 3))


async def _execute_single_sse_request(
    client: httpx.AsyncClient,
    request_index: int,
    prompt: str,
    max_tokens: int,
    cache_bust: bool,
    sem: asyncio.Semaphore,
    fault_mode: FaultMode = "none",
) -> RequestSample:
    async with sem:
        t0 = time.perf_counter()
        t_first_token: float | None = None
        tokens_received = 0
        cached = False
        cost_usd = 0.0
        error_reason: str | None = None

        async with client.stream(
            "POST",
            "/v1/stream",
            headers={"X-Request-Index": str(request_index)},
            json={
                "prompt": prompt,
                "max_tokens": max_tokens,
                "cache_bust": cache_bust,
                "fault_mode": fault_mode,
            },
        ) as resp:
            status_code = resp.status_code
            cached = resp.headers.get("x-cache-status", "").upper() == "HIT"
            if status_code != 200:
                await resp.aread()
                e2e_ms = (time.perf_counter() - t0) * 1000.0
                return RequestSample(
                    request_index=request_index,
                    status_code=status_code,
                    ok=False,
                    cached=cached,
                    ttft_ms=round(e2e_ms, 3),
                    e2e_ms=round(e2e_ms, 3),
                    tpot_ms=0.0,
                    tokens_received=0,
                    cost_usd=0.0,
                    error_reason=f"http_{status_code}",
                )

            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                payload_str = line.removeprefix("data:").strip()
                if not payload_str:
                    continue
                event = json.loads(payload_str)
                ev_type = event.get("event")
                if ev_type == "token":
                    if t_first_token is None:
                        t_first_token = time.perf_counter()
                    tokens_received += 1
                    cached = bool(event.get("cached", cached))
                elif ev_type == "done":
                    cost_usd = float(event.get("estimated_cost_usd", 0.0))
                elif ev_type == "error":
                    error_reason = str(event.get("detail", "sse_stream_error"))

        t_end = time.perf_counter()
        e2e_ms = (t_end - t0) * 1000.0
        ttft_ms = ((t_first_token - t0) * 1000.0) if t_first_token is not None else e2e_ms
        decode_tokens = max(1, tokens_received - 1)
        tpot_ms = max(0.0, (e2e_ms - ttft_ms) / decode_tokens) if tokens_received > 1 else 0.0
        ok = (error_reason is None) and (tokens_received > 0)

        return RequestSample(
            request_index=request_index,
            status_code=status_code,
            ok=ok,
            cached=cached,
            ttft_ms=round(ttft_ms, 3),
            e2e_ms=round(e2e_ms, 3),
            tpot_ms=round(tpot_ms, 3),
            tokens_received=tokens_received,
            cost_usd=cost_usd,
            error_reason=error_reason,
        )


def build_load_client(
    *,
    app: FastAPI | None = None,
    base_url: str | None = None,
) -> httpx.AsyncClient:
    """Create an httpx.AsyncClient wired to either a live HTTP base_url or StreamingASGITransport."""
    if base_url:
        return httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=30.0)
    target_app = app or create_streaming_app()
    return httpx.AsyncClient(transport=StreamingASGITransport(target_app), base_url="http://sse-testserver")


async def run_sse_load_test(
    *,
    app: FastAPI | None = None,
    base_url: str | None = None,
    total_requests: int = 24,
    concurrency: int = 6,
    max_tokens: int = 10,
    cache_bust_ratio: float = 0.75,
    slo: SLOConfig | None = None,
) -> LoadTestReport:
    """Execute a concurrent SSE load test and return exact numpy TTFT/TPOT/e2e percentiles & SLO verdict."""
    if total_requests < 1:
        raise ValueError("total_requests must be >= 1")
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    if not (0.0 <= cache_bust_ratio <= 1.0):
        raise ValueError("cache_bust_ratio must be in [0.0, 1.0]")

    slo_cfg = slo or SLOConfig()
    sem = asyncio.Semaphore(concurrency)
    bust_count = round(total_requests * cache_bust_ratio)

    async with build_load_client(app=app, base_url=base_url) as client:
        # Warm 1 shared prompt in cache when any cached requests are expected
        if bust_count < total_requests:
            await _execute_single_sse_request(
                client,
                request_index=999_999,
                prompt="Explain Google SRE error budgets concisely.",
                max_tokens=max_tokens,
                cache_bust=False,
                sem=sem,
            )

        t_wall0 = time.perf_counter()
        tasks = []
        for idx in range(total_requests):
            is_bust = idx < bust_count
            prompt = (
                f"Unique cache-busting query #{idx}: analyze tail latency p99 under load."
                if is_bust
                else "Explain Google SRE error budgets concisely."
            )
            tasks.append(
                _execute_single_sse_request(
                    client,
                    request_index=idx,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    cache_bust=is_bust,
                    sem=sem,
                )
            )
        samples: list[RequestSample] = list(await asyncio.gather(*tasks))
        wall_sec = max(time.perf_counter() - t_wall0, 1e-6)

    ok_samples = [s for s in samples if s.ok]
    errors = len(samples) - len(ok_samples)
    error_rate = round(errors / total_requests, 4)
    cache_hits = sum(1 for s in ok_samples if s.cached)
    cache_hit_rate = round(cache_hits / max(len(ok_samples), 1), 4)

    ttft_p50, ttft_p95, ttft_p99 = compute_percentiles([s.ttft_ms for s in ok_samples])
    e2e_p50, e2e_p95, e2e_p99 = compute_percentiles([s.e2e_ms for s in ok_samples])
    tpot_p50, tpot_p95, _ = compute_percentiles([s.tpot_ms for s in ok_samples])

    total_tokens = sum(s.tokens_received for s in ok_samples)
    rps = round(total_requests / wall_sec, 2)
    tok_per_sec = round(total_tokens / wall_sec, 2)
    total_cost = round(sum(s.cost_usd for s in ok_samples), 6)
    cost_per_1k = round((total_cost / total_requests) * 1000.0, 4)

    violations: list[str] = []
    if ttft_p95 > slo_cfg.max_ttft_p95_ms:
        violations.append(f"TTFT p95 {ttft_p95:.2f}ms > SLO {slo_cfg.max_ttft_p95_ms:.2f}ms")
    if e2e_p95 > slo_cfg.max_e2e_p95_ms:
        violations.append(f"E2E p95 {e2e_p95:.2f}ms > SLO {slo_cfg.max_e2e_p95_ms:.2f}ms")
    if error_rate > slo_cfg.max_error_rate:
        violations.append(f"Error rate {error_rate:.4f} > SLO {slo_cfg.max_error_rate:.4f}")
    if tok_per_sec < slo_cfg.min_throughput_tok_per_sec:
        violations.append(
            f"Throughput {tok_per_sec:.2f} tok/s < SLO {slo_cfg.min_throughput_tok_per_sec:.2f} tok/s"
        )

    return LoadTestReport(
        total_requests=total_requests,
        concurrency=concurrency,
        errors=errors,
        error_rate=error_rate,
        cache_hit_rate=cache_hit_rate,
        rps=rps,
        throughput_tok_per_sec=tok_per_sec,
        ttft_p50_ms=ttft_p50,
        ttft_p95_ms=ttft_p95,
        ttft_p99_ms=ttft_p99,
        e2e_p50_ms=e2e_p50,
        e2e_p95_ms=e2e_p95,
        e2e_p99_ms=e2e_p99,
        tpot_p50_ms=tpot_p50,
        tpot_p95_ms=tpot_p95,
        total_cost_usd=total_cost,
        cost_per_1k_requests_usd=cost_per_1k,
        slo_passed=len(violations) == 0,
        slo_violations=violations,
    )


async def compare_cache_profiles(
    *,
    total_requests: int = 16,
    concurrency: int = 4,
    max_tokens: int = 10,
) -> CacheImpactReport:
    """Quantify misleading all-cache-hit benchmarks versus realistic cache-busting traffic."""
    app_cached = create_streaming_app()
    app_bust = create_streaming_app()

    # Clear prior cyclic garbage so a Gen-2 GC pause does not skew sub-millisecond p95 benchmarks.
    gc.collect()
    cached_rep = await run_sse_load_test(
        app=app_cached,
        total_requests=total_requests,
        concurrency=concurrency,
        max_tokens=max_tokens,
        cache_bust_ratio=0.0,
    )
    gc.collect()
    bust_rep = await run_sse_load_test(
        app=app_bust,
        total_requests=total_requests,
        concurrency=concurrency,
        max_tokens=max_tokens,
        cache_bust_ratio=1.0,
    )

    ttft_ratio = round(bust_rep.ttft_p95_ms / max(cached_rep.ttft_p95_ms, 0.001), 2)
    e2e_ratio = round(bust_rep.e2e_p95_ms / max(cached_rep.e2e_p95_ms, 0.001), 2)
    cost_mult = round(bust_rep.cost_per_1k_requests_usd / max(cached_rep.cost_per_1k_requests_usd, 0.0001), 2)
    return CacheImpactReport(
        cached_profile=cached_rep,
        cache_busting_profile=bust_rep,
        ttft_p95_inflation_ratio=ttft_ratio,
        e2e_p95_inflation_ratio=e2e_ratio,
        cost_multiplier=cost_mult,
    )


# ---------------------------------------------------------------------------
# Google SRE Multi-Window SLO Error-Budget Burn-Rate Alerting
# ---------------------------------------------------------------------------


class MultiWindowBurnInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    slo_target: float = Field(default=0.999, gt=0.0, lt=1.0)
    window_5m_error_rate: float = Field(..., ge=0.0, le=1.0)
    window_1h_error_rate: float = Field(..., ge=0.0, le=1.0)
    window_30m_error_rate: float = Field(..., ge=0.0, le=1.0)
    window_6h_error_rate: float = Field(..., ge=0.0, le=1.0)
    window_30d_error_rate: float = Field(default=0.0, ge=0.0, le=1.0)


class BurnRateAlertReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    slo_target: float
    error_budget: float
    burn_rate_5m: float
    burn_rate_1h: float
    burn_rate_30m: float
    burn_rate_6h: float
    sev1_fast_burn_triggered: bool
    sev2_slow_burn_triggered: bool
    severity: AlertSeverity
    budget_consumed_pct: float
    remaining_budget_pct: float
    rationale: str


def evaluate_multi_window_burn_rate(obs: MultiWindowBurnInput) -> BurnRateAlertReport:
    """Evaluate Google SRE Workbook multi-window paired burn-rate alerts (1h/5m @ 14.4x, 6h/30m @ 6.0x)."""
    error_budget = round(1.0 - obs.slo_target, 8)
    br_5m = round(obs.window_5m_error_rate / error_budget, 2)
    br_1h = round(obs.window_1h_error_rate / error_budget, 2)
    br_30m = round(obs.window_30m_error_rate / error_budget, 2)
    br_6h = round(obs.window_6h_error_rate / error_budget, 2)

    # Paired fast + slow window confirmation eliminates post-recovery alert flapping
    sev1_triggered = (br_1h >= 14.4) and (br_5m >= 14.4)
    sev2_triggered = (br_6h >= 6.0) and (br_30m >= 6.0)

    if sev1_triggered:
        severity: AlertSeverity = "SEV1_PAGE"
        rationale = "Fast burn confirmed across both 1h and 5m windows (>= 14.4x; 2% 30d budget/hour)."
    elif sev2_triggered:
        severity = "SEV2_TICKET"
        rationale = "Sustained burn confirmed across both 6h and 30m windows (>= 6.0x; 5% 30d budget/6h)."
    else:
        severity = "OK"
        rationale = "No paired multi-window burn threshold breached; error budget burn within limits."

    consumed_pct = round((obs.window_30d_error_rate / error_budget) * 100.0, 2)
    remaining_pct = round(max(0.0, 100.0 - consumed_pct), 2)

    return BurnRateAlertReport(
        slo_target=obs.slo_target,
        error_budget=error_budget,
        burn_rate_5m=br_5m,
        burn_rate_1h=br_1h,
        burn_rate_30m=br_30m,
        burn_rate_6h=br_6h,
        sev1_fast_burn_triggered=sev1_triggered,
        sev2_slow_burn_triggered=sev2_triggered,
        severity=severity,
        budget_consumed_pct=consumed_pct,
        remaining_budget_pct=remaining_pct,
        rationale=rationale,
    )


def main() -> int:
    print(build_runtime_mode_banner(force_offline=True))
    impact = asyncio.run(compare_cache_profiles(total_requests=16, concurrency=4, max_tokens=10))
    sev1 = evaluate_multi_window_burn_rate(
        MultiWindowBurnInput(
            slo_target=0.999,
            window_5m_error_rate=0.018,
            window_1h_error_rate=0.016,
            window_30m_error_rate=0.012,
            window_6h_error_rate=0.008,
            window_30d_error_rate=0.0004,
        )
    )
    print(
        "Cache-Hit vs Cache-Busting comparison:",
        json.dumps(
            {
                "cached_ttft_p95_ms": impact.cached_profile.ttft_p95_ms,
                "bust_ttft_p95_ms": impact.cache_busting_profile.ttft_p95_ms,
                "ttft_p95_inflation_ratio": impact.ttft_p95_inflation_ratio,
                "cost_multiplier": impact.cost_multiplier,
                "sev1_alert": sev1.model_dump(),
            },
            indent=2,
        ),
    )
    assert impact.cached_profile.slo_passed is True
    assert impact.cache_busting_profile.slo_passed is True
    assert impact.cost_multiplier >= 10.0
    assert sev1.severity == "SEV1_PAGE"
    print("All Station 17 SSE load testing, cache-impact, and SRE multi-window burn-rate checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
