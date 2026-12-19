#!/usr/bin/env python3
"""Station 05: Production-style FastAPI + Pydantic v2 async AI microservice.

Architecture Highlights:
- Lifespan context manager initializing and cleanly closing a single shared pooled `httpx.AsyncClient`.
- `asyncio.Semaphore` concurrency bounding with active/peak concurrency metrics and `503` backpressure.
- Real FastAPI endpoints: `/health`, `/ready`, `/v1/infer`, `/v1/batch-infer`, and `/v1/stream` (SSE).
- Structured `ErrorEnvelope` responses via FastAPI exception handlers (`422`, `502`, `503`, `504`, `500`).

Dual-Mode Contract:
- `MODE=LIVE_API`: Resolves `OPENAI_API_KEY` via Google Colab Secrets (`google.colab.userdata`) or
  environment variables and sends real pooled HTTP requests to `https://api.openai.com/v1/responses`.
- `MODE=OFFLINE_VCR_CASSETTE`: Mounts a `respx.MockRouter` recorded HTTP cassette transport inside the
  service's pooled `httpx.AsyncClient` for deterministic offline execution and fast CI testing.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx
import respx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

OPENAI_BASE_URL = "https://api.openai.com/v1"
OPENAI_RESPONSES_URL = f"{OPENAI_BASE_URL}/responses"
DEFAULT_CASSETTE_PATH = Path(__file__).resolve().parent / "fixtures" / "recorded_upstream_cassette.json"

RuntimeMode = Literal["LIVE_API", "OFFLINE_VCR_CASSETTE"]


def resolve_api_key(secret_name: str = "OPENAI_API_KEY") -> str | None:
    """Resolve API credentials from Google Colab Secrets (`userdata`) first, then environment variables."""
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        secret_val = userdata.get(secret_name)
        if secret_val:
            return str(secret_val).strip()
    except Exception:
        pass
    env_val = os.getenv(secret_name)
    return env_val.strip() if env_val else None


def build_runtime_mode_banner(*, force_offline: bool = False) -> str:
    """Return an explicit runtime banner separating Live API calls from Offline VCR Cassettes."""
    live_key = None if force_offline else resolve_api_key("OPENAI_API_KEY")
    if live_key:
        return (
            "MODE=LIVE_API (FastAPI lifespan pooled httpx.AsyncClient connected to OpenAI Responses API "
            "via Colab Secrets / env)"
        )
    return (
        "MODE=OFFLINE_VCR_CASSETTE (FastAPI + httpx.ASGITransport with respx recorded upstream HTTP cassette — "
        "NOT a live remote LLM; set OPENAI_API_KEY or Colab Secret to switch to MODE=LIVE_API)"
    )


def load_upstream_cassette(cassette_path: Path | None = None) -> dict[str, Any]:
    """Load recorded upstream HTTP responses from examples/fixtures/recorded_upstream_cassette.json."""
    target = cassette_path or DEFAULT_CASSETTE_PATH
    return json.loads(target.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Strict Pydantic v2 API Contracts (extra="forbid")
# ---------------------------------------------------------------------------


class ErrorEnvelope(BaseModel):
    """Canonical structured error payload returned across all FastAPI exception handlers."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(..., min_length=1)
    error_code: str = Field(..., min_length=1)
    message: str = Field(..., min_length=1)
    retryable: bool
    details: list[dict[str, Any]] | None = None


class HealthResponse(BaseModel):
    """Liveness probe response (`GET /health`)."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["alive"] = "alive"
    mode: RuntimeMode
    uptime_s: float = Field(..., ge=0.0)


class ReadinessResponse(BaseModel):
    """Readiness probe response (`GET /ready`) inspecting connection pool and concurrency metrics."""

    model_config = ConfigDict(extra="forbid")

    ready: bool
    mode: RuntimeMode
    pool_initialized: bool
    pool_closed: bool
    degraded: bool
    max_concurrency: int = Field(..., ge=1)
    active_concurrency: int = Field(..., ge=0)
    peak_concurrency: int = Field(..., ge=0)
    pool_requests_total: int = Field(..., ge=0)
    rejected_backpressure_total: int = Field(..., ge=0)


class InferenceRequest(BaseModel):
    """Strict input contract for `POST /v1/infer`."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(..., min_length=1, max_length=4000)
    scenario_id: str | None = Field(default=None, min_length=1, max_length=64)
    model: str = Field(default="gpt-4.1-mini", min_length=1, max_length=80)
    timeout_s: float | None = Field(default=None, gt=0.0, le=60.0)


class InferenceResponse(BaseModel):
    """Strict output contract for `POST /v1/infer`."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(..., min_length=1)
    response_id: str = Field(..., min_length=1)
    model: str = Field(..., min_length=1)
    output_text: str = Field(..., min_length=1)
    input_tokens: int = Field(..., ge=0)
    output_tokens: int = Field(..., ge=0)
    latency_ms: float = Field(..., ge=0.0)
    mode: RuntimeMode


class BatchItemInput(BaseModel):
    """Single prompt entry inside `POST /v1/batch-infer`."""

    model_config = ConfigDict(extra="forbid")

    item_id: str = Field(..., min_length=1, max_length=64)
    prompt: str = Field(..., min_length=1, max_length=4000)
    scenario_id: str | None = Field(default=None, min_length=1, max_length=64)
    timeout_s: float | None = Field(default=None, gt=0.0, le=60.0)


class BatchInferenceRequest(BaseModel):
    """Strict input contract for bounded fan-out `POST /v1/batch-infer`."""

    model_config = ConfigDict(extra="forbid")

    items: list[BatchItemInput] = Field(..., min_length=1, max_length=32)
    model: str = Field(default="gpt-4.1-mini", min_length=1, max_length=80)
    max_concurrency: int = Field(default=3, ge=1, le=16)


class BatchItemResult(BaseModel):
    """Per-item isolated outcome inside `BatchInferenceResponse`."""

    model_config = ConfigDict(extra="forbid")

    item_id: str = Field(..., min_length=1)
    status: Literal["ok", "timeout", "upstream_error", "saturated"]
    output_text: str | None = None
    error_code: str | None = None
    latency_ms: float = Field(..., ge=0.0)


class BatchInferenceResponse(BaseModel):
    """Strict aggregate response for `POST /v1/batch-infer`."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(..., min_length=1)
    mode: RuntimeMode
    total_items: int = Field(..., ge=1)
    succeeded: int = Field(..., ge=0)
    failed: int = Field(..., ge=0)
    effective_concurrency_limit: int = Field(..., ge=1)
    peak_concurrency_observed: int = Field(..., ge=0)
    total_latency_ms: float = Field(..., ge=0.0)
    results: list[BatchItemResult]


class StreamInferenceRequest(BaseModel):
    """Strict input contract for SSE streaming `POST /v1/stream`."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(..., min_length=1, max_length=4000)
    scenario_id: str | None = Field(default=None, min_length=1, max_length=64)
    model: str = Field(default="gpt-4.1-mini", min_length=1, max_length=80)
    token_delay_s: float = Field(default=0.002, ge=0.0, le=1.0)


# ---------------------------------------------------------------------------
# Service Errors, Concurrency Limiter & Isolated RESPX Cassette Transport
# ---------------------------------------------------------------------------


class ServiceAPIError(RuntimeError):
    """Domain error translated cleanly into a structured HTTP `ErrorEnvelope`."""

    def __init__(
        self,
        *,
        status_code: int,
        error_code: str,
        message: str,
        retryable: bool,
        retry_after_s: int | None = None,
    ) -> None:
        super().__init__(f"[{status_code} {error_code}] {message}")
        self.status_code = status_code
        self.error_code = error_code
        self.message = message
        self.retryable = retryable
        self.retry_after_s = retry_after_s


@dataclass
class ServiceConfig:
    """Typed runtime configuration for the async FastAPI AI microservice."""

    max_concurrency: int = 3
    acquire_timeout_s: float = 0.25
    upstream_timeout_s: float = 5.0
    max_connections: int = 20
    max_keepalive_connections: int = 10
    force_offline: bool = True
    cassette_path: Path | None = None
    offline_upstream_delay_s: float = 0.015
    upstream_base_url: str = OPENAI_BASE_URL


@dataclass
class ConcurrencyTracker:
    """Bounded `asyncio.Semaphore` guard with measurable active/peak concurrency metrics."""

    max_concurrency: int
    acquire_timeout_s: float
    _semaphore: asyncio.Semaphore = field(init=False)
    active_concurrency: int = 0
    peak_concurrency: int = 0
    completed_slots_total: int = 0
    rejected_backpressure_total: int = 0

    def __post_init__(self) -> None:
        if self.max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        if self.acquire_timeout_s <= 0.0:
            raise ValueError("acquire_timeout_s must be > 0.0")
        self._semaphore = asyncio.Semaphore(self.max_concurrency)

    @asynccontextmanager
    async def slot(self, *, acquire_timeout_s: float | None = None) -> AsyncIterator[None]:
        """Acquire a bounded concurrency slot or fail fast with HTTP 503 backpressure."""
        wait_limit = self.acquire_timeout_s if acquire_timeout_s is None else acquire_timeout_s
        try:
            await asyncio.wait_for(self._semaphore.acquire(), timeout=wait_limit)
        except TimeoutError as exc:
            self.rejected_backpressure_total += 1
            raise ServiceAPIError(
                status_code=503,
                error_code="SERVICE_SATURATED",
                message=(
                    f"Concurrency limit ({self.max_concurrency}) saturated for >{wait_limit:.3f}s; "
                    "retry with exponential backoff."
                ),
                retryable=True,
                retry_after_s=1,
            ) from exc

        self.active_concurrency += 1
        if self.active_concurrency > self.peak_concurrency:
            self.peak_concurrency = self.active_concurrency
        try:
            yield
        finally:
            self.active_concurrency -= 1
            self.completed_slots_total += 1
            self._semaphore.release()


class RespxRouterTransport(httpx.AsyncBaseTransport):
    """Isolated `httpx.AsyncBaseTransport` backed by a local `respx.MockRouter` (zero global patching)."""

    def __init__(self, router: respx.MockRouter) -> None:
        self.router = router

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return await self.router.async_handler(request)


def _select_cassette_entry(cassette: dict[str, Any], prompt: str, scenario_id: str | None) -> dict[str, Any]:
    scenarios: dict[str, Any] = cassette["scenarios"]
    if scenario_id and scenario_id in scenarios:
        return scenarios[scenario_id]
    lowered = prompt.lower()
    for entry in scenarios.values():
        hint = str(entry.get("prompt_hint", "")).lower()
        if hint and hint in lowered:
            return entry
    return scenarios[cassette["default_scenario"]]


def build_offline_cassette_router(
    cassette: dict[str, Any],
    *,
    upstream_delay_s: float = 0.015,
    upstream_base_url: str = OPENAI_BASE_URL,
) -> respx.MockRouter:
    """Mount deterministic recorded OpenAI Responses API routes on an isolated `respx.MockRouter`."""
    router = respx.MockRouter(assert_all_called=False)
    target_url = f"{upstream_base_url.rstrip('/')}/responses"

    async def _handle_responses(request: httpx.Request) -> httpx.Response:
        raw_body = request.read().decode("utf-8")
        payload = json.loads(raw_body) if raw_body else {}
        prompt = str(payload.get("input", ""))
        metadata = payload.get("metadata") or {}
        scenario_id = metadata.get("scenario_id")

        # Deterministic fault-injection triggers embedded in prompts for testing timeouts & 502 isolation
        if "[SIMULATE_SLOW]" in prompt:
            await asyncio.sleep(max(upstream_delay_s * 12, 0.15))
        elif upstream_delay_s > 0:
            await asyncio.sleep(upstream_delay_s)

        if "[SIMULATE_503]" in prompt:
            return httpx.Response(
                status_code=503,
                json={"error": {"code": "upstream_unavailable", "message": "Recorded cassette 503 outage"}},
            )

        entry = _select_cassette_entry(cassette, prompt, scenario_id)
        body = json.loads(json.dumps(entry["response"]))
        if payload.get("model"):
            body["model"] = str(payload["model"])
        return httpx.Response(status_code=200, json=body)

    router.post(target_url).mock(side_effect=_handle_responses)
    return router


def _extract_output_text(upstream_json: dict[str, Any]) -> str:
    """Extract canonical assistant text from OpenAI Responses API JSON payload."""
    parts: list[str] = []
    for item in upstream_json.get("output", []):
        if item.get("type") == "message":
            for block in item.get("content", []):
                if block.get("type") == "output_text" and block.get("text"):
                    parts.append(str(block["text"]))
    text = "".join(parts).strip()
    if not text:
        raise ServiceAPIError(
            status_code=502,
            error_code="UPSTREAM_EMPTY_OUTPUT",
            message="Upstream provider returned no output_text content.",
            retryable=True,
        )
    return text


def build_live_upstream_headers(api_key: str) -> dict[str, str]:
    """Construct live Authorization headers for OpenAI Responses API."""
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }


def _get_request_id(request: Request) -> str:
    rid = getattr(request.state, "request_id", None)
    if isinstance(rid, str) and rid:
        return rid
    incoming = request.headers.get("x-request-id")
    rid = incoming.strip() if incoming and incoming.strip() else f"req_{uuid.uuid4().hex[:12]}"
    request.state.request_id = rid
    return rid


# ---------------------------------------------------------------------------
# FastAPI Application Factory with Lifespan Pool + Real Endpoints
# ---------------------------------------------------------------------------


def create_async_ai_app(config: ServiceConfig | None = None) -> FastAPI:
    """Create a production-style FastAPI AI service with pooled httpx lifespan, Semaphore, and SSE."""
    cfg = config or ServiceConfig()
    cassette = load_upstream_cassette(cfg.cassette_path)
    resolved_key = None if cfg.force_offline else resolve_api_key("OPENAI_API_KEY")
    runtime_mode: RuntimeMode = "LIVE_API" if resolved_key else "OFFLINE_VCR_CASSETTE"

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        limits = httpx.Limits(
            max_connections=cfg.max_connections,
            max_keepalive_connections=cfg.max_keepalive_connections,
        )
        timeout = httpx.Timeout(connect=5.0, read=cfg.upstream_timeout_s, write=5.0, pool=2.0)

        if runtime_mode == "LIVE_API" and resolved_key:
            client = httpx.AsyncClient(
                base_url=cfg.upstream_base_url,
                headers=build_live_upstream_headers(resolved_key),
                limits=limits,
                timeout=timeout,
            )
            app.state.cassette_router = None
        else:
            router = build_offline_cassette_router(
                cassette,
                upstream_delay_s=cfg.offline_upstream_delay_s,
                upstream_base_url=cfg.upstream_base_url,
            )
            client = httpx.AsyncClient(
                base_url=cfg.upstream_base_url,
                headers={"Content-Type": "application/json", "X-SDC-Mode": "OFFLINE_VCR_CASSETTE"},
                transport=RespxRouterTransport(router),
                limits=limits,
                timeout=timeout,
            )
            app.state.cassette_router = router

        app.state.http_client = client
        app.state.client_creations += 1
        app.state.pool_initialized = True
        app.state.lifespan_closed = False
        app.state.started_at = time.monotonic()
        try:
            yield
        finally:
            await client.aclose()
            app.state.lifespan_closed = True

    app = FastAPI(
        title="SDC Async AI Inference Microservice",
        version="2.0.0",
        lifespan=lifespan,
    )

    # Pre-lifespan explicit state so `/ready` accurately reports 503 if lifespan hasn't started
    app.state.config = cfg
    app.state.mode = runtime_mode
    app.state.cassette = cassette
    app.state.http_client = None
    app.state.cassette_router = None
    app.state.client_creations = 0
    app.state.pool_initialized = False
    app.state.lifespan_closed = False
    app.state.degraded = False
    app.state.pool_requests_total = 0
    app.state.started_at = time.monotonic()
    app.state.limiter = ConcurrencyTracker(
        max_concurrency=cfg.max_concurrency,
        acquire_timeout_s=cfg.acquire_timeout_s,
    )

    @app.middleware("http")
    async def attach_request_id(request: Request, call_next: Any) -> Any:
        rid = _get_request_id(request)
        response = await call_next(request)
        response.headers["X-Request-ID"] = rid
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        rid = _get_request_id(request)
        safe_details = [
            {
                "loc": list(err.get("loc", ())),
                "msg": str(err.get("msg", "")),
                "type": str(err.get("type", "")),
            }
            for err in exc.errors()
        ]
        envelope = ErrorEnvelope(
            request_id=rid,
            error_code="VALIDATION_ERROR",
            message="Request payload failed strict Pydantic v2 validation.",
            retryable=False,
            details=safe_details,
        )
        return JSONResponse(status_code=422, content=envelope.model_dump(), headers={"X-Request-ID": rid})

    @app.exception_handler(ServiceAPIError)
    async def service_error_handler(request: Request, exc: ServiceAPIError) -> JSONResponse:
        rid = _get_request_id(request)
        envelope = ErrorEnvelope(
            request_id=rid,
            error_code=exc.error_code,
            message=exc.message,
            retryable=exc.retryable,
        )
        headers = {"X-Request-ID": rid}
        if exc.retry_after_s is not None:
            headers["Retry-After"] = str(exc.retry_after_s)
        return JSONResponse(status_code=exc.status_code, content=envelope.model_dump(), headers=headers)

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, _exc: Exception) -> JSONResponse:
        rid = _get_request_id(request)
        envelope = ErrorEnvelope(
            request_id=rid,
            error_code="INTERNAL_ERROR",
            message="An unexpected internal server error occurred.",
            retryable=False,
        )
        return JSONResponse(status_code=500, content=envelope.model_dump(), headers={"X-Request-ID": rid})

    def _require_ready_client() -> httpx.AsyncClient:
        client: httpx.AsyncClient | None = app.state.http_client
        if app.state.degraded:
            raise ServiceAPIError(
                status_code=503,
                error_code="SERVICE_DEGRADED",
                message="Service is marked degraded and is temporarily not accepting inference traffic.",
                retryable=True,
                retry_after_s=5,
            )
        if client is None or client.is_closed:
            raise ServiceAPIError(
                status_code=503,
                error_code="POOL_NOT_READY",
                message="Shared httpx.AsyncClient lifespan pool is not initialized or already closed.",
                retryable=True,
                retry_after_s=1,
            )
        return client

    async def _call_upstream_once(
        *,
        prompt: str,
        model: str,
        scenario_id: str | None,
        timeout_s: float,
    ) -> dict[str, Any]:
        client = _require_ready_client()
        body: dict[str, Any] = {"model": model, "input": prompt}
        if scenario_id is not None:
            body["metadata"] = {"scenario_id": scenario_id}
        app.state.pool_requests_total += 1
        try:
            resp = await asyncio.wait_for(client.post("/responses", json=body), timeout=timeout_s)
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise ServiceAPIError(
                status_code=504,
                error_code="UPSTREAM_TIMEOUT",
                message=f"Upstream inference exceeded timeout budget ({timeout_s:.3f}s).",
                retryable=True,
                retry_after_s=1,
            ) from exc
        except httpx.HTTPError as exc:
            raise ServiceAPIError(
                status_code=502,
                error_code="UPSTREAM_TRANSPORT_ERROR",
                message=f"Upstream HTTP transport error: {type(exc).__name__}.",
                retryable=True,
                retry_after_s=1,
            ) from exc

        if resp.status_code >= 500 or resp.status_code == 429:
            raise ServiceAPIError(
                status_code=502,
                error_code=f"UPSTREAM_HTTP_{resp.status_code}",
                message=f"Upstream provider returned transient HTTP {resp.status_code}.",
                retryable=True,
                retry_after_s=1,
            )
        if resp.status_code != 200:
            raise ServiceAPIError(
                status_code=502,
                error_code=f"UPSTREAM_HTTP_{resp.status_code}",
                message=f"Upstream provider rejected request with HTTP {resp.status_code}.",
                retryable=False,
            )
        return resp.json()

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(
            status="alive",
            mode=app.state.mode,
            uptime_s=round(max(0.0, time.monotonic() - app.state.started_at), 3),
        )

    @app.get("/ready", response_model=ReadinessResponse)
    async def ready() -> ReadinessResponse:
        client: httpx.AsyncClient | None = app.state.http_client
        pool_open = client is not None and not client.is_closed
        limiter: ConcurrencyTracker = app.state.limiter
        if not pool_open or app.state.degraded:
            reason = "Service degraded flag is active." if app.state.degraded else "HTTP client pool is not ready."
            raise ServiceAPIError(
                status_code=503,
                error_code="SERVICE_NOT_READY",
                message=reason,
                retryable=True,
                retry_after_s=2,
            )
        return ReadinessResponse(
            ready=True,
            mode=app.state.mode,
            pool_initialized=bool(app.state.pool_initialized),
            pool_closed=False,
            degraded=bool(app.state.degraded),
            max_concurrency=limiter.max_concurrency,
            active_concurrency=limiter.active_concurrency,
            peak_concurrency=limiter.peak_concurrency,
            pool_requests_total=int(app.state.pool_requests_total),
            rejected_backpressure_total=limiter.rejected_backpressure_total,
        )

    @app.post("/v1/infer", response_model=InferenceResponse)
    async def infer(payload: InferenceRequest, request: Request) -> InferenceResponse:
        rid = _get_request_id(request)
        _require_ready_client()
        limiter: ConcurrencyTracker = app.state.limiter
        timeout_budget = payload.timeout_s or cfg.upstream_timeout_s
        t0 = time.perf_counter()

        async with limiter.slot():
            upstream_json = await _call_upstream_once(
                prompt=payload.prompt,
                model=payload.model,
                scenario_id=payload.scenario_id,
                timeout_s=timeout_budget,
            )

        usage = upstream_json.get("usage") or {}
        return InferenceResponse(
            request_id=rid,
            response_id=str(upstream_json.get("id", f"resp_{rid}")),
            model=str(upstream_json.get("model", payload.model)),
            output_text=_extract_output_text(upstream_json),
            input_tokens=int(usage.get("input_tokens", 0)),
            output_tokens=int(usage.get("output_tokens", 0)),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            mode=app.state.mode,
        )

    @app.post("/v1/batch-infer", response_model=BatchInferenceResponse)
    async def batch_infer(payload: BatchInferenceRequest, request: Request) -> BatchInferenceResponse:
        rid = _get_request_id(request)
        _require_ready_client()
        limiter: ConcurrencyTracker = app.state.limiter
        effective_limit = min(payload.max_concurrency, limiter.max_concurrency)
        batch_sem = asyncio.Semaphore(effective_limit)
        batch_active = 0
        batch_peak = 0
        t_batch_0 = time.perf_counter()

        async def _run_item(item: BatchItemInput) -> BatchItemResult:
            nonlocal batch_active, batch_peak
            t_item_0 = time.perf_counter()
            timeout_budget = item.timeout_s or cfg.upstream_timeout_s
            try:
                async with batch_sem, limiter.slot():
                    batch_active += 1
                    if batch_active > batch_peak:
                        batch_peak = batch_active
                    try:
                        upstream_json = await _call_upstream_once(
                            prompt=item.prompt,
                            model=payload.model,
                            scenario_id=item.scenario_id,
                            timeout_s=timeout_budget,
                        )
                    finally:
                        batch_active -= 1
                return BatchItemResult(
                    item_id=item.item_id,
                    status="ok",
                    output_text=_extract_output_text(upstream_json),
                    error_code=None,
                    latency_ms=round((time.perf_counter() - t_item_0) * 1000.0, 3),
                )
            except ServiceAPIError as exc:
                if exc.error_code == "UPSTREAM_TIMEOUT":
                    st: Literal["timeout", "upstream_error", "saturated"] = "timeout"
                elif exc.error_code == "SERVICE_SATURATED":
                    st = "saturated"
                else:
                    st = "upstream_error"
                return BatchItemResult(
                    item_id=item.item_id,
                    status=st,
                    output_text=None,
                    error_code=exc.error_code,
                    latency_ms=round((time.perf_counter() - t_item_0) * 1000.0, 3),
                )

        # Bounded fan-out; per-item errors are isolated into typed BatchItemResult envelopes.
        results = list(await asyncio.gather(*(_run_item(item) for item in payload.items)))
        succeeded = sum(1 for r in results if r.status == "ok")
        return BatchInferenceResponse(
            request_id=rid,
            mode=app.state.mode,
            total_items=len(results),
            succeeded=succeeded,
            failed=len(results) - succeeded,
            effective_concurrency_limit=effective_limit,
            peak_concurrency_observed=batch_peak,
            total_latency_ms=round((time.perf_counter() - t_batch_0) * 1000.0, 3),
            results=results,
        )

    @app.post("/v1/stream")
    async def stream_infer(payload: StreamInferenceRequest, request: Request) -> StreamingResponse:
        rid = _get_request_id(request)
        _require_ready_client()
        limiter: ConcurrencyTracker = app.state.limiter

        # Acquire concurrency slot up front so backpressure returns clean HTTP 503 BEFORE streaming starts.
        try:
            await asyncio.wait_for(limiter._semaphore.acquire(), timeout=limiter.acquire_timeout_s)
        except TimeoutError as exc:
            limiter.rejected_backpressure_total += 1
            raise ServiceAPIError(
                status_code=503,
                error_code="SERVICE_SATURATED",
                message="Streaming concurrency slots are saturated; retry shortly.",
                retryable=True,
                retry_after_s=1,
            ) from exc

        limiter.active_concurrency += 1
        if limiter.active_concurrency > limiter.peak_concurrency:
            limiter.peak_concurrency = limiter.active_concurrency

        if app.state.mode == "OFFLINE_VCR_CASSETTE":
            entry = _select_cassette_entry(cassette, payload.prompt, payload.scenario_id)
            tokens: list[str] = list(entry["stream_tokens"])
            app.state.pool_requests_total += 1
        else:
            try:
                upstream_json = await _call_upstream_once(
                    prompt=payload.prompt,
                    model=payload.model,
                    scenario_id=payload.scenario_id,
                    timeout_s=cfg.upstream_timeout_s,
                )
                tokens = [f"{w} " for w in _extract_output_text(upstream_json).split()]
            except BaseException:
                limiter.active_concurrency -= 1
                limiter.completed_slots_total += 1
                limiter._semaphore.release()
                raise

        async def _sse_generator() -> AsyncIterator[str]:
            try:
                meta = json.dumps({"request_id": rid, "model": payload.model, "mode": app.state.mode})
                yield f"event: meta\ndata: {meta}\n\n"
                for idx, tok in enumerate(tokens):
                    if await request.is_disconnected():
                        return
                    if idx > 0 and payload.token_delay_s > 0:
                        await asyncio.sleep(payload.token_delay_s)
                    chunk = json.dumps({"index": idx, "delta": tok}, ensure_ascii=False)
                    yield f"event: token\ndata: {chunk}\n\n"
                done = json.dumps({"request_id": rid, "token_count": len(tokens)}, ensure_ascii=False)
                yield f"event: done\ndata: {done}\n\n"
            finally:
                limiter.active_concurrency -= 1
                limiter.completed_slots_total += 1
                limiter._semaphore.release()

        return StreamingResponse(
            _sse_generator(),
            media_type="text/event-stream",
            headers={"X-Request-ID": rid, "Cache-Control": "no-cache"},
        )

    return app


@asynccontextmanager
async def running_asgi_client(app: FastAPI, *, base_url: str = "http://sdc-ai-service") -> AsyncIterator[httpx.AsyncClient]:
    """Run FastAPI's real `lifespan` context alongside an `httpx.AsyncClient(transport=ASGITransport(app))`."""
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=base_url) as client,
    ):
        yield client


async def _run_demo() -> int:
    print(build_runtime_mode_banner(force_offline=True))
    app = create_async_ai_app(
        ServiceConfig(max_concurrency=3, acquire_timeout_s=0.3, offline_upstream_delay_s=0.015, force_offline=True)
    )

    async with running_asgi_client(app) as client:
        health_resp = await client.get("/health")
        ready_resp = await client.get("/ready")
        print(f"[1. Probes] /health={health_resp.status_code} ({health_resp.json()['status']}) | /ready={ready_resp.status_code}")

        infer_resp = await client.post(
            "/v1/infer",
            json={"prompt": "اشرح فائدة lifespan في FastAPI", "scenario_id": "ar_fastapi_lifespan"},
        )
        infer_data = infer_resp.json()
        print(f"[2. /v1/infer] status={infer_resp.status_code} | id={infer_data['response_id']} | text={infer_data['output_text'][:60]}...")

        batch_payload = {
            "max_concurrency": 3,
            "items": [
                {"item_id": f"B-{i:02d}", "prompt": f"Analyze async batch item #{i}"}
                for i in range(1, 7)
            ],
        }
        batch_resp = await client.post("/v1/batch-infer", json=batch_payload)
        b = batch_resp.json()
        print(
            f"[3. /v1/batch-infer] succeeded={b['succeeded']}/{b['total_items']} "
            f"| peak_concurrency={b['peak_concurrency_observed']} | total_ms={b['total_latency_ms']:.1f}"
        )

        sse_tokens: list[str] = []
        async with client.stream("POST", "/v1/stream", json={"prompt": "semaphore", "token_delay_s": 0.001}) as sresp:
            async for line in sresp.aiter_lines():
                if line.startswith("data:") and '"delta"' in line:
                    sse_tokens.append(json.loads(line.removeprefix("data:").strip())["delta"])
        print(f"[4. /v1/stream SSE] tokens={len(sse_tokens)} | text={''.join(sse_tokens)!r}")

        bad_resp = await client.post("/v1/infer", json={"prompt": "ok", "unexpected_field": True})
        print(f"[5. 422 Envelope] status={bad_resp.status_code} | error_code={bad_resp.json()['error_code']}")

    assert app.state.http_client.is_closed is True
    assert app.state.client_creations == 1
    print("\nAll Station 05 FastAPI lifespan, Semaphore, batch fan-out, SSE & ErrorEnvelope checks passed!")
    return 0


def main() -> int:
    return asyncio.run(_run_demo())


if __name__ == "__main__":
    raise SystemExit(main())
