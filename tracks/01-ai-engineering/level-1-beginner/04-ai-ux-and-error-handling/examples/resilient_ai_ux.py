#!/usr/bin/env python3
"""Station 04: Real FastAPI SSE streaming, true TTFT vs ITL/TPOT metrics, tenacity jitter retries,
Circuit Breaker state machine, and graceful asyncio cancellation.

Dual-Mode Contract:
- LIVE_API: Uses httpx.AsyncClient against OpenAI Responses API streaming (`stream=True`) when
  OPENAI_API_KEY is supplied via Google Colab Secrets (`userdata`) or environment variables.
- OFFLINE_LOCAL_ASGI_SSE: Runs a real local FastAPI `StreamingResponse` (`text/event-stream`) server
  over `StreamingASGITransport` (custom incremental `httpx.AsyncBaseTransport` backed by `asyncio.Queue`)
  with zero external network calls for deterministic CI and free Colab labs.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import time
from collections.abc import AsyncIterator, Callable
from enum import StrEnum
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential_jitter

TRANSIENT_HTTP_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
PERMANENT_CLIENT_STATUSES = frozenset({400, 401, 403, 404, 422})


class CircuitState(StrEnum):
    """Explicit three-state Circuit Breaker lifecycle."""

    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


class StreamRequest(BaseModel):
    """Strict request contract for SSE streaming inference."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(..., min_length=1, max_length=4000)
    scenario_id: str = Field(default="ar_env_setup", min_length=1, max_length=64)
    model: str = Field(default="gpt-4.1-mini", min_length=1, max_length=80)
    prefill_delay_s: float = Field(default=0.025, ge=0.0, le=5.0)
    token_delay_s: float = Field(default=0.008, ge=0.0, le=2.0)


class StreamMetrics(BaseModel):
    """True streaming latency breakdown separating TTFT from inter-token latency (ITL/TPOT)."""

    model_config = ConfigDict(extra="forbid")

    provider: str
    model: str
    ttft_ms: float = Field(..., ge=0.0)
    total_latency_ms: float = Field(..., ge=0.0)
    mean_itl_ms: float = Field(..., ge=0.0)
    tpot_ms: float = Field(..., ge=0.0)
    token_count: int = Field(..., ge=0)
    tokens_per_second: float = Field(..., ge=0.0)
    attempts: int = Field(..., ge=1)
    fallback_used: bool = False
    cancelled: bool = False
    circuit_state: CircuitState = CircuitState.CLOSED
    user_notice: str | None = None
    text: str = ""
    itl_samples_ms: list[float] = Field(default_factory=list)


class ProviderHTTPError(RuntimeError):
    """Structured upstream HTTP failure carrying status code and safe retryability classification."""

    def __init__(
        self,
        status_code: int,
        internal_detail: str,
        *,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(f"HTTP {status_code}: {internal_detail}")
        self.status_code = status_code
        self.internal_detail = internal_detail
        self.retry_after_s = retry_after_s

    @property
    def is_transient(self) -> bool:
        return self.status_code in TRANSIENT_HTTP_STATUSES


def resolve_api_key(secret_name: str = "OPENAI_API_KEY") -> str | None:
    """Resolve API credentials from Google Colab Secrets (userdata) first, then environment variables."""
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
    """Return an explicit, honest banner distinguishing Live API SSE from Local FastAPI ASGI SSE."""
    live_key = None if force_offline else resolve_api_key("OPENAI_API_KEY")
    if live_key:
        return (
            "MODE=LIVE_API (OpenAI Responses SSE streaming enabled via Colab Secrets / env; "
            "real remote network streaming active)"
        )
    return (
        "MODE=OFFLINE_LOCAL_ASGI_SSE (Real FastAPI StreamingResponse + StreamingASGITransport — "
        "incremental local ASGI SSE server, NOT a live remote LLM; set OPENAI_API_KEY for Live API)"
    )


class _QueuedASGIByteStream(httpx.AsyncByteStream):
    """True incremental AsyncByteStream fed by a concurrent FastAPI ASGI task over asyncio.Queue."""

    def __init__(
        self,
        queue: asyncio.Queue[bytes | BaseException | None],
        server_task: asyncio.Task[None],
        disconnect_event: asyncio.Event,
    ) -> None:
        self._queue = queue
        self._server_task = server_task
        self._disconnect_event = disconnect_event

    async def __aiter__(self) -> AsyncIterator[bytes]:
        while True:
            item = await self._queue.get()
            if item is None:
                break
            if isinstance(item, BaseException):
                raise item
            if item:
                yield item

    async def aclose(self) -> None:
        self._disconnect_event.set()
        if not self._server_task.done():
            self._server_task.cancel()
            with contextlib.suppress(BaseException):
                await self._server_task


class StreamingASGITransport(httpx.AsyncBaseTransport):
    """True streaming ASGI transport for httpx.AsyncClient.

    Unlike httpx.ASGITransport (which awaits the full ASGI app before returning the response),
    StreamingASGITransport pipes `http.response.body` chunks concurrently over an asyncio.Queue so
    TTFT, ITL, TPOT, and mid-stream asyncio.CancelledError disconnects are measured accurately.
    """

    def __init__(self, app: Any) -> None:
        self._app = app

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        body_bytes = await request.aread()
        body_sent = False
        disconnect_event = asyncio.Event()
        response_started = asyncio.Event()
        chunk_queue: asyncio.Queue[bytes | BaseException | None] = asyncio.Queue()
        status_code = 500
        response_headers: list[tuple[bytes, bytes]] = []

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": request.method,
            "scheme": request.url.scheme,
            "path": request.url.path,
            "raw_path": request.url.raw_path,
            "query_string": request.url.query,
            "headers": [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in request.headers.items()],
            "client": ("127.0.0.1", 0),
            "server": (request.url.host or "local-sse", request.url.port or 80),
        }

        async def receive() -> dict[str, Any]:
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            await disconnect_event.wait()
            return {"type": "http.disconnect"}

        async def send(message: dict[str, Any]) -> None:
            nonlocal status_code, response_headers
            msg_type = message["type"]
            if msg_type == "http.response.start":
                status_code = int(message["status"])
                response_headers = list(message.get("headers", []))
                response_started.set()
            elif msg_type == "http.response.body":
                chunk = bytes(message.get("body", b""))
                if chunk:
                    await chunk_queue.put(chunk)
                if not message.get("more_body", False):
                    await chunk_queue.put(None)

        async def _run_app() -> None:
            try:
                await self._app(scope, receive, send)
            except asyncio.CancelledError:
                raise
            except BaseException as exc:
                await chunk_queue.put(exc)
                response_started.set()
            finally:
                await chunk_queue.put(None)
                response_started.set()

        server_task = asyncio.create_task(_run_app())
        await response_started.wait()
        return httpx.Response(
            status_code=status_code,
            headers=response_headers,
            stream=_QueuedASGIByteStream(chunk_queue, server_task, disconnect_event),
            request=request,
        )


def map_error_to_user_message(error_code: int | str) -> str:
    """Translate HTTP/runtime error codes into safe Arabic UX notices with zero internal leakage."""
    mapping: dict[int | str, str] = {
        400: "تعذّر قبول الطلب بسبب صياغة المدخلات؛ يرجى مراجعة النص والمحاولة مرة أخرى.",
        401: "تعذّر التحقق من صلاحية الاتصال بمزوّد الخدمة؛ يرجى إبلاغ فريق الدعم الفني.",
        403: "لا تملك الصلاحية اللازمة لإتمام هذا الطلب حالياً.",
        422: "بيانات الطلب غير مكتملة أو غير مطابقة للصيغة المطلوبة.",
        429: "الخدمة تشهد ضغطاً مرتفعاً حالياً؛ تمت إعادة المحاولة تلقائياً أو التحويل لمسار بديل.",
        503: "المزوّد الأساسي غير متاح مؤقتاً؛ تم التحويل إلى المسار الاحتياطي للحفاظ على استمرارية الخدمة.",
        504: "استغرق المزوّد وقتاً أطول من المهلة المسموحة؛ يرجى تقصير الطلب والمحاولة مجدداً.",
        "circuit_open": "تم تفعيل المسار الاحتياطي فوراً عبر قاطع الدائرة لحماية زمن الاستجابة.",
        "cancelled": "تم إيقاف البث بناءً على طلب المستخدم مع الاحتفاظ بالجزء المستلم.",
        "timeout": "انتهت مهلة الاتصال بالخادم؛ يرجى إعادة المحاولة بعد لحظات.",
    }
    return mapping.get(error_code, "حدث عطل مؤقت أثناء معالجة الطلب؛ يرجى المحاولة مجدداً.")


class CircuitBreaker:
    """Production-style three-state Circuit Breaker (CLOSED -> OPEN -> HALF_OPEN -> CLOSED/OPEN)."""

    def __init__(
        self,
        *,
        failure_threshold: int = 2,
        cooldown_s: float = 0.25,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if cooldown_s < 0.0:
            raise ValueError("cooldown_s must be >= 0.0")
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self._clock = clock
        self._state: CircuitState = CircuitState.CLOSED
        self._consecutive_failures: int = 0
        self._opened_at: float = 0.0
        self._half_open_probe_in_flight: bool = False
        self.transitions: list[tuple[str, str]] = []

    @property
    def state(self) -> CircuitState:
        return self._state

    @property
    def consecutive_failures(self) -> int:
        return self._consecutive_failures

    def _transition(self, target: CircuitState) -> None:
        if self._state != target:
            self.transitions.append((self._state.value, target.value))
            self._state = target

    def allow_request(self) -> bool:
        """Check whether a primary upstream call may proceed under the current circuit state."""
        if self._state == CircuitState.CLOSED:
            return True
        if self._state == CircuitState.OPEN:
            elapsed = self._clock() - self._opened_at
            if elapsed >= self.cooldown_s:
                self._transition(CircuitState.HALF_OPEN)
                self._half_open_probe_in_flight = True
                return True
            return False
        # HALF_OPEN: allow only a single probe request at a time to prevent thundering herd
        if not self._half_open_probe_in_flight:
            self._half_open_probe_in_flight = True
            return True
        return False

    def record_success(self) -> None:
        """Reset failure counter and close the circuit after a healthy primary response."""
        self._consecutive_failures = 0
        self._half_open_probe_in_flight = False
        self._transition(CircuitState.CLOSED)

    def record_failure(self) -> None:
        """Record a transient primary outage; trip to OPEN immediately from HALF_OPEN or at threshold."""
        self._half_open_probe_in_flight = False
        if self._state == CircuitState.HALF_OPEN:
            self._opened_at = self._clock()
            self._transition(CircuitState.OPEN)
            return
        self._consecutive_failures += 1
        if self._consecutive_failures >= self.failure_threshold:
            self._opened_at = self._clock()
            self._transition(CircuitState.OPEN)


def load_sse_scenarios(fixture_path: Path | None = None) -> dict[str, Any]:
    """Load recorded bilingual SSE scenarios from examples/fixtures/sse_scenarios.json."""
    target = fixture_path or (Path(__file__).resolve().parent / "fixtures" / "sse_scenarios.json")
    return json.loads(target.read_text(encoding="utf-8"))


def create_sse_gateway_app(
    scenarios: dict[str, Any] | None = None,
    *,
    primary_status_sequence: list[int] | None = None,
) -> FastAPI:
    """Build a real FastAPI SSE (`text/event-stream`) server with fault injection and disconnect tracking."""
    data = scenarios or load_sse_scenarios()
    app = FastAPI(title="SDC AI UX Streaming Gateway", version="1.0.0")
    app.state.primary_calls = 0
    app.state.fallback_calls = 0
    app.state.client_disconnects = 0
    app.state.status_queue = list(primary_status_sequence or [])

    def _next_status() -> int:
        if app.state.status_queue:
            return int(app.state.status_queue.pop(0))
        return 200

    @app.post("/v1/stream/primary")
    async def stream_primary(payload: StreamRequest, request: Request) -> StreamingResponse:
        app.state.primary_calls += 1
        status = _next_status()
        if status != 200:
            headers = {"Retry-After": "0.02"} if status == 429 else None
            raise HTTPException(
                status_code=status,
                detail=f"internal upstream node-eu-3 failure code={status} secret=sk-internal-redacted",
                headers=headers,
            )

        stream_entry = data["streams"].get(payload.scenario_id, data["streams"]["ar_env_setup"])
        tokens: list[str] = list(stream_entry["primary_tokens"])

        async def event_generator() -> AsyncIterator[str]:
            try:
                if payload.prefill_delay_s > 0:
                    await asyncio.sleep(payload.prefill_delay_s)
                for idx, tok in enumerate(tokens):
                    if await request.is_disconnected():
                        app.state.client_disconnects += 1
                        return
                    if idx > 0 and payload.token_delay_s > 0:
                        await asyncio.sleep(payload.token_delay_s)
                    frame = json.dumps({"index": idx, "delta": tok}, ensure_ascii=False)
                    yield f"event: token\ndata: {frame}\n\n"
                done_frame = json.dumps({"token_count": len(tokens), "provider": "primary"}, ensure_ascii=False)
                yield f"event: done\ndata: {done_frame}\n\n"
            except asyncio.CancelledError:
                app.state.client_disconnects += 1
                raise

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    @app.post("/v1/stream/fallback")
    async def stream_fallback(payload: StreamRequest) -> StreamingResponse:
        app.state.fallback_calls += 1
        stream_entry = data["streams"].get(payload.scenario_id, data["streams"]["ar_env_setup"])
        tokens: list[str] = list(stream_entry["fallback_tokens"])

        async def fallback_generator() -> AsyncIterator[str]:
            if payload.prefill_delay_s > 0:
                await asyncio.sleep(min(payload.prefill_delay_s, 0.01))
            for idx, tok in enumerate(tokens):
                if idx > 0 and payload.token_delay_s > 0:
                    await asyncio.sleep(min(payload.token_delay_s, 0.004))
                frame = json.dumps({"index": idx, "delta": tok}, ensure_ascii=False)
                yield f"event: token\ndata: {frame}\n\n"
            done_frame = json.dumps({"token_count": len(tokens), "provider": "fallback_mini"}, ensure_ascii=False)
            yield f"event: done\ndata: {done_frame}\n\n"

        return StreamingResponse(fallback_generator(), media_type="text/event-stream")

    return app


def _is_retryable_exception(exc: BaseException) -> bool:
    """Retry ONLY transient HTTP failures (429/5xx) and network timeouts; NEVER retry 400/401/403/422."""
    if isinstance(exc, ProviderHTTPError):
        return exc.is_transient
    return isinstance(exc, (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError))


async def _consume_sse_once(
    client: httpx.AsyncClient,
    endpoint: str,
    payload: StreamRequest,
    *,
    provider_label: str,
    cancel_after_tokens: int | None = None,
    on_token: Callable[[str], None] | None = None,
) -> tuple[list[str], float, float, list[float], bool]:
    """Stream SSE frames from FastAPI/HTTP endpoint and measure true TTFT vs inter-token latency."""
    t_start = time.perf_counter()
    first_token_time: float | None = None
    last_token_time: float | None = None
    itl_samples_ms: list[float] = []
    received_tokens: list[str] = []
    cancelled = False
    current_event = "message"

    async with client.stream("POST", endpoint, json=payload.model_dump()) as response:
        if response.status_code != 200:
            body = (await response.aread()).decode("utf-8", errors="replace")
            retry_after_raw = response.headers.get("retry-after")
            retry_after_s = float(retry_after_raw) if retry_after_raw else None
            raise ProviderHTTPError(
                response.status_code,
                f"{provider_label} rejected request: {body}",
                retry_after_s=retry_after_s,
            )

        try:
            async for raw_line in response.aiter_lines():
                line = raw_line.strip()
                if not line:
                    current_event = "message"
                    continue
                if line.startswith("event:"):
                    current_event = line.removeprefix("event:").strip()
                    continue
                if not line.startswith("data:"):
                    continue
                data_str = line.removeprefix("data:").strip()
                if current_event == "done" or data_str == "[DONE]":
                    break
                if current_event == "token":
                    chunk = json.loads(data_str)
                    delta = str(chunk.get("delta", ""))
                    now = time.perf_counter()
                    if first_token_time is None:
                        first_token_time = now
                    elif last_token_time is not None:
                        itl_samples_ms.append(round((now - last_token_time) * 1000.0, 3))
                    last_token_time = now
                    received_tokens.append(delta)
                    if on_token is not None:
                        on_token(delta)
                    if cancel_after_tokens is not None and len(received_tokens) >= cancel_after_tokens:
                        cancelled = True
                        break
        except asyncio.CancelledError:
            cancelled = True
            raise

    t_end = time.perf_counter()
    ttft_ms = round(((first_token_time or t_end) - t_start) * 1000.0, 3)
    total_ms = round((t_end - t_start) * 1000.0, 3)
    return received_tokens, ttft_ms, total_ms, itl_samples_ms, cancelled


def _finalize_metrics(
    *,
    provider: str,
    model: str,
    tokens: list[str],
    ttft_ms: float,
    total_ms: float,
    itl_samples_ms: list[float],
    attempts: int,
    fallback_used: bool,
    cancelled: bool,
    circuit_state: CircuitState,
    user_notice: str | None,
) -> StreamMetrics:
    token_count = len(tokens)
    mean_itl = round(sum(itl_samples_ms) / len(itl_samples_ms), 3) if itl_samples_ms else 0.0
    decode_ms = max(0.0, total_ms - ttft_ms)
    tpot_ms = round(decode_ms / max(token_count - 1, 1), 3) if token_count > 1 else 0.0
    tps = round(token_count / (total_ms / 1000.0), 2) if total_ms > 0 and token_count > 0 else 0.0
    return StreamMetrics(
        provider=provider,
        model=model,
        ttft_ms=ttft_ms,
        total_latency_ms=total_ms,
        mean_itl_ms=mean_itl,
        tpot_ms=tpot_ms,
        token_count=token_count,
        tokens_per_second=tps,
        attempts=attempts,
        fallback_used=fallback_used,
        cancelled=cancelled,
        circuit_state=circuit_state,
        user_notice=user_notice,
        text="".join(tokens).strip(),
        itl_samples_ms=itl_samples_ms,
    )


class ResilientStreamingClient:
    """Async SSE client combining tenacity exponential-backoff + jitter, Circuit Breaker, and fallback."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        breaker: CircuitBreaker | None = None,
        max_attempts: int = 3,
        backoff_initial_s: float = 0.01,
        backoff_max_s: float = 0.08,
        backoff_jitter_s: float = 0.01,
    ) -> None:
        self._client = client
        self.breaker = breaker or CircuitBreaker(failure_threshold=2, cooldown_s=0.2)
        self.max_attempts = max_attempts
        self.backoff_initial_s = backoff_initial_s
        self.backoff_max_s = backoff_max_s
        self.backoff_jitter_s = backoff_jitter_s

    async def stream_with_resilience(
        self,
        payload: StreamRequest,
        *,
        cancel_after_tokens: int | None = None,
        allow_fallback: bool = True,
        on_token: Callable[[str], None] | None = None,
    ) -> StreamMetrics:
        """Execute primary SSE stream with tenacity retries; fail fast to fallback when circuit is OPEN."""
        attempts = 0
        user_notice: str | None = None

        if self.breaker.allow_request():
            try:
                retrying = AsyncRetrying(
                    stop=stop_after_attempt(self.max_attempts),
                    wait=wait_exponential_jitter(
                        multiplier=self.backoff_initial_s,
                        max=self.backoff_max_s,
                        jitter=self.backoff_jitter_s,
                    ),
                    retry=retry_if_exception(_is_retryable_exception),
                    reraise=True,
                )
                async for attempt in retrying:
                    with attempt:
                        attempts = attempt.retry_state.attempt_number
                        tokens, ttft_ms, total_ms, itl_ms, cancelled = await _consume_sse_once(
                            self._client,
                            "/v1/stream/primary",
                            payload,
                            provider_label="primary",
                            cancel_after_tokens=cancel_after_tokens,
                            on_token=on_token,
                        )
                self.breaker.record_success()
                if cancelled:
                    user_notice = map_error_to_user_message("cancelled")
                return _finalize_metrics(
                    provider="primary",
                    model=payload.model,
                    tokens=tokens,
                    ttft_ms=ttft_ms,
                    total_ms=total_ms,
                    itl_samples_ms=itl_ms,
                    attempts=max(attempts, 1),
                    fallback_used=False,
                    cancelled=cancelled,
                    circuit_state=self.breaker.state,
                    user_notice=user_notice,
                )
            except ProviderHTTPError as exc:
                # Permanent client errors (400/401/403/422) indicate caller/auth bugs, not upstream outages.
                if exc.status_code in PERMANENT_CLIENT_STATUSES:
                    raise ProviderHTTPError(
                        exc.status_code,
                        map_error_to_user_message(exc.status_code),
                    ) from exc
                self.breaker.record_failure()
                user_notice = map_error_to_user_message(exc.status_code)
                if not allow_fallback:
                    raise
            except (httpx.TimeoutException, httpx.ConnectError) as exc:
                self.breaker.record_failure()
                user_notice = map_error_to_user_message("timeout")
                if not allow_fallback:
                    raise ProviderHTTPError(504, user_notice) from exc
        else:
            attempts = 1
            user_notice = map_error_to_user_message("circuit_open")
            if not allow_fallback:
                raise ProviderHTTPError(503, user_notice)

        # Fallback route (clean degraded experience)
        fb_tokens, fb_ttft, fb_total, fb_itl, fb_cancelled = await _consume_sse_once(
            self._client,
            "/v1/stream/fallback",
            payload,
            provider_label="fallback_mini",
            cancel_after_tokens=cancel_after_tokens,
            on_token=on_token,
        )
        return _finalize_metrics(
            provider="fallback_mini",
            model=f"{payload.model}-fallback",
            tokens=fb_tokens,
            ttft_ms=fb_ttft,
            total_ms=fb_total,
            itl_samples_ms=fb_itl,
            attempts=max(attempts, 1),
            fallback_used=True,
            cancelled=fb_cancelled,
            circuit_state=self.breaker.state,
            user_notice=user_notice,
        )


class LiveOpenAISSEClient:
    """Live provider streaming adapter for OpenAI Responses API (`POST /v1/responses`, `stream=True`)."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4.1-mini",
    ) -> None:
        resolved = api_key or resolve_api_key("OPENAI_API_KEY")
        if not resolved:
            raise RuntimeError("OPENAI_API_KEY is required for LiveOpenAISSEClient.")
        self.api_key = resolved
        self.base_url = base_url.rstrip("/")
        self.model = model

    def build_request_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }

    async def stream_response(self, prompt: str, *, timeout_s: float = 30.0) -> StreamMetrics:
        """Stream live SSE deltas from OpenAI Responses API and measure real TTFT/ITL."""
        t_start = time.perf_counter()
        first_token_time: float | None = None
        last_token_time: float | None = None
        itl_ms: list[float] = []
        tokens: list[str] = []

        async with (
            httpx.AsyncClient(base_url=self.base_url, timeout=timeout_s) as client,
            client.stream(
                "POST",
                "/responses",
                headers=self.build_request_headers(),
                json={"model": self.model, "input": prompt, "stream": True},
            ) as response,
        ):
            if response.status_code != 200:
                raise ProviderHTTPError(response.status_code, map_error_to_user_message(response.status_code))
            async for raw_line in response.aiter_lines():
                line = raw_line.strip()
                if not line.startswith("data:"):
                    continue
                payload_str = line.removeprefix("data:").strip()
                if payload_str == "[DONE]":
                    break
                event = json.loads(payload_str)
                if event.get("type") == "response.output_text.delta":
                    delta = str(event.get("delta", ""))
                    now = time.perf_counter()
                    if first_token_time is None:
                        first_token_time = now
                    elif last_token_time is not None:
                        itl_ms.append(round((now - last_token_time) * 1000.0, 3))
                    last_token_time = now
                    tokens.append(delta)

        t_end = time.perf_counter()
        ttft_ms = round(((first_token_time or t_end) - t_start) * 1000.0, 3)
        total_ms = round((t_end - t_start) * 1000.0, 3)
        return _finalize_metrics(
            provider="openai_live",
            model=self.model,
            tokens=tokens,
            ttft_ms=ttft_ms,
            total_ms=total_ms,
            itl_samples_ms=itl_ms,
            attempts=1,
            fallback_used=False,
            cancelled=False,
            circuit_state=CircuitState.CLOSED,
            user_notice=None,
        )


async def _run_demo() -> int:
    print(build_runtime_mode_banner(force_offline=True))
    scenarios = load_sse_scenarios()

    # 1. Healthy SSE stream proving TTFT < total_latency_ms
    app_ok = create_sse_gateway_app(scenarios)
    async with httpx.AsyncClient(transport=StreamingASGITransport(app=app_ok), base_url="http://local-sse") as client:
        runner = ResilientStreamingClient(client)
        ok_res = await runner.stream_with_resilience(
            StreamRequest(
                prompt=scenarios["streams"]["ar_env_setup"]["prompt"],
                scenario_id="ar_env_setup",
                prefill_delay_s=0.02,
                token_delay_s=0.006,
            )
        )
        print(
            f"[1. Healthy SSE] provider={ok_res.provider} | TTFT={ok_res.ttft_ms:.1f}ms "
            f"| Total={ok_res.total_latency_ms:.1f}ms | mean_ITL={ok_res.mean_itl_ms:.1f}ms "
            f"| tokens={ok_res.token_count}"
        )
        assert ok_res.ttft_ms < ok_res.total_latency_ms

    # 2. Transient 429 recovery via tenacity exponential backoff + jitter
    app_429 = create_sse_gateway_app(scenarios, primary_status_sequence=[429, 429, 200])
    async with httpx.AsyncClient(transport=StreamingASGITransport(app=app_429), base_url="http://local-sse") as client:
        runner = ResilientStreamingClient(client, max_attempts=3)
        rec_res = await runner.stream_with_resilience(
            StreamRequest(prompt="test 429 recovery", scenario_id="en_sse_explain", prefill_delay_s=0.01, token_delay_s=0.002)
        )
        print(f"[2. Tenacity 429 Recovery] attempts={rec_res.attempts} | provider={rec_res.provider}")
        assert rec_res.attempts == 3 and rec_res.provider == "primary"

    # 3. Circuit Breaker CLOSED -> OPEN -> fallback -> HALF_OPEN -> CLOSED
    now_t = [0.0]
    breaker = CircuitBreaker(failure_threshold=2, cooldown_s=1.0, clock=lambda: now_t[0])
    app_cb = create_sse_gateway_app(scenarios, primary_status_sequence=[503, 503, 503, 503, 200])
    async with httpx.AsyncClient(transport=StreamingASGITransport(app=app_cb), base_url="http://local-sse") as client:
        runner = ResilientStreamingClient(client, breaker=breaker, max_attempts=2)
        req = StreamRequest(prompt="cb test", prefill_delay_s=0.005, token_delay_s=0.001)
        r1 = await runner.stream_with_resilience(req)
        r2 = await runner.stream_with_resilience(req)
        calls_before_open = app_cb.state.primary_calls
        r3 = await runner.stream_with_resilience(req)
        assert app_cb.state.primary_calls == calls_before_open  # Fast-failed without hitting primary!
        now_t[0] += 1.5
        r4 = await runner.stream_with_resilience(req)
        print(
            f"[3. Circuit Breaker] states={breaker.transitions} | r1={r1.provider} r2={r2.provider} "
            f"r3(open)={r3.provider} r4(recovered)={r4.provider}"
        )
        assert r4.provider == "primary" and breaker.state == CircuitState.CLOSED

    # 4. Graceful mid-stream cancellation
    async with httpx.AsyncClient(transport=StreamingASGITransport(app=app_ok), base_url="http://local-sse") as client:
        runner = ResilientStreamingClient(client)
        cancel_res = await runner.stream_with_resilience(
            StreamRequest(prompt="cancel test", prefill_delay_s=0.005, token_delay_s=0.002),
            cancel_after_tokens=4,
        )
        print(f"[4. Graceful Cancel] cancelled={cancel_res.cancelled} | tokens={cancel_res.token_count} | text={cancel_res.text!r}")
        assert cancel_res.cancelled is True and cancel_res.token_count == 4

    print("\nAll Station 04 FastAPI SSE, TTFT/ITL, tenacity, Circuit Breaker & cancellation checks passed!")
    return 0


def main() -> int:
    return asyncio.run(_run_demo())


if __name__ == "__main__":
    raise SystemExit(main())
