#!/usr/bin/env python3
"""Station 15 Lab: Async SSE LLMOps Observability with OpenTelemetry GenAI, PDPL Redaction & Prometheus."""

from __future__ import annotations

import asyncio
import json
import re
from collections import defaultdict
from collections.abc import AsyncIterator, Callable, Coroutine, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from fastapi import FastAPI, Response
from fastapi.responses import StreamingResponse
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# 1. Deterministic Injectable Virtual Clock (Zero Wall-Clock Sleeps)
# ---------------------------------------------------------------------------


class VirtualClock:
    """Monotonic virtual clock for deterministic TTFT, ITL, and queue-wait measurements."""

    def __init__(self, initial_s: float = 0.0) -> None:
        self._now_s = float(initial_s)

    def now(self) -> float:
        return self._now_s

    def advance(self, delta_s: float) -> float:
        if delta_s < 0:
            raise ValueError("VirtualClock cannot move backwards")
        self._now_s += float(delta_s)
        return self._now_s


# ---------------------------------------------------------------------------
# 2. Hex-Safe Saudi PDPL & Secret Scrubber + OpenTelemetry RedactingSpanProcessor
# ---------------------------------------------------------------------------

SENSITIVE_ATTR_KEYS: frozenset[str] = frozenset(
    {
        "api_key",
        "authorization",
        "password",
        "secret",
        "token",
        "access_token",
        "x-api-key",
    }
)

# Strict lookaround boundaries (?<![A-Za-z0-9_]) ... (?![A-Za-z0-9_]) ensure
# 32-hex OpenTelemetry trace_ids, 16-hex span_ids, UUIDs, and file paths stay intact.
REDACTION_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "bearer_jwt",
        re.compile(r"Bearer\s+eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),
        "Bearer [REDACTED_JWT]",
    ),
    (
        "llm_api_key",
        re.compile(
            r"(?<![A-Za-z0-9_])sk-(?:proj-|ant-api\d+-|ant-)?[A-Za-z0-9_-]{12,}(?![A-Za-z0-9_])"
        ),
        "[REDACTED_API_KEY]",
    ),
    (
        "github_pat",
        re.compile(
            r"(?<![A-Za-z0-9_])(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})(?![A-Za-z0-9_])"
        ),
        "[REDACTED_GITHUB_TOKEN]",
    ),
    (
        "aws_access_key",
        re.compile(r"(?<![A-Za-z0-9_])AKIA[0-9A-Z]{16}(?![A-Za-z0-9_])"),
        "[REDACTED_AWS_KEY]",
    ),
    (
        "saudi_iban",
        re.compile(r"(?<![A-Za-z0-9_])SA\d{2}[A-Z0-9]{20}(?![A-Za-z0-9_])"),
        "[REDACTED_SA_IBAN]",
    ),
    (
        "saudi_phone",
        re.compile(r"(?<![A-Za-z0-9_+])(?:\+966|00966|0)5\d{8}(?![A-Za-z0-9_])"),
        "[REDACTED_SA_PHONE]",
    ),
    (
        "saudi_national_id",
        re.compile(r"(?<![A-Za-z0-9_])[12]\d{9}(?![A-Za-z0-9_])"),
        "[REDACTED_SA_ID]",
    ),
    (
        "email_address",
        re.compile(
            r"(?<![A-Za-z0-9_.+-])[A-Za-z0-9_.+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+(?![A-Za-z0-9_])"
        ),
        "[REDACTED_EMAIL]",
    ),
)


def scrub_text(text: str) -> str:
    """Redact cloud secrets and Saudi PDPL PII while preserving hex trace IDs and paths."""
    scrubbed = text
    for _name, pattern, replacement in REDACTION_RULES:
        scrubbed = pattern.sub(replacement, scrubbed)
    return scrubbed


def scrub_attributes(attrs: Mapping[str, Any] | None) -> dict[str, Any]:
    """Deeply scrub OpenTelemetry span attributes by sensitive key name and regex value."""
    if not attrs:
        return {}
    cleaned: dict[str, Any] = {}
    for key, val in attrs.items():
        leaf = key.rsplit(".", 1)[-1].lower()
        if leaf in SENSITIVE_ATTR_KEYS:
            cleaned[key] = "[REDACTED_SECRET]"
        elif isinstance(val, str):
            cleaned[key] = scrub_text(val)
        elif isinstance(val, (tuple, list)):
            cleaned[key] = tuple(scrub_text(v) if isinstance(v, str) else v for v in val)
        else:
            cleaned[key] = val
    return cleaned


class _RedactedReadableSpan:
    """Proxy over OpenTelemetry ReadableSpan exposing strictly scrubbed attributes."""

    def __init__(self, inner: ReadableSpan) -> None:
        self._inner = inner
        self._scrubbed_attrs = scrub_attributes(inner.attributes)

    @property
    def attributes(self) -> Mapping[str, Any]:
        return self._scrubbed_attrs

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)


class JSONLSpanExporter(SpanExporter):
    """Exports sanitized OpenTelemetry ReadableSpans as one JSON object per line."""

    def __init__(self, output_path: Path) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        with self.output_path.open("a", encoding="utf-8") as fh:
            for sp in spans:
                ctx = sp.get_span_context()
                parent_id = (
                    f"{sp.parent.span_id:016x}" if sp.parent is not None else None
                )
                record = {
                    "name": sp.name,
                    "trace_id": f"{ctx.trace_id:032x}",
                    "span_id": f"{ctx.span_id:016x}",
                    "parent_span_id": parent_id,
                    "attributes": dict(sp.attributes or {}),
                }
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None


class RedactingSpanProcessor(SpanProcessor):
    """OpenTelemetry SpanProcessor that scrubs PDPL PII & secrets before exporting spans."""

    def __init__(self, exporters: Sequence[SpanExporter]) -> None:
        self._exporters = list(exporters)

    def on_start(self, span: Span, parent_context: Any = None) -> None:
        return None

    def on_end(self, span: ReadableSpan) -> None:
        sanitized: Any = _RedactedReadableSpan(span)
        for exporter in self._exporters:
            exporter.export([sanitized])

    def shutdown(self) -> None:
        for exporter in self._exporters:
            exporter.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


# ---------------------------------------------------------------------------
# 3. Isolated Prometheus CollectorRegistry Metrics & Telemetry Models
# ---------------------------------------------------------------------------


class PricingConfig(BaseModel):
    """Per-1K token pricing including discounted cached-prefix input tokens."""

    model_config = ConfigDict(extra="forbid")

    input_per_1k_usd: float = Field(default=0.0006, ge=0.0)
    cached_input_per_1k_usd: float = Field(default=0.00015, ge=0.0)
    output_per_1k_usd: float = Field(default=0.0018, ge=0.0)

    def compute_cost_usd(
        self, input_tokens: int, cached_input_tokens: int, output_tokens: int
    ) -> float:
        uncached_in = max(0, input_tokens - cached_input_tokens)
        cost = (
            (uncached_in / 1000.0) * self.input_per_1k_usd
            + (cached_input_tokens / 1000.0) * self.cached_input_per_1k_usd
            + (output_tokens / 1000.0) * self.output_per_1k_usd
        )
        return round(cost, 6)


class StreamInferenceRequest(BaseModel):
    """Incoming SSE inference request with tenant, prompt version, and cache metadata."""

    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)
    model: str = "qwen2.5-32b-instruct"
    prompt_text: str = Field(min_length=1)
    input_tokens: int = Field(ge=1)
    cached_input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=10, ge=1, le=256)
    queue_wait_ms: float = Field(default=12.0, ge=0.0)
    prefill_ms_per_uncached_token: float = Field(default=0.18, ge=0.0)
    decode_ms_per_token: float = Field(default=16.0, gt=0.0)


class ObservedInferenceRecord(BaseModel):
    """End-to-end measured telemetry for one streamed LLM response."""

    model_config = ConfigDict(extra="forbid")

    trace_id: str
    tenant_id: str
    prompt_version: str
    model: str
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    prefix_cache_hit_ratio: float
    queue_wait_ms: float
    ttft_ms: float
    mean_itl_ms: float
    total_ms: float
    output_tokens_per_sec: float
    cost_usd: float


class LLMOpsMetrics:
    """Isolated Prometheus CollectorRegistry with LLM latency histograms and token/cost counters."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry(auto_describe=True)
        self.ttft_seconds = Histogram(
            "llm_ttft_seconds",
            "Time to first token in seconds",
            labelnames=["model", "prompt_version"],
            buckets=(0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.5, 3.0),
            registry=self.registry,
        )
        self.itl_seconds = Histogram(
            "llm_itl_seconds",
            "Inter-token latency (TPOT) in seconds",
            labelnames=["model", "prompt_version"],
            buckets=(0.005, 0.01, 0.02, 0.035, 0.05, 0.1, 0.25),
            registry=self.registry,
        )
        self.queue_wait_seconds = Histogram(
            "llm_queue_wait_seconds",
            "Queue wait duration prior to prefill in seconds",
            labelnames=["model"],
            buckets=(0.005, 0.015, 0.03, 0.06, 0.12, 0.25, 0.5),
            registry=self.registry,
        )
        self.tokens_total = Counter(
            "llm_tokens_total",
            "Total LLM tokens processed by type",
            labelnames=["model", "tenant_id", "token_type"],
            registry=self.registry,
        )
        self.cost_usd_total = Counter(
            "llm_cost_usd_total",
            "Accumulated inference cost in USD per tenant and prompt version",
            labelnames=["model", "tenant_id", "prompt_version"],
            registry=self.registry,
        )

    def record(
        self,
        rec: ObservedInferenceRecord,
        itl_samples_ms: Sequence[float],
    ) -> None:
        self.ttft_seconds.labels(model=rec.model, prompt_version=rec.prompt_version).observe(
            rec.ttft_ms / 1000.0
        )
        for sample_ms in itl_samples_ms:
            self.itl_seconds.labels(model=rec.model, prompt_version=rec.prompt_version).observe(
                sample_ms / 1000.0
            )
        self.queue_wait_seconds.labels(model=rec.model).observe(rec.queue_wait_ms / 1000.0)
        uncached = max(0, rec.input_tokens - rec.cached_input_tokens)
        self.tokens_total.labels(
            model=rec.model, tenant_id=rec.tenant_id, token_type="uncached_input"
        ).inc(uncached)
        self.tokens_total.labels(
            model=rec.model, tenant_id=rec.tenant_id, token_type="cached_input"
        ).inc(rec.cached_input_tokens)
        self.tokens_total.labels(
            model=rec.model, tenant_id=rec.tenant_id, token_type="output"
        ).inc(rec.output_tokens)
        self.cost_usd_total.labels(
            model=rec.model, tenant_id=rec.tenant_id, prompt_version=rec.prompt_version
        ).inc(rec.cost_usd)


# ---------------------------------------------------------------------------
# 4. Incremental StreamingASGITransport + Instrumented FastAPI SSE Service
# ---------------------------------------------------------------------------


class _ASGIIncrementalByteStream(httpx.AsyncByteStream):
    """Streams ASGI http.response.body chunks one by one for true SSE TTFT/ITL capture."""

    def __init__(self, app: Any, scope: dict[str, Any], body: bytes) -> None:
        self._app = app
        self._scope = scope
        self._body = body
        self._queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        self._disconnect = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self.status_code: int = 200
        self.headers: list[tuple[bytes, bytes]] = []

    async def start(self) -> None:
        sent = False

        async def receive() -> dict[str, Any]:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": self._body, "more_body": False}
            await self._disconnect.wait()
            return {"type": "http.disconnect"}

        async def send(message: dict[str, Any]) -> None:
            mtype = message["type"]
            if mtype == "http.response.start":
                self.status_code = int(message["status"])
                self.headers = list(message.get("headers", []))
                await self._queue.put(("start", None))
            elif mtype == "http.response.body":
                chunk = message.get("body", b"")
                if chunk:
                    await self._queue.put(("chunk", chunk))
                if not message.get("more_body", False):
                    await self._queue.put(("done", None))

        async def runner() -> None:
            try:
                await self._app(self._scope, receive, send)
            except Exception as exc:  # pragma: no cover
                await self._queue.put(("error", exc))
            finally:
                await self._queue.put(("done", None))

        self._task = asyncio.create_task(runner())
        ev, payload = await self._queue.get()
        if ev == "error":
            raise payload

    async def __aiter__(self) -> AsyncIterator[bytes]:
        while True:
            ev, payload = await self._queue.get()
            if ev == "chunk":
                yield payload
            elif ev == "done":
                break
            elif ev == "error":
                raise payload

    async def aclose(self) -> None:
        self._disconnect.set()
        if self._task is not None and not self._task.done():
            await self._task


class StreamingASGITransport(httpx.AsyncBaseTransport):
    """Non-buffering ASGI transport for async SSE observability tests."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        body = await request.aread()
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": request.method,
            "scheme": request.url.scheme,
            "path": request.url.path,
            "raw_path": request.url.raw_path,
            "query_string": request.url.query,
            "headers": [
                (k.lower().encode("ascii"), v.encode("ascii")) for k, v in request.headers.items()
            ],
            "client": ("127.0.0.1", 0),
            "server": (request.url.host or "llmops.local", request.url.port or 80),
        }
        stream = _ASGIIncrementalByteStream(self.app, scope, body)
        await stream.start()
        return httpx.Response(
            status_code=stream.status_code,
            headers=stream.headers,
            stream=stream,
            request=request,
        )


class LLMOpsObservabilityStack:
    """Self-contained OTel + Prometheus + FastAPI SSE observability pipeline."""

    def __init__(
        self,
        jsonl_path: Path,
        clock: VirtualClock | None = None,
        pricing: PricingConfig | None = None,
    ) -> None:
        self.clock = clock if clock is not None else VirtualClock(initial_s=1000.0)
        self.pricing = pricing if pricing is not None else PricingConfig()
        self.jsonl_path = Path(jsonl_path)
        self.memory_exporter = InMemorySpanExporter()
        self.jsonl_exporter = JSONLSpanExporter(self.jsonl_path)
        self.tracer_provider = TracerProvider(
            resource=Resource.create({"service.name": "sdc-llmops-gateway"})
        )
        self.tracer_provider.add_span_processor(
            RedactingSpanProcessor([self.memory_exporter, self.jsonl_exporter])
        )
        self.tracer = self.tracer_provider.get_tracer("sdc.llmops.observability", "1.0.0")
        self.metrics = LLMOpsMetrics()
        self.records: list[ObservedInferenceRecord] = []
        self.app = self._build_app()

    def _build_app(self) -> FastAPI:
        app = FastAPI(title="SDC LLMOps Instrumented SSE Service")

        @app.get("/healthz")
        async def healthz() -> dict[str, str]:
            return {"status": "ok"}

        @app.get("/metrics")
        async def metrics_endpoint() -> Response:
            payload = generate_latest(self.metrics.registry)
            return Response(content=payload, media_type=CONTENT_TYPE_LATEST)

        @app.post("/v1/infer/stream")
        async def infer_stream(req: StreamInferenceRequest) -> StreamingResponse:
            cached = min(req.cached_input_tokens, req.input_tokens)
            uncached = req.input_tokens - cached
            queue_s = req.queue_wait_ms / 1000.0
            prefill_s = (18.0 + uncached * req.prefill_ms_per_uncached_token) / 1000.0
            decode_s = req.decode_ms_per_token / 1000.0

            async def sse_gen() -> AsyncIterator[bytes]:
                with self.tracer.start_as_current_span("llm.gateway.request") as root_span:
                    trace_id_hex = f"{root_span.get_span_context().trace_id:032x}"
                    root_span.set_attribute("gen_ai.system", "vllm")
                    root_span.set_attribute("gen_ai.operation.name", "chat")
                    root_span.set_attribute("gen_ai.request.model", req.model)
                    root_span.set_attribute("gen_ai.usage.input_tokens", req.input_tokens)
                    root_span.set_attribute("gen_ai.usage.cached_input_tokens", cached)
                    root_span.set_attribute("gen_ai.usage.output_tokens", req.output_tokens)
                    root_span.set_attribute("llmops.tenant_id", req.tenant_id)
                    root_span.set_attribute("llmops.prompt_version", req.prompt_version)
                    # Intentionally pass raw prompt preview to prove RedactingSpanProcessor scrubs it
                    root_span.set_attribute("llmops.prompt_preview", req.prompt_text[:512])

                    with self.tracer.start_as_current_span("llm.queue.wait") as q_span:
                        self.clock.advance(queue_s)
                        q_span.set_attribute("llmops.queue_wait_ms", req.queue_wait_ms)

                    with self.tracer.start_as_current_span("llm.sse.stream") as s_span:
                        self.clock.advance(prefill_s)
                        first_token_ts = self.clock.now()
                        ttft_s = queue_s + prefill_s
                        for idx in range(req.output_tokens):
                            if idx > 0:
                                self.clock.advance(decode_s)
                            chunk = {
                                "trace_id": trace_id_hex,
                                "token_index": idx,
                                "delta": f"w{idx + 1} ",
                                "queue_wait_ms": req.queue_wait_ms,
                                "usage": (
                                    {
                                        "input_tokens": req.input_tokens,
                                        "cached_input_tokens": cached,
                                        "output_tokens": req.output_tokens,
                                    }
                                    if idx + 1 == req.output_tokens
                                    else None
                                ),
                            }
                            yield f"data: {json.dumps(chunk)}\n\n".encode()
                            await asyncio.sleep(0)

                        decode_elapsed_s = max(self.clock.now() - first_token_ts, 1e-6)
                        tpot_s = (
                            decode_elapsed_s / (req.output_tokens - 1)
                            if req.output_tokens > 1
                            else 0.0
                        )
                        s_span.set_attribute("gen_ai.server.time_to_first_token", round(ttft_s, 6))
                        s_span.set_attribute("gen_ai.server.time_per_output_token", round(tpot_s, 6))
                        s_span.set_attribute("gen_ai.response.finish_reasons", ("stop",))

                    cost = self.pricing.compute_cost_usd(req.input_tokens, cached, req.output_tokens)
                    root_span.set_attribute("gen_ai.server.time_to_first_token", round(ttft_s, 6))
                    root_span.set_attribute("llmops.cost_usd", cost)
                    yield b"data: [DONE]\n\n"

            return StreamingResponse(sse_gen(), media_type="text/event-stream")

        return app

    async def invoke_and_observe(
        self,
        req: StreamInferenceRequest,
        clock_fn: Callable[[], float] | None = None,
    ) -> ObservedInferenceRecord:
        """Send an async SSE request via incremental StreamingASGITransport and record metrics."""
        now_fn = clock_fn if clock_fn is not None else self.clock.now
        t_start = now_fn()
        token_times: list[float] = []
        trace_id = ""
        final_usage: dict[str, int] = {}

        async with (
            httpx.AsyncClient(
                transport=StreamingASGITransport(self.app),
                base_url="http://llmops.local",
            ) as client,
            client.stream("POST", "/v1/infer/stream", json=req.model_dump()) as resp,
        ):
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                raw = line[len("data:") :].strip()
                if raw == "[DONE]":
                    break
                data = json.loads(raw)
                trace_id = data["trace_id"]
                token_times.append(now_fn())
                if data.get("usage"):
                    final_usage = data["usage"]

        t_end = now_fn()
        ttft_ms = (token_times[0] - t_start) * 1000.0
        itls_ms = [
            (token_times[i] - token_times[i - 1]) * 1000.0 for i in range(1, len(token_times))
        ]
        mean_itl_ms = float(np.mean(itls_ms)) if itls_ms else 0.0
        total_ms = (t_end - t_start) * 1000.0
        decode_s = max(token_times[-1] - token_times[0], 1e-6)
        tps = (len(token_times) - 1) / decode_s if len(token_times) > 1 else 0.0

        in_tok = int(final_usage.get("input_tokens", req.input_tokens))
        cached_tok = int(final_usage.get("cached_input_tokens", req.cached_input_tokens))
        out_tok = int(final_usage.get("output_tokens", len(token_times)))
        cost_usd = self.pricing.compute_cost_usd(in_tok, cached_tok, out_tok)

        rec = ObservedInferenceRecord(
            trace_id=trace_id,
            tenant_id=req.tenant_id,
            prompt_version=req.prompt_version,
            model=req.model,
            input_tokens=in_tok,
            cached_input_tokens=cached_tok,
            output_tokens=out_tok,
            prefix_cache_hit_ratio=round(cached_tok / max(1, in_tok), 4),
            queue_wait_ms=round(req.queue_wait_ms, 2),
            ttft_ms=round(ttft_ms, 2),
            mean_itl_ms=round(mean_itl_ms, 2),
            total_ms=round(total_ms, 2),
            output_tokens_per_sec=round(tps, 2),
            cost_usd=cost_usd,
        )
        self.metrics.record(rec, itls_ms)
        self.records.append(rec)
        return rec

    def summarize_by_prompt_version(self) -> dict[str, dict[str, float]]:
        grouped: dict[str, list[ObservedInferenceRecord]] = defaultdict(list)
        for r in self.records:
            grouped[r.prompt_version].append(r)
        out: dict[str, dict[str, float]] = {}
        for ver, items in sorted(grouped.items()):
            ttfts = [x.ttft_ms for x in items]
            itls = [x.mean_itl_ms for x in items]
            totals = [x.total_ms for x in items]
            hit_ratios = [x.prefix_cache_hit_ratio for x in items]
            out[ver] = {
                "count": float(len(items)),
                "ttft_p50_ms": round(float(np.percentile(ttfts, 50)), 2),
                "ttft_p95_ms": round(float(np.percentile(ttfts, 95)), 2),
                "itl_p95_ms": round(float(np.percentile(itls, 95)), 2),
                "total_p95_ms": round(float(np.percentile(totals, 95)), 2),
                "avg_cache_hit_ratio": round(float(np.mean(hit_ratios)), 4),
                "total_cost_usd": round(sum(x.cost_usd for x in items), 6),
            }
        return out

    def cost_by_tenant(self) -> dict[str, float]:
        totals: dict[str, float] = defaultdict(float)
        for r in self.records:
            totals[r.tenant_id] += r.cost_usd
        return {k: round(v, 6) for k, v in sorted(totals.items())}

    def detect_prompt_regression(
        self,
        baseline_version: str,
        candidate_version: str,
        max_ttft_increase_pct: float = 25.0,
    ) -> dict[str, Any]:
        summary = self.summarize_by_prompt_version()
        base_ttft = summary[baseline_version]["ttft_p95_ms"]
        cand_ttft = summary[candidate_version]["ttft_p95_ms"]
        pct_change = ((cand_ttft - base_ttft) / max(base_ttft, 1e-6)) * 100.0
        regressed = pct_change > max_ttft_increase_pct
        return {
            "baseline_version": baseline_version,
            "candidate_version": candidate_version,
            "baseline_ttft_p95_ms": base_ttft,
            "candidate_ttft_p95_ms": cand_ttft,
            "ttft_change_pct": round(pct_change, 2),
            "status": "REGRESSION" if regressed else "PASS",
        }

    def shutdown(self) -> None:
        self.tracer_provider.shutdown()


async def run_observability_lab_async(work_dir: Path) -> dict[str, Any]:
    """Run an isolated async SSE observability workload and export OTel + Prometheus metrics."""
    jsonl_path = Path(work_dir) / "llmops_spans.jsonl"
    stack = LLMOpsObservabilityStack(jsonl_path=jsonl_path, clock=VirtualClock(1000.0))

    workload = [
        StreamInferenceRequest(
            tenant_id="riyadh-finops",
            prompt_version="p-v1.0",
            prompt_text="Summarize policy for customer ID 1098765432 email ops@company.sa key sk-proj-abcd1234efgh5678",
            input_tokens=600,
            cached_input_tokens=480,
            output_tokens=10,
            queue_wait_ms=10.0,
            decode_ms_per_token=14.0,
        ),
        StreamInferenceRequest(
            tenant_id="riyadh-finops",
            prompt_version="p-v1.0",
            prompt_text="Audit IBAN SA0380000000608010167519 phone +966512345678",
            input_tokens=640,
            cached_input_tokens=480,
            output_tokens=12,
            queue_wait_ms=12.0,
            decode_ms_per_token=15.0,
        ),
        StreamInferenceRequest(
            tenant_id="jeddah-logistics",
            prompt_version="p-v1.0",
            prompt_text="Route shipment summary for warehouse-07 without PII",
            input_tokens=520,
            cached_input_tokens=380,
            output_tokens=9,
            queue_wait_ms=8.0,
            decode_ms_per_token=14.0,
        ),
        StreamInferenceRequest(
            tenant_id="riyadh-finops",
            prompt_version="p-v2.0",
            prompt_text="Extended chain-of-thought prompt with cache miss due to leading timestamp",
            input_tokens=1150,
            cached_input_tokens=0,
            output_tokens=14,
            queue_wait_ms=32.0,
            decode_ms_per_token=19.0,
        ),
        StreamInferenceRequest(
            tenant_id="jeddah-logistics",
            prompt_version="p-v2.0",
            prompt_text="Extended prompt v2.0 for dispatch optimization with zero prefix reuse",
            input_tokens=1280,
            cached_input_tokens=0,
            output_tokens=15,
            queue_wait_ms=38.0,
            decode_ms_per_token=20.0,
        ),
    ]

    for req in workload:
        await stack.invoke_and_observe(req)

    async with httpx.AsyncClient(
        transport=StreamingASGITransport(stack.app),
        base_url="http://llmops.local",
    ) as client:
        metrics_resp = await client.get("/metrics")
        metrics_text = metrics_resp.text

    summary = stack.summarize_by_prompt_version()
    tenant_costs = stack.cost_by_tenant()
    regression = stack.detect_prompt_regression("p-v1.0", "p-v2.0", max_ttft_increase_pct=25.0)
    spans = stack.memory_exporter.get_finished_spans()
    jsonl_lines = jsonl_path.read_text(encoding="utf-8").strip().splitlines()
    stack.shutdown()

    return {
        "records": stack.records,
        "version_summary": summary,
        "tenant_costs": tenant_costs,
        "regression": regression,
        "span_count": len(spans),
        "jsonl_line_count": len(jsonl_lines),
        "jsonl_path": str(jsonl_path),
        "metrics_text": metrics_text,
    }


def _run_async(coro: Coroutine[Any, Any, Any]) -> Any:
    """Run an async coroutine cleanly from both sync CLI/pytest and active Jupyter/Colab loops."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def run_observability_lab(work_dir: Path) -> dict[str, Any]:
    """Synchronous entrypoint for CLI, Colab/Jupyter notebooks, and pytest fixtures."""
    return _run_async(run_observability_lab_async(work_dir))


def main() -> int:
    import tempfile

    with tempfile.TemporaryDirectory(prefix="sdc_t08_s15_") as tmp:
        res = run_observability_lab(Path(tmp))
        print("Prompt Version Summary:", json.dumps(res["version_summary"], indent=2))
        print("Tenant Cost Breakdown :", json.dumps(res["tenant_costs"], indent=2))
        print("Regression Gate       :", json.dumps(res["regression"], indent=2))
        print(f"OTel Spans Exported   : {res['span_count']} (JSONL lines: {res['jsonl_line_count']})")
        assert res["regression"]["status"] == "REGRESSION"
        assert "llm_ttft_seconds_bucket" in res["metrics_text"]
        assert res["span_count"] == 15  # 5 requests * 3 spans (gateway + queue + sse)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
