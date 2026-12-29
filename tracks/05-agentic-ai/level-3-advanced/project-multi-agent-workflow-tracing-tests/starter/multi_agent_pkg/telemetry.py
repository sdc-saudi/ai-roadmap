"""Real OpenTelemetry GenAI parent-child tracing, hex-safe PII redaction, and DAG critical-path analysis."""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.trace import SpanKind, Status, StatusCode
from pydantic import BaseModel, ConfigDict, Field

# Hex-safe boundaries prevent false positives inside 32-hex trace_ids or 64-hex SHA-256 digests.
_SECRET_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:sk-proj-[A-Za-z0-9_-]{12,}|sk-ant-[A-Za-z0-9_-]{12,}|"
    r"sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{16,})(?![A-Za-z0-9_])"
)
_SAUDI_IBAN_RE = re.compile(r"(?<![A-Za-z0-9_])SA\d{22}(?![A-Za-z0-9_])")
_SAUDI_MOBILE_RE = re.compile(r"(?<![A-Za-z0-9_])(?:\+966|0)5\d{8}(?![A-Za-z0-9_])")
_SAUDI_ID_RE = re.compile(r"(?<![A-Za-z0-9_])[12]\d{9}(?![A-Za-z0-9_])")
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9_])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9_])"
)


def redact_pii_and_secrets(text: str) -> tuple[str, int]:
    """Redact API keys, Saudi IBAN/mobile/ID, and emails while preserving 32-hex/64-hex digests."""
    hits = 0

    def _sub(pat: re.Pattern[str], token: str, src: str) -> str:
        nonlocal hits
        cleaned, cnt = pat.subn(token, src)
        hits += cnt
        return cleaned

    out = _sub(_SECRET_RE, "[REDACTED_SECRET]", text)
    out = _sub(_SAUDI_IBAN_RE, "[REDACTED_SA_IBAN]", out)
    out = _sub(_SAUDI_MOBILE_RE, "[REDACTED_SA_MOBILE]", out)
    out = _sub(_SAUDI_ID_RE, "[REDACTED_SA_ID]", out)
    out = _sub(_EMAIL_RE, "[REDACTED_EMAIL]", out)
    return out, hits


def _redact_attr_value(value: Any) -> tuple[Any, int]:
    if isinstance(value, str):
        return redact_pii_and_secrets(value)
    if isinstance(value, tuple):
        out_list = []
        total = 0
        for item in value:
            c, h = _redact_attr_value(item)
            out_list.append(c)
            total += h
        return tuple(out_list), total
    if isinstance(value, list):
        out_list = []
        total = 0
        for item in value:
            c, h = _redact_attr_value(item)
            out_list.append(c)
            total += h
        return out_list, total
    return value, 0


class ExportedSpanRecord(BaseModel):
    """Structured snapshot of an exported OpenTelemetry ReadableSpan."""

    model_config = ConfigDict(extra="forbid")

    trace_id: str
    span_id: str
    parent_span_id: str | None
    name: str
    start_time_ns: int
    end_time_ns: int
    duration_ms: float
    status_code: str
    attributes: dict[str, Any] = Field(default_factory=dict)


class InMemorySpanCollector(SpanExporter):
    """Deterministic OpenTelemetry SpanExporter capturing exported spans for analysis and CI."""

    def __init__(self) -> None:
        self.records: list[ExportedSpanRecord] = []

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        for sp in spans:
            ctx = sp.get_span_context()
            parent_ctx = sp.parent
            start_ns = int(sp.start_time or 0)
            end_ns = int(sp.end_time or start_ns)
            dur_ms = round(max(0.0, (end_ns - start_ns) / 1_000_000.0), 3)
            self.records.append(
                ExportedSpanRecord(
                    trace_id=f"{ctx.trace_id:032x}",
                    span_id=f"{ctx.span_id:016x}",
                    parent_span_id=f"{parent_ctx.span_id:016x}" if parent_ctx is not None else None,
                    name=sp.name,
                    start_time_ns=start_ns,
                    end_time_ns=end_ns,
                    duration_ms=dur_ms,
                    status_code=sp.status.status_code.name,
                    attributes=dict(sp.attributes or {}),
                )
            )
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None


class PIIRedactingSpanProcessor(SpanProcessor):
    """Pre-export OpenTelemetry SpanProcessor scrubbing PII and secrets from span attributes."""

    def __init__(self, next_processor: SpanProcessor) -> None:
        self._next_processor = next_processor
        self.redaction_count: int = 0

    def on_start(self, span: Span, parent_context: Any | None = None) -> None:
        self._next_processor.on_start(span, parent_context)

    def on_end(self, span: ReadableSpan) -> None:
        raw_attrs: Mapping[str, Any] = span.attributes or {}
        clean_attrs: dict[str, Any] = {}
        for k, v in raw_attrs.items():
            cleaned, hits = _redact_attr_value(v)
            clean_attrs[k] = cleaned
            self.redaction_count += hits
        # Mutate private attribute mapping safely before passing downstream to SimpleSpanProcessor
        if hasattr(span, "_attributes") and span._attributes is not None:
            span._attributes = dict(clean_attrs)
        self._next_processor.on_end(span)

    def shutdown(self) -> None:
        self._next_processor.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._next_processor.force_flush(timeout_millis)


class AgentOTelTracer:
    """Real opentelemetry-sdk TracerProvider wrapper with injectable monotonic clock."""

    def __init__(
        self,
        *,
        service_name: str = "sdc-l3-multi-agent-capstone",
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._clock = clock
        self.collector = InMemorySpanCollector()
        self.redactor = PIIRedactingSpanProcessor(SimpleSpanProcessor(self.collector))
        self.provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
        self.provider.add_span_processor(self.redactor)
        self._tracer = self.provider.get_tracer("sdc.multi_agent_pkg", "1.0.0")

    def now_ns(self) -> int:
        return int(self._clock() * 1_000_000_000)

    def start_root_span(
        self,
        name: str,
        *,
        start_time_ns: int,
        attributes: dict[str, Any] | None = None,
    ) -> Span:
        span = self._tracer.start_span(
            name=name,
            kind=SpanKind.INTERNAL,
            start_time=start_time_ns,
            attributes=attributes or {},
        )
        return span

    def record_child_span(
        self,
        parent_span: Span,
        name: str,
        *,
        start_time_ns: int,
        end_time_ns: int,
        attributes: dict[str, Any] | None = None,
        ok: bool = True,
        error_message: str | None = None,
    ) -> Span:
        parent_ctx = trace.set_span_in_context(parent_span)
        child = self._tracer.start_span(
            name=name,
            context=parent_ctx,
            kind=SpanKind.CLIENT,
            start_time=start_time_ns,
            attributes=attributes or {},
        )
        if ok:
            child.set_status(Status(StatusCode.OK))
        else:
            child.set_status(Status(StatusCode.ERROR, description=error_message or "span_error"))
        child.end(end_time=end_time_ns)
        return child

    def end_root_span(self, root_span: Span, *, end_time_ns: int, ok: bool = True) -> None:
        root_span.set_status(Status(StatusCode.OK if ok else StatusCode.ERROR))
        root_span.end(end_time=end_time_ns)


def compute_critical_path_ms(spans: Sequence[ExportedSpanRecord]) -> tuple[float, float]:
    """Compute exact execution critical path (union of active child intervals) vs naive duration sum.

    When two workers execute concurrently over overlapping monotonic intervals [t0, t0+240] and
    [t0, t0+180], their wall-clock critical path contribution is 240ms rather than 420ms.
    """
    child_spans = [sp for sp in spans if sp.parent_span_id is not None]
    target = child_spans if child_spans else list(spans)
    if not target:
        return 0.0, 0.0

    naive_sum = round(sum(sp.duration_ms for sp in target), 3)
    intervals = sorted((sp.start_time_ns, sp.end_time_ns) for sp in target)
    merged: list[tuple[int, int]] = []
    for start_ns, end_ns in intervals:
        if not merged or start_ns > merged[-1][1]:
            merged.append((start_ns, end_ns))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end_ns))

    critical_ns = sum(max(0, e - s) for s, e in merged)
    return round(critical_ns / 1_000_000.0, 3), naive_sum


def find_orphan_spans(spans: Sequence[ExportedSpanRecord]) -> list[str]:
    """Return any span_ids whose parent_span_id is missing from the trace."""
    known = {sp.span_id for sp in spans}
    return [
        sp.span_id
        for sp in spans
        if sp.parent_span_id is not None and sp.parent_span_id not in known
    ]


def summarize_latency_percentiles(values_ms: Sequence[float]) -> dict[str, float]:
    """Compute p50 and p95 latencies via numpy.percentile."""
    arr = np.array(list(values_ms) or [0.0], dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
    }
