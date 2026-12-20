"""Real OpenTelemetry SDK GenAI Tracing with Pre-Export PII & Secret Redacting SpanProcessor."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import Event, ReadableSpan, Span, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

REDACTION_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("secret_openai_anthropic", re.compile(r"\bsk[-_](?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{8,}\b"), "[SECRET_REDACTED]"),
    ("secret_github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{16,}\b"), "[SECRET_REDACTED]"),
    ("secret_hf_token", re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"), "[SECRET_REDACTED]"),
    ("secret_bearer", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{12,}\b"), "Bearer [SECRET_REDACTED]"),
    ("pii_saudi_iban", re.compile(r"\bSA\d{2}[A-Z0-9]{20}\b"), "[IBAN_REDACTED]"),
    ("pii_email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[EMAIL_REDACTED]"),
    ("pii_saudi_phone", re.compile(r"(?<![A-Za-z0-9_])(?:\+966|00966|0)5\d{8}(?![A-Za-z0-9_])"), "[PHONE_REDACTED]"),
    ("pii_saudi_national_id", re.compile(r"(?<![A-Za-z0-9_])[12]\d{9}(?![A-Za-z0-9_])"), "[NATIONAL_ID_REDACTED]"),
)


def redact_sensitive_text(text: str) -> str:
    cleaned = text
    for _name, pat, repl in REDACTION_RULES:
        cleaned = pat.sub(repl, cleaned)
    return cleaned


def _redact_value(val: Any) -> Any:
    if isinstance(val, str):
        return redact_sensitive_text(val)
    if isinstance(val, tuple):
        return tuple(_redact_value(v) for v in val)
    if isinstance(val, list):
        return [_redact_value(v) for v in val]
    return val


def _redact_mapping(attrs: Any) -> dict[str, Any]:
    if not attrs:
        return {}
    return {str(k): _redact_value(v) for k, v in dict(attrs).items()}


class JsonlGenAISpanExporter(SpanExporter):
    """Structured JSONL exporter compatible with `otel_genai_jsonl_v1` schema."""

    def __init__(self, output_path: Path | None = None) -> None:
        self.output_path = output_path
        self.lines: list[str] = []

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        batch: list[str] = []
        for span in spans:
            ctx = span.get_span_context()
            trace_id = f"{ctx.trace_id:032x}" if ctx else "0" * 32
            span_id = f"{ctx.span_id:016x}" if ctx else "0" * 16
            parent_id = f"{span.parent.span_id:016x}" if span.parent is not None else None
            start_ns = int(span.start_time or 0)
            end_ns = int(span.end_time or start_ns)
            dur_ms = round(max(0.0, (end_ns - start_ns) / 1_000_000.0), 4)
            attrs = {
                str(k): (list(v) if isinstance(v, tuple) else v)
                for k, v in dict(span.attributes or {}).items()
            }
            record = {
                "schema_version": "otel_genai_jsonl_v1",
                "trace_id": trace_id,
                "span_id": span_id,
                "parent_span_id": parent_id,
                "name": span.name,
                "status": span.status.status_code.name,
                "duration_ms": dur_ms,
                "attributes": attrs,
            }
            line = json.dumps(record, ensure_ascii=False)
            self.lines.append(line)
            batch.append(line)

        if self.output_path is not None and batch:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            with self.output_path.open("a", encoding="utf-8") as fh:
                for ln in batch:
                    fh.write(ln + "\n")
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True

    def to_jsonl(self) -> str:
        return "\n".join(self.lines)


class PIISecretRedactingSpanProcessor(SpanProcessor):
    """Scrubs all PII and hyphenated secrets from span attributes and events BEFORE export."""

    def __init__(self, exporters: Sequence[SpanExporter]) -> None:
        self._exporters = list(exporters)

    def on_start(self, span: Span, parent_context: Any = None) -> None:
        if span.attributes:
            for key, value in list(span.attributes.items()):
                cleaned = _redact_value(value)
                if cleaned != value:
                    span.set_attribute(key, cleaned)

    def on_end(self, span: ReadableSpan) -> None:
        sanitized = ReadableSpan(
            name=span.name,
            context=span.get_span_context(),
            parent=span.parent,
            resource=span.resource,
            attributes=_redact_mapping(span.attributes),
            events=tuple(
                Event(name=e.name, attributes=_redact_mapping(e.attributes), timestamp=e.timestamp)
                for e in span.events
            ),
            links=span.links,
            kind=span.kind,
            status=span.status,
            start_time=span.start_time,
            end_time=span.end_time,
            instrumentation_scope=span.instrumentation_scope,
        )
        for exporter in self._exporters:
            exporter.export((sanitized,))

    def shutdown(self) -> None:
        for exporter in self._exporters:
            exporter.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return all(exporter.force_flush(timeout_millis) for exporter in self._exporters)


class TelemetryManager:
    """Encapsulates isolated OTel TracerProvider + Redacting Processor + Dual Exporters."""

    def __init__(self, *, service_name: str = "sdc-l3-multimodal-rag", jsonl_path: Path | None = None) -> None:
        self.service_name = service_name
        self.memory_exporter = InMemorySpanExporter()
        self.jsonl_exporter = JsonlGenAISpanExporter(output_path=jsonl_path)
        self.processor = PIISecretRedactingSpanProcessor([self.memory_exporter, self.jsonl_exporter])
        resource = Resource.create({"service.name": service_name, "service.version": "2026.1"})
        self.provider = TracerProvider(resource=resource)
        self.provider.add_span_processor(self.processor)
        self.tracer = self.provider.get_tracer("sdc.t01.p3.multimodal_rag", "1.0.0")

    def shutdown(self) -> None:
        self.provider.shutdown()
