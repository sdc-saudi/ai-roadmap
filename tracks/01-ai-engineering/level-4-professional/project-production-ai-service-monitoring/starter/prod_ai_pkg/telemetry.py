"""OpenTelemetry SDK GenAI TracerProvider with pre-export PII/secret redaction and JSONL exporter."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import Event, ReadableSpan, Span, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from .schemas import ExportedSpanRecord
from .security import redact_attribute_value, redact_attributes_mapping


def readable_span_to_record(span: ReadableSpan) -> ExportedSpanRecord:
    """Convert an OpenTelemetry ReadableSpan into an `otel_genai_jsonl_v1` record."""
    ctx = span.get_span_context()
    trace_id_hex = f"{ctx.trace_id:032x}" if ctx else "0" * 32
    span_id_hex = f"{ctx.span_id:016x}" if ctx else "0" * 16
    parent_hex = f"{span.parent.span_id:016x}" if span.parent is not None else None
    start_ns = int(span.start_time or 0)
    end_ns = int(span.end_time or start_ns)
    attrs = {str(k): (list(v) if isinstance(v, tuple) else v) for k, v in dict(span.attributes or {}).items()}
    explicit_e2e = attrs.get("sdc.e2e_ms")
    dur_ms = (
        float(explicit_e2e)
        if explicit_e2e is not None
        else round(max(0.0, (end_ns - start_ns) / 1_000_000.0), 4)
    )
    svc_name = str(span.resource.attributes.get("service.name", "sdc-l4-prod-ai")) if span.resource else "sdc-l4-prod-ai"
    return ExportedSpanRecord(
        trace_id=trace_id_hex,
        span_id=span_id_hex,
        parent_span_id=parent_hex,
        name=span.name,
        kind=span.kind.name,
        status=span.status.status_code.name,
        start_time_unix_nano=start_ns,
        end_time_unix_nano=end_ns,
        duration_ms=dur_ms,
        service_name=svc_name,
        attributes=attrs,
    )


class JsonlGenAISpanExporter(SpanExporter):
    """In-memory + optional file JSONL exporter for `otel_genai_jsonl_v1` spans."""

    def __init__(self, output_path: Path | None = None) -> None:
        self.output_path = output_path
        self.records: list[ExportedSpanRecord] = []
        self.lines: list[str] = []

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        new_lines: list[str] = []
        for sp in spans:
            rec = readable_span_to_record(sp)
            line = rec.model_dump_json()
            self.records.append(rec)
            self.lines.append(line)
            new_lines.append(line)
        if self.output_path is not None and new_lines:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            with self.output_path.open("a", encoding="utf-8") as fh:
                for line in new_lines:
                    fh.write(line + "\n")
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True

    def to_jsonl(self) -> str:
        return "\n".join(self.lines)


class PIISecretRedactingSpanProcessor(SpanProcessor):
    """Scrubs all hyphenated/underscored API secrets and Saudi PDPL PII BEFORE span export."""

    def __init__(self, exporters: Sequence[SpanExporter]) -> None:
        self._exporters = list(exporters)

    def on_start(self, span: Span, parent_context: Any = None) -> None:
        if span.attributes:
            for key, value in list(span.attributes.items()):
                redacted = redact_attribute_value(value)
                if redacted != value:
                    span.set_attribute(key, redacted)

    def on_end(self, span: ReadableSpan) -> None:
        redacted_attrs = redact_attributes_mapping(span.attributes)
        redacted_events = tuple(
            Event(
                name=ev.name,
                attributes=redact_attributes_mapping(ev.attributes),
                timestamp=ev.timestamp,
            )
            for ev in span.events
        )
        sanitized = ReadableSpan(
            name=span.name,
            context=span.get_span_context(),
            parent=span.parent,
            resource=span.resource,
            attributes=redacted_attrs,
            events=redacted_events,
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


class ServiceTelemetry:
    """Bundled TracerProvider, InMemorySpanExporter, and JsonlGenAISpanExporter for the FastAPI service."""

    def __init__(self, service_name: str = "sdc-l4-prod-ai", jsonl_path: Path | None = None) -> None:
        self.memory_exporter = InMemorySpanExporter()
        self.jsonl_exporter = JsonlGenAISpanExporter(output_path=jsonl_path)
        self.provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
        self.provider.add_span_processor(
            PIISecretRedactingSpanProcessor([self.memory_exporter, self.jsonl_exporter])
        )
        self.tracer = self.provider.get_tracer("sdc.prod_ai_pkg", "1.0.0")

    def request_records(self) -> list[ExportedSpanRecord]:
        return [rec for rec in self.jsonl_exporter.records if rec.name == "prod_ai.request"]

    def shutdown(self) -> None:
        self.provider.force_flush()
        self.provider.shutdown()
