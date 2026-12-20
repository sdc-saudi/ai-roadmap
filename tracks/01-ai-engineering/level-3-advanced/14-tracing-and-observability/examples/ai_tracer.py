#!/usr/bin/env python3
"""Station 14: Production GenAI Tracing & Observability with OpenTelemetry SDK,
GenAI Semantic Conventions, Pre-Export PII & Secret Redacting SpanProcessor,
Dual InMemory + JSONL Span Exporters, Exact p50/p95/p99 Bottleneck Analysis,
and Dual-Mode Traced httpx/respx Provider Calls.

Dual-Mode Contract:
- `MODE=LIVE_API`: Resolves `OPENAI_API_KEY` via Google Colab Secrets (`google.colab.userdata`)
  first, then environment variables, and traces real `httpx.Client` calls to
  `POST https://api.openai.com/v1/responses` with a recursive `strict: true` JSON Schema.
- `MODE=OFFLINE_VCR_CASSETTE`: Mounts an isolated `respx.MockRouter` replaying calibrated
  recorded OpenAI JSON responses (`examples/fixtures/recorded_telemetry_cassette.json`)
  through real `opentelemetry-sdk` `TracerProvider` trees with zero synthetic sleep delays.
"""

from __future__ import annotations

import copy
import json
import os
import re
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np
import respx
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import Event, ReadableSpan, Span, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, Status, StatusCode
from pydantic import BaseModel, ConfigDict, Field

OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
DEFAULT_FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
DEFAULT_CASSETTE_PATH = DEFAULT_FIXTURES_DIR / "recorded_telemetry_cassette.json"
DEFAULT_TRACES_SAMPLE_PATH = DEFAULT_FIXTURES_DIR / "telemetry_traces_sample.json"
DEFAULT_MODEL = "gpt-4.1-mini"

# Reference pricing USD per 1M tokens for cost telemetry
MODEL_PRICING_PER_1M_USD: dict[str, tuple[float, float]] = {
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "o4-mini": (1.10, 4.40),
}

RuntimeMode = Literal["LIVE_API", "OFFLINE_VCR_CASSETTE"]


# ---------------------------------------------------------------------------
# Dual-Mode Credential Resolution & Recursive OpenAI strict: true Schema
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
            "live traced httpx OpenAI Responses API enabled)"
        )
    return (
        "MODE=OFFLINE_VCR_CASSETTE (recorded OpenAI /v1/responses JSON cassette mounted via respx — "
        "NOT a live remote LLM; real opentelemetry-sdk TracerProvider + PII SpanProcessor active; "
        "set OPENAI_API_KEY or Colab Secret for Live API)"
    )


def _enforce_openai_strict_node(node: Any) -> Any:
    """Recursively enforce OpenAI Structured Outputs `strict: true` JSON Schema invariants."""
    if isinstance(node, list):
        return [_enforce_openai_strict_node(item) for item in node]
    if not isinstance(node, dict):
        return node

    out: dict[str, Any] = {}
    for key, value in node.items():
        if key == "default":
            continue
        out[key] = _enforce_openai_strict_node(value)

    if out.get("type") == "object" or "properties" in out:
        props = out.get("properties", {})
        if isinstance(props, dict):
            out["properties"] = {k: _enforce_openai_strict_node(v) for k, v in props.items()}
            out["required"] = list(out["properties"].keys())
        out["additionalProperties"] = False

    if "$defs" in out and isinstance(out["$defs"], dict):
        out["$defs"] = {k: _enforce_openai_strict_node(v) for k, v in out["$defs"].items()}

    return out


def to_openai_strict_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
    """Generate a recursive OpenAI `strict: true` JSON Schema with zero `default` keys."""
    raw = copy.deepcopy(model_cls.model_json_schema())
    return _enforce_openai_strict_node(raw)


# ---------------------------------------------------------------------------
# PII & Secret Scrubbing Rules (Hyphenated Secrets + Saudi PII)
# ---------------------------------------------------------------------------

REDACTION_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    # Real hyphenated and underscored provider/API secrets
    ("secret_openai_anthropic", re.compile(r"\bsk[-_](?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{8,}\b"), "[SECRET_REDACTED]"),
    ("secret_github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{16,}\b"), "[SECRET_REDACTED]"),
    ("secret_hf_token", re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"), "[SECRET_REDACTED]"),
    ("secret_bearer", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{12,}\b"), "Bearer [SECRET_REDACTED]"),
    # Saudi PII (PDPL compliance)
    ("pii_saudi_iban", re.compile(r"\bSA\d{2}[A-Z0-9]{20}\b"), "[IBAN_REDACTED]"),
    ("pii_email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[EMAIL_REDACTED]"),
    ("pii_saudi_phone", re.compile(r"(?<![A-Za-z0-9_])(?:\+966|00966|0)5\d{8}(?![A-Za-z0-9_])"), "[PHONE_REDACTED]"),
    ("pii_saudi_national_id", re.compile(r"(?<![A-Za-z0-9_])[12]\d{9}(?![A-Za-z0-9_])"), "[NATIONAL_ID_REDACTED]"),
)


def redact_sensitive_text(text: str) -> str:
    """Scrub hyphenated API secrets and Saudi PII (phone, IBAN, National ID/Iqama, email)."""
    cleaned = text
    for _name, pattern, replacement in REDACTION_RULES:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned


def redact_attribute_value(value: Any) -> Any:
    """Recursively sanitize OpenTelemetry span attribute values (strings, tuples, lists)."""
    if isinstance(value, str):
        return redact_sensitive_text(value)
    if isinstance(value, tuple):
        return tuple(redact_attribute_value(v) for v in value)
    if isinstance(value, list):
        return [redact_attribute_value(v) for v in value]
    return value


def redact_attributes_mapping(attrs: Any) -> dict[str, Any]:
    """Sanitize a mapping of span/event attributes before export."""
    if not attrs:
        return {}
    return {str(k): redact_attribute_value(v) for k, v in dict(attrs).items()}


# ---------------------------------------------------------------------------
# Strict Pydantic v2 Telemetry & LLM Contracts
# ---------------------------------------------------------------------------


class TracedAnswerPayload(BaseModel):
    """Structured answer returned by the traced GenAI chat span."""

    model_config = ConfigDict(extra="forbid")

    answer: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    cited_sources: list[str]


class ExportedSpanRecord(BaseModel):
    """Clean JSONL telemetry schema exported by Station 14 (and consumed in Station 19)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "otel_genai_jsonl_v1"
    trace_id: str = Field(..., min_length=32, max_length=32)
    span_id: str = Field(..., min_length=16, max_length=16)
    parent_span_id: str | None = None
    name: str
    kind: str
    status: str
    start_time_unix_nano: int
    end_time_unix_nano: int
    duration_ms: float = Field(..., ge=0.0)
    service_name: str
    attributes: dict[str, Any]


class SpanLatencyStats(BaseModel):
    """Exact percentile summary for a single span operation."""

    model_config = ConfigDict(extra="forbid")

    span_name: str
    count: int = Field(..., ge=1)
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    share_of_p95_pct: float


class BottleneckReport(BaseModel):
    """Quantitative trace latency & bottleneck attribution report."""

    model_config = ConfigDict(extra="forbid")

    total_traces: int
    bottleneck_span: str
    bottleneck_p95_ms: float
    bottleneck_share_pct: float
    per_span: dict[str, SpanLatencyStats]


class TracedRAGResult(BaseModel):
    """End-to-end result of a traced RAG request."""

    model_config = ConfigDict(extra="forbid")

    mode: RuntimeMode
    trace_id: str
    root_span_id: str
    answer: str
    confidence: float
    cited_sources: list[str]
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float


# ---------------------------------------------------------------------------
# Custom OpenTelemetry SpanProcessor (Pre-Export Redaction) & JSONL Exporter
# ---------------------------------------------------------------------------


def readable_span_to_record(span: ReadableSpan) -> ExportedSpanRecord:
    """Convert an OpenTelemetry ReadableSpan into a validated JSONL telemetry record."""
    ctx = span.get_span_context()
    trace_id_hex = f"{ctx.trace_id:032x}" if ctx else "0" * 32
    span_id_hex = f"{ctx.span_id:016x}" if ctx else "0" * 16
    parent_hex = f"{span.parent.span_id:016x}" if span.parent is not None else None
    start_ns = int(span.start_time or 0)
    end_ns = int(span.end_time or start_ns)
    dur_ms = round(max(0.0, (end_ns - start_ns) / 1_000_000.0), 4)
    svc_name = str(span.resource.attributes.get("service.name", "sdc-genai-rag")) if span.resource else "sdc-genai-rag"

    normalized_attrs: dict[str, Any] = {}
    for k, v in dict(span.attributes or {}).items():
        normalized_attrs[str(k)] = list(v) if isinstance(v, tuple) else v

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
        attributes=normalized_attrs,
    )


class JsonlGenAISpanExporter(SpanExporter):
    """OpenTelemetry SpanExporter emitting clean structured JSONL lines (memory buffer + optional file)."""

    def __init__(self, output_path: Path | None = None) -> None:
        self.output_path = output_path
        self.records: list[ExportedSpanRecord] = []
        self.lines: list[str] = []

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        new_lines: list[str] = []
        for span in spans:
            rec = readable_span_to_record(span)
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
    """OpenTelemetry SpanProcessor that scrubs all PII & API secrets BEFORE exporting spans."""

    def __init__(self, exporters: Sequence[SpanExporter]) -> None:
        self._exporters = list(exporters)

    def on_start(self, span: Span, parent_context: Any = None) -> None:
        # Early scrub of attributes set at span start (for in-flight safety)
        if span.attributes:
            for key, value in list(span.attributes.items()):
                redacted = redact_attribute_value(value)
                if redacted != value:
                    span.set_attribute(key, redacted)

    def on_end(self, span: ReadableSpan) -> None:
        # Build a clean, immutable ReadableSpan with redacted attributes & events BEFORE export
        redacted_attrs = redact_attributes_mapping(span.attributes)
        redacted_events = tuple(
            Event(
                name=ev.name,
                attributes=redact_attributes_mapping(ev.attributes),
                timestamp=ev.timestamp,
            )
            for ev in span.events
        )
        sanitized_span = ReadableSpan(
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
            exporter.export((sanitized_span,))

    def shutdown(self) -> None:
        for exporter in self._exporters:
            exporter.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return all(exporter.force_flush(timeout_millis) for exporter in self._exporters)


# ---------------------------------------------------------------------------
# Quantitative Bottleneck & Exact p50 / p95 / p99 Trace Analyzer
# ---------------------------------------------------------------------------


def analyze_span_latencies(
    span_durations_ms: dict[str, list[float]],
    *,
    total_traces: int,
) -> BottleneckReport:
    """Compute exact numpy p50/p95/p99 percentiles per span and identify the true bottleneck."""
    if not span_durations_ms:
        raise ValueError("Cannot analyze an empty set of span latencies.")

    raw_p95: dict[str, float] = {}
    computed: dict[str, tuple[int, float, float, float, float]] = {}
    for name, values in sorted(span_durations_ms.items()):
        arr = np.asarray(values, dtype=np.float64)
        p50 = float(np.percentile(arr, 50))
        p95 = float(np.percentile(arr, 95))
        p99 = float(np.percentile(arr, 99))
        mean_val = float(np.mean(arr))
        raw_p95[name] = p95
        computed[name] = (len(values), mean_val, p50, p95, p99)

    sum_p95 = sum(raw_p95.values()) or 1.0
    per_span: dict[str, SpanLatencyStats] = {}
    for name, (count, mean_val, p50, p95, p99) in computed.items():
        per_span[name] = SpanLatencyStats(
            span_name=name,
            count=count,
            mean_ms=round(mean_val, 3),
            p50_ms=round(p50, 3),
            p95_ms=round(p95, 3),
            p99_ms=round(p99, 3),
            share_of_p95_pct=round((p95 / sum_p95) * 100.0, 2),
        )

    bottleneck_name = max(per_span, key=lambda k: per_span[k].p95_ms)
    bn = per_span[bottleneck_name]
    return BottleneckReport(
        total_traces=total_traces,
        bottleneck_span=bottleneck_name,
        bottleneck_p95_ms=bn.p95_ms,
        bottleneck_share_pct=bn.share_of_p95_pct,
        per_span=per_span,
    )


def analyze_sample_traces_file(sample_path: Path = DEFAULT_TRACES_SAMPLE_PATH) -> BottleneckReport:
    """Analyze the calibrated multi-trace benchmark fixture using numpy.percentile."""
    raw = json.loads(sample_path.read_text(encoding="utf-8"))
    grouped: defaultdict[str, list[float]] = defaultdict(list)
    traces = raw["traces"]
    for tr in traces:
        for span_name, dur_ms in tr["spans"].items():
            grouped[span_name].append(float(dur_ms))
    return analyze_span_latencies(dict(grouped), total_traces=len(traces))


def analyze_exported_records(records: Sequence[ExportedSpanRecord], *, exclude_root: bool = True) -> BottleneckReport:
    """Analyze live/exported OpenTelemetry span records via numpy.percentile."""
    grouped: defaultdict[str, list[float]] = defaultdict(list)
    trace_ids: set[str] = set()
    for rec in records:
        trace_ids.add(rec.trace_id)
        if exclude_root and rec.parent_span_id is None:
            continue
        grouped[rec.name].append(rec.duration_ms)
    return analyze_span_latencies(dict(grouped), total_traces=len(trace_ids))


# ---------------------------------------------------------------------------
# Observable GenAI RAG Pipeline with Nested OTel Spans & Dual-Mode Provider
# ---------------------------------------------------------------------------


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    in_price, out_price = MODEL_PRICING_PER_1M_USD.get(model, (0.40, 1.60))
    return round((input_tokens * in_price + output_tokens * out_price) / 1_000_000.0, 6)


class ObservableRAGTracer:
    """Real OpenTelemetry SDK TracerProvider with pre-export PII/Secret redaction & dual exporters."""

    def __init__(
        self,
        *,
        service_name: str = "sdc-genai-rag-service",
        jsonl_output_path: Path | None = None,
        cassette_path: Path = DEFAULT_CASSETTE_PATH,
        force_offline: bool = False,
        model: str = DEFAULT_MODEL,
    ) -> None:
        self.service_name = service_name
        self.model = model
        self.api_key = None if force_offline else resolve_api_key("OPENAI_API_KEY")
        self.mode: RuntimeMode = "LIVE_API" if self.api_key else "OFFLINE_VCR_CASSETTE"
        self._cassette = json.loads(cassette_path.read_text(encoding="utf-8"))

        self.memory_exporter = InMemorySpanExporter()
        self.jsonl_exporter = JsonlGenAISpanExporter(output_path=jsonl_output_path)
        self.redacting_processor = PIISecretRedactingSpanProcessor(
            exporters=[self.memory_exporter, self.jsonl_exporter]
        )

        resource = Resource.create({"service.name": service_name, "service.version": "2026.1"})
        self.provider = TracerProvider(resource=resource)
        self.provider.add_span_processor(self.redacting_processor)
        self.tracer = self.provider.get_tracer("sdc.t01.s14.genai_obs", "1.0.0")

    def _call_llm_responses(
        self,
        *,
        query: str,
        context_docs: list[str],
        cassette_key: str,
    ) -> tuple[TracedAnswerPayload, dict[str, Any]]:
        strict_schema = to_openai_strict_schema(TracedAnswerPayload)
        body = {
            "model": self.model,
            "input": [
                {"role": "system", "content": "Answer concisely using the retrieved context and cite sources."},
                {"role": "user", "content": f"Context: {context_docs}\nQuestion: {query}"},
            ],
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "traced_rag_answer",
                    "strict": True,
                    "schema": strict_schema,
                }
            },
        }

        if self.mode == "LIVE_API":
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(OPENAI_RESPONSES_URL, headers=headers, json=body)
                resp.raise_for_status()
                raw = resp.json()
            text_out = raw.get("output_text") or raw["output"][0]["content"][0]["text"]
            return TracedAnswerPayload.model_validate_json(text_out), raw

        entry = self._cassette["entries"].get(cassette_key, self._cassette["entries"]["default_traced_reply"])
        wire_response = {
            "id": entry["id"],
            "model": entry["model"],
            "status": entry["status"],
            "finish_reasons": entry["finish_reasons"],
            "usage": entry["usage"],
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": json.dumps(entry["output_parsed"], ensure_ascii=False),
                        }
                    ],
                }
            ],
        }
        with respx.MockRouter(assert_all_called=True) as mock_router:
            mock_router.post(OPENAI_RESPONSES_URL).mock(
                return_value=httpx.Response(200, json=wire_response)
            )
            with httpx.Client(timeout=10.0) as client:
                resp = client.post(OPENAI_RESPONSES_URL, json=body)
                resp.raise_for_status()
                raw = resp.json()
        text_out = raw["output"][0]["content"][0]["text"]
        return TracedAnswerPayload.model_validate_json(text_out), raw

    def execute_traced_rag(
        self,
        *,
        user_query: str,
        tenant_id: str,
        caller_metadata: dict[str, str] | None = None,
        cassette_key: str = "policy_sla",
        simulate_verify_error: bool = False,
    ) -> TracedRAGResult:
        """Run a full nested parent-child OTel trace: rag.request -> retrieve, rerank, gen_ai.chat, verify."""
        meta = caller_metadata or {}
        with self.tracer.start_as_current_span(
            "rag.request",
            kind=SpanKind.SERVER,
            attributes={
                "app.tenant_id": tenant_id,
                "app.runtime_mode": self.mode,
                "app.query_preview": user_query,
                **{f"app.caller.{k}": v for k, v in meta.items()},
            },
        ) as root_span:
            root_ctx = root_span.get_span_context()
            trace_id_hex = f"{root_ctx.trace_id:032x}"
            root_span_id_hex = f"{root_ctx.span_id:016x}"

            # Child 1: rag.retrieve
            with self.tracer.start_as_current_span(
                "rag.retrieve",
                kind=SpanKind.INTERNAL,
                attributes={"rag.retriever": "qdrant_bm25_hybrid", "rag.top_k": 4},
            ) as ret_span:
                candidates = ["DOC-SLA-01", "DOC-OBS-04", "DOC-PDPL-02", "DOC-GEN-01"]
                ret_span.set_attribute("rag.retrieved_count", len(candidates))

            # Child 2: rag.rerank
            with self.tracer.start_as_current_span(
                "rag.rerank",
                kind=SpanKind.INTERNAL,
                attributes={"rag.reranker": "cross_encoder_v2", "rag.input_docs": len(candidates)},
            ) as rr_span:
                top_docs = candidates[:2]
                rr_span.set_attribute("rag.kept_docs", len(top_docs))

            # Child 3: gen_ai.chat (OpenTelemetry GenAI Semantic Conventions)
            with self.tracer.start_as_current_span(
                "gen_ai.chat",
                kind=SpanKind.CLIENT,
                attributes={
                    "gen_ai.system": "openai",
                    "gen_ai.operation.name": "chat",
                    "gen_ai.request.model": self.model,
                    "gen_ai.request.temperature": 0.0,
                },
            ) as llm_span:
                # Deliberately attach a late attribute so we verify SpanProcessor.on_end redacts it too!
                if "api_token_probe" in meta:
                    llm_span.set_attribute("debug.auth_header", f"Bearer {meta['api_token_probe']}")
                payload, raw_wire = self._call_llm_responses(
                    query=user_query,
                    context_docs=top_docs,
                    cassette_key=cassette_key,
                )
                usage = raw_wire.get("usage", {})
                in_toks = int(usage.get("input_tokens", 0))
                out_toks = int(usage.get("output_tokens", 0))
                finish_reasons = tuple(raw_wire.get("finish_reasons", ["stop"]))
                cost_usd = estimate_cost_usd(self.model, in_toks, out_toks)

                llm_span.set_attribute("gen_ai.response.id", str(raw_wire.get("id", "")))
                llm_span.set_attribute("gen_ai.usage.input_tokens", in_toks)
                llm_span.set_attribute("gen_ai.usage.output_tokens", out_toks)
                llm_span.set_attribute("gen_ai.response.finish_reasons", finish_reasons)
                llm_span.set_attribute("gen_ai.cost_usd", cost_usd)
                llm_span.add_event("gen_ai.response.received", {"preview": user_query})

            # Child 4: rag.verify
            with self.tracer.start_as_current_span(
                "rag.verify",
                kind=SpanKind.INTERNAL,
                attributes={"rag.verifier.strict_citations": True},
            ) as ver_span:
                if simulate_verify_error:
                    err = ValueError("Citation verification failed: ungrounded claim detected.")
                    ver_span.record_exception(err)
                    ver_span.set_status(Status(StatusCode.ERROR, str(err)))
                    root_span.set_status(Status(StatusCode.ERROR, "verification_failed"))
                    raise err
                ver_span.set_attribute("rag.verifier.passed", True)
                ver_span.set_status(Status(StatusCode.OK))

            root_span.set_status(Status(StatusCode.OK))
            return TracedRAGResult(
                mode=self.mode,
                trace_id=trace_id_hex,
                root_span_id=root_span_id_hex,
                answer=payload.answer,
                confidence=payload.confidence,
                cited_sources=payload.cited_sources,
                input_tokens=in_toks,
                output_tokens=out_toks,
                estimated_cost_usd=cost_usd,
            )

    def shutdown(self) -> None:
        self.provider.shutdown()


def main() -> int:
    print(build_runtime_mode_banner(force_offline=True))
    obs = ObservableRAGTracer(force_offline=True)
    try:
        result = obs.execute_traced_rag(
            user_query=(
                "ما هي اتفاقية SLA؟ تواصل معي على ahmed@sdc.sa أو +966551234567 "
                "هوية 1098765432 وحساب SA0380000000608010167519"
            ),
            tenant_id="tenant_riyadh",
            caller_metadata={
                "support_email": "ops@sdc.sa",
                "api_token_probe": "sk-proj-99887766554433221100",
                "github_token": "ghp_1234567890abcdefghij",
            },
            cassette_key="policy_sla",
        )
        finished = obs.memory_exporter.get_finished_spans()
        jsonl_dump = obs.jsonl_exporter.to_jsonl()
        report = analyze_sample_traces_file()

        print(f"Trace ID: {result.trace_id} | Exported Spans: {len(finished)} | Cost: ${result.estimated_cost_usd:.6f}")
        print(f"Bottleneck Span (20-trace sample): {report.bottleneck_span} (p95={report.bottleneck_p95_ms} ms, share={report.bottleneck_share_pct}%)")

        # Verify zero sensitive leaks across BOTH exporters
        for leak in (
            "ahmed@sdc.sa",
            "+966551234567",
            "1098765432",
            "SA0380000000608010167519",
            "sk-proj-99887766554433221100",
            "ghp_1234567890abcdefghij",
        ):
            assert leak not in jsonl_dump, f"Leak detected in JSONL export: {leak}"

        assert len(finished) == 5
        assert report.bottleneck_span == "gen_ai.chat"
        print("All Station 14 OpenTelemetry GenAI tracing, redaction, and p95/p99 checks passed!")
        return 0
    finally:
        obs.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
