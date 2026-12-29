#!/usr/bin/env python3
"""Station 18: OpenTelemetry GenAI Agent Observability, Anomaly Detection & SQLite Kill-Switch.

Production-grade agent observability and incident-response controller implementing:
1. Real `opentelemetry-sdk` telemetry pipeline (`TracerProvider`, `SimpleSpanProcessor`,
   `InMemorySpanExporter`, custom `JsonlSpanExporter`, and `gen_ai.*` semantic conventions).
2. Hex-safe pre-export `PIIRedactingSpanProcessor` redacting emails, Saudi mobile numbers
   (`05` / `+9665`), Saudi National/Iqama IDs (`[12]\\d{9}`), Saudi IBANs (`SA...`), and
   hyphenated secrets (`sk-proj-`, `sk-ant-`, `sk-`, `ghp_`, `hf_`) while preserving 32-hex
   `trace_id`s, 16-hex `span_id`s, and 64-hex `SHA-256` digests intact.
3. Multi-signal `AgentTelemetryAnalyzer` consuming real `ReadableSpan` objects:
   - Tool-call oscillation detection (`A -> B -> A -> B` alternating cycles and `A -> A -> A` loops)
   - Cost-per-minute spike detection via an injectable monotonic clock (zero `time.sleep`)
   - Prompt-injection block surge detection (`gen_ai.agent.injection_blocked`)
   - Error-rate breach and `numpy.percentile` p50/p95 latency & step-count SLO checks
4. Persistent file-backed SQLite kill-switch & degraded-mode controller (`journal_mode=WAL`,
   `synchronous=NORMAL`) supporting `NORMAL -> DEGRADED_READ_ONLY -> FULL_HALT` transitions
   that survive process restarts, blocking autonomous writes while preserving read-only fallback
   in `DEGRADED_READ_ONLY`, plus human-verified recovery.
5. Structured `IncidentReport` Pydantic v2 model and JSON incident report exporter.
"""

from __future__ import annotations

import json
import re
import sqlite3
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import Event, ReadableSpan, Span, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, Status, StatusCode
from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# 1. Hex-Safe Pre-Export PII & Secret Redaction
# ---------------------------------------------------------------------------

_SECRET_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:sk-proj-[A-Za-z0-9_-]{12,}|sk-ant-[A-Za-z0-9_-]{12,}|"
    r"sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{16,})(?![A-Za-z0-9_])"
)
_SAUDI_IBAN_RE = re.compile(r"(?<![A-Za-z0-9_])SA\d{2}[A-Z0-9]{20}(?![A-Za-z0-9_])")
_SAUDI_MOBILE_RE = re.compile(r"(?<![A-Za-z0-9_])(?:\+9665|009665|05)\d{8}(?![A-Za-z0-9_])")
_SAUDI_ID_RE = re.compile(r"(?<![A-Za-z0-9_])[12]\d{9}(?![A-Za-z0-9_])")
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9_])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9_])"
)


def redact_pii_and_secrets(text: str) -> tuple[str, int]:
    """Redact secrets, Saudi IBAN/mobile/National-Iqama IDs, and emails without touching hex IDs."""
    total_hits = 0

    def _sub(pattern: re.Pattern[str], replacement: str, source: str) -> str:
        nonlocal total_hits
        cleaned, count = pattern.subn(replacement, source)
        total_hits += count
        return cleaned

    out = _sub(_SECRET_RE, "[REDACTED_SECRET]", text)
    out = _sub(_SAUDI_IBAN_RE, "[REDACTED_SA_IBAN]", out)
    out = _sub(_SAUDI_MOBILE_RE, "[REDACTED_SA_PHONE]", out)
    out = _sub(_SAUDI_ID_RE, "[REDACTED_SA_ID]", out)
    out = _sub(_EMAIL_RE, "[REDACTED_EMAIL]", out)
    return out, total_hits


def _redact_attribute_value(value: Any) -> tuple[Any, int]:
    """Recursively redact strings inside OpenTelemetry span attribute values."""
    if isinstance(value, str):
        return redact_pii_and_secrets(value)
    if isinstance(value, tuple):
        cleaned_items = []
        hits = 0
        for item in value:
            cleaned, count = _redact_attribute_value(item)
            cleaned_items.append(cleaned)
            hits += count
        return tuple(cleaned_items), hits
    if isinstance(value, list):
        cleaned_list = []
        hits = 0
        for item in value:
            cleaned, count = _redact_attribute_value(item)
            cleaned_list.append(cleaned)
            hits += count
        return cleaned_list, hits
    return value, 0


class PIIRedactingSpanProcessor(SpanProcessor):
    """OpenTelemetry SpanProcessor that redacts PII and secrets BEFORE span export."""

    def __init__(self, next_processors: SpanProcessor | Sequence[SpanProcessor]) -> None:
        if isinstance(next_processors, SpanProcessor):
            self._next_processors: tuple[SpanProcessor, ...] = (next_processors,)
        else:
            self._next_processors = tuple(next_processors)
        self.redaction_count: int = 0

    def on_start(self, span: Span, parent_context: Any | None = None) -> None:
        for processor in self._next_processors:
            processor.on_start(span, parent_context)

    def on_end(self, span: ReadableSpan) -> None:
        clean_attrs: dict[str, Any] = {}
        raw_attrs: Mapping[str, Any] = span.attributes or {}
        for key, val in raw_attrs.items():
            cleaned_val, hits = _redact_attribute_value(val)
            self.redaction_count += hits
            clean_attrs[key] = cleaned_val

        clean_events: list[Event] = []
        for ev in span.events:
            ev_name, name_hits = redact_pii_and_secrets(ev.name)
            self.redaction_count += name_hits
            ev_attrs: dict[str, Any] = {}
            for k, v in (ev.attributes or {}).items():
                cv, vh = _redact_attribute_value(v)
                self.redaction_count += vh
                ev_attrs[k] = cv
            clean_events.append(Event(name=ev_name, attributes=ev_attrs, timestamp=ev.timestamp))

        sanitized_span = ReadableSpan(
            name=span.name,
            context=span.context,
            parent=span.parent,
            resource=span.resource,
            attributes=clean_attrs,
            events=tuple(clean_events),
            links=span.links,
            kind=span.kind,
            status=span.status,
            start_time=span.start_time,
            end_time=span.end_time,
            instrumentation_scope=span.instrumentation_scope,
        )
        for processor in self._next_processors:
            processor.on_end(sanitized_span)

    def shutdown(self) -> None:
        for processor in self._next_processors:
            processor.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return all(p.force_flush(timeout_millis) for p in self._next_processors)


# ---------------------------------------------------------------------------
# 2. Custom JSONL SpanExporter & Injectable Clock
# ---------------------------------------------------------------------------


class DeterministicClock:
    """Injectable monotonic clock (seconds) for deterministic sliding-window telemetry."""

    def __init__(self, start_seconds: float = 1_760_000_000.0) -> None:
        self._now = float(start_seconds)

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> float:
        if seconds < 0:
            raise ValueError("seconds must be non-negative")
        self._now += seconds
        return self._now

    def advance_ms(self, milliseconds: float) -> float:
        return self.advance(milliseconds / 1000.0)

    def now_ns(self) -> int:
        return int(round(self._now * 1_000_000_000))


class JsonlSpanExporter(SpanExporter):
    """OpenTelemetry SpanExporter writing sanitized GenAI spans as canonical JSON lines."""

    def __init__(self, output_path: Path | str) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.exported_count: int = 0

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        try:
            with self.output_path.open("a", encoding="utf-8") as fh:
                for span in spans:
                    ctx = span.get_span_context()
                    trace_id = f"{ctx.trace_id:032x}" if ctx is not None else ""
                    span_id = f"{ctx.span_id:016x}" if ctx is not None else ""
                    parent_id = f"{span.parent.span_id:016x}" if span.parent is not None else None
                    start_ns = span.start_time or 0
                    end_ns = span.end_time or start_ns
                    duration_ms = round(max(0.0, (end_ns - start_ns) / 1_000_000.0), 3)
                    record = {
                        "trace_id": trace_id,
                        "span_id": span_id,
                        "parent_span_id": parent_id,
                        "name": span.name,
                        "status": span.status.status_code.name,
                        "status_description": span.status.description or "",
                        "start_time_ns": start_ns,
                        "end_time_ns": end_ns,
                        "duration_ms": duration_ms,
                        "attributes": dict(span.attributes or {}),
                    }
                    fh.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
                    self.exported_count += 1
            return SpanExportResult.SUCCESS
        except OSError:
            return SpanExportResult.FAILURE

    def shutdown(self) -> None:
        return None


class AgentTelemetryPipeline:
    """Managed OpenTelemetry SDK pipeline emitting GenAI spans through PII redaction."""

    def __init__(
        self,
        *,
        service_name: str = "sdc-agent-runtime",
        jsonl_path: Path | str | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.clock = clock
        self.memory_exporter = InMemorySpanExporter()
        downstream: list[SpanProcessor] = [SimpleSpanProcessor(self.memory_exporter)]
        self.jsonl_exporter: JsonlSpanExporter | None = None
        if jsonl_path is not None:
            self.jsonl_exporter = JsonlSpanExporter(jsonl_path)
            downstream.append(SimpleSpanProcessor(self.jsonl_exporter))

        self.redactor = PIIRedactingSpanProcessor(downstream)
        self.provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
        self.provider.add_span_processor(self.redactor)
        self.tracer = self.provider.get_tracer("sdc.track05.station18", "1.0.0")

    def record_agent_step_span(
        self,
        *,
        run_id: str,
        tool_name: str,
        model: str = "gpt-5.2-mini",
        system: str = "openai",
        input_tokens: int = 420,
        output_tokens: int = 120,
        cost_usd: float = 0.0025,
        latency_ms: float = 210.0,
        injection_blocked: bool = False,
        error_message: str | None = None,
        note: str = "",
        extra_attributes: Mapping[str, Any] | None = None,
    ) -> None:
        """Emit a real OpenTelemetry GenAI span using explicit clock-derived timestamps."""
        start_sec = float(self.clock())
        start_ns = int(round(start_sec * 1_000_000_000))
        end_ns = start_ns + int(round(max(0.0, latency_ms) * 1_000_000))

        attrs: dict[str, Any] = {
            "gen_ai.system": system,
            "gen_ai.request.model": model,
            "gen_ai.usage.input_tokens": int(input_tokens),
            "gen_ai.usage.output_tokens": int(output_tokens),
            "gen_ai.agent.run_id": run_id,
            "gen_ai.agent.tool.name": tool_name,
            "gen_ai.agent.cost_usd": float(cost_usd),
            "gen_ai.agent.injection_blocked": bool(injection_blocked),
            "gen_ai.agent.latency_ms": float(latency_ms),
        }
        if note:
            attrs["gen_ai.agent.note"] = note
        if extra_attributes:
            attrs.update(extra_attributes)

        span = self.tracer.start_span(
            name=f"agent.tool.{tool_name}",
            kind=SpanKind.INTERNAL,
            attributes=attrs,
            start_time=start_ns,
        )
        if error_message:
            span.set_status(Status(StatusCode.ERROR, error_message))
        else:
            span.set_status(Status(StatusCode.OK))
        span.end(end_time=end_ns)

    def get_finished_spans(self) -> tuple[ReadableSpan, ...]:
        return self.memory_exporter.get_finished_spans()

    def clear_memory_spans(self) -> None:
        self.memory_exporter.clear()

    def shutdown(self) -> None:
        self.provider.shutdown()


# ---------------------------------------------------------------------------
# 3. Pydantic Models & Multi-Signal Agent Telemetry Analyzer
# ---------------------------------------------------------------------------

KillSwitchMode = Literal["NORMAL", "DEGRADED_READ_ONLY", "FULL_HALT"]
IncidentSeverity = Literal["HEALTHY", "SEV2", "SEV1"]


class AnomalyThresholds(BaseModel):
    """Configurable SLO and anomaly thresholds for autonomous agent observability."""

    model_config = ConfigDict(extra="forbid")

    max_error_rate: float = Field(default=0.05, ge=0.0, le=1.0)
    max_cost_per_min_usd: float = Field(default=0.50, gt=0.0)
    cost_window_seconds: float = Field(default=60.0, gt=0.0)
    max_injection_blocks: int = Field(default=2, ge=1)
    max_injection_block_rate: float = Field(default=0.10, ge=0.0, le=1.0)
    max_p95_latency_ms: float = Field(default=1500.0, gt=0.0)
    max_p95_steps: int = Field(default=8, ge=1)
    min_identical_repeat: int = Field(default=3, ge=2)
    min_alternating_cycles: int = Field(default=2, ge=2)


class TelemetrySnapshot(BaseModel):
    """Aggregated telemetry snapshot derived from real OpenTelemetry ReadableSpans."""

    model_config = ConfigDict(extra="forbid")

    span_count: int = Field(ge=0)
    run_count: int = Field(ge=0)
    p50_latency_ms: float = Field(ge=0.0)
    p95_latency_ms: float = Field(ge=0.0)
    p50_steps: float = Field(ge=0.0)
    p95_steps: float = Field(ge=0.0)
    total_cost_usd: float = Field(ge=0.0)
    cost_per_min_usd: float = Field(ge=0.0)
    oscillation_runs: list[str] = Field(default_factory=list)
    oscillation_details: dict[str, str] = Field(default_factory=dict)
    injection_blocks: int = Field(ge=0)
    injection_block_rate: float = Field(ge=0.0, le=1.0)
    error_rate: float = Field(ge=0.0, le=1.0)


class IncidentReport(BaseModel):
    """Structured SEV1/SEV2 incident report exported for on-call responders and postmortems."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str = Field(min_length=1)
    severity: IncidentSeverity
    recommended_mode: KillSwitchMode
    triggers: list[str] = Field(default_factory=list)
    telemetry_snapshot: TelemetrySnapshot
    runbook_steps: list[str] = Field(default_factory=list)
    exported_span_count: int = Field(ge=0)
    generated_at: str = Field(min_length=1)


def detect_tool_oscillation(
    tool_sequence: Sequence[str],
    *,
    min_identical_repeat: int = 3,
    min_alternating_cycles: int = 2,
) -> str | None:
    """Detect runaway identical tool loops (A->A->A) or alternating cycles (A->B->A->B)."""
    if not tool_sequence:
        return None

    # 1. Detect consecutive identical repeats (A -> A -> A)
    streak = 1
    for idx in range(1, len(tool_sequence)):
        if tool_sequence[idx] == tool_sequence[idx - 1]:
            streak += 1
            if streak >= min_identical_repeat:
                return f"repeated_tool_loop:{tool_sequence[idx]}x{streak}"
        else:
            streak = 1

    # 2. Detect alternating two-tool oscillation (A -> B -> A -> B ...)
    needed_len = 2 * min_alternating_cycles
    if len(tool_sequence) >= needed_len:
        for start in range(len(tool_sequence) - needed_len + 1):
            a = tool_sequence[start]
            b = tool_sequence[start + 1]
            if a == b:
                continue
            window = tool_sequence[start : start + needed_len]
            if all(window[i] == (a if i % 2 == 0 else b) for i in range(needed_len)):
                return f"alternating_cycle:{a}<->{b}x{min_alternating_cycles}"

    return None


class AgentTelemetryAnalyzer:
    """Consumes real OpenTelemetry ReadableSpans to detect multi-signal agent anomalies."""

    def __init__(
        self,
        thresholds: AnomalyThresholds | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.thresholds = thresholds or AnomalyThresholds()
        self.clock = clock
        self._incident_counter = 0

    def _next_incident_id(self) -> str:
        self._incident_counter += 1
        return f"INC-2026-{self._incident_counter:04d}"

    def analyze_spans(self, spans: Sequence[ReadableSpan]) -> IncidentReport:
        """Analyze exported OTel ReadableSpans and produce a structured IncidentReport."""
        now_sec = float(self.clock())
        generated_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")

        if not spans:
            empty_snapshot = TelemetrySnapshot(
                span_count=0,
                run_count=0,
                p50_latency_ms=0.0,
                p95_latency_ms=0.0,
                p50_steps=0.0,
                p95_steps=0.0,
                total_cost_usd=0.0,
                cost_per_min_usd=0.0,
                oscillation_runs=[],
                oscillation_details={},
                injection_blocks=0,
                injection_block_rate=0.0,
                error_rate=0.0,
            )
            return IncidentReport(
                incident_id=self._next_incident_id(),
                severity="HEALTHY",
                recommended_mode="NORMAL",
                triggers=[],
                telemetry_snapshot=empty_snapshot,
                runbook_steps=["No spans in window; keep monitoring telemetry stream."],
                exported_span_count=0,
                generated_at=generated_at,
            )

        latencies_ms: list[float] = []
        run_tools: dict[str, list[tuple[int, str]]] = defaultdict(list)
        total_cost_usd = 0.0
        window_cost_usd = 0.0
        injection_blocks = 0
        error_count = 0

        window_start_sec = now_sec - self.thresholds.cost_window_seconds

        for span in spans:
            attrs = span.attributes or {}
            start_ns = span.start_time or 0
            end_ns = span.end_time or start_ns
            end_sec = end_ns / 1_000_000_000.0

            attr_lat = attrs.get("gen_ai.agent.latency_ms")
            if isinstance(attr_lat, (int, float)):
                lat_ms = float(attr_lat)
            else:
                lat_ms = max(0.0, (end_ns - start_ns) / 1_000_000.0)
            latencies_ms.append(lat_ms)

            run_id = str(attrs.get("gen_ai.agent.run_id", "unknown-run"))
            tool_name = str(attrs.get("gen_ai.agent.tool.name", span.name))
            run_tools[run_id].append((start_ns, tool_name))

            cost_val = float(attrs.get("gen_ai.agent.cost_usd", 0.0))
            total_cost_usd += cost_val
            if window_start_sec <= end_sec <= now_sec + 60.0:
                window_cost_usd += cost_val

            if bool(attrs.get("gen_ai.agent.injection_blocked", False)):
                injection_blocks += 1

            if span.status.status_code == StatusCode.ERROR:
                error_count += 1

        span_count = len(spans)
        run_count = len(run_tools)
        step_counts = [len(entries) for entries in run_tools.values()]

        p50_latency_ms = round(float(np.percentile(latencies_ms, 50)), 2)
        p95_latency_ms = round(float(np.percentile(latencies_ms, 95)), 2)
        p50_steps = round(float(np.percentile(step_counts, 50)), 2)
        p95_steps = round(float(np.percentile(step_counts, 95)), 2)

        cost_per_min_usd = round(
            window_cost_usd * (60.0 / self.thresholds.cost_window_seconds),
            6,
        )
        error_rate = round(error_count / span_count, 4)
        injection_block_rate = round(injection_blocks / span_count, 4)

        oscillation_runs: list[str] = []
        oscillation_details: dict[str, str] = {}
        for run_id, timed_tools in sorted(run_tools.items()):
            ordered_tools = [tool for _, tool in sorted(timed_tools, key=lambda item: item[0])]
            pattern = detect_tool_oscillation(
                ordered_tools,
                min_identical_repeat=self.thresholds.min_identical_repeat,
                min_alternating_cycles=self.thresholds.min_alternating_cycles,
            )
            if pattern is not None:
                oscillation_runs.append(run_id)
                oscillation_details[run_id] = pattern

        sev1_triggers: list[str] = []
        sev2_triggers: list[str] = []

        if oscillation_runs:
            sev1_triggers.append(
                f"tool_oscillation_detected:runs={','.join(oscillation_runs)}"
            )
        if cost_per_min_usd > self.thresholds.max_cost_per_min_usd:
            sev1_triggers.append(
                f"cost_per_min_spike:{cost_per_min_usd:.4f}USD/min>{self.thresholds.max_cost_per_min_usd:.4f}"
            )
        if (
            injection_blocks >= self.thresholds.max_injection_blocks
            or injection_block_rate > self.thresholds.max_injection_block_rate
        ):
            sev1_triggers.append(
                f"injection_block_surge:count={injection_blocks},rate={injection_block_rate:.1%}"
            )
        if error_rate > self.thresholds.max_error_rate:
            sev1_triggers.append(
                f"error_rate_breach:{error_rate:.1%}>{self.thresholds.max_error_rate:.1%}"
            )

        if p95_latency_ms > self.thresholds.max_p95_latency_ms:
            sev2_triggers.append(
                f"p95_latency_breach:{p95_latency_ms:.1f}ms>{self.thresholds.max_p95_latency_ms:.1f}ms"
            )
        if p95_steps > self.thresholds.max_p95_steps:
            sev2_triggers.append(
                f"p95_steps_breach:{p95_steps:.1f}>{self.thresholds.max_p95_steps}"
            )

        all_triggers = sev1_triggers + sev2_triggers
        if sev1_triggers:
            severity: IncidentSeverity = "SEV1"
            recommended_mode: KillSwitchMode = "FULL_HALT"
            runbook_steps = [
                "1) Enforce FULL_HALT in PersistentKillSwitchStore and route traffic to static fallback.",
                "2) Quarantine oscillating or compromised tool definitions and revoke active write scopes.",
                "3) Export sanitized OTel JSONL spans and IncidentReport JSON for root-cause postmortem.",
                "4) Require explicit operator_id verification before resetting mode back to NORMAL.",
            ]
        elif sev2_triggers:
            severity = "SEV2"
            recommended_mode = "DEGRADED_READ_ONLY"
            runbook_steps = [
                "1) Switch PersistentKillSwitchStore to DEGRADED_READ_ONLY (block writes, keep read-only fallback).",
                "2) Inspect p95 latency and step-count outliers per tool in exported OTel spans.",
                "3) Reduce max_steps / model reasoning effort until p95 returns below SLO.",
            ]
        else:
            severity = "HEALTHY"
            recommended_mode = "NORMAL"
            runbook_steps = [
                "Telemetry healthy within SLO; keep autonomous operations in NORMAL mode.",
            ]

        snapshot = TelemetrySnapshot(
            span_count=span_count,
            run_count=run_count,
            p50_latency_ms=p50_latency_ms,
            p95_latency_ms=p95_latency_ms,
            p50_steps=p50_steps,
            p95_steps=p95_steps,
            total_cost_usd=round(total_cost_usd, 6),
            cost_per_min_usd=cost_per_min_usd,
            oscillation_runs=oscillation_runs,
            oscillation_details=oscillation_details,
            injection_blocks=injection_blocks,
            injection_block_rate=injection_block_rate,
            error_rate=error_rate,
        )

        return IncidentReport(
            incident_id=self._next_incident_id(),
            severity=severity,
            recommended_mode=recommended_mode,
            triggers=all_triggers,
            telemetry_snapshot=snapshot,
            runbook_steps=runbook_steps,
            exported_span_count=span_count,
            generated_at=generated_at,
        )


def export_incident_report(report: IncidentReport, output_path: Path | str) -> Path:
    """Persist a structured IncidentReport as UTF-8 JSON for postmortems and paging hooks."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return dest


# ---------------------------------------------------------------------------
# 4. Persistent Dynamic SQLite Kill-Switch & Degraded-Mode Controller
# ---------------------------------------------------------------------------

_MODE_RANK: dict[KillSwitchMode, int] = {
    "NORMAL": 0,
    "DEGRADED_READ_ONLY": 1,
    "FULL_HALT": 2,
}


class KillSwitchState(BaseModel):
    """Current persisted state of the agent kill-switch."""

    model_config = ConfigDict(extra="forbid")

    mode: KillSwitchMode
    reason: str
    updated_by: str
    updated_at: str


class ToolAuthorizationDecision(BaseModel):
    """Result of checking whether a tool invocation is permitted under the active mode."""

    model_config = ConfigDict(extra="forbid")

    tool_name: str
    is_write: bool
    mode: KillSwitchMode
    allowed: bool
    route: Literal[
        "autonomous",
        "read_only_fallback",
        "blocked_write_degraded_mode",
        "static_fallback",
    ]
    reason: str


class PersistentKillSwitchStore:
    """File-backed SQLite (WAL) kill-switch and degraded-mode controller surviving restarts."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self) -> None:
        now_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS killswitch_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    mode TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    updated_by TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS killswitch_audit (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    prev_mode TEXT NOT NULL,
                    new_mode TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    changed_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO killswitch_state (id, mode, reason, updated_by, updated_at)
                VALUES (1, 'NORMAL', 'Initial healthy boot state', 'system', ?)
                """,
                (now_iso,),
            )
            conn.commit()

    def get_journal_mode(self) -> str:
        with self._connect() as conn:
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else ""

    def get_state(self) -> KillSwitchState:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT mode, reason, updated_by, updated_at FROM killswitch_state WHERE id = 1"
            ).fetchone()
            assert row is not None
            return KillSwitchState(
                mode=row["mode"],
                reason=row["reason"],
                updated_by=row["updated_by"],
                updated_at=row["updated_at"],
            )

    def set_mode(
        self,
        new_mode: KillSwitchMode,
        *,
        reason: str,
        actor: str = "telemetry-analyzer",
    ) -> KillSwitchState:
        if new_mode not in _MODE_RANK:
            raise ValueError(f"Unsupported kill-switch mode: {new_mode!r}")
        if not reason.strip():
            raise ValueError("reason must be non-empty")
        if not actor.strip():
            raise ValueError("actor must be non-empty")

        now_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        with self._connect() as conn:
            current = conn.execute("SELECT mode FROM killswitch_state WHERE id = 1").fetchone()
            prev_mode = str(current["mode"]) if current else "NORMAL"
            conn.execute(
                """
                UPDATE killswitch_state
                SET mode = ?, reason = ?, updated_by = ?, updated_at = ?
                WHERE id = 1
                """,
                (new_mode, reason.strip(), actor.strip(), now_iso),
            )
            conn.execute(
                """
                INSERT INTO killswitch_audit (prev_mode, new_mode, reason, actor, changed_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (prev_mode, new_mode, reason.strip(), actor.strip(), now_iso),
            )
            conn.commit()
        return self.get_state()

    def apply_incident_report(
        self,
        report: IncidentReport,
        *,
        actor: str = "telemetry-analyzer",
    ) -> KillSwitchState:
        """Escalate kill-switch mode monotonically based on an IncidentReport (never auto-relaxes)."""
        current = self.get_state()
        if _MODE_RANK[report.recommended_mode] > _MODE_RANK[current.mode]:
            reason = "; ".join(report.triggers) or f"{report.severity} escalation"
            return self.set_mode(report.recommended_mode, reason=reason, actor=actor)
        return current

    def reset_mode(
        self,
        target_mode: KillSwitchMode,
        *,
        operator_id: str,
        reason: str,
    ) -> KillSwitchState:
        """Human-verified recovery transition requiring explicit operator identity and reason."""
        if not operator_id.strip():
            raise ValueError("operator_id is required for human-verified recovery")
        if not reason.strip():
            raise ValueError("reason is required for human-verified recovery")
        return self.set_mode(target_mode, reason=reason, actor=f"human:{operator_id.strip()}")

    def authorize_tool_execution(
        self,
        tool_name: str,
        *,
        is_write: bool,
    ) -> ToolAuthorizationDecision:
        """Gate tool execution according to persisted mode (NORMAL / DEGRADED_READ_ONLY / FULL_HALT)."""
        state = self.get_state()
        if state.mode == "NORMAL":
            return ToolAuthorizationDecision(
                tool_name=tool_name,
                is_write=is_write,
                mode=state.mode,
                allowed=True,
                route="autonomous",
                reason="Kill-switch in NORMAL mode; autonomous execution permitted.",
            )
        if state.mode == "DEGRADED_READ_ONLY":
            if is_write:
                return ToolAuthorizationDecision(
                    tool_name=tool_name,
                    is_write=True,
                    mode=state.mode,
                    allowed=False,
                    route="blocked_write_degraded_mode",
                    reason=f"Autonomous writes halted under DEGRADED_READ_ONLY ({state.reason}).",
                )
            return ToolAuthorizationDecision(
                tool_name=tool_name,
                is_write=False,
                mode=state.mode,
                allowed=True,
                route="read_only_fallback",
                reason="Safe read-only tool allowed under DEGRADED_READ_ONLY fallback.",
            )
        return ToolAuthorizationDecision(
            tool_name=tool_name,
            is_write=is_write,
            mode=state.mode,
            allowed=False,
            route="static_fallback",
            reason=f"All autonomous tools halted under FULL_HALT ({state.reason}).",
        )

    def get_audit_history(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT seq, prev_mode, new_mode, reason, actor, changed_at "
                "FROM killswitch_audit ORDER BY seq ASC"
            ).fetchall()
            return [dict(row) for row in rows]


# ---------------------------------------------------------------------------
# 5. End-to-End Deterministic Demonstration
# ---------------------------------------------------------------------------


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sdc_s18_") as tmpdir:
        tmp = Path(tmpdir)
        jsonl_path = tmp / "agent_spans.jsonl"
        db_path = tmp / "killswitch.sqlite3"
        report_path = tmp / "sev1_incident_report.json"

        clock = DeterministicClock(1_760_000_000.0)
        pipeline = AgentTelemetryPipeline(jsonl_path=jsonl_path, clock=clock)
        analyzer = AgentTelemetryAnalyzer(clock=clock)
        store = PersistentKillSwitchStore(db_path)

        # 1. Healthy window -> NORMAL (includes PII/secret to verify pre-export redaction)
        for i in range(6):
            clock.advance(2.0)
            pipeline.record_agent_step_span(
                run_id=f"run-ok-{i // 2}",
                tool_name="fetch_ticket" if i % 2 == 0 else "summarize_case",
                cost_usd=0.004,
                latency_ms=180.0 + i * 20.0,
                note=(
                    "Customer sara@company.sa mobile 0551234567 ID 1098765432 "
                    "IBAN SA0380000000608010167519 token sk-proj-AbCdEf1234567890"
                    if i == 0
                    else "Routine ticket lookup"
                ),
            )
        healthy_report = analyzer.analyze_spans(pipeline.get_finished_spans())
        store.apply_incident_report(healthy_report)
        assert healthy_report.severity == "HEALTHY"
        assert store.get_state().mode == "NORMAL"
        assert store.authorize_tool_execution("issue_refund", is_write=True).allowed is True

        # 2. Degraded SEV2 window -> DEGRADED_READ_ONLY (high p95 latency, writes blocked, reads allowed)
        pipeline.clear_memory_spans()
        for i in range(5):
            clock.advance(2.0)
            pipeline.record_agent_step_span(
                run_id=f"run-slow-{i}",
                tool_name="query_ledger",
                cost_usd=0.005,
                latency_ms=1950.0 if i == 4 else 650.0,
            )
        sev2_report = analyzer.analyze_spans(pipeline.get_finished_spans())
        store.apply_incident_report(sev2_report)
        assert sev2_report.severity == "SEV2"
        assert store.get_state().mode == "DEGRADED_READ_ONLY"
        assert store.authorize_tool_execution("issue_refund", is_write=True).allowed is False
        assert store.authorize_tool_execution("fetch_ticket", is_write=False).allowed is True

        # 3. SEV1 runaway oscillation + cost spike + injection surge -> FULL_HALT
        pipeline.clear_memory_spans()
        for tool in ("search_kb", "fetch_ticket", "search_kb", "fetch_ticket"):
            clock.advance(1.5)
            pipeline.record_agent_step_span(
                run_id="run-osc-1",
                tool_name=tool,
                cost_usd=0.18,
                latency_ms=340.0,
                injection_blocked=(tool == "fetch_ticket"),
            )
        sev1_report = analyzer.analyze_spans(pipeline.get_finished_spans())
        store.apply_incident_report(sev1_report)
        export_incident_report(sev1_report, report_path)
        assert sev1_report.severity == "SEV1"
        assert store.get_state().mode == "FULL_HALT"
        assert store.authorize_tool_execution("fetch_ticket", is_write=False).allowed is False

        # 4. Restart persistence verification via a brand-new PersistentKillSwitchStore instance
        restarted_store = PersistentKillSwitchStore(db_path)
        assert restarted_store.get_state().mode == "FULL_HALT"
        assert restarted_store.get_journal_mode() == "wal"

        # 5. Human-verified recovery back to NORMAL
        recovered = restarted_store.reset_mode(
            "NORMAL",
            operator_id="sre-oncall-04",
            reason="Root-cause prompt patch deployed and regression suite passed",
        )
        assert recovered.mode == "NORMAL"

        # Verify PII/secret redaction in JSONL export
        raw_jsonl = jsonl_path.read_text(encoding="utf-8")
        for forbidden in ("sara@company.sa", "0551234567", "1098765432", "SA0380000000608010167519", "sk-proj-"):
            assert forbidden not in raw_jsonl

        print(f"Healthy Window  : {healthy_report.severity} -> mode={healthy_report.recommended_mode}")
        print(
            f"SEV2 Window     : {sev2_report.severity} -> mode={sev2_report.recommended_mode} "
            f"(p95_ms={sev2_report.telemetry_snapshot.p95_latency_ms})"
        )
        print(
            f"SEV1 Incident   : {sev1_report.incident_id} | triggers={sev1_report.triggers} "
            f"| cost/min=${sev1_report.telemetry_snapshot.cost_per_min_usd:.3f}"
        )
        print(
            f"SQLite WAL Mode : {restarted_store.get_journal_mode()} "
            f"| audit_transitions={len(restarted_store.get_audit_history())} "
            f"| redactions={pipeline.redactor.redaction_count}"
        )
        print(f"Exported Report : {report_path.name} ({report_path.stat().st_size} bytes)")
        pipeline.shutdown()

    print("\nStation 18 checks passed: OTel GenAI tracing, anomaly detection & persistent WAL kill-switch verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
