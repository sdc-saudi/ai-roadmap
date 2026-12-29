#!/usr/bin/env python3
"""Station 13: OpenTelemetry GenAI Agent Tracing, Critical-Path Analysis & PII Redaction.

Production-grade agent observability and evaluation module implementing:
1. Real `opentelemetry-sdk` instrumentation (`TracerProvider`, `SimpleSpanProcessor`,
   `SpanExporter`, `trace.set_span_in_context`, real 32-hex `trace_id` / 16-hex `span_id`
   / `parent_span_id`, and OpenTelemetry GenAI Semantic Conventions `gen_ai.*`).
2. Deterministic injectable clock (`clock: Callable[[], float] = time.monotonic`) with
   explicit nanosecond `start_time` / `end_time` timestamps — zero blocking sleep delays.
3. Custom pre-export `PIIRedactingSpanProcessor` redacting hyphenated secrets
   (`sk-`, `sk-proj-`, `sk-ant-`, `ghp_`, `hf_`), Saudi National IDs, Saudi mobile
   numbers, Saudi IBANs, and email addresses using hex-safe boundaries that never corrupt
   32-hex `trace_id`s or 64-hex `SHA-256` hashes.
4. Structured JSONL / Langfuse-compatible `JsonlLangfuseExporter`.
5. Unified `TraceEvaluator` computing exact DAG `critical_path_ms` (across parallel tool
   branches vs naive duration summation), `tool_ok_rate`, `find_orphan_spans`,
   `tool_precision`, `tool_recall`, `step_efficiency`, and `numpy.percentile` `p50`/`p95`
   latency & cost distributions across multi-run batches.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import (
    Event,
    ReadableSpan,
    Span,
    SpanProcessor,
    TracerProvider,
)
from opentelemetry.sdk.trace.export import (
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.trace import SpanKind, Status, StatusCode
from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# 1. Hex-Safe Pre-Export PII & Secret Redaction
# ---------------------------------------------------------------------------

# Hex-safe boundaries prevent false positives inside 32-hex trace_ids or 64-hex SHA-256 hashes.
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
    """Redact API keys, Saudi IBAN/mobile/ID, and emails without corrupting hex digests."""
    total_hits = 0

    def _apply(pattern: re.Pattern[str], token: str, src: str) -> str:
        nonlocal total_hits
        cleaned, count = pattern.subn(token, src)
        total_hits += count
        return cleaned

    out = _apply(_SECRET_RE, "[REDACTED_SECRET]", text)
    out = _apply(_SAUDI_IBAN_RE, "[REDACTED_SA_IBAN]", out)
    out = _apply(_SAUDI_MOBILE_RE, "[REDACTED_SA_MOBILE]", out)
    out = _apply(_SAUDI_ID_RE, "[REDACTED_SA_ID]", out)
    out = _apply(_EMAIL_RE, "[REDACTED_EMAIL]", out)
    return out, total_hits


def _redact_attribute_value(value: Any) -> tuple[Any, int]:
    """Recursively redact strings inside OTel attribute scalars or sequences."""
    if isinstance(value, str):
        return redact_pii_and_secrets(value)
    if isinstance(value, tuple):
        items = []
        hits = 0
        for item in value:
            cleaned, count = _redact_attribute_value(item)
            items.append(cleaned)
            hits += count
        return tuple(items), hits
    if isinstance(value, list):
        items_list = []
        hits = 0
        for item in value:
            cleaned, count = _redact_attribute_value(item)
            items_list.append(cleaned)
            hits += count
        return items_list, hits
    return value, 0


class PIIRedactingSpanProcessor(SpanProcessor):
    """Custom OpenTelemetry SpanProcessor redacting PII & secrets before downstream export."""

    def __init__(self, next_processor: SpanProcessor) -> None:
        self._next_processor = next_processor
        self.redaction_count: int = 0

    def on_start(self, span: Span, parent_context: Any | None = None) -> None:
        self._next_processor.on_start(span, parent_context)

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
        self._next_processor.on_end(sanitized_span)

    def shutdown(self) -> None:
        self._next_processor.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._next_processor.force_flush(timeout_millis)


# ---------------------------------------------------------------------------
# 2. Deterministic Injectable Clock (Zero Blocking Delays)
# ---------------------------------------------------------------------------


class DeterministicClock:
    """Injectable monotonic clock (seconds) for reproducible nanosecond OTel timestamps."""

    def __init__(self, start_seconds: float = 1_700_000_000.0) -> None:
        self._now = float(start_seconds)

    def __call__(self) -> float:
        return self._now

    def advance_ms(self, delta_ms: float) -> float:
        if delta_ms < 0:
            raise ValueError("delta_ms must be non-negative")
        self._now += delta_ms / 1000.0
        return self._now

    def now_ns(self) -> int:
        return int(round(self._now * 1_000_000_000))


# ---------------------------------------------------------------------------
# 3. Pydantic Models & Structured JSONL / Langfuse-Compatible OTel Exporter
# ---------------------------------------------------------------------------


class SpanRecord(BaseModel):
    """Normalized Pydantic representation of an exported OpenTelemetry span."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    trace_id: str = Field(min_length=1)
    span_id: str = Field(min_length=1)
    parent_span_id: str | None = None
    name: str = Field(min_length=1)
    kind: Literal["agent", "llm", "tool"]
    start_ms: float = Field(ge=0.0)
    end_ms: float = Field(ge=0.0)
    duration_ms: float = Field(ge=0.0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    status: Literal["ok", "error"] = "ok"
    attributes: dict[str, Any] = Field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class TraceEvaluationReport(BaseModel):
    """Unified evaluation report combining trajectory, health, and critical-path metrics."""

    model_config = ConfigDict(extra="forbid")

    trace_id: str
    task_success: float = Field(ge=0.0, le=1.0)
    tool_precision: float = Field(ge=0.0, le=1.0)
    tool_recall: float = Field(ge=0.0, le=1.0)
    tool_ok_rate: float = Field(ge=0.0, le=1.0)
    step_efficiency: float = Field(ge=0.0, le=1.0)
    orphan_span_ids: list[str] = Field(default_factory=list)
    critical_path_ms: float = Field(ge=0.0)
    critical_path_spans: list[str] = Field(default_factory=list)
    naive_sum_ms: float = Field(ge=0.0)
    leaf_sum_ms: float = Field(ge=0.0)
    parallelism_speedup: float = Field(ge=1.0)
    total_input_tokens: int = Field(ge=0)
    total_output_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)


class BatchPercentileSummary(BaseModel):
    """NumPy-computed p50 / p95 summary across multiple traced agent runs."""

    model_config = ConfigDict(extra="forbid")

    run_count: int = Field(ge=1)
    critical_path_p50_ms: float = Field(ge=0.0)
    critical_path_p95_ms: float = Field(ge=0.0)
    naive_sum_p50_ms: float = Field(ge=0.0)
    naive_sum_p95_ms: float = Field(ge=0.0)
    tokens_p50: float = Field(ge=0.0)
    tokens_p95: float = Field(ge=0.0)
    mean_tool_ok_rate: float = Field(ge=0.0, le=1.0)
    mean_tool_precision: float = Field(ge=0.0, le=1.0)
    mean_step_efficiency: float = Field(ge=0.0, le=1.0)


def _infer_span_kind(attrs: Mapping[str, Any]) -> Literal["agent", "llm", "tool"]:
    explicit = attrs.get("agent.span.kind")
    if explicit in ("agent", "llm", "tool"):
        return explicit  # type: ignore[return-value]
    op = str(attrs.get("gen_ai.operation.name", ""))
    if op == "chat":
        return "llm"
    if op == "execute_tool":
        return "tool"
    return "agent"


class JsonlLangfuseExporter(SpanExporter):
    """OpenTelemetry SpanExporter emitting Pydantic SpanRecords and Langfuse JSONL observations."""

    def __init__(self, output_path: Path | None = None) -> None:
        self.output_path = output_path
        self.records: list[SpanRecord] = []
        self.langfuse_observations: list[dict[str, Any]] = []
        self._trace_epoch_ns: dict[str, int] = {}

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        lines: list[str] = []
        for span in spans:
            if span.context is None:
                continue
            trace_id = f"{span.context.trace_id:032x}"
            span_id = f"{span.context.span_id:016x}"
            parent_id = f"{span.parent.span_id:016x}" if span.parent is not None else None
            start_ns = span.start_time or 0
            end_ns = span.end_time or start_ns
            if trace_id not in self._trace_epoch_ns or start_ns < self._trace_epoch_ns[trace_id]:
                self._trace_epoch_ns[trace_id] = start_ns

            attrs = dict(span.attributes or {})
            kind = _infer_span_kind(attrs)
            in_tok = int(attrs.get("gen_ai.usage.input_tokens", 0))
            out_tok = int(attrs.get("gen_ai.usage.output_tokens", 0))
            status_str: Literal["ok", "error"] = (
                "error" if span.status.status_code == StatusCode.ERROR else "ok"
            )
            duration_ms = round(max(0.0, (end_ns - start_ns) / 1_000_000.0), 3)

            record = SpanRecord(
                trace_id=trace_id,
                span_id=span_id,
                parent_span_id=parent_id,
                name=span.name,
                kind=kind,
                start_ms=round(start_ns / 1_000_000.0, 3),
                end_ms=round(end_ns / 1_000_000.0, 3),
                duration_ms=duration_ms,
                input_tokens=in_tok,
                output_tokens=out_tok,
                status=status_str,
                attributes=attrs,
            )
            self.records.append(record)

            langfuse_obs: dict[str, Any] = {
                "id": span_id,
                "traceId": trace_id,
                "parentObservationId": parent_id,
                "type": "GENERATION" if kind == "llm" else "SPAN",
                "name": span.name,
                "startTimeNs": start_ns,
                "endTimeNs": end_ns,
                "durationMs": duration_ms,
                "level": "ERROR" if status_str == "error" else "DEFAULT",
                "model": attrs.get("gen_ai.request.model"),
                "usage": {
                    "input": in_tok,
                    "output": out_tok,
                    "total": in_tok + out_tok,
                },
                "metadata": attrs,
            }
            self.langfuse_observations.append(langfuse_obs)
            lines.append(json.dumps(langfuse_obs, ensure_ascii=False))

        if self.output_path is not None and lines:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            with self.output_path.open("a", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")

        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None

    def records_for_trace(self, trace_id: str) -> list[SpanRecord]:
        return [r for r in self.records if r.trace_id == trace_id]


# ---------------------------------------------------------------------------
# 4. Critical-Path DAG Engine & Unified TraceEvaluator
# ---------------------------------------------------------------------------


def find_orphan_spans(spans: Sequence[SpanRecord]) -> list[str]:
    """Return span_ids whose parent_span_id references a missing span within the trace."""
    known_ids = {s.span_id for s in spans}
    return [
        s.span_id
        for s in spans
        if s.parent_span_id is not None and s.parent_span_id not in known_ids
    ]


def _union_interval_coverage_ms(intervals: Sequence[tuple[float, float]]) -> float:
    """Compute total wall-clock time covered by the union of [start_ms, end_ms] intervals."""
    if not intervals:
        return 0.0
    ordered = sorted(intervals, key=lambda pair: (pair[0], pair[1]))
    cur_start, cur_end = ordered[0]
    total = 0.0
    for start, end in ordered[1:]:
        if start <= cur_end:
            cur_end = max(cur_end, end)
        else:
            total += max(0.0, cur_end - cur_start)
            cur_start, cur_end = start, end
    total += max(0.0, cur_end - cur_start)
    return total


def _longest_chain_among_siblings(
    siblings: Sequence[SpanRecord],
    weights: Mapping[str, float],
    paths: Mapping[str, list[str]],
) -> tuple[float, list[str]]:
    """Compute the longest sequential path over sibling spans where overlapping spans run in parallel.

    Two siblings `a` and `b` have a directed sequential edge `a -> b` iff `a.end_ms <= b.start_ms`
    (with 1e-6 tolerance). Overlapping siblings have NO edge between them so parallel branches
    contribute `max(branch_a, branch_b)` rather than `branch_a + branch_b`.
    """
    if not siblings:
        return 0.0, []
    ordered = sorted(siblings, key=lambda s: (s.start_ms, s.end_ms, s.span_id))
    n = len(ordered)
    dp_cost = [weights[s.span_id] for s in ordered]
    dp_prev: list[int | None] = [None] * n

    eps = 1e-6
    for i in range(n):
        for j in range(i + 1, n):
            if ordered[i].end_ms <= ordered[j].start_ms + eps:
                candidate = dp_cost[i] + weights[ordered[j].span_id]
                if candidate > dp_cost[j] + eps:
                    dp_cost[j] = candidate
                    dp_prev[j] = i

    best_idx = max(range(n), key=lambda idx: dp_cost[idx])
    chain_indices: list[int] = []
    cur: int | None = best_idx
    while cur is not None:
        chain_indices.append(cur)
        cur = dp_prev[cur]
    chain_indices.reverse()

    merged_names: list[str] = []
    for idx in chain_indices:
        merged_names.extend(paths[ordered[idx].span_id])
    return dp_cost[best_idx], merged_names


def compute_critical_path_ms(spans: Sequence[SpanRecord]) -> tuple[float, list[str]]:
    """Compute exact critical-path duration (ms) and critical span names across a span tree/DAG.

    For each span `u`:
    - Leaf span: `cp(u) = u.duration_ms`
    - Parent span: `cp(u) = self_overhead(u) + longest_sequential_chain(children(u))`,
      where `self_overhead(u) = max(0, u.duration_ms - union_coverage(children(u)))`.
    Parallel sibling spans overlap in `[start_ms, end_ms]` and therefore take `max(...)`
    rather than being overcounted by naive summation.
    """
    if not spans:
        return 0.0, []

    by_id: dict[str, SpanRecord] = {s.span_id: s for s in spans}
    children_map: dict[str, list[SpanRecord]] = {s.span_id: [] for s in spans}
    roots: list[SpanRecord] = []

    for span in spans:
        if span.parent_span_id is not None and span.parent_span_id in by_id:
            children_map[span.parent_span_id].append(span)
        else:
            roots.append(span)

    memo_weight: dict[str, float] = {}
    memo_path: dict[str, list[str]] = {}

    def _solve(span_id: str, visiting: set[str]) -> tuple[float, list[str]]:
        if span_id in memo_weight:
            return memo_weight[span_id], memo_path[span_id]
        if span_id in visiting:
            raise ValueError(f"Cycle detected in span hierarchy at {span_id}")
        visiting.add(span_id)
        node = by_id[span_id]
        kids = children_map[span_id]
        if not kids:
            memo_weight[span_id] = node.duration_ms
            memo_path[span_id] = [node.name]
            visiting.remove(span_id)
            return memo_weight[span_id], memo_path[span_id]

        for kid in kids:
            _solve(kid.span_id, visiting)

        chain_ms, chain_names = _longest_chain_among_siblings(kids, memo_weight, memo_path)
        clamped_intervals = [
            (max(node.start_ms, k.start_ms), min(node.end_ms, k.end_ms))
            for k in kids
            if min(node.end_ms, k.end_ms) > max(node.start_ms, k.start_ms)
        ]
        covered_ms = _union_interval_coverage_ms(clamped_intervals)
        self_overhead_ms = max(0.0, node.duration_ms - covered_ms)
        total_ms = self_overhead_ms + chain_ms

        memo_weight[span_id] = total_ms
        memo_path[span_id] = [node.name, *chain_names]
        visiting.remove(span_id)
        return total_ms, memo_path[span_id]

    for root in roots:
        _solve(root.span_id, set())

    total_cp, cp_names = _longest_chain_among_siblings(roots, memo_weight, memo_path)
    return round(total_cp, 3), cp_names


class TraceEvaluator:
    """Unified evaluator for OpenTelemetry agent traces and multi-run percentile rollups."""

    @staticmethod
    def evaluate_trace(
        spans: Sequence[SpanRecord],
        expected_tools: set[str],
        task_succeeded: bool,
        optimal_steps: int,
    ) -> TraceEvaluationReport:
        if not spans:
            raise ValueError("Cannot evaluate an empty trace.")

        tool_spans = [s for s in spans if s.kind == "tool"]
        called_tool_names = [s.name for s in tool_spans]
        unique_called = set(called_tool_names)
        tp = len(unique_called & expected_tools)

        precision = (
            tp / len(called_tool_names)
            if called_tool_names
            else (1.0 if not expected_tools else 0.0)
        )
        recall = tp / len(expected_tools) if expected_tools else 1.0
        tool_ok_rate = (
            sum(1 for s in tool_spans if s.status == "ok") / len(tool_spans)
            if tool_spans
            else 1.0
        )

        llm_steps = sum(1 for s in spans if s.kind == "llm")
        efficiency = min(1.0, optimal_steps / llm_steps) if llm_steps > 0 else 0.0

        orphans = find_orphan_spans(spans)
        cp_ms, cp_spans = compute_critical_path_ms(spans)

        parent_ids = {s.parent_span_id for s in spans if s.parent_span_id is not None}
        leaf_spans = [s for s in spans if s.span_id not in parent_ids]
        leaf_sum_ms = round(sum(s.duration_ms for s in leaf_spans), 3)
        naive_sum_ms = round(sum(s.duration_ms for s in spans), 3)
        speedup = round(max(1.0, leaf_sum_ms / cp_ms), 3) if cp_ms > 0 else 1.0

        total_in = sum(s.input_tokens for s in spans)
        total_out = sum(s.output_tokens for s in spans)

        return TraceEvaluationReport(
            trace_id=spans[0].trace_id,
            task_success=1.0 if task_succeeded else 0.0,
            tool_precision=round(precision, 3),
            tool_recall=round(recall, 3),
            tool_ok_rate=round(tool_ok_rate, 3),
            step_efficiency=round(efficiency, 3),
            orphan_span_ids=orphans,
            critical_path_ms=cp_ms,
            critical_path_spans=cp_spans,
            naive_sum_ms=naive_sum_ms,
            leaf_sum_ms=leaf_sum_ms,
            parallelism_speedup=speedup,
            total_input_tokens=total_in,
            total_output_tokens=total_out,
            total_tokens=total_in + total_out,
        )

    @staticmethod
    def summarize_batch(reports: Sequence[TraceEvaluationReport]) -> BatchPercentileSummary:
        if not reports:
            raise ValueError("Cannot summarize an empty list of trace reports.")
        cp_arr = np.array([r.critical_path_ms for r in reports], dtype=float)
        naive_arr = np.array([r.naive_sum_ms for r in reports], dtype=float)
        tok_arr = np.array([r.total_tokens for r in reports], dtype=float)

        return BatchPercentileSummary(
            run_count=len(reports),
            critical_path_p50_ms=round(float(np.percentile(cp_arr, 50)), 3),
            critical_path_p95_ms=round(float(np.percentile(cp_arr, 95)), 3),
            naive_sum_p50_ms=round(float(np.percentile(naive_arr, 50)), 3),
            naive_sum_p95_ms=round(float(np.percentile(naive_arr, 95)), 3),
            tokens_p50=round(float(np.percentile(tok_arr, 50)), 1),
            tokens_p95=round(float(np.percentile(tok_arr, 95)), 1),
            mean_tool_ok_rate=round(float(np.mean([r.tool_ok_rate for r in reports])), 3),
            mean_tool_precision=round(float(np.mean([r.tool_precision for r in reports])), 3),
            mean_step_efficiency=round(float(np.mean([r.step_efficiency for r in reports])), 3),
        )


# ---------------------------------------------------------------------------
# 5. Real OpenTelemetry Multi-Step & Parallel-Tool Agent Instrumentation
# ---------------------------------------------------------------------------


class OTelAgentTracerHarness:
    """Instruments multi-step & parallel-tool agent runs using real opentelemetry-sdk."""

    def __init__(
        self,
        *,
        service_name: str = "sdc-agent-observability",
        model_name: str = "gpt-4.1-mini",
        jsonl_path: Path | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.model_name = model_name
        self.clock = clock
        self.exporter = JsonlLangfuseExporter(output_path=jsonl_path)
        self.pii_processor = PIIRedactingSpanProcessor(SimpleSpanProcessor(self.exporter))
        self.provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
        self.provider.add_span_processor(self.pii_processor)
        self.tracer = self.provider.get_tracer("sdc.t05.s13.agent_tracer", "1.0.0")

    def _clock_ns(self) -> int:
        return int(round(self.clock() * 1_000_000_000))

    def _emit_timed_span(
        self,
        *,
        name: str,
        kind: Literal["agent", "llm", "tool"],
        start_ns: int,
        end_ns: int,
        parent_span: Span | None = None,
        attributes: dict[str, Any] | None = None,
        status_ok: bool = True,
        error_message: str | None = None,
    ) -> Span:
        ctx = trace.set_span_in_context(parent_span) if parent_span is not None else None
        otel_kind = SpanKind.CLIENT if kind in ("llm", "tool") else SpanKind.INTERNAL
        merged_attrs: dict[str, Any] = {
            "agent.span.kind": kind,
            "gen_ai.system": "openai",
            "gen_ai.request.model": self.model_name,
            "gen_ai.agent.name": "ops-triage-agent",
            "gen_ai.operation.name": (
                "chat" if kind == "llm" else ("execute_tool" if kind == "tool" else "invoke_agent")
            ),
        }
        if kind == "tool":
            merged_attrs["gen_ai.tool.name"] = name
        if attributes:
            merged_attrs.update(attributes)

        span = self.tracer.start_span(
            name=name,
            context=ctx,
            kind=otel_kind,
            attributes=merged_attrs,
            start_time=start_ns,
        )
        if not status_ok:
            span.set_status(Status(StatusCode.ERROR, error_message or "Tool execution failed"))
        else:
            span.set_status(Status(StatusCode.OK))
        span.end(end_time=end_ns)
        return span

    def run_parallel_clean_trace(
        self,
        *,
        user_input: str = (
            "Order ORD-202 delayed for customer ID 1045678912, phone +966501234567, "
            "email ops.lead@example.sa, IBAN SA0380000000608010167519."
        ),
        request_sha256: str = "a1b2c3d4e5f61045678912a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6012345",
        scale_factor: float = 1.0,
    ) -> str:
        """Emit a clean agent run with 3 parallel read tools (get_order, search_kb, check_inventory)."""
        t0 = self._clock_ns()
        ms = lambda v: int(round(v * scale_factor * 1_000_000))  # noqa: E731

        # Root agent span covers full wall-clock window [0, 665ms * scale]
        root_start = t0
        root_end = t0 + ms(665.0)
        root = self.tracer.start_span(
            name="agent.run",
            kind=SpanKind.INTERNAL,
            attributes={
                "agent.span.kind": "agent",
                "gen_ai.system": "openai",
                "gen_ai.request.model": self.model_name,
                "gen_ai.agent.name": "ops-triage-agent",
                "gen_ai.operation.name": "invoke_agent",
                "agent.user.input": user_input,
                "agent.request.sha256": request_sha256,
            },
            start_time=root_start,
        )

        # Step 1: LLM planning [10ms, 250ms] -> 240ms
        self._emit_timed_span(
            name="llm.plan_1",
            kind="llm",
            start_ns=t0 + ms(10.0),
            end_ns=t0 + ms(250.0),
            parent_span=root,
            attributes={
                "gen_ai.usage.input_tokens": 310,
                "gen_ai.usage.output_tokens": 110,
            },
        )

        # Step 2: Parallel tool batch container [250ms, 390ms] -> 140ms wall-clock
        # Contains 3 concurrent tools: get_order (60ms), search_kb (140ms), check_inventory (90ms)
        # Naive leaf sum of tools = 290ms, exact critical path of batch = max(60, 140, 90) = 140ms!
        batch_span = self.tracer.start_span(
            name="agent.parallel_tools",
            context=trace.set_span_in_context(root),
            kind=SpanKind.INTERNAL,
            attributes={
                "agent.span.kind": "agent",
                "gen_ai.operation.name": "invoke_agent",
                "gen_ai.agent.name": "ops-triage-agent",
            },
            start_time=t0 + ms(250.0),
        )
        self._emit_timed_span(
            name="get_order",
            kind="tool",
            start_ns=t0 + ms(250.0),
            end_ns=t0 + ms(310.0),
            parent_span=batch_span,
            attributes={"agent.tool.args": '{"order_id": "ORD-202"}'},
        )
        self._emit_timed_span(
            name="search_kb",
            kind="tool",
            start_ns=t0 + ms(250.0),
            end_ns=t0 + ms(390.0),
            parent_span=batch_span,
            attributes={"agent.tool.args": '{"topic": "sla"}'},
        )
        self._emit_timed_span(
            name="check_inventory",
            kind="tool",
            start_ns=t0 + ms(255.0),
            end_ns=t0 + ms(345.0),
            parent_span=batch_span,
            attributes={"agent.tool.args": '{"sku": "SKU-900"}'},
        )
        batch_span.set_status(Status(StatusCode.OK))
        batch_span.end(end_time=t0 + ms(390.0))

        # Step 3: LLM synthesis [390ms, 600ms] -> 210ms
        self._emit_timed_span(
            name="llm.plan_2",
            kind="llm",
            start_ns=t0 + ms(390.0),
            end_ns=t0 + ms(600.0),
            parent_span=root,
            attributes={
                "gen_ai.usage.input_tokens": 280,
                "gen_ai.usage.output_tokens": 100,
            },
        )

        # Step 4: Final write tool [600ms, 660ms] -> 60ms
        self._emit_timed_span(
            name="create_ticket",
            kind="tool",
            start_ns=t0 + ms(600.0),
            end_ns=t0 + ms(660.0),
            parent_span=root,
            attributes={
                "agent.tool.args": '{"severity": "SEV2", "auth_hint": "sk-proj-secretValue1234567890"}',
            },
        )

        root.set_status(Status(StatusCode.OK))
        root.end(end_time=root_end)

        if isinstance(self.clock, DeterministicClock):
            self.clock.advance_ms(700.0 * scale_factor)

        return f"{root.get_span_context().trace_id:032x}"

    def run_noisy_trace(self, *, scale_factor: float = 1.0) -> str:
        """Emit a noisy sequential run with a failing wrong tool call and extra LLM step."""
        t0 = self._clock_ns()
        ms = lambda v: int(round(v * scale_factor * 1_000_000))  # noqa: E731

        root = self.tracer.start_span(
            name="agent.run",
            kind=SpanKind.INTERNAL,
            attributes={
                "agent.span.kind": "agent",
                "gen_ai.system": "openai",
                "gen_ai.request.model": self.model_name,
                "gen_ai.agent.name": "ops-triage-agent",
                "gen_ai.operation.name": "invoke_agent",
                "agent.user.input": "Investigate ORD-202 with key ghp_1234567890abcdefghij123456",
            },
            start_time=t0,
        )

        self._emit_timed_span(
            name="llm.plan_1",
            kind="llm",
            start_ns=t0 + ms(10.0),
            end_ns=t0 + ms(270.0),
            parent_span=root,
            attributes={"gen_ai.usage.input_tokens": 360, "gen_ai.usage.output_tokens": 140},
        )
        self._emit_timed_span(
            name="wrong_weather_tool",
            kind="tool",
            start_ns=t0 + ms(270.0),
            end_ns=t0 + ms(350.0),
            parent_span=root,
            status_ok=False,
            error_message="404 weather endpoint irrelevant to SLA ticket",
        )
        self._emit_timed_span(
            name="llm.plan_2",
            kind="llm",
            start_ns=t0 + ms(350.0),
            end_ns=t0 + ms(600.0),
            parent_span=root,
            attributes={"gen_ai.usage.input_tokens": 350, "gen_ai.usage.output_tokens": 140},
        )
        self._emit_timed_span(
            name="search_kb",
            kind="tool",
            start_ns=t0 + ms(600.0),
            end_ns=t0 + ms(645.0),
            parent_span=root,
        )
        self._emit_timed_span(
            name="llm.plan_3",
            kind="llm",
            start_ns=t0 + ms(645.0),
            end_ns=t0 + ms(875.0),
            parent_span=root,
            attributes={"gen_ai.usage.input_tokens": 340, "gen_ai.usage.output_tokens": 120},
        )
        self._emit_timed_span(
            name="create_ticket",
            kind="tool",
            start_ns=t0 + ms(875.0),
            end_ns=t0 + ms(935.0),
            parent_span=root,
        )

        root.set_status(Status(StatusCode.OK))
        root.end(end_time=t0 + ms(950.0))

        if isinstance(self.clock, DeterministicClock):
            self.clock.advance_ms(1000.0 * scale_factor)

        return f"{root.get_span_context().trace_id:032x}"


def main() -> int:
    clock = DeterministicClock()
    harness = OTelAgentTracerHarness(clock=clock)

    clean_trace_id = harness.run_parallel_clean_trace()
    noisy_trace_id = harness.run_noisy_trace()

    clean_spans = harness.exporter.records_for_trace(clean_trace_id)
    noisy_spans = harness.exporter.records_for_trace(noisy_trace_id)

    clean_report = TraceEvaluator.evaluate_trace(
        clean_spans,
        expected_tools={"get_order", "search_kb", "check_inventory", "create_ticket"},
        task_succeeded=True,
        optimal_steps=2,
    )
    noisy_report = TraceEvaluator.evaluate_trace(
        noisy_spans,
        expected_tools={"search_kb", "create_ticket"},
        task_succeeded=True,
        optimal_steps=2,
    )

    # Batch run across latency scales for NumPy p50 / p95 summary
    batch_reports: list[TraceEvaluationReport] = [clean_report]
    for scale in (0.95, 1.05, 1.15, 1.40):
        tid = harness.run_parallel_clean_trace(scale_factor=scale)
        batch_reports.append(
            TraceEvaluator.evaluate_trace(
                harness.exporter.records_for_trace(tid),
                expected_tools={"get_order", "search_kb", "check_inventory", "create_ticket"},
                task_succeeded=True,
                optimal_steps=2,
            )
        )
    summary = TraceEvaluator.summarize_batch(batch_reports)

    print(
        f"Clean Parallel Run ({clean_trace_id[:12]}...): "
        f"critical_path_ms={clean_report.critical_path_ms} vs leaf_sum_ms={clean_report.leaf_sum_ms} "
        f"(speedup={clean_report.parallelism_speedup}x) | tool_ok_rate={clean_report.tool_ok_rate} "
        f"| precision={clean_report.tool_precision} | efficiency={clean_report.step_efficiency}"
    )
    print(
        f"Noisy Serial Run   ({noisy_trace_id[:12]}...): "
        f"critical_path_ms={noisy_report.critical_path_ms} | tool_ok_rate={noisy_report.tool_ok_rate} "
        f"| precision={noisy_report.tool_precision} | efficiency={noisy_report.step_efficiency}"
    )
    print("Batch p50/p95 Summary:", summary.model_dump())
    print("Total PII/Secret Redactions Before Export:", harness.pii_processor.redaction_count)

    assert clean_report.critical_path_ms == 665.0
    assert clean_report.leaf_sum_ms > clean_report.critical_path_ms
    assert clean_report.tool_ok_rate == 1.0
    assert noisy_report.tool_ok_rate == 0.667
    assert noisy_report.tool_precision < clean_report.tool_precision
    assert noisy_report.step_efficiency < clean_report.step_efficiency
    assert harness.pii_processor.redaction_count >= 6
    print("\nStation 13 checks passed: OTel GenAI tracing, DAG critical path, PII redaction & p50/p95 verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
