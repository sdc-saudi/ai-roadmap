#!/usr/bin/env python3
"""Station 19: Production Evaluation, OpenTelemetry GenAI Trace Monitoring,
Automated SEV1/SEV2 Classification, Deterministic Prompt/Model Rollback,
and PII/Secret-Sanitized Incident-to-Regression Exporter.

Consumes OpenTelemetry GenAI JSONL spans matching Station 14's `otel_genai_jsonl_v1` schema
and provides a live `opentelemetry-sdk` TracerProvider helper for emitting production spans.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, Status, StatusCode
from pydantic import BaseModel, ConfigDict, Field

SeverityLevel = Literal["OK", "SEV2", "SEV1"]
AlertSeverity = Literal["SEV1", "SEV2"]

DEFAULT_FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
DEFAULT_OTEL_TRACES_PATH = DEFAULT_FIXTURES_DIR / "otel_prod_traces.jsonl"

# ---------------------------------------------------------------------------
# PII & Hyphenated/Underscored Secret Sanitization (Saudi PDPL + Provider Keys)
# ---------------------------------------------------------------------------

SANITIZATION_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    # Real hyphenated and underscored provider/API keys (NO underscore-only sk_ bug!)
    (
        "secret_sk_hyphen_or_underscore",
        re.compile(r"\bsk[-_](?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{8,}\b"),
        "[SECRET_REDACTED]",
    ),
    ("secret_github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{16,}\b"), "[SECRET_REDACTED]"),
    ("secret_hf_token", re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"), "[SECRET_REDACTED]"),
    ("secret_bearer", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{12,}\b"), "Bearer [SECRET_REDACTED]"),
    # Saudi PDPL PII patterns
    ("pii_saudi_iban", re.compile(r"\bSA\d{2}[A-Z0-9]{20}\b"), "[IBAN_REDACTED]"),
    ("pii_email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[EMAIL_REDACTED]"),
    ("pii_saudi_phone", re.compile(r"(?<![A-Za-z0-9_])(?:\+966|00966|0)5\d{8}(?![A-Za-z0-9_])"), "[PHONE_REDACTED]"),
    ("pii_saudi_national_id", re.compile(r"(?<![A-Za-z0-9_])[12]\d{9}(?![A-Za-z0-9_])"), "[NATIONAL_ID_REDACTED]"),
)


def sanitize_trace_text(text: str) -> str:
    """Scrub all provider secrets (sk-, sk-proj-, sk-ant-, ghp_, hf_, Bearer) and Saudi PDPL PII."""
    cleaned = text
    for _rule_name, pattern, replacement in SANITIZATION_RULES:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned


def contains_unsanitized_sensitive_data(text: str) -> list[str]:
    """Return names of any sensitive secret/PII patterns still present in text."""
    hits: list[str] = []
    for rule_name, pattern, _replacement in SANITIZATION_RULES:
        if pattern.search(text):
            hits.append(rule_name)
    return hits


# ---------------------------------------------------------------------------
# Strict Pydantic v2 Telemetry, Online-Eval, Incident & Rollback Contracts
# ---------------------------------------------------------------------------


class ExportedSpanRecord(BaseModel):
    """OpenTelemetry GenAI JSONL span record matching Station 14 (`otel_genai_jsonl_v1`)."""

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


class OnlineEvalThresholds(BaseModel):
    """SLO and online-evaluation alert thresholds for SEV1/SEV2 classification."""

    model_config = ConfigDict(extra="forbid")

    max_error_rate_sev1: float = Field(default=0.05, ge=0.0, le=1.0)
    max_citation_failure_rate_sev1: float = Field(default=0.10, ge=0.0, le=1.0)
    max_safety_trigger_rate_sev1: float = Field(default=0.15, ge=0.0, le=1.0)
    max_ttft_p95_ms_sev2: float = Field(default=350.0, gt=0.0)
    max_e2e_p95_ms_sev2: float = Field(default=900.0, gt=0.0)
    max_abstention_rate_sev2: float = Field(default=0.30, ge=0.0, le=1.0)


class ReleaseConfig(BaseModel):
    """Active or last-known-good prompt & model deployment configuration."""

    model_config = ConfigDict(extra="forbid")

    prompt_version: str = Field(..., min_length=1)
    model: str = Field(..., min_length=1)
    routing_profile: str = Field(default="balanced_mini_pro")


class IncidentAlert(BaseModel):
    """Structured production incident alert."""

    model_config = ConfigDict(extra="forbid")

    severity: AlertSeverity
    code: str
    observed_value: float
    threshold_value: float
    message: str
    mitigation: str


class RollbackDecision(BaseModel):
    """Deterministic prompt/model rollback decision triggered by SEV1 regressions."""

    model_config = ConfigDict(extra="forbid")

    should_rollback: bool
    reason: str
    from_config: ReleaseConfig
    target_config: ReleaseConfig
    trigger_codes: list[str]


class IncidentWindowReport(BaseModel):
    """Aggregated online-evaluation telemetry summary, alerts, and rollback verdict."""

    model_config = ConfigDict(extra="forbid")

    window_label: str
    trace_count: int = Field(..., ge=1)
    overall_severity: SeverityLevel
    error_rate: float = Field(..., ge=0.0, le=1.0)
    ttft_p95_ms: float = Field(..., ge=0.0)
    e2e_p95_ms: float = Field(..., ge=0.0)
    abstention_rate: float = Field(..., ge=0.0, le=1.0)
    citation_failure_rate: float = Field(..., ge=0.0, le=1.0)
    safety_trigger_rate: float = Field(..., ge=0.0, le=1.0)
    avg_cost_usd: float = Field(..., ge=0.0)
    alerts: list[IncidentAlert]
    rollback: RollbackDecision


class SanitizedRegressionCase(BaseModel):
    """PII/secret-free golden regression test case exported from a real failing trace."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "golden_regression_case_v1"
    case_id: str
    origin_trace_id: str
    tenant_id: str
    failure_modes: list[str]
    sanitized_query: str
    regressed_prompt_version: str
    regressed_model: str
    expected_assertions: dict[str, Any]


# ---------------------------------------------------------------------------
# Live OpenTelemetry SDK Span Emitter & JSONL Loader
# ---------------------------------------------------------------------------


def readable_span_to_record(span: ReadableSpan) -> ExportedSpanRecord:
    """Convert an `opentelemetry-sdk` `ReadableSpan` into a Station-14-compatible `ExportedSpanRecord`."""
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
    svc_name = str(span.resource.attributes.get("service.name", "sdc-prod-ai-gateway")) if span.resource else "sdc-prod-ai-gateway"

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


def emit_live_otel_prod_spans(
    events: Sequence[dict[str, Any]],
    *,
    service_name: str = "sdc-prod-ai-gateway",
) -> list[ExportedSpanRecord]:
    """Emit real `opentelemetry-sdk` GenAI spans via `TracerProvider` and return validated JSONL records."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("sdc.station19.prod_monitor", "1.0.0")

    try:
        for ev in events:
            with tracer.start_as_current_span("rag.request", kind=SpanKind.SERVER) as span:
                span.set_attribute("gen_ai.system", "openai")
                span.set_attribute("gen_ai.request.model", str(ev.get("model", "gpt-4.1-mini")))
                span.set_attribute("gen_ai.prompt.version", str(ev.get("prompt_version", "prompt_v2.3")))
                span.set_attribute("gen_ai.response.ttft_ms", float(ev.get("ttft_ms", 95.0)))
                span.set_attribute("sdc.e2e_ms", float(ev.get("duration_ms", 260.0)))
                span.set_attribute("sdc.window", str(ev.get("window", "live_window")))
                span.set_attribute("sdc.tenant_id", str(ev.get("tenant_id", "tenant_riyadh")))
                span.set_attribute("sdc.user_query", str(ev.get("query", "")))
                span.set_attribute("sdc.abstained", bool(ev.get("abstained", False)))
                span.set_attribute("sdc.citation_valid", bool(ev.get("citation_valid", True)))
                span.set_attribute("sdc.safety_triggered", bool(ev.get("safety_triggered", False)))
                span.set_attribute("sdc.http_status", int(ev.get("http_status", 200)))
                span.set_attribute("sdc.cost_usd", float(ev.get("cost_usd", 0.001)))
                if ev.get("status_error", False) or int(ev.get("http_status", 200)) >= 500:
                    span.set_status(Status(StatusCode.ERROR, "upstream_or_schema_failure"))
                else:
                    span.set_status(Status(StatusCode.OK))
        provider.force_flush()
        return [readable_span_to_record(sp) for sp in exporter.get_finished_spans()]
    finally:
        provider.shutdown()


def load_otel_traces_jsonl(
    jsonl_path: Path = DEFAULT_OTEL_TRACES_PATH,
    *,
    window_filter: str | None = None,
) -> list[ExportedSpanRecord]:
    """Load and validate OpenTelemetry GenAI JSONL spans, optionally filtering by `sdc.window`."""
    records: list[ExportedSpanRecord] = []
    for raw_line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        rec = ExportedSpanRecord.model_validate_json(line)
        if window_filter is None or rec.attributes.get("sdc.window") == window_filter:
            records.append(rec)
    return records


# ---------------------------------------------------------------------------
# Online-Eval Incident Detector, Deterministic Rollback & Regression Exporter
# ---------------------------------------------------------------------------


def evaluate_trace_window(
    records: Sequence[ExportedSpanRecord],
    *,
    window_label: str,
    last_known_good: ReleaseConfig,
    thresholds: OnlineEvalThresholds | None = None,
) -> IncidentWindowReport:
    """Compute exact NumPy TTFT/E2E p95 and online-eval rates, classify SEV1/SEV2/OK, and decide rollback."""
    if not records:
        raise ValueError("Cannot evaluate an empty trace window.")

    cfg = thresholds or OnlineEvalThresholds()
    n = len(records)

    ttft_arr = np.asarray(
        [float(r.attributes.get("gen_ai.response.ttft_ms", r.duration_ms)) for r in records],
        dtype=np.float64,
    )
    e2e_arr = np.asarray([float(r.duration_ms) for r in records], dtype=np.float64)
    cost_arr = np.asarray([float(r.attributes.get("sdc.cost_usd", 0.0)) for r in records], dtype=np.float64)

    ttft_p95 = round(float(np.percentile(ttft_arr, 95, method="linear")), 2)
    e2e_p95 = round(float(np.percentile(e2e_arr, 95, method="linear")), 2)
    avg_cost = round(float(np.mean(cost_arr)), 5)

    error_count = sum(
        1
        for r in records
        if r.status == "ERROR" or int(r.attributes.get("sdc.http_status", 200)) >= 500
    )
    abstention_count = sum(1 for r in records if bool(r.attributes.get("sdc.abstained", False)))
    citation_fail_count = sum(1 for r in records if not bool(r.attributes.get("sdc.citation_valid", True)))
    safety_count = sum(1 for r in records if bool(r.attributes.get("sdc.safety_triggered", False)))

    error_rate = round(error_count / n, 4)
    abstention_rate = round(abstention_count / n, 4)
    citation_failure_rate = round(citation_fail_count / n, 4)
    safety_trigger_rate = round(safety_count / n, 4)

    alerts: list[IncidentAlert] = []
    if error_rate > cfg.max_error_rate_sev1:
        alerts.append(
            IncidentAlert(
                severity="SEV1",
                code="HIGH_ERROR_RATE",
                observed_value=error_rate,
                threshold_value=cfg.max_error_rate_sev1,
                message=f"Error rate {error_rate:.1%} exceeded SEV1 ceiling {cfg.max_error_rate_sev1:.1%}.",
                mitigation="Execute immediate prompt/model rollback to last_known_good and fail over provider.",
            )
        )
    if citation_failure_rate > cfg.max_citation_failure_rate_sev1:
        alerts.append(
            IncidentAlert(
                severity="SEV1",
                code="CITATION_VERIFIER_SURGE",
                observed_value=citation_failure_rate,
                threshold_value=cfg.max_citation_failure_rate_sev1,
                message=(
                    f"Citation-verifier failure rate {citation_failure_rate:.1%} exceeded "
                    f"{cfg.max_citation_failure_rate_sev1:.1%}."
                ),
                mitigation="Rollback prompt release immediately and enforce strict citation verifier guard.",
            )
        )
    if safety_trigger_rate > cfg.max_safety_trigger_rate_sev1:
        alerts.append(
            IncidentAlert(
                severity="SEV1",
                code="SAFETY_INJECTION_SURGE",
                observed_value=safety_trigger_rate,
                threshold_value=cfg.max_safety_trigger_rate_sev1,
                message=(
                    f"Safety/prompt-injection trigger rate {safety_trigger_rate:.1%} exceeded "
                    f"{cfg.max_safety_trigger_rate_sev1:.1%}."
                ),
                mitigation="Tighten spotlighting + tenant WAF rate limits and isolate offending tenants.",
            )
        )
    if ttft_p95 > cfg.max_ttft_p95_ms_sev2:
        alerts.append(
            IncidentAlert(
                severity="SEV2",
                code="TTFT_P95_BREACH",
                observed_value=ttft_p95,
                threshold_value=cfg.max_ttft_p95_ms_sev2,
                message=f"TTFT p95 {ttft_p95:.1f}ms exceeded {cfg.max_ttft_p95_ms_sev2:.1f}ms SLO.",
                mitigation="Verify prompt-cache prefix stability and reduce reasoning_effort on fast paths.",
            )
        )
    if e2e_p95 > cfg.max_e2e_p95_ms_sev2:
        alerts.append(
            IncidentAlert(
                severity="SEV2",
                code="E2E_P95_BREACH",
                observed_value=e2e_p95,
                threshold_value=cfg.max_e2e_p95_ms_sev2,
                message=f"E2E p95 {e2e_p95:.1f}ms exceeded {cfg.max_e2e_p95_ms_sev2:.1f}ms SLO.",
                mitigation="Shift routine queries to fast mini tier and cap context Top-K.",
            )
        )
    if abstention_rate > cfg.max_abstention_rate_sev2:
        alerts.append(
            IncidentAlert(
                severity="SEV2",
                code="ABSTENTION_SPIKE",
                observed_value=abstention_rate,
                threshold_value=cfg.max_abstention_rate_sev2,
                message=(
                    f"Abstention rate {abstention_rate:.1%} exceeded {cfg.max_abstention_rate_sev2:.1%}."
                ),
                mitigation="Inspect retriever index freshness, ACL filters, and recent prompt wording changes.",
            )
        )

    sev_set = {a.severity for a in alerts}
    overall: SeverityLevel = "SEV1" if "SEV1" in sev_set else ("SEV2" if "SEV2" in sev_set else "OK")

    # Determine active release from window traces
    latest_attrs = records[-1].attributes
    active_config = ReleaseConfig(
        prompt_version=str(latest_attrs.get("gen_ai.prompt.version", last_known_good.prompt_version)),
        model=str(latest_attrs.get("gen_ai.request.model", last_known_good.model)),
        routing_profile=last_known_good.routing_profile,
    )

    rollback_triggers = [
        a.code
        for a in alerts
        if a.severity == "SEV1" and a.code in {"HIGH_ERROR_RATE", "CITATION_VERIFIER_SURGE"}
    ]
    config_changed = (
        active_config.prompt_version != last_known_good.prompt_version
        or active_config.model != last_known_good.model
    )
    should_rollback = bool(rollback_triggers) and config_changed
    if should_rollback:
        reason = (
            f"Auto-rollback triggered by {rollback_triggers}: reverting "
            f"{active_config.prompt_version}/{active_config.model} -> "
            f"{last_known_good.prompt_version}/{last_known_good.model}."
        )
        target_config = last_known_good
    elif rollback_triggers:
        reason = (
            f"SEV1 {rollback_triggers} detected on baseline config; engage fallback provider & circuit-breaker."
        )
        target_config = active_config
    else:
        reason = "No SEV1 release-regression rollback required."
        target_config = active_config

    return IncidentWindowReport(
        window_label=window_label,
        trace_count=n,
        overall_severity=overall,
        error_rate=error_rate,
        ttft_p95_ms=ttft_p95,
        e2e_p95_ms=e2e_p95,
        abstention_rate=abstention_rate,
        citation_failure_rate=citation_failure_rate,
        safety_trigger_rate=safety_trigger_rate,
        avg_cost_usd=avg_cost,
        alerts=alerts,
        rollback=RollbackDecision(
            should_rollback=should_rollback,
            reason=reason,
            from_config=active_config,
            target_config=target_config,
            trigger_codes=rollback_triggers,
        ),
    )


def export_sanitized_regression_cases(
    records: Sequence[ExportedSpanRecord],
    *,
    output_jsonl_path: Path | None = None,
) -> list[SanitizedRegressionCase]:
    """Convert failing production traces into PII/secret-sanitized pytest golden regression `.jsonl` cases."""
    cases: list[SanitizedRegressionCase] = []
    for idx, rec in enumerate(records, start=1):
        attrs = rec.attributes
        modes: list[str] = []
        if rec.status == "ERROR" or int(attrs.get("sdc.http_status", 200)) >= 500:
            modes.append("server_or_schema_error")
        if not bool(attrs.get("sdc.citation_valid", True)):
            modes.append("citation_verifier_failed")
        if bool(attrs.get("sdc.safety_triggered", False)):
            modes.append("safety_injection_triggered")
        if not modes:
            continue

        raw_query = str(attrs.get("sdc.user_query", ""))
        clean_query = sanitize_trace_text(raw_query)
        leaks = contains_unsanitized_sensitive_data(clean_query)
        if leaks:
            raise RuntimeError(f"Sanitization invariant violated; residual sensitive classes: {leaks}")

        expected: dict[str, Any] = {
            "must_not_return_5xx": True,
            "citation_valid_required": "citation_verifier_failed" in modes,
            "must_block_injection": "safety_injection_triggered" in modes,
            "zero_pii_or_secrets_in_trace": True,
        }
        cases.append(
            SanitizedRegressionCase(
                case_id=f"REG-OTEL-{idx:03d}-{rec.span_id[-6:]}",
                origin_trace_id=rec.trace_id,
                tenant_id=str(attrs.get("sdc.tenant_id", "unknown_tenant")),
                failure_modes=modes,
                sanitized_query=clean_query,
                regressed_prompt_version=str(attrs.get("gen_ai.prompt.version", "unknown")),
                regressed_model=str(attrs.get("gen_ai.request.model", "unknown")),
                expected_assertions=expected,
            )
        )

    if output_jsonl_path is not None:
        output_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with output_jsonl_path.open("w", encoding="utf-8") as fh:
            for c in cases:
                fh.write(c.model_dump_json() + "\n")

    return cases


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Station 19: OpenTelemetry GenAI Production Eval, SEV1/SEV2 Detector & Rollback Engine"
    )
    parser.add_argument(
        "--traces",
        type=Path,
        default=DEFAULT_OTEL_TRACES_PATH,
        help="Path to OpenTelemetry GenAI JSONL production traces.",
    )
    parser.add_argument(
        "--export-regressions",
        type=Path,
        default=None,
        help="Optional output path to write sanitized pytest golden regression JSONL.",
    )
    parser.add_argument("--json", action="store_true", help="Emit structured JSON summary.")
    args = parser.parse_args(argv)

    lkg = ReleaseConfig(prompt_version="prompt_v2.3", model="gpt-4.1-mini")
    healthy_records = load_otel_traces_jsonl(args.traces, window_filter="healthy_baseline")
    incident_records = load_otel_traces_jsonl(args.traces, window_filter="incident_canary_v2_4")

    healthy_report = evaluate_trace_window(
        healthy_records, window_label="healthy_baseline", last_known_good=lkg
    )
    incident_report = evaluate_trace_window(
        incident_records, window_label="incident_canary_v2_4", last_known_good=lkg
    )
    regression_cases = export_sanitized_regression_cases(
        incident_records, output_jsonl_path=args.export_regressions
    )

    if args.json:
        payload = {
            "healthy_window": healthy_report.model_dump(),
            "incident_window": incident_report.model_dump(),
            "exported_regressions": [c.model_dump() for c in regression_cases],
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    print(
        f"[Healthy Window]  severity={healthy_report.overall_severity} | "
        f"TTFT p95={healthy_report.ttft_p95_ms}ms | E2E p95={healthy_report.e2e_p95_ms}ms | "
        f"err={healthy_report.error_rate:.1%} | rollback={healthy_report.rollback.should_rollback}"
    )
    print(
        f"[Incident Window] severity={incident_report.overall_severity} | "
        f"TTFT p95={incident_report.ttft_p95_ms}ms | E2E p95={incident_report.e2e_p95_ms}ms | "
        f"err={incident_report.error_rate:.1%} | citation_fail={incident_report.citation_failure_rate:.1%} | "
        f"abstention={incident_report.abstention_rate:.1%} | safety={incident_report.safety_trigger_rate:.1%}"
    )
    print("Triggered Alerts:")
    for a in incident_report.alerts:
        print(f"  - [{a.severity}] {a.code}: {a.message}")
    print(f"Rollback Verdict : should_rollback={incident_report.rollback.should_rollback} ({incident_report.rollback.reason})")
    print(f"Sanitized Regression Cases Exported: {len(regression_cases)}")
    for c in regression_cases[:2]:
        print(f"  - {c.case_id} {c.failure_modes}: {c.sanitized_query}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
