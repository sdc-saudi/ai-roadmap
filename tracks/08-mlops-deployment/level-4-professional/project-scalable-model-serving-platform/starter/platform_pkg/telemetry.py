"""Isolated Prometheus metrics, local OpenTelemetry SDK gen_ai.* tracing, and hex-safe Saudi PDPL scrubbing."""

from __future__ import annotations

import re
from typing import Any

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

# Hex-safe boundary lookarounds (?<![A-Za-z0-9_])...(?![A-Za-z0-9_]) preserve 32-hex OTel trace IDs & 64-hex SHA-256
_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?<![A-Za-z0-9_])sk-[A-Za-z0-9_-]{12,}(?![A-Za-z0-9_])"), "[REDACTED_API_KEY]"),
    (re.compile(r"(?i)Bearer\s+[A-Za-z0-9._-]{12,}"), "Bearer [REDACTED_TOKEN]"),
    (re.compile(r"(?<![A-Za-z0-9_])(?:\+966|00966|0)5\d{8}(?![A-Za-z0-9_])"), "[REDACTED_KSA_PHONE]"),
    (re.compile(r"(?<![A-Za-z0-9_])[12]\d{9}(?![A-Za-z0-9_])"), "[REDACTED_KSA_ID]"),
    (re.compile(r"(?<![A-Za-z0-9_])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9_])"), "[REDACTED_EMAIL]"),
]


def scrub_pdpl_and_secrets(text: str) -> str:
    """Redact Saudi PDPL PII and credentials while leaving hex OTel trace IDs and SHA-256 digests intact."""
    cleaned = text
    for pattern, replacement in _PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned


class PlatformTelemetry:
    """Self-contained per-instance Prometheus CollectorRegistry + OpenTelemetry SDK TracerProvider."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests_total = Counter(
            "ml_platform_requests_total",
            "Total requests served by the L4 ML & LLM platform",
            ["endpoint", "variant", "status"],
            registry=self.registry,
        )
        self.inference_latency_ms = Histogram(
            "ml_platform_inference_latency_ms",
            "Model inference latency in milliseconds",
            ["endpoint", "variant"],
            buckets=(1.0, 5.0, 15.0, 50.0, 150.0, 500.0),
            registry=self.registry,
        )
        self.canary_rollbacks_total = Counter(
            "ml_platform_canary_rollbacks_total",
            "Number of automatic canary rollbacks triggered",
            registry=self.registry,
        )
        self.drift_psi_gauge = Gauge(
            "ml_platform_feature_drift_psi",
            "Latest observed PSI drift score by feature",
            ["feature"],
            registry=self.registry,
        )
        self.llm_tokens_total = Counter(
            "ml_platform_llm_tokens_total",
            "Total LLM tokens processed by direction",
            ["direction"],
            registry=self.registry,
        )

        # Local non-global OTel TracerProvider so parallel pytest tests never collide
        self.span_exporter = InMemorySpanExporter()
        self.tracer_provider = TracerProvider()
        self.tracer_provider.add_span_processor(SimpleSpanProcessor(self.span_exporter))
        self.tracer = self.tracer_provider.get_tracer("sdc.t08.l4.platform")

    def render_prometheus(self) -> bytes:
        return generate_latest(self.registry)

    def exported_spans(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for sp in self.span_exporter.get_finished_spans():
            out.append(
                {
                    "name": sp.name,
                    "trace_id": format(sp.context.trace_id, "032x"),
                    "attributes": dict(sp.attributes or {}),
                }
            )
        return out

    def shutdown(self) -> None:
        self.tracer_provider.shutdown()
