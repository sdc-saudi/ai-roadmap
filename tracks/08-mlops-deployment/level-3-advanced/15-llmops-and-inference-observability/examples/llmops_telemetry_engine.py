#!/usr/bin/env python3
"""Station 15 Example: LLMOps Telemetry Engine (TTFT, Tokens/sec, Tenant Cost & p95 Histograms)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field


@dataclass(frozen=True)
class InferenceTrace:
    """Single LLM inference observation."""

    trace_id: str
    tenant_id: str
    prompt_version: str
    model_version: str
    input_tokens: int
    output_tokens: int
    ttft_ms: float
    total_ms: float
    input_cost_per_1k: float = 0.0005
    output_cost_per_1k: float = 0.0015

    @property
    def tokens_per_sec(self) -> float:
        gen_s = max((self.total_ms - self.ttft_ms) / 1000.0, 0.001)
        return round(self.output_tokens / gen_s, 2)

    @property
    def cost_usd(self) -> float:
        cost = (
            (self.input_tokens / 1000.0) * self.input_cost_per_1k
            + (self.output_tokens / 1000.0) * self.output_cost_per_1k
        )
        return round(cost, 6)


def percentile(sorted_values: list[float], pct: float) -> float:
    """Compute exact linear/nearest-rank percentile from sorted values."""
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, max(0, int(round(pct * (len(sorted_values) - 1)))))
    return round(sorted_values[idx], 2)


@dataclass
class LLMOpsTelemetryEngine:
    """Collect and aggregate LLM inference metrics by tenant and version tags."""

    traces: list[InferenceTrace] = field(default_factory=list)

    def record(self, trace: InferenceTrace) -> None:
        self.traces.append(trace)

    def latency_histogram(self, version_filter: str | None = None) -> dict[str, int]:
        buckets = {"<200ms": 0, "200-500ms": 0, "500-1000ms": 0, ">1000ms": 0}
        for tr in self.traces:
            if version_filter and tr.prompt_version != version_filter:
                continue
            if tr.total_ms < 200:
                buckets["<200ms"] += 1
            elif tr.total_ms < 500:
                buckets["200-500ms"] += 1
            elif tr.total_ms < 1000:
                buckets["500-1000ms"] += 1
            else:
                buckets[">1000ms"] += 1
        return buckets

    def cost_by_tenant(self) -> dict[str, float]:
        totals: dict[str, float] = defaultdict(float)
        for tr in self.traces:
            totals[tr.tenant_id] += tr.cost_usd
        return {k: round(v, 6) for k, v in sorted(totals.items())}

    def summarize_by_prompt_version(self) -> dict[str, dict[str, object]]:
        grouped: dict[str, list[InferenceTrace]] = defaultdict(list)
        for tr in self.traces:
            grouped[tr.prompt_version].append(tr)

        summary: dict[str, dict[str, object]] = {}
        for ver, items in sorted(grouped.items()):
            totals = sorted(t.total_ms for t in items)
            ttfts = sorted(t.ttft_ms for t in items)
            tps_vals = [t.tokens_per_sec for t in items]
            summary[ver] = {
                "count": len(items),
                "ttft_p95_ms": percentile(ttfts, 0.95),
                "total_p95_ms": percentile(totals, 0.95),
                "avg_tokens_per_sec": round(sum(tps_vals) / len(tps_vals), 2),
                "total_cost_usd": round(sum(t.cost_usd for t in items), 6),
                "histogram": self.latency_histogram(version_filter=ver),
            }
        return summary


def main() -> int:
    engine = LLMOpsTelemetryEngine()
    sample_traces = [
        InferenceTrace("t1", "acme-bank", "p-v1.0", "qwen-32b", 420, 120, 85.0, 410.0),
        InferenceTrace("t2", "acme-bank", "p-v1.0", "qwen-32b", 510, 150, 95.0, 480.0),
        InferenceTrace("t3", "riyadh-ops", "p-v1.0", "qwen-32b", 380, 110, 80.0, 390.0),
        InferenceTrace("t4", "acme-bank", "p-v2.0", "qwen-32b", 980, 180, 145.0, 790.0),
        InferenceTrace("t5", "riyadh-ops", "p-v2.0", "qwen-32b", 1100, 210, 175.0, 1080.0),
    ]
    for tr in sample_traces:
        engine.record(tr)

    by_ver = engine.summarize_by_prompt_version()
    by_tenant = engine.cost_by_tenant()
    print("Prompt Version Summary:", by_ver)
    print("Tenant Cost Breakdown:", by_tenant)

    assert by_ver["p-v1.0"]["total_p95_ms"] == 480.0
    assert by_ver["p-v2.0"]["total_p95_ms"] == 1080.0
    assert by_tenant["acme-bank"] > by_tenant["riyadh-ops"]
    assert sum(engine.latency_histogram().values()) == 5
    print("Station 15 LLMOps observability checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
