#!/usr/bin/env python3
"""Station 14 Example: OpenTelemetry-style context-manager tracer with PII redaction and p95 bottleneck summary."""

from __future__ import annotations

import json
import math
import re
import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
KEY_RE = re.compile(r"\bsk_[A-Za-z0-9_-]{8,}\b")


def sanitize_attrs(attrs: dict[str, object]) -> dict[str, object]:
    cleaned: dict[str, object] = {}
    for k, v in attrs.items():
        if isinstance(v, str):
            s = EMAIL_RE.sub("[EMAIL_REDACTED]", v)
            s = KEY_RE.sub("[SECRET_REDACTED]", s)
            cleaned[k] = s
        else:
            cleaned[k] = v
    return cleaned


@dataclass(frozen=True)
class SpanRecord:
    trace_id: str
    span_name: str
    duration_ms: float
    status: str
    attributes: dict[str, object]


class AITracer:
    def __init__(self) -> None:
        self.spans: list[SpanRecord] = []

    @contextmanager
    def span(self, trace_id: str, span_name: str, **attrs: object) -> Iterator[None]:
        t0 = time.perf_counter()
        status = "ok"
        try:
            yield
        except Exception:
            status = "error"
            raise
        finally:
            dur = round((time.perf_counter() - t0) * 1000, 3)
            self.spans.append(SpanRecord(trace_id, span_name, dur, status, sanitize_attrs(attrs)))

    def to_jsonl(self) -> str:
        return "\n".join(json.dumps(asdict(s), ensure_ascii=False) for s in self.spans)

    def summarize_p95(self) -> dict[str, dict[str, float]]:
        grouped: defaultdict[str, list[float]] = defaultdict(list)
        for sp in self.spans:
            grouped[sp.span_name].append(sp.duration_ms)

        summary: dict[str, dict[str, float]] = {}
        for name, vals in sorted(grouped.items()):
            ordered = sorted(vals)
            p50 = ordered[len(ordered) // 2]
            p95_idx = min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)
            summary[name] = {"p50_ms": p50, "p95_ms": ordered[p95_idx], "count": float(len(ordered))}
        return summary


def main() -> int:
    tracer = AITracer()
    for i in range(1, 6):
        tid = f"tr-{i:03d}"
        with tracer.span(tid, "retrieve", query=f"ticket from user{i}@sdc.sa", top_k=3):
            time.sleep(0.005)
        with tracer.span(tid, "llm_generate", model="mini", token="sk_live_secret12345"):
            time.sleep(0.015 if i < 5 else 0.035)  # Tail latency spike on trace 5!

    jsonl_log = tracer.to_jsonl()
    stats = tracer.summarize_p95()
    bottleneck = max(stats.items(), key=lambda kv: kv[1]["p95_ms"])[0]

    print("Sample JSONL line:", jsonl_log.splitlines()[0])
    print("Span p50/p95 Stats:", stats)
    print("Detected p95 bottleneck:", bottleneck)

    assert "user1@sdc.sa" not in jsonl_log
    assert "sk_live_secret12345" not in jsonl_log
    assert bottleneck == "llm_generate"
    assert len(tracer.spans) == 10
    print("All tracing, PII redaction, and p95 bottleneck checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
