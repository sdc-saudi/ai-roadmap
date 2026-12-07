#!/usr/bin/env python3
"""Station 13: Span-Level Agent Tracer (trace_id, parent_span_id) & Trajectory Evaluator."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Span:
    trace_id: str
    span_id: str
    parent_span_id: str | None
    name: str
    kind: str  # "agent" | "llm" | "tool"
    duration_ms: float
    tokens: int
    status: str = "ok"
    attributes: dict[str, str] = field(default_factory=dict)


class Tracer:
    def __init__(self, trace_id: str) -> None:
        self.trace_id = trace_id
        self._seq = 0
        self.spans: list[Span] = []

    def record_span(
        self,
        name: str,
        kind: str,
        duration_ms: float,
        tokens: int = 0,
        parent_span_id: str | None = None,
        status: str = "ok",
        attributes: dict[str, str] | None = None,
    ) -> Span:
        self._seq += 1
        span = Span(
            trace_id=self.trace_id,
            span_id=f"sp-{self._seq:03d}",
            parent_span_id=parent_span_id,
            name=name,
            kind=kind,
            duration_ms=duration_ms,
            tokens=tokens,
            status=status,
            attributes=attributes or {},
        )
        self.spans.append(span)
        return span


def evaluate_trace(
    spans: list[Span], expected_tools: set[str], task_succeeded: bool, optimal_steps: int
) -> dict[str, float]:
    called_tools = [s.name for s in spans if s.kind == "tool"]
    unique_called = set(called_tools)
    tp = len(unique_called & expected_tools)
    precision = tp / len(called_tools) if called_tools else (1.0 if not expected_tools else 0.0)
    recall = tp / len(expected_tools) if expected_tools else 1.0
    llm_steps = sum(1 for s in spans if s.kind == "llm")
    efficiency = min(1.0, optimal_steps / llm_steps) if llm_steps else 0.0
    total_tokens = sum(s.tokens for s in spans)
    total_ms = round(sum(s.duration_ms for s in spans), 1)
    return {
        "tool_precision": round(precision, 3),
        "tool_recall": round(recall, 3),
        "step_efficiency": round(efficiency, 3),
        "task_success": 1.0 if task_succeeded else 0.0,
        "total_tokens": float(total_tokens),
        "total_duration_ms": total_ms,
    }


def main() -> int:
    # Run A: Clean optimal trace
    t1 = Tracer("tr-101")
    root1 = t1.record_span("agent.run", "agent", 12.0)
    t1.record_span("llm.plan_1", "llm", 240.0, tokens=420, parent_span_id=root1.span_id)
    t1.record_span("search_kb", "tool", 45.0, parent_span_id=root1.span_id, attributes={"topic": "sla"})
    t1.record_span("llm.plan_2", "llm", 210.0, tokens=380, parent_span_id=root1.span_id)
    t1.record_span("create_ticket", "tool", 60.0, parent_span_id=root1.span_id)

    # Run B: Noisy trace with redundant/wrong tool call
    t2 = Tracer("tr-102")
    root2 = t2.record_span("agent.run", "agent", 15.0)
    t2.record_span("llm.plan_1", "llm", 260.0, tokens=500, parent_span_id=root2.span_id)
    t2.record_span("wrong_weather_tool", "tool", 80.0, parent_span_id=root2.span_id, status="error")
    t2.record_span("llm.plan_2", "llm", 250.0, tokens=490, parent_span_id=root2.span_id)
    t2.record_span("search_kb", "tool", 45.0, parent_span_id=root2.span_id)
    t2.record_span("llm.plan_3", "llm", 230.0, tokens=460, parent_span_id=root2.span_id)
    t2.record_span("create_ticket", "tool", 60.0, parent_span_id=root2.span_id)

    m1 = evaluate_trace(t1.spans, {"search_kb", "create_ticket"}, True, optimal_steps=2)
    m2 = evaluate_trace(t2.spans, {"search_kb", "create_ticket"}, True, optimal_steps=2)
    print("Clean Run Metrics:", m1)
    print("Noisy Run Metrics:", m2)

    assert m1["tool_precision"] == 1.0 and m1["tool_recall"] == 1.0 and m1["step_efficiency"] == 1.0
    assert m2["tool_precision"] < m1["tool_precision"]
    assert m2["step_efficiency"] < m1["step_efficiency"]
    assert all(s.parent_span_id == root1.span_id for s in t1.spans[1:])
    print("\nStation 13 checks passed: Span hierarchy & agent evaluation metrics verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
