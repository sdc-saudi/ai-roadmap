#!/usr/bin/env python3
"""Station 19 Example: Rolling-window production alert engine and incident-to-eval generator."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ProdEvent:
    request_id: str
    query: str
    status_ok: bool
    latency_ms: float
    cost_usd: float


@dataclass(frozen=True)
class Alert:
    severity: str  # "SEV1" | "SEV2"
    code: str
    message: str
    mitigation: str


def percentile(values: list[float], p: float) -> float:
    """Compute the p-th percentile (0.0 <= p <= 1.0) using linear interpolation."""
    if not values:
        raise ValueError("values must be non-empty")
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be in [0.0, 1.0]")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    idx = p * (len(ordered) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (idx - lo) * (ordered[hi] - ordered[lo])


def evaluate_window(events: list[ProdEvent]) -> list[Alert]:
    """Detect error-rate spikes, latency breaches, and spend anomalies over a rolling window."""
    if not events:
        return []

    n = len(events)
    err_rate = sum(1 for e in events if not e.status_ok) / n
    p95 = percentile([e.latency_ms for e in events], 0.95)
    avg_cost = sum(e.cost_usd for e in events) / n

    alerts: list[Alert] = []
    if err_rate > 0.05:
        alerts.append(
            Alert(
                "SEV1",
                "HIGH_ERROR_RATE",
                f"Error rate {err_rate:.1%} exceeded 5% threshold.",
                "Rollback latest prompt/model release and route traffic to fallback adapter.",
            )
        )
    if p95 > 500.0:
        alerts.append(
            Alert(
                "SEV2",
                "P95_LATENCY_BREACH",
                f"p95 latency {p95:.1f}ms exceeded 500ms SLO.",
                "Switch simple queries to mini tier and verify cache hit rate.",
            )
        )
    if avg_cost > 0.02:
        alerts.append(
            Alert(
                "SEV2",
                "COST_SPIKE",
                f"Average cost ${avg_cost:.4f}/req exceeded $0.02 budget.",
                "Enforce context trimming and strict spend cap.",
            )
        )
    return alerts


def incident_to_eval_case(failed_event: ProdEvent, expected_behavior: str) -> dict[str, object]:
    """Convert a real production failure into a permanent regression test case."""
    return {
        "case_id": f"REG-{failed_event.request_id}",
        "query": failed_event.query,
        "expected_behavior": expected_behavior,
        "origin": "production_incident",
    }


def main() -> int:
    healthy_events = [
        ProdEvent(f"OK-{i}", "What is venv?", True, 120.0 + i * 10, 0.002) for i in range(1, 11)
    ]
    assert evaluate_window(healthy_events) == []

    incident_events = [
        ProdEvent("INC-1", "Arabic complex legal query", True, 610.0, 0.025),
        ProdEvent("INC-2", "Malformed JSON response on billing ticket", False, 480.0, 0.025),
        ProdEvent("INC-3", "Standard FAQ", True, 190.0, 0.022),
    ]
    alerts = evaluate_window(incident_events)
    print("Triggered Alerts:")
    for a in alerts:
        print(" ", a)

    new_eval = incident_to_eval_case(
        incident_events[1],
        expected_behavior="Return valid JSON with priority in {low, medium, high}",
    )
    print("Generated Regression Eval Case:", json.dumps(new_eval, ensure_ascii=False))

    severities = {a.severity for a in alerts}
    codes = {a.code for a in alerts}
    assert "SEV1" in severities and "SEV2" in severities
    assert "P95_LATENCY_BREACH" in codes
    assert new_eval["case_id"] == "REG-INC-2"
    print("All production monitoring & incident-to-eval checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
