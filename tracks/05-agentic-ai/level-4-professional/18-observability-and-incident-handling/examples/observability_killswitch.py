#!/usr/bin/env python3
"""Station 18: Agent Observability Metrics, Anomaly Alerts & Incident Kill-Switch."""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class AgentRunEvent:
    run_id: str
    steps: int
    latency_ms: float
    error: bool
    loop_stopped: bool
    cost_usd: float


def percentile_95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[idx]


@dataclass
class ObservabilityMonitor:
    max_error_rate: float = 0.05
    max_loop_rate: float = 0.10
    max_p95_steps: int = 8
    kill_switch_active: bool = False
    kill_reason: str = ""
    incidents: list[dict[str, object]] = field(default_factory=list)

    def evaluate_window(self, events: list[AgentRunEvent]) -> dict[str, object]:
        n = len(events)
        if n == 0:
            return {
                "window_size": 0,
                "error_rate": 0.0,
                "loop_rate": 0.0,
                "p95_steps": 0,
                "p95_latency_ms": 0.0,
                "severity": "HEALTHY",
                "kill_switch_active": self.kill_switch_active,
                "triggers": [],
            }
        error_rate = round(sum(1 for e in events if e.error) / n, 4)
        loop_rate = round(sum(1 for e in events if e.loop_stopped) / n, 4)
        p95_steps = int(percentile_95([float(e.steps) for e in events]))
        p95_lat = round(percentile_95([e.latency_ms for e in events]), 1)

        severity = "HEALTHY"
        triggers: list[str] = []
        if error_rate > self.max_error_rate:
            severity = "SEV1"
            triggers.append(f"error_rate={error_rate:.1%} > {self.max_error_rate:.1%}")
        if loop_rate > self.max_loop_rate:
            severity = "SEV1"
            triggers.append(f"loop_rate={loop_rate:.1%} > {self.max_loop_rate:.1%}")
        if p95_steps > self.max_p95_steps:
            if severity != "SEV1":
                severity = "SEV2"
            triggers.append(f"p95_steps={p95_steps} > {self.max_p95_steps}")

        if severity == "SEV1":
            self.kill_switch_active = True
            self.kill_reason = "; ".join(triggers)
            self.incidents.append(
                {
                    "severity": severity,
                    "triggers": triggers,
                    "action": "ACTIVATE_KILL_SWITCH & ROUTE_TO_STATIC_FALLBACK",
                    "runbook": "1) Freeze autonomous tool loop; 2) Inspect recent prompt/tool diff; 3) Add regression scenario",
                }
            )
        elif severity == "SEV2":
            self.incidents.append(
                {
                    "severity": severity,
                    "triggers": triggers,
                    "action": "ALERT_ONCALL & CAP_MAX_STEPS",
                    "runbook": "1) Reduce max_steps temporarily; 2) Profile tool latency",
                }
            )

        return {
            "window_size": n,
            "error_rate": error_rate,
            "loop_rate": loop_rate,
            "p95_steps": p95_steps,
            "p95_latency_ms": p95_lat,
            "severity": severity,
            "kill_switch_active": self.kill_switch_active,
            "triggers": triggers,
        }


def main() -> int:
    healthy_events = [
        AgentRunEvent(f"R-{i}", steps=3 + (i % 2), latency_ms=420 + i * 15, error=False, loop_stopped=False, cost_usd=0.004)
        for i in range(20)
    ]
    degraded_events = healthy_events[:16] + [
        AgentRunEvent("R-17", steps=10, latency_ms=2800, error=True, loop_stopped=True, cost_usd=0.03),
        AgentRunEvent("R-18", steps=9, latency_ms=2500, error=False, loop_stopped=True, cost_usd=0.025),
        AgentRunEvent("R-19", steps=10, latency_ms=2700, error=True, loop_stopped=True, cost_usd=0.03),
        AgentRunEvent("R-20", steps=4, latency_ms=500, error=False, loop_stopped=False, cost_usd=0.004),
    ]

    mon = ObservabilityMonitor()
    rep_ok = mon.evaluate_window(healthy_events)
    rep_bad = mon.evaluate_window(degraded_events)

    print("Healthy Window :", rep_ok)
    print("Degraded Window:", rep_bad)
    print("Incident Log   :", mon.incidents)

    assert rep_ok["severity"] == "HEALTHY" and not rep_ok["kill_switch_active"]
    assert rep_bad["severity"] == "SEV1" and rep_bad["kill_switch_active"] is True
    assert rep_bad["loop_rate"] == 0.15 and rep_bad["error_rate"] == 0.10
    assert len(mon.incidents) == 1
    print("\nStation 18 checks passed: Observability SLOs, SEV1 alert & kill-switch verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
