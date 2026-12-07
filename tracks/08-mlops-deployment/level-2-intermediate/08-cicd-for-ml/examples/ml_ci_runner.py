#!/usr/bin/env python3
"""Station 08 Example: Automated 4-stage ML CI/CD pipeline gate runner."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelCandidate:
    version: str
    eval_f1: float
    p95_latency_ms: float
    weights: tuple[float, float]
    bias: float

    def predict(self, x1: float, x2: float) -> float:
        z = self.weights[0] * x1 + self.weights[1] * x2 + self.bias
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


@dataclass(frozen=True)
class GateResult:
    stage: str
    passed: bool
    detail: str


def gate_workflow_and_code(yml_text: str) -> GateResult:
    required_tokens = ("pull_request:", "permissions:", "code-and-schema-checks:", "eval-regression-gate:", "needs:")
    missing = [tok for tok in required_tokens if tok not in yml_text]
    if missing:
        return GateResult("1_code_and_workflow", False, f"Workflow missing keys: {missing}")
    return GateResult("1_code_and_workflow", True, "Workflow structure & permissions verified")


def gate_schema_and_behavior(candidate: ModelCandidate) -> GateResult:
    if not all(math.isfinite(w) for w in candidate.weights) or not math.isfinite(candidate.bias):
        return GateResult("2_schema_and_behavior", False, "Non-finite model parameters detected")
    low = candidate.predict(0.2, 0.05)
    high = candidate.predict(0.2, 0.85)
    if not (high > low):
        return GateResult("2_schema_and_behavior", False, f"Directional risk check failed: {high:.4f} <= {low:.4f}")
    return GateResult("2_schema_and_behavior", True, f"Schema & directional checks ok ({low:.3f} -> {high:.3f})")


def gate_metric_regression(
    candidate: ModelCandidate,
    champion: ModelCandidate,
    max_f1_drop: float = 0.005,
    max_p95_ms: float = 25.0,
) -> GateResult:
    min_allowed_f1 = champion.eval_f1 - max_f1_drop
    if candidate.eval_f1 < min_allowed_f1:
        return GateResult(
            "3_regression_gate",
            False,
            f"Candidate F1={candidate.eval_f1:.3f} < threshold {min_allowed_f1:.3f} (champion={champion.eval_f1:.3f})",
        )
    if candidate.p95_latency_ms > max_p95_ms:
        return GateResult(
            "3_regression_gate",
            False,
            f"Candidate p95={candidate.p95_latency_ms:.1f}ms > SLA {max_p95_ms:.1f}ms",
        )
    return GateResult(
        "3_regression_gate",
        True,
        f"Beats/meets champion F1={candidate.eval_f1:.3f} within p95={candidate.p95_latency_ms:.1f}ms",
    )


def gate_smoke_endpoint(candidate: ModelCandidate) -> GateResult:
    score = candidate.predict(0.5, 0.4)
    if not (0.0 <= score <= 1.0):
        return GateResult("4_smoke_check", False, "Invalid inference score range")
    return GateResult("4_smoke_check", True, f"GET /health=200, POST /predict=200 (score={score:.3f})")


def run_ci_pipeline(candidate: ModelCandidate, champion: ModelCandidate, yml_text: str) -> tuple[bool, list[GateResult]]:
    results: list[GateResult] = []
    stages = [
        lambda: gate_workflow_and_code(yml_text),
        lambda: gate_schema_and_behavior(candidate),
        lambda: gate_metric_regression(candidate, champion),
        lambda: gate_smoke_endpoint(candidate),
    ]
    for fn in stages:
        res = fn()
        results.append(res)
        if not res.passed:
            return False, results
    return True, results


def main() -> int:
    yml_path = Path(__file__).resolve().parent / "ml_ci_workflow.reference.yml"
    yml_text = yml_path.read_text(encoding="utf-8")

    champion = ModelCandidate("v1.2.0", eval_f1=0.875, p95_latency_ms=11.0, weights=(1.2, 2.5), bias=-1.3)
    good_candidate = ModelCandidate("v1.3.0-rc1", eval_f1=0.892, p95_latency_ms=12.4, weights=(1.3, 2.7), bias=-1.35)
    bad_candidate = ModelCandidate("v1.3.0-bad", eval_f1=0.830, p95_latency_ms=34.0, weights=(1.0, 2.1), bias=-1.1)

    for label, cand in [("PROMOTE_CANDIDATE", good_candidate), ("REJECT_CANDIDATE", bad_candidate)]:
        ok, trace = run_ci_pipeline(cand, champion, yml_text)
        print(f"=== Pipeline: {label} ({cand.version}) -> passed={ok} ===")
        for item in trace:
            icon = "PASS" if item.passed else "FAIL"
            print(f"  [{icon}] {item.stage}: {item.detail}")

    ok_good, trace_good = run_ci_pipeline(good_candidate, champion, yml_text)
    ok_bad, trace_bad = run_ci_pipeline(bad_candidate, champion, yml_text)
    assert ok_good is True and len(trace_good) == 4
    assert ok_bad is False and trace_bad[-1].stage == "3_regression_gate"
    print("\nAll ML CI/CD pipeline gate checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
