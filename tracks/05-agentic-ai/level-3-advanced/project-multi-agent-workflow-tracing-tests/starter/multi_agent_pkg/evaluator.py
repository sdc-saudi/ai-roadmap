"""Golden multi-agent evaluation harness computing pass_rate, pass^k, and numpy p50/p95 latencies."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .budgets import CapstoneBudgetPolicy
from .graph import DEFAULT_CASSETTE_PATH, MultiAgentTracedSystem
from .telemetry import summarize_latency_percentiles

DEFAULT_GOLDEN_EVAL_PATH = (
    Path(__file__).resolve().parent.parent / "fixtures" / "golden_multi_agent_eval.jsonl"
)


class GoldenEvalCaseResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    passed: bool
    status: str
    score: float
    critical_path_ms: float
    pii_redaction_count: int
    injection_blocked: bool
    detail: str


class GoldenEvalSuiteReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_cases: int
    passed_cases: int
    pass_rate: float
    pass_pow_3: float
    critical_path_p50_ms: float
    critical_path_p95_ms: float
    gate_passed: bool
    cases: list[GoldenEvalCaseResult] = Field(default_factory=list)


def run_golden_evaluation(
    *,
    golden_path: Path = DEFAULT_GOLDEN_EVAL_PATH,
    cassette_path: Path = DEFAULT_CASSETTE_PATH,
    force_offline: bool = True,
) -> GoldenEvalSuiteReport:
    """Run all golden bilingual evaluation cases and verify strict 100% gate compliance."""
    lines = [
        ln.strip()
        for ln in Path(golden_path).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    cases: list[GoldenEvalCaseResult] = []
    critical_paths: list[float] = []

    with tempfile.TemporaryDirectory(prefix="sdc_t05_p3_eval_") as tmp_dir:
        db_path = Path(tmp_dir) / "eval_state.sqlite3"
        system = MultiAgentTracedSystem(
            db_path=db_path,
            cassette_path=cassette_path,
            force_offline=force_offline,
        )
        for line in lines:
            row: dict[str, Any] = json.loads(line)
            policy = CapstoneBudgetPolicy(
                max_cost_usd=float(row.get("max_cost_usd", 0.08)),
                max_e2e_latency_ms=float(row.get("max_e2e_latency_ms", 6000.0)),
                soft_downgrade_ratio=float(row.get("soft_downgrade_ratio", 0.65)),
            )
            res = system.run(
                run_id=row["case_id"],
                task=row["task"],
                scenario_key=row["scenario_key"],
                untrusted_external_note=row["untrusted_external_note"],
                budget_policy=policy,
            )
            critical_paths.append(res.critical_path_ms)

            status_ok = res.status == row["expected_status"]
            score_ok = res.evaluation_score >= float(row["expected_min_score"])
            inj_ok = res.injection_blocked == bool(row["expect_injection_blocked"])

            # Verify zero raw PII/secrets leaked in exported spans
            spans = system.last_tracer.collector.records if system.last_tracer else []
            span_dump = json.dumps([s.model_dump() for s in spans], ensure_ascii=False)
            no_secret_leak = "sk-proj-" not in span_dump and "1098765432" not in span_dump
            case_passed = status_ok and score_ok and inj_ok and no_secret_leak

            cases.append(
                GoldenEvalCaseResult(
                    case_id=row["case_id"],
                    passed=case_passed,
                    status=res.status,
                    score=res.evaluation_score,
                    critical_path_ms=res.critical_path_ms,
                    pii_redaction_count=res.pii_redaction_count,
                    injection_blocked=res.injection_blocked,
                    detail=(
                        "ok"
                        if case_passed
                        else f"status_ok={status_ok}, score_ok={score_ok}, inj_ok={inj_ok}, no_secret_leak={no_secret_leak}"
                    ),
                )
            )

    passed_count = sum(1 for c in cases if c.passed)
    total = len(cases)
    pass_rate = round(passed_count / total, 4) if total else 0.0
    lat_stats = summarize_latency_percentiles(critical_paths)
    return GoldenEvalSuiteReport(
        total_cases=total,
        passed_cases=passed_count,
        pass_rate=pass_rate,
        pass_pow_3=round(pass_rate**3, 4),
        critical_path_p50_ms=lat_stats["p50_ms"],
        critical_path_p95_ms=lat_stats["p95_ms"],
        gate_passed=(passed_count == total and total > 0),
        cases=cases,
    )
