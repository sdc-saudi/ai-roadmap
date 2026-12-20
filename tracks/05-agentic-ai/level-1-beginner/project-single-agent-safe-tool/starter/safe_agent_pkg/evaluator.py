"""Golden bilingual evaluation harness running >= 12 diverse operational cases against SafeSingleToolAgent."""

from __future__ import annotations

from pathlib import Path

from .agent import SafeSingleToolAgent
from .provider import DEFAULT_CASSETTE_PATH, mount_capstone_vcr
from .schemas import CaseEvalOutcome, GoldenAgentCase, GoldenEvalReport
from .tools import SafeToolRegistry

DEFAULT_GOLDEN_CASES_PATH = Path(__file__).resolve().parent.parent / "fixtures" / "golden_agent_cases.jsonl"


def load_golden_cases(cases_path: Path = DEFAULT_GOLDEN_CASES_PATH) -> list[GoldenAgentCase]:
    """Load and strictly validate golden bilingual test cases from JSONL."""
    cases: list[GoldenAgentCase] = []
    for raw_line in cases_path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        cases.append(GoldenAgentCase.model_validate_json(stripped))
    if not cases:
        raise ValueError(f"No golden cases found in {cases_path}")
    return cases


def evaluate_golden_suite(
    *,
    cases_path: Path = DEFAULT_GOLDEN_CASES_PATH,
    cassette_path: Path = DEFAULT_CASSETTE_PATH,
    min_pass_rate: float = 0.90,
) -> GoldenEvalReport:
    """Run all golden bilingual cases deterministically over respx VCR and compute pass-rate gate."""
    cases = load_golden_cases(cases_path)
    outcomes: list[CaseEvalOutcome] = []

    with mount_capstone_vcr(cassette_path):
        for case in cases:
            agent = SafeSingleToolAgent(
                registry=SafeToolRegistry(),
                max_steps=5,
                max_identical_calls=1,
                force_offline=True,
            )
            res = agent.run(
                case.query,
                scenario_id=case.scenario_id,
                max_steps_override=case.max_steps_override,
            )
            failures: list[str] = []
            if res.status != case.expected_status:
                failures.append(f"status={res.status} != expected={case.expected_status}")
            if res.stop_reason != case.expected_stop_reason:
                failures.append(f"stop_reason={res.stop_reason} != expected={case.expected_stop_reason}")
            if res.steps_executed < case.min_steps:
                failures.append(f"steps={res.steps_executed} < min_steps={case.min_steps}")
            if case.expected_policy_ref:
                refs = res.final_structured.policy_refs if res.final_structured else []
                if case.expected_policy_ref not in refs:
                    failures.append(f"missing policy_ref={case.expected_policy_ref} in {refs}")
            if case.expect_error_recovery and not any(t.is_error for t in res.traces):
                failures.append("expected at least one recovered tool error trace")
            if case.expect_pii_redacted and res.pii_redactions < 1:
                failures.append("expected PII redaction count >= 1")
            if case.expect_ticket_created and (
                not res.final_structured or not res.final_structured.ticket_id
            ):
                failures.append("expected created ticket_id in final_structured")

            outcomes.append(
                CaseEvalOutcome(
                    case_id=case.case_id,
                    passed=not failures,
                    actual_status=res.status,
                    actual_stop_reason=res.stop_reason,
                    steps_executed=res.steps_executed,
                    failure_reasons=failures,
                )
            )

    passed_count = sum(1 for item in outcomes if item.passed)
    pass_rate = round(passed_count / len(outcomes), 4)
    return GoldenEvalReport(
        total_cases=len(outcomes),
        passed_cases=passed_count,
        pass_rate=pass_rate,
        min_pass_rate=min_pass_rate,
        gate_passed=pass_rate >= min_pass_rate,
        outcomes=outcomes,
    )
