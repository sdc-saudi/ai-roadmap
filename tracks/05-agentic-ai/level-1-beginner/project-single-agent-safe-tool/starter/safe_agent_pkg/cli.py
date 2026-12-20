"""CLI entrypoint for the Level 1 Safe Single-Tool Agent Capstone."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from .agent import SafeSingleToolAgent
from .evaluator import evaluate_golden_suite, load_golden_cases
from .provider import DEFAULT_CASSETTE_PATH, build_runtime_mode_banner, mount_capstone_vcr


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Level 1 Capstone: Safe Single-Tool Agent CLI")
    parser.add_argument("--eval", action="store_true", help="Run the 14-case bilingual golden evaluation gate.")
    parser.add_argument("--case", default=None, help="Run a single golden case ID (e.g., GC-01).")
    parser.add_argument("--query", default=None, help="Run a custom query (live API if OPENAI_API_KEY set).")
    args = parser.parse_args(argv)

    if args.query:
        print(build_runtime_mode_banner())
        agent = SafeSingleToolAgent()
        if agent.force_offline or "OFFLINE_VCR" in build_runtime_mode_banner():
            with mount_capstone_vcr(DEFAULT_CASSETTE_PATH):
                res = agent.run(args.query, scenario_id="gc_01_refund_en")
        else:
            res = agent.run(args.query)
        print(f"status={res.status} | stop_reason={res.stop_reason} | steps={res.steps_executed} | {res.answer}")
        return 0

    if args.case:
        cases = {c.case_id: c for c in load_golden_cases()}
        if args.case not in cases:
            print(f"Unknown case ID '{args.case}'. Available: {sorted(cases)}")
            return 2
        case = cases[args.case]
        print(build_runtime_mode_banner(force_offline=True))
        with mount_capstone_vcr(DEFAULT_CASSETTE_PATH):
            agent = SafeSingleToolAgent(force_offline=True)
            res = agent.run(
                case.query,
                scenario_id=case.scenario_id,
                max_steps_override=case.max_steps_override,
            )
        print(
            f"{case.case_id}: status={res.status} | stop_reason={res.stop_reason} | "
            f"steps={res.steps_executed} | {res.answer}"
        )
        return 0

    # Default action (--eval or bare invocation): run full 14-case golden evaluation gate.
    print(build_runtime_mode_banner(force_offline=True))
    report = evaluate_golden_suite()
    for item in report.outcomes:
        tag = "PASS" if item.passed else "FAIL"
        print(
            f"  [{tag}] {item.case_id} | status={item.actual_status:<9} | "
            f"stop_reason={item.actual_stop_reason:<24} | steps={item.steps_executed}"
        )
    print(
        f"\nGolden Eval Gate: {report.passed_cases}/{report.total_cases} "
        f"({report.pass_rate:.1%}, threshold>={report.min_pass_rate:.0%}) -> "
        f"gate_passed={report.gate_passed}"
    )
    return 0 if report.gate_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
