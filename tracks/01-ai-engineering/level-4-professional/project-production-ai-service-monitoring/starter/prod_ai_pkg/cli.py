"""CLI entrypoint for Level 4 Capstone contract & ASGI golden/red-team evaluation gates."""

from __future__ import annotations

import argparse
import asyncio
import json
from typing import Any

from .evaluator import run_golden_and_redteam_eval, verify_container_and_ci_contracts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SDC L4 Production AI Service CLI & Eval Gate")
    parser.add_argument("--eval", action="store_true", help="Run golden + red-team ASGI evaluation gate.")
    parser.add_argument("--check-contracts", action="store_true", help="Verify Dockerfile & PyYAML CI contracts.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(argv)

    run_both = not args.eval and not args.check_contracts
    output: dict[str, Any] = {}
    if args.check_contracts or run_both:
        output["contracts"] = verify_container_and_ci_contracts()
    if args.eval or run_both:
        output["evaluation"] = asyncio.run(run_golden_and_redteam_eval())

    if args.json:
        print(json.dumps(output, indent=2, ensure_ascii=False))
    else:
        if "contracts" in output:
            print(
                f"Contracts Gate : all_passed={output['contracts']['all_contracts_passed']} "
                f"jobs={output['contracts']['ci_jobs']}"
            )
        if "evaluation" in output:
            ev = output["evaluation"]
            print(
                f"Eval/RedTeam   : {ev['passed_cases']}/{ev['total_cases']} passed "
                f"(pass_rate={ev['pass_rate']:.1%}, otel_leaks={len(ev['otel_pii_secret_leaks'])})"
            )

    all_ok = output.get("contracts", {}).get("all_contracts_passed", True) and output.get(
        "evaluation", {}
    ).get("all_gates_passed", True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
