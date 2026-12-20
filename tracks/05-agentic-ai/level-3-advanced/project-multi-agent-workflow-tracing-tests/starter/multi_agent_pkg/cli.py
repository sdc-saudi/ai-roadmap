"""Command-line interface for the Track 05 Level 3 Capstone multi-agent system."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from .evaluator import run_golden_evaluation
from .graph import MultiAgentTracedSystem, build_runtime_mode_banner


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Track 05 L3 Capstone: Durable LangGraph Orchestrator-Workers with OTel Tracing."
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Run the golden bilingual evaluation gate (6 cases) and print JSON metrics.",
    )
    parser.add_argument(
        "--db-path",
        default=None,
        help="Optional SQLite WAL database path (uses temporary file if omitted).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Force deterministic respx VCR cassette mode even if OPENAI_API_KEY is set.",
    )
    args = parser.parse_args(argv)

    print(build_runtime_mode_banner(force_offline=args.offline))
    if args.eval:
        report = run_golden_evaluation(force_offline=True)
        print(json.dumps(report.model_dump(), indent=2, ensure_ascii=False))
        return 0 if report.gate_passed else 1

    if args.db_path:
        db_file = Path(args.db_path)
        system = MultiAgentTracedSystem(db_path=db_file, force_offline=args.offline)
        result = system.run(
            run_id="DEMO-L3-01",
            task="Investigate Riyadh checkout Redis 503 latency spike",
            scenario_key="redis_latency_en",
        )
        print(json.dumps(result.model_dump(), indent=2, ensure_ascii=False))
        return 0 if result.status == "COMPLETED" else 1

    with tempfile.TemporaryDirectory(prefix="sdc_t05_p3_demo_") as tmp_dir:
        system = MultiAgentTracedSystem(
            db_path=Path(tmp_dir) / "capstone_wal.sqlite3",
            force_offline=args.offline,
        )
        result = system.run(
            run_id="DEMO-L3-01",
            task="Investigate Riyadh checkout Redis 503 latency spike",
            scenario_key="redis_latency_en",
        )
        print(json.dumps(result.model_dump(), indent=2, ensure_ascii=False))
        return 0 if result.status == "COMPLETED" else 1
