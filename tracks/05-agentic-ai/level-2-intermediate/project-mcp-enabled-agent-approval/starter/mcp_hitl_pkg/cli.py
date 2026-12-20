"""Runnable CLI for the Level 2 Capstone over a real cross-process FastMCP stdio server."""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
from pathlib import Path

from .agent import MCPApprovalAgent, evaluate_golden_cases
from .hitl_gate import ApprovalDecision, DurableMCPApprovalGate
from .provider import build_runtime_mode_banner


async def run_end_to_end_demo() -> int:
    print(build_runtime_mode_banner(force_offline=True))
    with tempfile.TemporaryDirectory(prefix="sdc_mcp_hitl_") as tmp_dir:
        db_file = Path(tmp_dir) / "hitl_approvals.sqlite3"
        with DurableMCPApprovalGate(db_file, default_ttl_seconds=120.0) as gate:
            async with MCPApprovalAgent(gate=gate, force_offline=True) as agent:
                print(
                    f"Connected over stdio to '{agent.server_name}' | "
                    f"pinned manifest sha256={agent.manifest_sha256[:16]}..."
                )

                # 1. Read-only MCP tool (readOnlyHint=True, destructiveHint=False) -> auto-executed
                read_out = await agent.run_task(
                    "Check status and active incidents for payments-api",
                    scenario_id="readonly_health_check",
                )
                print(
                    f"[1. READ-ONLY] status={read_out.status} | tools={read_out.tool_calls_executed}"
                )

                # 2. Destructive MCP tool (destructiveHint=True) -> paused -> approved -> executed
                paused = await agent.run_task(
                    "Inspect payments-api and restart it under CHG-2041",
                    scenario_id="restart_payments_approve",
                )
                print(
                    f"[2. PAUSED   ] status={paused.status} | approval_id={paused.approval_id} | "
                    f"tool={paused.pending_tool} | sha256={str(paused.args_sha256)[:12]}..."
                )
                assert paused.approval_id is not None

                approved = await agent.resume_approval(
                    paused.approval_id,
                    ApprovalDecision(
                        approved=True,
                        reviewer="sre-lead@sdc.sa",
                        rationale="Verified 8.5% error rate and approved CHG-2041.",
                    ),
                )
                print(
                    f"[3. EXECUTED ] status={approved.status} | reason={approved.reason_code} | "
                    f"result={approved.tool_result}"
                )

                # 3. Single-use replay defense
                replay = await agent.resume_approval(
                    paused.approval_id,
                    ApprovalDecision(
                        approved=True,
                        reviewer="sre-lead@sdc.sa",
                        rationale="Duplicate callback replay.",
                    ),
                )
                print(f"[4. REPLAY   ] status={replay.status} | reason={replay.reason_code}")

                assert read_out.status == "completed"
                assert paused.status == "paused_for_approval"
                assert approved.status == "completed" and approved.tool_result is not None
                assert approved.tool_result.get("restarted") is True
                assert replay.status == "blocked" and replay.reason_code == "APPROVAL_ALREADY_CONSUMED"

    print("\nLevel 2 Capstone real-stdio FastMCP + SQLite HITL demo passed.")
    return 0


async def run_eval_cli() -> int:
    print(build_runtime_mode_banner(force_offline=True))
    report = await evaluate_golden_cases()
    print(json.dumps(report.model_dump(), indent=2, ensure_ascii=False))
    if not report.gate_passed:
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Track 05 Level 2 Capstone: Real FastMCP stdio Agent + Durable SQLite HITL Gate"
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Run the full golden JSONL evaluation suite over real FastMCP stdio subprocess.",
    )
    args = parser.parse_args(argv)
    if args.eval:
        return asyncio.run(run_eval_cli())
    return asyncio.run(run_end_to_end_demo())


if __name__ == "__main__":
    raise SystemExit(main())
