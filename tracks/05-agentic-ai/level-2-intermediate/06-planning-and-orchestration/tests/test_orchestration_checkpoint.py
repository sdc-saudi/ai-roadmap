"""Proof-of-Build Checkpoint tests for Station 06: Kahn DAG Waves, Asyncio Concurrency & LangGraph Replanning."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest


def test_kahn_topological_waves_and_critical_path_speedup(dag_mod: Any) -> None:
    plan = dag_mod.decompose_incident_goal("Checkout 503 spike in Riyadh region")
    waves = plan.topological_waves()
    assert waves == [
        ["fetch_deploy", "fetch_logs"],
        ["check_sla_impact", "correlate_root_cause"],
        ["draft_report"],
    ]
    metrics = plan.critical_path_metrics()
    assert metrics["serial_ms"] > metrics["parallel_ms"]
    assert metrics["speedup"] > 1.5
    assert metrics["wave_count"] == 3.0


def test_kahn_rejects_cycles_and_unknown_dependencies(dag_mod: Any) -> None:
    cyclic_plan = dag_mod.ExecutionPlan(
        goal="Cycle test",
        nodes={
            "a": dag_mod.TaskNode("a", "Task A", depends_on=("b",)),
            "b": dag_mod.TaskNode("b", "Task B", depends_on=("a",)),
        },
    )
    with pytest.raises(ValueError, match="Cyclic dependency"):
        cyclic_plan.topological_waves()

    unknown_dep_plan = dag_mod.ExecutionPlan(
        goal="Unknown dependency test",
        nodes={
            "draft": dag_mod.TaskNode("draft", "Draft report", depends_on=("missing_task",)),
        },
    )
    with pytest.raises(ValueError, match="unknown task"):
        unknown_dep_plan.topological_waves()


def test_true_asyncio_gather_concurrency_inside_wave_without_sleep(dag_mod: Any) -> None:
    """Prove Wave 1 tasks genuinely overlap via asyncio.Barrier (deadlocks if run sequentially)."""

    async def _run_barrier_proof() -> Any:
        barrier = asyncio.Barrier(2)
        active = 0
        max_active = 0

        async def _concurrent_task(label: str) -> str:
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            # Both Wave 1 tasks MUST enter concurrently to pass the barrier.
            await asyncio.wait_for(barrier.wait(), timeout=2.0)
            active -= 1
            return f"done:{label}"

        plan = dag_mod.ExecutionPlan(
            goal="Concurrent wave proof",
            nodes={
                "w1_a": dag_mod.TaskNode("w1_a", "Wave 1 task A"),
                "w1_b": dag_mod.TaskNode("w1_b", "Wave 1 task B"),
                "w2_merge": dag_mod.TaskNode("w2_merge", "Wave 2 merge", depends_on=("w1_a", "w1_b")),
            },
        )
        runners = {
            "w1_a": lambda _ctx: _concurrent_task("A"),
            "w1_b": lambda _ctx: _concurrent_task("B"),
            "w2_merge": lambda ctx: f"{ctx['w1_a']}+{ctx['w1_b']}",
        }
        res = await dag_mod.orchestrate_plan_async(plan, runners)
        return res, max_active

    result, peak_concurrency = asyncio.run(_run_barrier_proof())
    assert peak_concurrency == 2
    assert result.wave_concurrency == [2, 1]
    assert result.statuses == {"w1_a": "completed", "w1_b": "completed", "w2_merge": "completed"}
    assert result.outputs["w2_merge"] == "done:A+done:B"


def test_failure_propagation_marks_downstream_skipped_when_replan_disabled(dag_mod: Any) -> None:
    plan = dag_mod.decompose_incident_goal("Checkout 503 spike in Riyadh region")
    runners = dag_mod.build_default_incident_runners(fail_primary_logs=True)

    report = dag_mod.run_langgraph_orchestration(
        plan,
        runners,
        enable_replan=False,
        force_offline=True,
    )
    assert report.stop_reason == "FAILED_WITH_PROPAGATION"
    assert report.replan_count == 0
    assert report.statuses["fetch_deploy"] == "completed"
    assert report.statuses["fetch_logs"] == "failed"
    assert report.statuses["check_sla_impact"] == "skipped_upstream_failed"
    assert report.statuses["correlate_root_cause"] == "skipped_upstream_failed"
    assert report.statuses["draft_report"] == "skipped_upstream_failed"


def test_langgraph_happy_path_completes_without_replanning(dag_mod: Any) -> None:
    plan = dag_mod.decompose_incident_goal("Checkout 503 spike in Riyadh region")
    runners = dag_mod.build_default_incident_runners(fail_primary_logs=False)

    report = dag_mod.run_langgraph_orchestration(
        plan,
        runners,
        enable_replan=True,
        max_replans=1,
        force_offline=True,
    )
    assert report.stop_reason == "COMPLETED"
    assert report.replan_count == 0
    assert report.mode == "OFFLINE_VCR_CASSETTE"
    assert all(st == "completed" for st in report.statuses.values())
    assert "FINAL RCA =>" in report.final_summary


def test_langgraph_dynamic_structured_replanning_recovers_via_vcr(
    dag_mod: Any, replan_cassette_path: Path
) -> None:
    plan = dag_mod.decompose_incident_goal("Checkout 503 spike in Riyadh region")
    runners = dag_mod.build_default_incident_runners(fail_primary_logs=True)

    with dag_mod.mount_recorded_replan_vcr(replan_cassette_path):
        report = dag_mod.run_langgraph_orchestration(
            plan,
            runners,
            enable_replan=True,
            max_replans=1,
            scenario_id="incident_replan_backup_metrics",
            force_offline=True,
        )

    assert report.stop_reason == "COMPLETED_AFTER_REPLAN"
    assert report.replan_count == 1
    assert report.mode == "OFFLINE_VCR_CASSETTE"
    assert report.statuses["fetch_deploy"] == "completed"
    assert report.statuses["fetch_backup_metrics"] == "completed"
    assert report.statuses["correlate_root_cause"] == "completed"
    assert report.statuses["check_sla_impact"] == "completed"
    assert report.statuses["draft_report"] == "completed"
    assert "Prometheus backup" in report.final_summary
    assert report.replan_history[0]["accepted"] is True


def test_langgraph_replan_rejects_cyclic_llm_proposal(
    dag_mod: Any, replan_cassette_path: Path
) -> None:
    plan = dag_mod.decompose_incident_goal("Checkout 503 spike in Riyadh region")
    runners = dag_mod.build_default_incident_runners(fail_primary_logs=True)

    with dag_mod.mount_recorded_replan_vcr(replan_cassette_path):
        report = dag_mod.run_langgraph_orchestration(
            plan,
            runners,
            enable_replan=True,
            max_replans=1,
            scenario_id="incident_replan_cyclic_invalid",
            force_offline=True,
        )

    assert report.stop_reason == "REPLAN_CYCLE_REJECTED"
    assert report.replan_count == 1
    assert report.replan_history[0]["accepted"] is False
    assert "Cyclic dependency" in report.replan_history[0]["rejection_error"]


def test_langgraph_max_replans_cap_halts_and_propagates_failure(
    dag_mod: Any, replan_cassette_path: Path
) -> None:
    plan = dag_mod.decompose_incident_goal("Checkout 503 spike in Riyadh region")
    runners = dag_mod.build_default_incident_runners(fail_primary_logs=True)

    async def failing_secondary(_ctx: dict[str, str]) -> str:
        raise RuntimeError("Secondary log mirror also unreachable")

    runners["fetch_secondary_logs"] = failing_secondary

    with dag_mod.mount_recorded_replan_vcr(replan_cassette_path):
        report = dag_mod.run_langgraph_orchestration(
            plan,
            runners,
            enable_replan=True,
            max_replans=1,
            scenario_id="incident_replan_exhausted",
            force_offline=True,
        )

    assert report.stop_reason == "REPLAN_EXHAUSTED"
    assert report.replan_count == 1
    assert report.statuses["fetch_secondary_logs"] == "failed"
    assert report.statuses["correlate_root_cause"] == "skipped_upstream_failed"
    assert report.statuses["draft_report"] == "skipped_upstream_failed"


def test_openai_strict_schema_enforced_recursively_on_replan_decision(dag_mod: Any) -> None:
    client = dag_mod.DualModeReplanClient(force_offline=True)
    payload = client.build_request_payload(
        goal="Test strict schema",
        failed_tasks=["fetch_logs"],
        completed_tasks={"fetch_deploy": "ok"},
        available_runners=["fetch_backup_metrics"],
        scenario_id="incident_replan_backup_metrics",
    )
    fmt = payload["text"]["format"]
    assert fmt["strict"] is True
    schema = fmt["schema"]

    def _assert_strict(node: Any) -> None:
        if isinstance(node, list):
            for item in node:
                _assert_strict(item)
            return
        if not isinstance(node, dict):
            return
        assert "default" not in node
        if node.get("type") == "object" or "properties" in node:
            assert node.get("additionalProperties") is False
            assert set(node.get("required", [])) == set(node.get("properties", {}).keys())
        for val in node.values():
            _assert_strict(val)

    _assert_strict(schema)


def test_runtime_mode_banner_distinguishes_live_vs_vcr(
    dag_mod: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    offline_banner = dag_mod.build_runtime_mode_banner()
    assert "MODE=OFFLINE_VCR_CASSETTE" in offline_banner

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy-key")
    live_banner = dag_mod.build_runtime_mode_banner()
    assert "MODE=LIVE_API" in live_banner
    forced_offline = dag_mod.build_runtime_mode_banner(force_offline=True)
    assert "MODE=OFFLINE_VCR_CASSETTE" in forced_offline


def test_sync_orchestrate_plan_wrapper_supports_sync_and_async_runners(dag_mod: Any) -> None:
    plan = dag_mod.decompose_incident_goal("Sync/async mix", include_billing_check=False)
    runners = {
        "fetch_logs": lambda _ctx: "sync logs ok",
        "fetch_deploy": dag_mod.build_default_incident_runners()["fetch_deploy"],
        "correlate_root_cause": lambda ctx: f"{ctx['fetch_logs']} + {ctx['fetch_deploy']}",
        "draft_report": lambda ctx: f"RCA: {ctx['correlate_root_cause']}",
    }
    res = dag_mod.orchestrate_plan(plan, runners)
    assert len(res.waves) == 3
    assert all(st == "completed" for st in res.statuses.values())
    assert "sync logs ok" in res.outputs["draft_report"]


def test_cli_main_exits_zero(dag_mod: Any) -> None:
    assert dag_mod.main() == 0
