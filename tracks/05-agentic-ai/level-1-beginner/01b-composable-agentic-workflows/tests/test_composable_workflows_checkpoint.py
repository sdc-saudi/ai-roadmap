"""Offline Proof-of-Build checkpoint tests for Track 05 / Station 01b (Composable Agentic Workflows)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError


def _assert_recursive_strict_schema(node: Any) -> None:
    """Assert OpenAI strict JSON Schema invariants recursively across root and $defs."""
    if isinstance(node, list):
        for item in node:
            _assert_recursive_strict_schema(item)
        return
    if not isinstance(node, dict):
        return
    assert "default" not in node, f"Strict schema must strip default keys: {node}"
    if "$ref" in node:
        assert list(node.keys()) == ["$ref"], f"$ref must not carry sibling keys: {node}"
        return
    if node.get("type") == "object" or "properties" in node:
        assert node.get("additionalProperties") is False
        props = node.get("properties", {})
        assert set(node.get("required", [])) == set(props.keys())
    for val in node.values():
        _assert_recursive_strict_schema(val)


def test_recursive_strict_schema_enforced_across_nested_workflow_models(workflows_mod: Any) -> None:
    models = [
        (workflows_mod.AdvisoryDraft, "advisory_draft"),
        (workflows_mod.RouteClassification, "route_classification"),
        (workflows_mod.OrchestratorPlan, "orchestrator_plan"),
        (workflows_mod.EvaluationVerdict, "evaluation_verdict"),
    ]
    for model_cls, name in models:
        fmt = workflows_mod.enforce_openai_strict_schema(model_cls, name=name)
        assert fmt["type"] == "json_schema"
        assert fmt["strict"] is True
        _assert_recursive_strict_schema(fmt["schema"])
    # Verify nested WorkerTaskSpec inside $defs of OrchestratorPlan
    plan_fmt = workflows_mod.enforce_openai_strict_schema(workflows_mod.OrchestratorPlan, name="orchestrator_plan")
    nested = plan_fmt["schema"]["$defs"]["WorkerTaskSpec"]
    assert nested["additionalProperties"] is False
    assert set(nested["required"]) == {"worker_id", "focus_area", "instructions"}


def test_pattern1_prompt_chaining_clean_pass_on_first_attempt(
    workflows_mod: Any, cassette_path: Path
) -> None:
    async def _run() -> tuple[Any, int]:
        with workflows_mod.recorded_patterns_vcr(cassette_path) as router:
            client = workflows_mod.AsyncResponsesWorkflowClient(api_key="vcr-test-key")
            result = await workflows_mod.run_prompt_chain(
                client,
                incident_id="INC-2026-501",
                raw_incident_brief="تباطؤ مؤقت في بوابة مدى.",
                step1_scenario_prefix="chain_step1_clean",
                step2_scenario="chain_step2_publish",
                allow_repair=True,
            )
            return result, len(router.calls)

    res, calls = asyncio.run(_run())
    assert calls == 2
    assert res.gate_repairs_used == 0
    assert res.gate_violations_caught == []
    assert res.published.approved_for_broadcast is True
    assert res.published.incident_id == "INC-2026-501"


def test_pattern1_prompt_chaining_gate_fails_fast_when_repair_disabled(
    workflows_mod: Any, cassette_path: Path
) -> None:
    async def _run() -> int:
        with workflows_mod.recorded_patterns_vcr(cassette_path) as router:
            client = workflows_mod.AsyncResponsesWorkflowClient(api_key="vcr-test-key")
            with pytest.raises(workflows_mod.ChainGateFailedError) as exc_info:
                await workflows_mod.run_prompt_chain(
                    client,
                    incident_id="INC-2026-502",
                    raw_incident_brief="تأخر الإشعارات.",
                    step1_scenario_prefix="chain_step1_leaky",
                    step2_scenario="chain_step2_publish_502",
                    allow_repair=False,
                )
            assert len(exc_info.value.violations) == 3
            assert exc_info.value.attempts == 1
            return len(router.calls)

    calls = asyncio.run(_run())
    # Must stop before calling Step 2!
    assert calls == 1


def test_pattern1_prompt_chaining_bounded_repair_recovers_before_step2(
    workflows_mod: Any, cassette_path: Path
) -> None:
    async def _run() -> tuple[Any, int]:
        with workflows_mod.recorded_patterns_vcr(cassette_path) as router:
            client = workflows_mod.AsyncResponsesWorkflowClient(api_key="vcr-test-key")
            result = await workflows_mod.run_prompt_chain(
                client,
                incident_id="INC-2026-502",
                raw_incident_brief="تأخر الإشعارات.",
                step1_scenario_prefix="chain_step1_leaky",
                step2_scenario="chain_step2_publish_502",
                allow_repair=True,
                max_repairs=1,
            )
            return result, len(router.calls)

    res, calls = asyncio.run(_run())
    assert calls == 3  # Step 1 attempt 0 (blocked) + Step 1 attempt 1 (repaired) + Step 2 publish
    assert res.gate_repairs_used == 1
    assert len(res.gate_violations_caught) == 3
    assert "INC-2026-502" in res.draft.body_ar
    assert res.published.approved_for_broadcast is True


def test_pattern2_routing_dispatches_tiers_and_enforces_security_tier_invariant(
    workflows_mod: Any, cassette_path: Path
) -> None:
    # Pydantic model_validator must reject downgrading security_escalation to tier_fast.
    with pytest.raises(ValidationError):
        workflows_mod.RouteClassification.model_validate(
            {
                "route": "security_escalation",
                "model_tier": "tier_fast",
                "confidence": 0.95,
                "rationale": "Attempted downgrade of security escalation to fast tier.",
            }
        )

    async def _run() -> tuple[Any, Any]:
        with workflows_mod.recorded_patterns_vcr(cassette_path):
            client = workflows_mod.AsyncResponsesWorkflowClient(api_key="vcr-test-key")
            bill = await workflows_mod.run_routed_workflow(
                client,
                request_text="أريد تحميل فاتورة ضريبة القيمة المضافة.",
                classify_scenario="route_classify_billing",
                handler_scenario="route_handle_billing",
            )
            sec = await workflows_mod.run_routed_workflow(
                client,
                request_text="تسريب مفتاح API إنتاجي.",
                classify_scenario="route_classify_security",
                handler_scenario="route_handle_security",
            )
            return bill, sec

    bill, sec = asyncio.run(_run())
    assert bill.classification.model_tier == "tier_fast"
    assert bill.handler_output.model_used == "gpt-4.1-mini"
    assert bill.handler_output.escalation_required is False
    assert sec.classification.model_tier == "tier_reasoning"
    assert sec.handler_output.model_used == "o4-mini"
    assert sec.handler_output.escalation_required is True


def test_pattern3a_parallel_sectioning_merges_three_specialists_with_speedup(
    workflows_mod: Any, cassette_path: Path
) -> None:
    async def _run() -> tuple[Any, int]:
        with workflows_mod.recorded_patterns_vcr(cassette_path) as router:
            client = workflows_mod.AsyncResponsesWorkflowClient(api_key="vcr-test-key")
            report = await workflows_mod.run_parallel_sectioning(
                client,
                launch_brief="Saudi fintech instant-transfer v2 launch.",
            )
            return report, len(router.calls)

    report, calls = asyncio.run(_run())
    assert calls == 3
    assert {s.section_name for s in report.sections} == {
        "pdpl_compliance",
        "security_posture",
        "arabic_ux_clarity",
    }
    assert report.overall_status == "warn"
    assert report.sequential_latency_ms == pytest.approx(265.0 + 310.5 + 229.3)
    assert report.parallel_critical_path_ms == pytest.approx(310.5)
    assert report.speedup_factor > 2.5


def test_pattern3b_parallel_voting_enforces_majority_quorum_for_approve_and_reject(
    workflows_mod: Any, cassette_path: Path
) -> None:
    async def _run() -> tuple[Any, Any]:
        with workflows_mod.recorded_patterns_vcr(cassette_path):
            client = workflows_mod.AsyncResponsesWorkflowClient(api_key="vcr-test-key")
            ok_vote = await workflows_mod.run_parallel_voting(
                client,
                change_request="Canary 5% rollout with rollback trigger.",
                scenario_prefix="parallel_vote_approve",
                num_voters=3,
            )
            rej_vote = await workflows_mod.run_parallel_voting(
                client,
                change_request="Destructive DROP COLUMN without backup.",
                scenario_prefix="parallel_vote_reject",
                num_voters=3,
            )
            return ok_vote, rej_vote

    ok_vote, rej_vote = asyncio.run(_run())
    assert ok_vote.approved is True
    assert ok_vote.votes_for == 2 and ok_vote.votes_against == 1 and ok_vote.quorum_required == 2
    assert len(ok_vote.dissent_rationales) == 1
    assert rej_vote.approved is False
    assert rej_vote.votes_for == 1 and rej_vote.votes_against == 2
    assert len(rej_vote.dissent_rationales) == 1

    with pytest.raises(ValueError):
        asyncio.run(
            workflows_mod.run_parallel_voting(
                workflows_mod.AsyncResponsesWorkflowClient(api_key="vcr-test-key"),
                change_request="Even voter count rejected.",
                num_voters=4,
            )
        )


def test_pattern4_orchestrator_workers_plans_fans_out_and_synthesizes(
    workflows_mod: Any, cassette_path: Path
) -> None:
    async def _run() -> tuple[Any, int]:
        with workflows_mod.recorded_patterns_vcr(cassette_path) as router:
            client = workflows_mod.AsyncResponsesWorkflowClient(api_key="vcr-test-key")
            res = await workflows_mod.run_orchestrator_workers(
                client,
                objective_prompt="Prepare Saudi Cloud Migration Readiness Brief.",
            )
            return res, len(router.calls)

    res, calls = asyncio.run(_run())
    assert calls == 5  # 1 orchestrator + 3 parallel workers + 1 synthesizer
    planned_ids = [t.worker_id for t in res.plan.subtasks]
    worker_ids = [w.worker_id for w in res.worker_outputs]
    assert planned_ids == worker_ids == res.synthesized.worker_ids_used
    assert res.synthesized.overall_readiness == "ready_with_monitoring"


def test_pattern5_evaluator_optimizer_converges_before_max_iterations(
    workflows_mod: Any, cassette_path: Path
) -> None:
    async def _run() -> tuple[Any, int]:
        with workflows_mod.recorded_patterns_vcr(cassette_path) as router:
            client = workflows_mod.AsyncResponsesWorkflowClient(api_key="vcr-test-key")
            res = await workflows_mod.run_evaluator_optimizer(
                client,
                policy_prompt="سياسة الاحتفاظ بسجلات التدقيق وفق PDPL.",
                scenario_prefix="converge",
                target_score=0.85,
                max_iterations=3,
            )
            return res, len(router.calls)

    res, calls = asyncio.run(_run())
    assert calls == 4  # 2 iterations * (1 generator + 1 evaluator)
    assert res.converged is True
    assert res.stopped_by_circuit_breaker is False
    assert res.iterations_used == 2
    assert res.score_history == [0.58, 0.93]
    assert res.final_score == pytest.approx(0.93)


def test_pattern5_evaluator_optimizer_circuit_breaker_stops_stalled_loop(
    workflows_mod: Any, cassette_path: Path
) -> None:
    async def _run() -> tuple[Any, int]:
        with workflows_mod.recorded_patterns_vcr(cassette_path) as router:
            client = workflows_mod.AsyncResponsesWorkflowClient(api_key="vcr-test-key")
            res = await workflows_mod.run_evaluator_optimizer(
                client,
                policy_prompt="مسودة سياسة غير مكتملة.",
                scenario_prefix="stalled",
                target_score=0.85,
                max_iterations=2,
            )
            return res, len(router.calls)

    res, calls = asyncio.run(_run())
    assert calls == 4  # Hard cap at 2 iterations * 2 calls
    assert res.converged is False
    assert res.stopped_by_circuit_breaker is True
    assert res.iterations_used == 2
    assert res.score_history == [0.42, 0.54]


def test_vcr_enforces_bearer_auth_and_strict_json_schema_format(
    workflows_mod: Any, cassette_path: Path
) -> None:
    async def _run() -> tuple[int, int]:
        with workflows_mod.recorded_patterns_vcr(cassette_path):
            async with httpx.AsyncClient() as client:
                r1 = await client.post(
                    workflows_mod.OPENAI_RESPONSES_URL,
                    json={"text": {"format": {"type": "json_schema", "strict": True}}},
                )
                r2 = await client.post(
                    workflows_mod.OPENAI_RESPONSES_URL,
                    headers={"Authorization": "Bearer vcr-key"},
                    json={"text": {"format": {"type": "json_schema", "strict": False}}},
                )
                return r1.status_code, r2.status_code

    s1, s2 = asyncio.run(_run())
    assert s1 == 401
    assert s2 == 400


def test_dual_mode_resolve_api_key_and_runtime_mode_banner(
    workflows_mod: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert workflows_mod.resolve_api_key("OPENAI_API_KEY") is None
    assert "MODE=OFFLINE_VCR_CASSETTE" in workflows_mod.build_runtime_mode_banner()

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-live-sentinel")
    assert workflows_mod.resolve_api_key("OPENAI_API_KEY") == "sk-test-live-sentinel"
    assert "MODE=LIVE_API" in workflows_mod.build_runtime_mode_banner()
    assert "MODE=OFFLINE_VCR_CASSETTE" in workflows_mod.build_runtime_mode_banner(force_offline=True)
