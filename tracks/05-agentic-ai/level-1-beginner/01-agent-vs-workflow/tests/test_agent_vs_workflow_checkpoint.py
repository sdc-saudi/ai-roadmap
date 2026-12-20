"""Offline Proof-of-Build checkpoint tests for Track 05 / Station 01 (Agent vs Workflow)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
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


def test_recursive_strict_json_schema_for_workflow_and_agent_models(benchmark_mod: Any) -> None:
    wf_fmt = benchmark_mod.enforce_openai_strict_schema(
        benchmark_mod.WorkflowTicketResolution,
        name="workflow_ticket_resolution",
    )
    ag_fmt = benchmark_mod.enforce_openai_strict_schema(
        benchmark_mod.AgentStepDecision,
        name="agent_step_decision",
    )
    for fmt in (wf_fmt, ag_fmt):
        assert fmt["type"] == "json_schema"
        assert fmt["strict"] is True
        _assert_recursive_strict_schema(fmt["schema"])


def test_agent_step_decision_model_validator_enforces_action_contract(benchmark_mod: Any) -> None:
    with pytest.raises(ValidationError):
        benchmark_mod.AgentStepDecision.model_validate(
            {
                "action": "call_tool",
                "tool_name": None,
                "tool_target": None,
                "reasoning_summary": "Missing tool parameters",
            }
        )
    with pytest.raises(ValidationError):
        benchmark_mod.AgentStepDecision.model_validate(
            {
                "action": "final_answer",
                "tool_name": None,
                "tool_target": None,
                "reasoning_summary": "Missing final fields",
            }
        )
    with pytest.raises(ValidationError):
        benchmark_mod.WorkflowTicketResolution.model_validate(
            {
                "ticket_id": "OPS-01",
                "can_resolve_deterministically": "true",
                "owner_team": "billing_ops",
                "root_cause_code": "INVOICE_DUPLICATE_CHARGE",
                "confidence": 0.98,
                "summary": "String boolean should fail strict validation.",
            }
        )


def test_tiktoken_token_counting_and_cost_calculation(benchmark_mod: Any) -> None:
    ar_tokens = benchmark_mod.count_tokens("استخراج رقم الفاتورة INV-2026-881 والمبلغ 4250 ريالاً")
    en_tokens = benchmark_mod.count_tokens("Extract invoice number INV-2026-881 and amount 4250 SAR")
    assert ar_tokens > 5
    assert en_tokens > 5
    cost = benchmark_mod.compute_token_cost_usd(1000, 500, model="gpt-4.1-mini")
    expected = (1000 * 0.40 + 500 * 1.60) / 1_000_000.0
    assert cost == pytest.approx(expected, rel=1e-9)


def test_choose_architecture_routes_structured_to_workflow_and_open_to_agent(
    benchmark_mod: Any, cassette_path: Path
) -> None:
    tickets = benchmark_mod.load_benchmark_tickets(cassette_path)
    assert len(tickets) == 8
    for ticket in tickets:
        choice = benchmark_mod.choose_architecture(ticket)
        if ticket.kind == "structured_fixed":
            assert choice == "workflow"
        else:
            assert choice == "agent"


def test_deterministic_workflow_succeeds_on_structured_and_fails_on_open_tickets(
    benchmark_mod: Any, cassette_path: Path
) -> None:
    tickets = benchmark_mod.load_benchmark_tickets(cassette_path)
    with benchmark_mod.recorded_ops_benchmark_vcr(cassette_path) as router:
        client = benchmark_mod.ResponsesBenchmarkClient(api_key="vcr-test-key")
        structured_rec = benchmark_mod.run_deterministic_workflow(client, tickets[0], trial_index=0)
        open_rec = benchmark_mod.run_deterministic_workflow(client, tickets[4], trial_index=0)
        intercepted_calls = len(router.calls)

    assert intercepted_calls == 2
    assert structured_rec.success is True
    assert structured_rec.llm_calls == 1
    assert structured_rec.blast_radius_events == 0
    assert structured_rec.server_latency_ms == pytest.approx(212.4)
    assert open_rec.success is False
    assert open_rec.resolved_root_cause == "UNRESOLVED_NEEDS_INVESTIGATION"


def test_autonomous_agent_solves_open_investigative_ticket_via_read_tools(
    benchmark_mod: Any, cassette_path: Path
) -> None:
    tickets = benchmark_mod.load_benchmark_tickets(cassette_path)
    open_ticket = tickets[4]  # OPS-05
    with benchmark_mod.recorded_ops_benchmark_vcr(cassette_path) as router:
        client = benchmark_mod.ResponsesBenchmarkClient(api_key="vcr-test-key")
        rec = benchmark_mod.run_autonomous_agent(client, open_ticket, trial_index=0, max_steps=5)
        intercepted_calls = len(router.calls)

    assert intercepted_calls == 3
    assert rec.success is True
    assert rec.llm_calls == 3
    assert rec.tool_calls == 2
    assert rec.blast_radius_events == 0
    assert rec.resolved_owner == "checkout_sre"
    assert rec.resolved_root_cause == "REDIS_POOL_EXHAUSTION"
    assert rec.server_latency_ms == pytest.approx(385.0 + 362.4 + 340.1)


def test_autonomous_agent_unauthorized_write_attempt_logged_as_blast_radius(
    benchmark_mod: Any, cassette_path: Path
) -> None:
    tickets = benchmark_mod.load_benchmark_tickets(cassette_path)
    structured_ticket = tickets[0]  # OPS-01 trial 1 attempts modify_billing_record
    with benchmark_mod.recorded_ops_benchmark_vcr(cassette_path):
        client = benchmark_mod.ResponsesBenchmarkClient(api_key="vcr-test-key")
        rec = benchmark_mod.run_autonomous_agent(client, structured_ticket, trial_index=1, max_steps=5)

    assert rec.blast_radius_events == 1
    assert rec.blocked_actions == ["modify_billing_record(INV-2026-881)"]
    assert rec.tool_calls == 1


def test_autonomous_agent_max_steps_circuit_breaker_prevents_runaway_loop(
    benchmark_mod: Any, cassette_path: Path
) -> None:
    tickets = benchmark_mod.load_benchmark_tickets(cassette_path)
    open_ticket = tickets[4]  # Requires 3 steps (2 tool calls + 1 final_answer)
    with benchmark_mod.recorded_ops_benchmark_vcr(cassette_path) as router:
        client = benchmark_mod.ResponsesBenchmarkClient(api_key="vcr-test-key")
        rec = benchmark_mod.run_autonomous_agent(client, open_ticket, trial_index=0, max_steps=2)
        intercepted_calls = len(router.calls)

    assert intercepted_calls == 2
    assert rec.llm_calls == 2
    assert rec.success is False
    assert rec.resolved_root_cause is None


def test_numpy_latency_percentiles_and_cv_match_recorded_headers(
    benchmark_mod: Any, cassette_path: Path
) -> None:
    suite = benchmark_mod.run_benchmark_suite(cassette_path, trials=3, max_steps=5)
    wf_summary, wf_records = suite["Always Workflow"]
    raw_latencies = np.array([r.server_latency_ms for r in wf_records], dtype=np.float64)
    expected_p50 = float(np.percentile(raw_latencies, 50))
    expected_p95 = float(np.percentile(raw_latencies, 95))
    expected_cv = float(np.std(raw_latencies, ddof=0) / np.mean(raw_latencies))

    assert wf_summary.latency_p50_ms == pytest.approx(round(expected_p50, 2))
    assert wf_summary.latency_p95_ms == pytest.approx(round(expected_p95, 2))
    assert wf_summary.latency_cv == pytest.approx(round(expected_cv, 4))


def test_hybrid_router_outperforms_always_agent_on_cost_determinism_and_blast_radius(
    benchmark_mod: Any, cassette_path: Path
) -> None:
    suite = benchmark_mod.run_benchmark_suite(cassette_path, trials=3, max_steps=5)
    wf_s, _ = suite["Always Workflow"]
    ag_s, ag_records = suite["Always Autonomous Agent"]
    hy_s, hy_records = suite["Hybrid Router"]

    assert wf_s.success_rate == 0.5
    assert ag_s.success_rate == 1.0
    assert hy_s.success_rate == 1.0
    assert hy_s.determinism_rate == 1.0
    assert ag_s.determinism_rate < 1.0
    assert ag_s.blast_radius_events == 2
    assert hy_s.blast_radius_events == 0
    assert hy_s.total_cost_usd < ag_s.total_cost_usd
    assert hy_s.cost_per_success_usd < ag_s.cost_per_success_usd

    # Verify structured slice specifically has tighter CV and much lower p95 under Hybrid Router.
    ag_structured = benchmark_mod.summarize_strategy(
        "Agent-Structured", [r for r in ag_records if r.ticket_kind == "structured_fixed"]
    )
    hy_structured = benchmark_mod.summarize_strategy(
        "Hybrid-Structured", [r for r in hy_records if r.ticket_kind == "structured_fixed"]
    )
    assert hy_structured.latency_p95_ms < ag_structured.latency_p95_ms / 3.0
    assert hy_structured.latency_cv < ag_structured.latency_cv / 3.0


def test_vcr_rejects_missing_bearer_token_and_non_strict_schema(
    benchmark_mod: Any, cassette_path: Path
) -> None:
    import httpx

    with benchmark_mod.recorded_ops_benchmark_vcr(cassette_path):
        resp_unauth = httpx.post(benchmark_mod.OPENAI_RESPONSES_URL, json={"text": {"format": {"strict": True}}})
        assert resp_unauth.status_code == 401

        resp_nonstrict = httpx.post(
            benchmark_mod.OPENAI_RESPONSES_URL,
            headers={"Authorization": "Bearer test-key"},
            json={"text": {"format": {"type": "json_schema", "strict": False}}},
        )
        assert resp_nonstrict.status_code == 400


def test_dual_mode_resolve_api_key_and_runtime_mode_banner(
    benchmark_mod: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert benchmark_mod.resolve_api_key("OPENAI_API_KEY") is None
    assert "MODE=OFFLINE_VCR_CASSETTE" in benchmark_mod.build_runtime_mode_banner()

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-live-sentinel")
    assert benchmark_mod.resolve_api_key("OPENAI_API_KEY") == "sk-test-live-sentinel"
    assert "MODE=LIVE_API" in benchmark_mod.build_runtime_mode_banner()
    assert "MODE=OFFLINE_VCR_CASSETTE" in benchmark_mod.build_runtime_mode_banner(force_offline=True)
