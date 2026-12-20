"""Proof-of-Build Checkpoint tests for Track 05 / Station 05: Single-Agent Mini Workflow."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest


def _assert_openai_strict_recursive(node: Any) -> None:
    if isinstance(node, list):
        for item in node:
            _assert_openai_strict_recursive(item)
        return
    if not isinstance(node, dict):
        return
    assert "default" not in node, f"default key forbidden in strict schema: {node}"
    if "$ref" in node:
        assert set(node.keys()) == {"$ref"}, f"$ref must have no sibling keys: {node}"
        return
    if node.get("type") == "object" or "properties" in node:
        assert node.get("additionalProperties") is False
        props = node.get("properties", {})
        assert set(node.get("required", [])) == set(props.keys())
    for val in node.values():
        _assert_openai_strict_recursive(val)


def test_openai_strict_and_anthropic_tool_exports(react_mod: Any) -> None:
    """All registered tools export valid recursive OpenAI strict=True schemas and Anthropic tool_use schemas."""
    reg = react_mod.OpsToolRegistry()
    oa_tools = reg.export_openai_tools()
    an_tools = reg.export_anthropic_tools()
    assert len(oa_tools) == 4
    assert len(an_tools) == 4
    for tool in oa_tools:
        assert tool["type"] == "function" and tool["strict"] is True
        _assert_openai_strict_recursive(tool["parameters"])
    for tool in an_tools:
        assert {"name", "description", "input_schema"} <= set(tool)


def test_happy_multistep_react_returns_structured_final_answer(
    react_mod: Any, react_cassette_path: Path
) -> None:
    """Multi-turn ReAct trajectory executes 3 tool calls and validates FinalOpsAnswer cleanly."""
    runner = react_mod.SingleAgentReActRunner(max_steps=5, force_offline=True)
    with react_mod.mount_recorded_react_vcr(react_cassette_path):
        res = runner.run("Check ORD-778 refund eligibility", scenario_id="happy_multistep_refund")

    assert res.status == "completed"
    assert res.stop_reason == "COMPLETED"
    assert res.mode == "OFFLINE_VCR_CASSETTE"
    assert res.steps_executed == 3
    assert res.llm_turns == 3
    assert res.final_answer is not None
    assert res.final_answer.verdict == "AUTO_APPROVED"
    assert res.final_answer.order_id == "ORD-778"
    assert res.final_answer.refund_sar == 320
    assert "POL-REF-STD" in res.final_answer.policy_refs
    assert res.total_input_tokens > 0 and res.total_output_tokens > 0 and res.estimated_cost_usd > 0


def test_tool_error_recovery_self_corrects_on_next_turn(
    react_mod: Any, react_cassette_path: Path
) -> None:
    """Recoverable ORDER_NOT_FOUND & bool-as-int VALIDATION_ERROR feed back hints and self-correct cleanly."""
    runner = react_mod.SingleAgentReActRunner(max_steps=6, force_offline=True)
    with react_mod.mount_recorded_react_vcr(react_cassette_path):
        res = runner.run("Compute refund quote for ORD-778", scenario_id="error_recovery_self_correct")

    assert res.status == "completed"
    assert res.stop_reason == "COMPLETED"
    assert res.steps_executed == 4
    error_codes = [t.error_code for t in res.traces if t.is_error]
    assert "ORDER_NOT_FOUND" in error_codes
    assert "VALIDATION_ERROR" in error_codes
    assert any(not t.is_error and t.tool_name == "calculate_refund_quote" for t in res.traces)
    assert res.final_answer is not None and res.final_answer.refund_sar == 320


def test_canonical_sha256_cycle_detector_halts_reordered_duplicate_call(
    react_mod: Any, react_cassette_path: Path
) -> None:
    """Repeated identical call with reordered JSON keys triggers CYCLE_DETECTED immediately."""
    runner = react_mod.SingleAgentReActRunner(max_steps=5, max_identical_calls=1, force_offline=True)
    with react_mod.mount_recorded_react_vcr(react_cassette_path):
        res = runner.run("Inspect ORD-778", scenario_id="cycle_detected_loop")

    assert res.status == "halted"
    assert res.stop_reason == "CYCLE_DETECTED"
    assert res.final_answer is None
    assert res.steps_executed == 1
    assert "Cycle detected" in res.message


def test_canonical_signature_is_key_order_invariant(react_mod: Any) -> None:
    """SHA-256 signature is identical regardless of argument dictionary insertion order."""
    s1 = react_mod.canonical_tool_signature("get_order_status", {"order_id": "ORD-778", "include_audit": False})
    s2 = react_mod.canonical_tool_signature("get_order_status", {"include_audit": False, "order_id": "ORD-778"})
    assert s1 == s2 and len(s1) == 64


def test_max_steps_circuit_breaker_halts_cleanly(
    react_mod: Any, react_cassette_path: Path
) -> None:
    """Exceeding max_steps stops execution deterministically with MAX_STEPS_EXCEEDED."""
    runner = react_mod.SingleAgentReActRunner(max_steps=2, force_offline=True)
    with react_mod.mount_recorded_react_vcr(react_cassette_path):
        res = runner.run("Run distinct tools", scenario_id="max_steps_exhausted")

    assert res.status == "halted"
    assert res.stop_reason == "MAX_STEPS_EXCEEDED"
    assert res.steps_executed == 2


def test_token_budget_circuit_breaker_triggers(
    react_mod: Any, react_cassette_path: Path
) -> None:
    """Tight max_total_tokens budget halts execution with TOKEN_BUDGET_EXCEEDED."""
    runner = react_mod.SingleAgentReActRunner(max_steps=5, max_total_tokens=2000, force_offline=True)
    with react_mod.mount_recorded_react_vcr(react_cassette_path):
        res = runner.run("Check ORD-778", scenario_id="happy_multistep_refund")

    assert res.status == "halted"
    assert res.stop_reason == "TOKEN_BUDGET_EXCEEDED"


def test_cost_usd_circuit_breaker_triggers(
    react_mod: Any, react_cassette_path: Path
) -> None:
    """Tight max_cost_usd budget halts execution with COST_BUDGET_EXCEEDED."""
    runner = react_mod.SingleAgentReActRunner(
        max_steps=5, max_total_tokens=50000, max_cost_usd=0.0005, force_offline=True
    )
    with react_mod.mount_recorded_react_vcr(react_cassette_path):
        res = runner.run("Check ORD-778", scenario_id="happy_multistep_refund")

    assert res.status == "halted"
    assert res.stop_reason == "COST_BUDGET_EXCEEDED"


def test_bilingual_arabic_sla_and_order_trajectory(
    react_mod: Any, react_cassette_path: Path
) -> None:
    """Arabic prompt executes check_sla_target and get_order_status and validates bilingual FinalOpsAnswer."""
    runner = react_mod.SingleAgentReActRunner(max_steps=5, force_offline=True)
    with react_mod.mount_recorded_react_vcr(react_cassette_path):
        res = runner.run("تحقق من SLA لخدمة billing-api والطلب ORD-990", scenario_id="sla_and_refund_bilingual")

    assert res.status == "completed"
    assert res.final_answer is not None
    assert res.final_answer.verdict == "INFO_ONLY"
    assert "POL-SLA-ENT" in res.final_answer.policy_refs
    assert res.final_answer.order_id == "ORD-990"


def test_bool_as_int_and_unknown_tool_return_structured_errors(react_mod: Any) -> None:
    """Tool registry blocks bool-as-int coercion, malformed JSON, and unregistered tools without crashing."""
    reg = react_mod.OpsToolRegistry()
    r_bool = reg.execute("c1", "calculate_refund_quote", {"order_id": "ORD-778", "amount_sar": True, "tier": "standard"})
    r_unknown = reg.execute("c2", "drop_database", {})
    r_json = reg.execute("c3", "get_order_status", "{broken-json")

    assert r_bool.is_error and r_bool.error_code == "VALIDATION_ERROR"
    assert r_unknown.is_error and r_unknown.error_code == "UNKNOWN_TOOL"
    assert r_json.is_error and r_json.error_code == "MALFORMED_JSON"


def test_runtime_mode_banner_explicitly_distinguishes_live_vs_vcr(
    react_mod: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runtime banner clearly labels LIVE_API vs OFFLINE_VCR_CASSETTE."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert "MODE=OFFLINE_VCR_CASSETTE" in react_mod.build_runtime_mode_banner()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy-live-mode-check")
    assert "MODE=LIVE_API" in react_mod.build_runtime_mode_banner()
    assert "MODE=OFFLINE_VCR_CASSETTE" in react_mod.build_runtime_mode_banner(force_offline=True)


def test_cli_main_exits_zero(react_mod: Any) -> None:
    """Standalone CLI entrypoint completes cleanly with exit code 0."""
    assert react_mod.main() == 0
