"""Proof-of-Build checkpoint tests for Track 05 / Station 02 (Tool & Function Calling)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest


def _assert_openai_strict_invariants(node: Any, path: str = "$") -> None:
    """Recursively verify OpenAI strict=True JSON Schema invariants on every nested node."""
    if isinstance(node, list):
        for idx, item in enumerate(node):
            _assert_openai_strict_invariants(item, f"{path}[{idx}]")
        return
    if not isinstance(node, dict):
        return

    assert "default" not in node, f"Forbidden 'default' key found at {path}"
    if "$ref" in node:
        assert set(node.keys()) == {"$ref"}, f"$ref node at {path} has forbidden sibling keys: {list(node.keys())}"
        return

    if node.get("type") == "object" or "properties" in node:
        assert node.get("additionalProperties") is False, f"Missing additionalProperties=False at {path}"
        props = node.get("properties", {})
        assert set(node.get("required", [])) == set(props.keys()), f"required mismatch at {path}"

    for key, val in node.items():
        _assert_openai_strict_invariants(val, f"{path}.{key}")


def test_default_registry_exposes_core_operations_tools(dispatcher_mod: Any) -> None:
    """Default registry must include calculate_sla_credit, lookup_service_owner, and check_service_slo."""
    registry = dispatcher_mod.build_default_registry()
    assert registry.tool_names() == [
        "calculate_sla_credit",
        "check_service_slo",
        "lookup_service_owner",
    ]


def test_bool_as_int_is_explicitly_rejected_on_all_integer_arguments(dispatcher_mod: Any) -> None:
    """Python bool (subclass of int) must be rejected for StrictInt fields like downtime_minutes and window_days."""
    registry = dispatcher_mod.build_default_registry()

    res_true = registry.dispatch_call("c-bool-1", "calculate_sla_credit", {"downtime_minutes": True})
    assert res_true.is_error is True
    assert res_true.error_code == "VALIDATION_ERROR"
    assert "bool" in (res_true.error_message or "").lower()

    res_false = registry.dispatch_call("c-bool-2", "check_service_slo", {"service_id": "billing-api", "window_days": False})
    assert res_false.is_error is True
    assert res_false.error_code == "VALIDATION_ERROR"
    assert "bool" in (res_false.error_message or "").lower()


def test_extra_fields_and_invalid_constraints_are_rejected(dispatcher_mod: Any) -> None:
    """ConfigDict(extra='forbid') and field constraints must block undeclared keys and out-of-range values."""
    registry = dispatcher_mod.build_default_registry()

    extra_res = registry.dispatch_call(
        "c-extra",
        "calculate_sla_credit",
        {"downtime_minutes": 20, "tier": "standard", "override_credit": 9999},
    )
    assert extra_res.is_error is True
    assert extra_res.error_code == "VALIDATION_ERROR"
    assert any(d["field"] == "override_credit" for d in extra_res.validation_details)

    neg_res = registry.dispatch_call("c-neg", "calculate_sla_credit", {"downtime_minutes": -10})
    assert neg_res.is_error is True
    assert neg_res.error_code == "VALIDATION_ERROR"


def test_openai_responses_strict_schema_enforces_recursive_invariants(dispatcher_mod: Any) -> None:
    """Exported OpenAI Responses API tool schemas must satisfy strict=True recursively across $defs and $ref."""
    registry = dispatcher_mod.build_default_registry()
    tools = registry.export_openai_tools()
    assert len(tools) == 3

    for tool in tools:
        assert tool["type"] == "function"
        assert tool["strict"] is True
        assert isinstance(tool["name"], str) and tool["name"]
        assert isinstance(tool["description"], str) and tool["description"]
        _assert_openai_strict_invariants(tool["parameters"], f"${tool['name']}")

    sla_tool = next(t for t in tools if t["name"] == "calculate_sla_credit")
    assert "OutageContext" in sla_tool["parameters"]["$defs"]
    context_prop = sla_tool["parameters"]["properties"]["context"]
    assert any(branch == {"$ref": "#/$defs/OutageContext"} for branch in context_prop["anyOf"])


def test_anthropic_tool_use_schema_export_structure(dispatcher_mod: Any) -> None:
    """Exported Anthropic tools must expose name, description, and strict input_schema with additionalProperties=False."""
    registry = dispatcher_mod.build_default_registry()
    anthropic_tools = registry.export_anthropic_tools()
    assert len(anthropic_tools) == 3

    for tool in anthropic_tools:
        assert set(tool.keys()) == {"name", "description", "input_schema"}
        schema = tool["input_schema"]
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False


def test_lookup_service_owner_and_slo_happy_and_error_paths(dispatcher_mod: Any) -> None:
    """lookup_service_owner and check_service_slo must return structured outputs and actionable hints on unknown slugs."""
    registry = dispatcher_mod.build_default_registry()

    owner_ok = registry.dispatch_call("c-own", "lookup_service_owner", {"service_id": "billing-api"})
    assert owner_ok.ok is True
    assert owner_ok.output is not None
    assert owner_ok.output["owner_team"] == "FinOps Core Team"

    slo_ok = registry.dispatch_call("c-slo", "check_service_slo", {"service_id": "billing-api", "window_days": 30})
    assert slo_ok.ok is True
    assert slo_ok.output is not None
    assert slo_ok.output["breached"] is True

    owner_err = registry.dispatch_call("c-miss", "lookup_service_owner", {"service_id": "nonexistent-svc"})
    assert owner_err.is_error is True
    assert owner_err.error_code == "SERVICE_NOT_FOUND"
    assert "billing-api" in (owner_err.hint or "")


def test_unknown_tool_and_malformed_json_return_structured_errors(dispatcher_mod: Any) -> None:
    """Unknown tool names and malformed JSON strings must never crash the dispatcher."""
    registry = dispatcher_mod.build_default_registry()

    unknown_res = registry.dispatch_json('{"call_id": "c-unk", "name": "drop_database", "arguments": {}}')
    assert unknown_res.is_error is True
    assert unknown_res.error_code == "UNKNOWN_TOOL"
    assert "lookup_service_owner" in (unknown_res.hint or "")

    bad_json_res = registry.dispatch_json('{"call_id": "c-bad", "name": "lookup_service_owner"')
    assert bad_json_res.is_error is True
    assert bad_json_res.error_code == "MALFORMED_JSON"

    bad_args_str = registry.dispatch_call("c-args", "lookup_service_owner", "{not valid json")
    assert bad_args_str.is_error is True
    assert bad_args_str.error_code == "MALFORMED_JSON"


def test_parallel_tool_dispatch_executes_multiple_calls_in_order(dispatcher_mod: Any) -> None:
    """dispatch_parallel must execute multiple simultaneous tool calls and preserve call_id correlation."""
    registry = dispatcher_mod.build_default_registry()
    batch = [
        {"call_id": "p1", "name": "lookup_service_owner", "arguments": '{"service_id": "auth-gateway"}'},
        {"call_id": "p2", "name": "check_service_slo", "arguments": '{"service_id": "auth-gateway", "window_days": 14}'},
        {"call_id": "p3", "name": "calculate_sla_credit", "arguments": '{"downtime_minutes": 10, "tier": "standard"}'},
    ]
    results = registry.dispatch_parallel(batch)
    assert [r.call_id for r in results] == ["p1", "p2", "p3"]
    assert all(r.ok for r in results)
    assert results[0].output["owner_team"] == "Platform Security Team"
    assert results[1].output["breached"] is False
    assert results[2].output["credit_sar"] == 15.0


def test_tool_result_formats_both_openai_and_anthropic_payloads(dispatcher_mod: Any) -> None:
    """ToolResult must serialize cleanly into both OpenAI function_call_output and Anthropic tool_result blocks."""
    registry = dispatcher_mod.build_default_registry()
    err_res = registry.dispatch_call("call-99", "calculate_sla_credit", {"downtime_minutes": True})

    oai_msg = err_res.to_openai_function_call_output()
    assert oai_msg["type"] == "function_call_output"
    assert oai_msg["call_id"] == "call-99"
    oai_payload = json.loads(oai_msg["output"])
    assert oai_payload["is_error"] is True
    assert oai_payload["error_code"] == "VALIDATION_ERROR"

    anth_msg = err_res.to_anthropic_tool_result()
    assert anth_msg["type"] == "tool_result"
    assert anth_msg["tool_use_id"] == "call-99"
    assert anth_msg["is_error"] is True
    anth_payload = json.loads(anth_msg["content"])
    assert anth_payload["error_code"] == "VALIDATION_ERROR"


def test_vcr_parallel_tool_calling_single_turn_batch(dispatcher_mod: Any, cassette_path: Path) -> None:
    """VCR Scenario 1: Model emits 3 parallel calls in Turn 1 and synthesizes the final answer on Turn 2."""
    registry = dispatcher_mod.build_default_registry()
    with dispatcher_mod.recorded_tool_calls_vcr(cassette_path) as router:
        agent = dispatcher_mod.ToolCallingAgentLoop(registry, api_key="vcr-offline-cassette-key")
        trace = agent.run(
            "Triage incident INC-2026 on billing-api in me-central-1 with 45m enterprise downtime.",
            max_turns=5,
        )
        assert trace.turns == 2
        assert len(trace.tool_results) == 3
        assert all(r.ok for r in trace.tool_results)
        assert "180.0 SAR" in trace.final_answer
        assert "FinOps Core Team" in trace.final_answer
        assert len(router.calls) == 2

        # Verify Turn 2 HTTP request actually carried all 3 function_call_output items
        turn2_body = json.loads(router.calls[1].request.content.decode("utf-8"))
        outputs_sent = [item for item in turn2_body["input"] if item.get("type") == "function_call_output"]
        assert len(outputs_sent) == 3


def test_vcr_multi_turn_self_correction_on_bool_and_unknown_service(
    dispatcher_mod: Any, cassette_path: Path
) -> None:
    """VCR Scenario 2: Structured is_error=True payloads enable the model to self-correct on Turn 2."""
    registry = dispatcher_mod.build_default_registry()
    with dispatcher_mod.recorded_tool_calls_vcr(cassette_path) as router:
        agent = dispatcher_mod.ToolCallingAgentLoop(registry, api_key="vcr-offline-cassette-key")
        trace = agent.run("Run SELF-CORRECT-30 for billing-api enterprise 30m outage.", max_turns=5)

        assert trace.turns == 3
        assert len(trace.tool_results) == 4
        assert trace.tool_results[0].is_error is True
        assert trace.tool_results[0].error_code == "VALIDATION_ERROR"
        assert trace.tool_results[1].is_error is True
        assert trace.tool_results[1].error_code == "SERVICE_NOT_FOUND"
        assert trace.tool_results[2].ok is True
        assert trace.tool_results[3].ok is True
        assert "120.0 SAR" in trace.final_answer

        # Confirm structured error hints were actually transmitted back to the model in Turn 2
        turn2_body = json.loads(router.calls[1].request.content.decode("utf-8"))
        turn2_outputs = [
            json.loads(item["output"])
            for item in turn2_body["input"]
            if item.get("type") == "function_call_output"
        ]
        assert len(turn2_outputs) == 2
        assert all(out["is_error"] is True and out["hint"] for out in turn2_outputs)


def test_vcr_multi_turn_self_correction_on_unknown_tool_name(dispatcher_mod: Any, cassette_path: Path) -> None:
    """VCR Scenario 3: Hallucinated tool name returns UNKNOWN_TOOL + registered tool list so model recovers."""
    registry = dispatcher_mod.build_default_registry()
    with dispatcher_mod.recorded_tool_calls_vcr(cassette_path):
        agent = dispatcher_mod.ToolCallingAgentLoop(registry, api_key="vcr-offline-cassette-key")
        trace = agent.run("AUTH-OWNER-CHECK: who owns auth-gateway?", max_turns=5)

        assert trace.turns == 3
        assert len(trace.tool_results) == 2
        assert trace.tool_results[0].error_code == "UNKNOWN_TOOL"
        assert trace.tool_results[1].ok is True
        assert "Platform Security Team" in trace.final_answer


def test_resolve_api_key_and_runtime_mode_banner_dual_mode(
    dispatcher_mod: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dual-mode credential resolution must cleanly distinguish LIVE_API vs OFFLINE_VCR_CASSETTE."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert dispatcher_mod.resolve_api_key("OPENAI_API_KEY") is None
    assert "MODE=OFFLINE_VCR_CASSETTE" in dispatcher_mod.build_runtime_mode_banner()

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-station02-live")
    assert dispatcher_mod.resolve_api_key("OPENAI_API_KEY") == "sk-test-station02-live"
    assert "MODE=LIVE_API" in dispatcher_mod.build_runtime_mode_banner()
    assert "MODE=OFFLINE_VCR_CASSETTE" in dispatcher_mod.build_runtime_mode_banner(force_offline=True)
