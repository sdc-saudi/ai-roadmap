"""Proof-of-Build Checkpoint for Track 01 / Station 05b
(Provider Gateways, Prompt Caching, Reasoning Budgets & Single-Turn Typed Tool Calling).

Pass Criteria:
- Unified OpenAI Responses API & Anthropic Messages API request/response normalization over respx cassettes
- Deterministic prompt prefix SHA-256 stability across turns and tool ordering; detects volatile cache-busters
- Exact USD prompt caching savings math for OpenAI (inclusive 0.25x) and Anthropic (additive 1.25x write / 0.10x read)
- Tenacity retries transient 429 errors cleanly while failing fast on permanent 401 errors
- Multi-provider failover switches cleanly from OpenAI 503 outage to Anthropic Messages API
- Reasoning-effort router selects low/medium/high tiers, downgrades under tight SLA/cost, and enforces hard caps
- Single-turn typed tool calling exports sorted Pydantic v2 JSON schemas and executes deterministic read-only handlers
- Unregistered tool names, malformed JSON, and extra/invalid arguments are safely rejected without crashing
- Explicit Dual-Mode runtime banner, Colab/env key resolution, and live wire header builders work cleanly
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest


async def test_unified_gateway_normalizes_openai_responses_and_anthropic_messages(
    sdc_t01_s05b_gateway_mod: Any, sdc_t01_s05b_cassette_path: Path
) -> None:
    """Both OpenAI (inclusive) and Anthropic (additive) responses normalize into identical GatewayResponse contracts."""
    mod = sdc_t01_s05b_gateway_mod
    gw = mod.ProviderGateway(force_offline=True, cassette_path=sdc_t01_s05b_cassette_path)

    oai_res = await gw.invoke(
        mod.GatewayRequest(
            system_prompt="You are an SDC AI Engineering assistant.",
            static_context="Policy context block.",
            user_message="Explain OpenAI caching.",
            primary_provider="openai",
            complexity="simple_lookup",
            cassette_scenario="warm_prefix",
        )
    )
    ant_res = await gw.invoke(
        mod.GatewayRequest(
            system_prompt="You are an SDC AI Engineering assistant.",
            static_context="Policy context block.",
            user_message="Explain Anthropic caching.",
            primary_provider="anthropic",
            complexity="structured_analysis",
            cassette_scenario="warm_prefix",
        )
    )

    assert oai_res.provider_used == "openai" and oai_res.mode == "OFFLINE_VCR_CASSETTE"
    assert ant_res.provider_used == "anthropic" and ant_res.mode == "OFFLINE_VCR_CASSETTE"
    # OpenAI: 2400 total = 352 uncached + 2048 cached
    assert oai_res.usage.total_input_tokens == 2400
    assert oai_res.usage.uncached_input_tokens == 352
    assert oai_res.usage.cache_read_input_tokens == 2048
    # Anthropic: additive 352 + 0 + 2048 = 2400 total
    assert ant_res.usage.total_input_tokens == 2400
    assert ant_res.usage.uncached_input_tokens == 352
    assert ant_res.usage.cache_read_input_tokens == 2048
    assert oai_res.usage.cache_hit_ratio == ant_res.usage.cache_hit_ratio > 0.85


def test_deterministic_prefix_sha256_stability_and_cache_busting_detection(
    sdc_t01_s05b_gateway_mod: Any,
) -> None:
    """Stable prefix keeps identical SHA-256 across turns & shuffled tools; volatile timestamp flips hash & flags hazard."""
    mod = sdc_t01_s05b_gateway_mod
    tools_order_a = [{"name": "z_tool", "schema": {"b": 2, "a": 1}}, {"name": "a_tool", "schema": {"x": 9}}]
    tools_order_b = [{"name": "a_tool", "schema": {"x": 9}}, {"name": "z_tool", "schema": {"a": 1, "b": 2}}]

    p1 = mod.build_stable_prompt_prefix(
        system_prompt="Immutable system rules for SDC.",
        static_context="Static handbook v1.",
        tool_schemas=tools_order_a,
        user_message="Question 1",
        request_metadata={"timestamp": "2026-12-19T10:00:00Z"},
    )
    p2 = mod.build_stable_prompt_prefix(
        system_prompt="Immutable system rules for SDC.",
        static_context="Static handbook v1.",
        tool_schemas=tools_order_b,
        user_message="Question 2 completely different",
        request_metadata={"timestamp": "2026-12-19T10:05:12Z"},
    )
    assert p1.prefix_sha256 == p2.prefix_sha256
    assert p1.cache_hazards == []
    assert p1.prefix_tokens > 0 and p1.volatile_tokens > 0

    # Injecting timestamp or request_id into system_prompt busts the prefix hash and triggers hazard detection
    p_busted = mod.build_stable_prompt_prefix(
        system_prompt="Immutable system rules. now=2026-12-19T10:05:12Z request_id=req_991",
        static_context="Static handbook v1.",
        tool_schemas=tools_order_a,
        user_message="Question 2 completely different",
    )
    assert p_busted.prefix_sha256 != p1.prefix_sha256
    assert "iso_timestamp" in p_busted.cache_hazards
    assert "request_or_session_id" in p_busted.cache_hazards


async def test_prompt_caching_exact_usd_savings_and_anthropic_breakeven(
    sdc_t01_s05b_gateway_mod: Any, sdc_t01_s05b_cassette_path: Path
) -> None:
    """Verify exact cold vs warm caching USD math for OpenAI (0.25x) and Anthropic (1.25x write / 0.10x read)."""
    mod = sdc_t01_s05b_gateway_mod
    gw = mod.ProviderGateway(force_offline=True, cassette_path=sdc_t01_s05b_cassette_path)

    ant_cold = await gw.invoke(
        mod.GatewayRequest(
            system_prompt="Rules",
            user_message="Turn 1 cold write",
            primary_provider="anthropic",
            complexity="structured_analysis",
            cassette_scenario="cold_prefix",
        )
    )
    ant_warm = await gw.invoke(
        mod.GatewayRequest(
            system_prompt="Rules",
            user_message="Turn 2 warm read",
            primary_provider="anthropic",
            complexity="structured_analysis",
            cassette_scenario="warm_prefix",
        )
    )
    # Cold Anthropic write incurs 1.25x surcharge -> negative savings on turn 1
    assert ant_cold.cache_savings.cache_write_cost_usd > 0.0
    assert ant_cold.cache_savings.savings_usd < 0.0
    # Warm Anthropic read gets 0.10x (90% off cached tokens) -> strong positive savings on turn 2
    assert ant_warm.cache_savings.savings_usd > 0.0
    assert ant_warm.cache_savings.savings_pct > 45.0
    # Two calls combined already beat 2 uncached baseline calls (N* == 2)
    assert mod.compute_cache_breakeven_calls(write_multiplier=1.25, read_multiplier=0.10) == 2
    two_turn_cached = ant_cold.cache_savings.total_cost_usd + ant_warm.cache_savings.total_cost_usd
    two_turn_baseline = ant_cold.cache_savings.baseline_without_cache_usd + ant_warm.cache_savings.baseline_without_cache_usd
    assert two_turn_cached < two_turn_baseline


async def test_tenacity_retries_transient_429_without_failover(
    sdc_t01_s05b_gateway_mod: Any, sdc_t01_s05b_cassette_path: Path
) -> None:
    """Two transient 429 errors on OpenAI followed by 200 recover cleanly on attempt 3 with zero failover."""
    mod = sdc_t01_s05b_gateway_mod
    gw = mod.ProviderGateway(
        force_offline=True,
        cassette_path=sdc_t01_s05b_cassette_path,
        openai_status_sequence=[429, 429, 200],
        max_attempts_per_provider=3,
    )
    res = await gw.invoke(
        mod.GatewayRequest(
            system_prompt="Rules",
            user_message="Retry test",
            primary_provider="openai",
            complexity="simple_lookup",
        )
    )
    assert res.provider_used == "openai"
    assert res.attempts_on_primary == 3
    assert res.failover_used is False
    assert res.attempted_providers == ["openai"]


async def test_permanent_401_fails_fast_without_retry_or_failover(
    sdc_t01_s05b_gateway_mod: Any, sdc_t01_s05b_cassette_path: Path
) -> None:
    """Permanent 401 auth errors must NEVER retry and NEVER silently fail over."""
    mod = sdc_t01_s05b_gateway_mod
    gw = mod.ProviderGateway(
        force_offline=True,
        cassette_path=sdc_t01_s05b_cassette_path,
        openai_status_sequence=[401, 200, 200],
        max_attempts_per_provider=3,
    )
    with pytest.raises(mod.GatewayHTTPError) as exc_info:
        await gw.invoke(
            mod.GatewayRequest(
                system_prompt="Rules",
                user_message="Auth check",
                primary_provider="openai",
                enable_failover=True,
            )
        )
    assert exc_info.value.status_code == 401
    assert len(gw.router.calls) == 1


async def test_transient_503_exhaustion_fails_over_to_secondary_provider(
    sdc_t01_s05b_gateway_mod: Any, sdc_t01_s05b_cassette_path: Path
) -> None:
    """When OpenAI exhausts transient 503 retries, gateway seamlessly fails over to Anthropic Messages API."""
    mod = sdc_t01_s05b_gateway_mod
    gw = mod.ProviderGateway(
        force_offline=True,
        cassette_path=sdc_t01_s05b_cassette_path,
        openai_status_sequence=[503, 503],
        anthropic_status_sequence=[200],
        max_attempts_per_provider=2,
    )
    res = await gw.invoke(
        mod.GatewayRequest(
            system_prompt="Rules",
            user_message="Failover drill",
            primary_provider="openai",
            complexity="structured_analysis",
            enable_failover=True,
        )
    )
    assert res.provider_used == "anthropic"
    assert res.failover_used is True
    assert res.attempts_on_primary == 2
    assert res.attempted_providers == ["openai", "anthropic"]
    assert "Anthropic" in res.output_text


def test_reasoning_effort_budget_router_tiers_downgrade_and_hard_guardrails(
    sdc_t01_s05b_gateway_mod: Any,
) -> None:
    """Router selects low/medium/high tiers, downgrades under tight latency/cost SLA, and rejects impossible caps."""
    mod = sdc_t01_s05b_gateway_mod

    low_plan = mod.route_reasoning_budget(
        provider="openai",
        complexity="simple_lookup",
        estimated_input_tokens=1500,
        max_latency_ms=2000,
        max_cost_usd=0.02,
        max_total_tokens=8000,
    )
    assert low_plan.selected_effort == "low" and low_plan.downgraded is False
    assert low_plan.provider_reasoning_param == {"reasoning": {"effort": "low"}}

    high_plan = mod.route_reasoning_budget(
        provider="anthropic",
        complexity="deep_synthesis",
        estimated_input_tokens=2000,
        max_latency_ms=10000,
        max_cost_usd=0.10,
        max_total_tokens=16000,
    )
    assert high_plan.selected_effort == "high" and high_plan.downgraded is False
    assert high_plan.max_output_tokens > high_plan.reasoning_budget_tokens
    assert high_plan.provider_reasoning_param["thinking"]["budget_tokens"] == high_plan.reasoning_budget_tokens

    # Tight latency SLA forces deep_synthesis (high) to downgrade cleanly to low
    downgraded_plan = mod.route_reasoning_budget(
        provider="openai",
        complexity="deep_synthesis",
        estimated_input_tokens=1500,
        max_latency_ms=1800,
        max_cost_usd=0.05,
        max_total_tokens=16000,
    )
    assert downgraded_plan.selected_effort == "low"
    assert downgraded_plan.downgraded is True
    assert downgraded_plan.downgrade_reason and "SLA" in downgraded_plan.downgrade_reason

    # Impossible cost cap violates hard guardrails even for low tier
    with pytest.raises(mod.BudgetGuardrailExceededError):
        mod.route_reasoning_budget(
            provider="openai",
            complexity="simple_lookup",
            estimated_input_tokens=5000,
            max_latency_ms=5000,
            max_cost_usd=0.0001,
            max_total_tokens=16000,
        )


async def test_single_turn_typed_tool_calling_across_openai_and_anthropic(
    sdc_t01_s05b_gateway_mod: Any, sdc_t01_s05b_cassette_path: Path
) -> None:
    """Sorted Pydantic v2 schemas validate and execute read-only tools for both OpenAI and Anthropic."""
    mod = sdc_t01_s05b_gateway_mod
    gw = mod.ProviderGateway(force_offline=True, cassette_path=sdc_t01_s05b_cassette_path)

    # Exported schemas are deterministically sorted; OpenAI strict mode requires all properties in `required` & no `default`
    oai_schemas = gw.tool_registry.export_schemas("openai")
    ant_schemas = gw.tool_registry.export_schemas("anthropic")
    assert [t["name"] for t in oai_schemas] == sorted(t["name"] for t in oai_schemas)
    assert [t["name"] for t in ant_schemas] == [t["name"] for t in oai_schemas]
    for tool_def in oai_schemas:
        params = tool_def["parameters"]
        assert tool_def["strict"] is True
        assert params.get("additionalProperties") is False
        assert set(params.get("required", [])) == set(params.get("properties", {}).keys())
        assert all("default" not in prop for prop in params.get("properties", {}).values())

    # OpenAI function_call -> lookup_policy
    oai_tool = await gw.invoke(
        mod.GatewayRequest(
            system_prompt="Rules",
            user_message="Lookup PDPL-01",
            primary_provider="openai",
            complexity="simple_lookup",
            enable_tools=True,
            cassette_scenario="tool_call_valid",
        )
    )
    assert len(oai_tool.tool_results) == 1
    tr1 = oai_tool.tool_results[0]
    assert tr1.status == "executed" and tr1.tool_name == "lookup_policy"
    assert tr1.output and tr1.output["policy_code"] == "PDPL-01" and "PDPL" in tr1.output["summary"]

    # Anthropic tool_use -> estimate_token_cost
    ant_tool = await gw.invoke(
        mod.GatewayRequest(
            system_prompt="Rules",
            user_message="Estimate token cost",
            primary_provider="anthropic",
            complexity="structured_analysis",
            enable_tools=True,
            cassette_scenario="tool_call_valid",
        )
    )
    assert len(ant_tool.tool_results) == 1
    tr2 = ant_tool.tool_results[0]
    assert tr2.status == "executed" and tr2.tool_name == "estimate_token_cost"
    assert tr2.output and tr2.output["savings_usd"] > 0.0


async def test_tool_calling_rejects_unregistered_extra_and_malformed_calls_safely(
    sdc_t01_s05b_gateway_mod: Any, sdc_t01_s05b_cassette_path: Path
) -> None:
    """Unknown tool names, extra undeclared args, and broken JSON return typed rejection envelopes safely."""
    mod = sdc_t01_s05b_gateway_mod
    gw = mod.ProviderGateway(force_offline=True, cassette_path=sdc_t01_s05b_cassette_path)

    # 1. Extra undeclared argument rejected by Pydantic extra="forbid"
    bad_args_res = await gw.invoke(
        mod.GatewayRequest(
            system_prompt="Rules",
            user_message="Bad args test",
            primary_provider="openai",
            complexity="simple_lookup",
            enable_tools=True,
            cassette_scenario="tool_call_invalid_args",
        )
    )
    r_bad = bad_args_res.tool_results[0]
    assert r_bad.status == "rejected_invalid_args" and r_bad.error_code == "INVALID_TOOL_ARGS"
    assert r_bad.output is None

    # 2. Unregistered tool name safely blocked
    unknown_res = await gw.invoke(
        mod.GatewayRequest(
            system_prompt="Rules",
            user_message="Unknown tool test",
            primary_provider="openai",
            complexity="simple_lookup",
            enable_tools=True,
            cassette_scenario="tool_call_unknown",
        )
    )
    r_unk = unknown_res.tool_results[0]
    assert r_unk.status == "rejected_unknown_tool" and r_unk.error_code == "UNKNOWN_TOOL"
    assert r_unk.output is None

    # 3. Malformed JSON string safely rejected
    r_json = gw.tool_registry.execute_single_turn(
        mod.EmittedToolCall(call_id="call_malformed", name="lookup_policy", raw_arguments="{not valid json")
    )
    assert r_json.status == "rejected_invalid_args" and r_json.error_code == "MALFORMED_TOOL_JSON"


def test_dual_mode_banner_headers_and_tiktoken_counter(
    sdc_t01_s05b_gateway_mod: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify honest dual-mode banner, wire auth headers for both providers, and real tiktoken counting."""
    mod = sdc_t01_s05b_gateway_mod
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert "MODE=OFFLINE_VCR_CASSETTE" in mod.build_runtime_mode_banner(force_offline=False)

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-only")
    live_banner = mod.build_runtime_mode_banner(force_offline=False)
    assert "MODE=LIVE_API" in live_banner and "anthropic" in live_banner

    oai_hdrs = mod.build_provider_headers("openai", "sk-oai-test")
    ant_hdrs = mod.build_provider_headers("anthropic", "sk-ant-test")
    assert oai_hdrs["Authorization"] == "Bearer sk-oai-test"
    assert ant_hdrs["x-api-key"] == "sk-ant-test" and ant_hdrs["anthropic-version"] == mod.ANTHROPIC_API_VERSION

    assert mod.count_tokens("Prompt caching saves up to 90% on repeated system prefixes.") > 5
    assert mod.count_tokens("التخزين المؤقت للموجه يخفض تكلفة الإدخال المتكرر.") > 5

    # In LIVE_API mode with only ANTHROPIC_API_KEY set, building an OpenAI wire request fails fast instead of faking a key
    live_gw = mod.ProviderGateway(force_offline=False)
    assert live_gw.mode == "LIVE_API"
    prefix = mod.build_stable_prompt_prefix(system_prompt="Rules", user_message="Hi")
    plan = mod.route_reasoning_budget(
        provider="openai",
        complexity="simple_lookup",
        estimated_input_tokens=100,
        max_latency_ms=3000,
        max_cost_usd=0.05,
        max_total_tokens=4000,
    )
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        live_gw._build_wire_request(
            "openai",
            mod.GatewayRequest(system_prompt="Rules", user_message="Hi"),
            prefix,
            plan,
            cassette_scenario="warm_prefix",
        )
