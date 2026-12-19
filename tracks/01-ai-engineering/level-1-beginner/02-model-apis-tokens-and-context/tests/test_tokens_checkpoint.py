"""Proof-of-Build Checkpoint tests for Track 01 / Station 02 — Model APIs, Tokens & Context."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError


def test_real_tiktoken_arabic_vs_english_fertility_improvement(tokens_mod: Any) -> None:
    """o200k_base must dramatically reduce Arabic token count vs cl100k_base while English stays stable."""
    comparisons = tokens_mod.benchmark_arabic_vs_english_fertility(
        tokens_mod.BENCHMARK_BILINGUAL_PAIRS,
        encodings=("cl100k_base", "o200k_base"),
    )
    cl_rows = [c for c in comparisons if c.encoding_name == "cl100k_base"]
    o2_rows = [c for c in comparisons if c.encoding_name == "o200k_base"]

    cl_ar = sum(r.arabic.tokens for r in cl_rows)
    cl_en = sum(r.english.tokens for r in cl_rows)
    o2_ar = sum(r.arabic.tokens for r in o2_rows)
    o2_en = sum(r.english.tokens for r in o2_rows)

    assert cl_ar / cl_en > 3.5
    assert o2_ar / o2_en < 2.2
    assert o2_ar < cl_ar * 0.55
    assert abs(o2_en - cl_en) <= 5


def test_airgapped_byte_bpe_fallback_encodes_arabic_safely(tokens_mod: Any) -> None:
    """Offline byte-BPE fallback must remain a real tiktoken.Encoding that encodes UTF-8 cleanly."""
    fallback_enc = tokens_mod._build_airgapped_byte_bpe_fallback("o200k_base")
    text = "الذكاء الاصطناعي"
    encoded = fallback_enc.encode(text)
    assert len(encoded) == len(text.encode("utf-8"))
    assert fallback_enc.decode(encoded) == text


def test_sliding_window_preserves_system_and_latest_user_and_enforces_budget(
    tokens_mod: Any,
) -> None:
    """Sliding-window trimmer must NEVER drop system or latest user turn and must respect input budget."""
    ChatMessage = tokens_mod.ChatMessage
    history = [
        ChatMessage(role="user", content="Old turn 1: explain legacy bash profile configuration in detail."),
        ChatMessage(role="assistant", content="Legacy bash profile instructions from turn 1."),
        ChatMessage(role="user", content="Recent turn 2: ما هي معادلة خصم التخزين المؤقت؟"),
        ChatMessage(role="assistant", content="خصم القراءة 75% في OpenAI و90% في Anthropic."),
    ]
    budget = tokens_mod.ReasoningBudgetConfig(
        provider="openai",
        context_window_limit=260,
        max_output_tokens=160,
        reasoning_tokens_reserve=96,
        reasoning_effort="medium",
    )
    res = tokens_mod.trim_conversation_with_budget(
        system_prompt="You are a strict bilingual AI engineering assistant.",
        history=history,
        current_user_msg="الآن أعطني مثالاً عملياً قصيراً.",
        budget=budget,
        encoding_name="o200k_base",
    )
    assert res.messages[0].role == "system"
    assert res.messages[-1].role == "user"
    assert res.messages[-1].content == "الآن أعطني مثالاً عملياً قصيراً."
    assert res.input_tokens <= res.available_input_budget
    assert res.dropped_history_count >= 1
    assert res.visible_output_headroom == 64


def test_trimmer_raises_when_fixed_messages_exceed_available_budget(tokens_mod: Any) -> None:
    """If system + latest user + output reserve exceed context_window_limit, raise ContextBudgetExceededError."""
    budget = tokens_mod.ReasoningBudgetConfig(
        provider="anthropic",
        context_window_limit=120,
        max_output_tokens=100,
        reasoning_tokens_reserve=40,
    )
    with pytest.raises(tokens_mod.ContextBudgetExceededError):
        tokens_mod.trim_conversation_with_budget(
            system_prompt="Detailed enterprise security handbook " * 10,
            history=[],
            current_user_msg="Explain PDPL compliance controls.",
            budget=budget,
        )


def test_reasoning_budget_config_rejects_starved_visible_output_and_extra_keys(
    tokens_mod: Any,
) -> None:
    """ReasoningBudgetConfig must reject reasoning_tokens_reserve >= max_output_tokens and extra fields."""
    with pytest.raises(ValidationError):
        tokens_mod.ReasoningBudgetConfig(
            provider="anthropic",
            context_window_limit=4096,
            max_output_tokens=1024,
            reasoning_tokens_reserve=1024,
        )

    with pytest.raises(ValidationError):
        tokens_mod.ReasoningBudgetConfig(
            provider="openai",
            context_window_limit=4096,
            max_output_tokens=512,
            reasoning_tokens_reserve=600,
        )

    with pytest.raises(ValidationError):
        tokens_mod.ChatMessage(role="user", content="hello", unknown_key=True)


def test_openai_and_anthropic_payload_builders_match_official_wire_contracts(
    tokens_mod: Any,
) -> None:
    """Payload builders must emit official OpenAI Responses and Anthropic Messages field layouts."""
    msgs = [
        tokens_mod.ChatMessage(role="system", content="Policy instructions."),
        tokens_mod.ChatMessage(role="user", content="Check cache headers."),
    ]
    oai = tokens_mod.build_openai_responses_payload(
        msgs,
        model="o4-mini",
        max_output_tokens=1500,
        reasoning_effort="medium",
        prompt_cache_key="policy-v1",
    )
    assert oai["instructions"] == "Policy instructions."
    assert oai["input"] == [{"role": "user", "content": "Check cache headers."}]
    assert oai["reasoning"] == {"effort": "medium"}
    assert oai["prompt_cache_key"] == "policy-v1"

    ant = tokens_mod.build_anthropic_messages_payload(
        msgs,
        model="claude-sonnet-4-20250514",
        max_tokens=2048,
        enable_prompt_caching=True,
        thinking_budget_tokens=1024,
    )
    assert ant["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert ant["messages"] == [{"role": "user", "content": "Check cache headers."}]
    assert ant["thinking"] == {"type": "enabled", "budget_tokens": 1024}


def test_openai_inclusive_vs_anthropic_additive_prompt_caching_cost_math(
    tokens_mod: Any, api_cassette_path: Path
) -> None:
    """Verify OpenAI inclusive usage subtraction vs Anthropic additive usage summation and exact savings."""
    msgs_cold = [
        tokens_mod.ChatMessage(role="system", content="Large policy handbook."),
        tokens_mod.ChatMessage(role="user", content="Initial cold request."),
    ]
    msgs_warm = [
        tokens_mod.ChatMessage(role="system", content="Large policy handbook."),
        tokens_mod.ChatMessage(role="user", content="Initial cold request."),
        tokens_mod.ChatMessage(role="assistant", content="Initial reply."),
        tokens_mod.ChatMessage(role="user", content="Warm follow-up query."),
    ]

    with tokens_mod.recorded_api_contracts_vcr(api_cassette_path) as router:
        client = tokens_mod.DualModeAPIContractClient(transport_mode="OFFLINE_VCR_CASSETTE")
        oai_cold = client.call_openai(tokens_mod.build_openai_responses_payload(msgs_cold))
        oai_warm = client.call_openai(tokens_mod.build_openai_responses_payload(msgs_warm))
        ant_cold = client.call_anthropic(tokens_mod.build_anthropic_messages_payload(msgs_cold))
        ant_warm = client.call_anthropic(tokens_mod.build_anthropic_messages_payload(msgs_warm))
        assert len(router.calls) == 4

    # OpenAI: total_input_tokens=2400 stays identical; cached=2048 -> uncached=352
    assert oai_cold.total_input_tokens == 2400
    assert oai_cold.cache_read_input_tokens == 0
    assert oai_warm.total_input_tokens == 2400
    assert oai_warm.uncached_input_tokens == 352
    assert oai_warm.cache_read_input_tokens == 2048

    # Anthropic: 352 + 2048 = 2400 total input; cold has 1.25x write surcharge (negative savings on turn 1)
    assert ant_cold.total_input_tokens == 2400
    assert ant_cold.cache_creation_input_tokens == 2048
    assert ant_warm.total_input_tokens == 2400
    assert ant_warm.cache_read_input_tokens == 2048

    oai_warm_cost = tokens_mod.compute_prompt_cache_cost(oai_warm)
    ant_cold_cost = tokens_mod.compute_prompt_cache_cost(ant_cold)
    ant_warm_cost = tokens_mod.compute_prompt_cache_cost(ant_warm)

    assert oai_warm_cost.savings_usd > 0
    assert oai_warm_cost.total_cost_usd < oai_warm_cost.baseline_without_cache_usd
    # Turn 1 Anthropic cache write pays 1.25x surcharge before Turn 2+ recovers with 0.10x reads
    assert ant_cold_cost.total_cost_usd > ant_cold_cost.baseline_without_cache_usd
    assert ant_warm_cost.savings_usd > 0
    assert ant_warm_cost.savings_pct > 50.0


def test_reasoning_usage_tokens_parsed_from_vcr_cassette(
    tokens_mod: Any, api_cassette_path: Path
) -> None:
    """OpenAI reasoning_tokens and Anthropic thinking payloads must parse cleanly over httpx+respx."""
    msgs = [
        tokens_mod.ChatMessage(role="system", content="Analyze architectural tradeoffs."),
        tokens_mod.ChatMessage(role="user", content="Compare token budgets."),
    ]
    with tokens_mod.recorded_api_contracts_vcr(api_cassette_path) as router:
        client = tokens_mod.DualModeAPIContractClient(transport_mode="OFFLINE_VCR_CASSETTE")
        oai_reason = client.call_openai(
            tokens_mod.build_openai_responses_payload(
                msgs, model="o4-mini", max_output_tokens=1500, reasoning_effort="medium"
            )
        )
        ant_reason = client.call_anthropic(
            tokens_mod.build_anthropic_messages_payload(
                msgs, max_tokens=2048, thinking_budget_tokens=1024
            )
        )
        sent_oai = json.loads(router.calls[0].request.content.decode("utf-8"))
        sent_ant = json.loads(router.calls[1].request.content.decode("utf-8"))

    assert sent_oai["reasoning"]["effort"] == "medium"
    assert sent_ant["thinking"]["budget_tokens"] == 1024
    assert oai_reason.reasoning_tokens == 860
    assert oai_reason.output_tokens == 1120
    assert "thinking.budget_tokens" in ant_reason.output_text


def test_live_mode_requires_credentials_and_banners_match_environment(
    tokens_mod: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Live API client must refuse to run without resolved API key and banners must stay honest."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    assert "MODE=OFFLINE_VCR_CASSETTE" in tokens_mod.build_runtime_mode_banner("openai")
    live_client = tokens_mod.DualModeAPIContractClient(transport_mode="LIVE_API")
    msgs = [
        tokens_mod.ChatMessage(role="system", content="System"),
        tokens_mod.ChatMessage(role="user", content="Hello"),
    ]
    with pytest.raises(tokens_mod.APIContractTransportError):
        live_client.call_openai(tokens_mod.build_openai_responses_payload(msgs))
    with pytest.raises(tokens_mod.APIContractTransportError):
        live_client.call_anthropic(tokens_mod.build_anthropic_messages_payload(msgs))

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-live-key")
    assert tokens_mod.resolve_api_key("ANTHROPIC_API_KEY") == "sk-ant-test-live-key"
    assert "MODE=LIVE_API" in tokens_mod.build_runtime_mode_banner("anthropic")
