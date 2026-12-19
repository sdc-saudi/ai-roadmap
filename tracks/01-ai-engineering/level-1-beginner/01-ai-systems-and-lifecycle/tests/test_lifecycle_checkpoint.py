"""Proof-of-Build Checkpoint tests for Track 01 / Station 01 — AI Systems & Lifecycle."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError


def test_strict_pydantic_extra_forbid_rejects_unknown_fields(lifecycle_mod: Any) -> None:
    """All core contracts must reject undeclared extra keys via ConfigDict(extra='forbid')."""
    with pytest.raises(ValidationError):
        lifecycle_mod.SystemRequest(
            request_id="REQ-EXTRA",
            raw_text="valid ticket",
            unexpected_field="should_fail",
        )

    with pytest.raises(ValidationError):
        lifecycle_mod.TicketClassification(
            category="infrastructure",
            priority="high",
            summary="Valid summary text",
            requires_escalation=True,
            extra_hallucination=123,
        )

    with pytest.raises(ValidationError):
        lifecycle_mod.PromptSpec(
            prompt_id="triage",
            prompt_version="v1",
            system_template="Classify support tickets strictly.",
            user_template="Missing ticket placeholder",
        )


def test_prompt_spec_versioning_and_deterministic_sha256(lifecycle_mod: Any) -> None:
    """PromptSpec sha256 must be deterministic and change whenever prompt text or version changes."""
    v1 = lifecycle_mod.PROMPT_V1
    v2 = lifecycle_mod.PROMPT_V2
    assert len(v1.sha256) == 64
    assert len(v2.sha256) == 64
    assert v1.sha256 != v2.sha256

    v1_clone = lifecycle_mod.PromptSpec(
        prompt_id=v1.prompt_id,
        prompt_version=v1.prompt_version,
        system_template=v1.system_template,
        user_template=v1.user_template,
    )
    assert v1_clone.sha256 == v1.sha256


def test_input_guard_rejects_empty_oversized_and_redacts_secrets(lifecycle_mod: Any) -> None:
    """InputGuard must reject empty/oversized inputs and redact API keys, bearer tokens, and IDs."""
    guard = lifecycle_mod.InputGuard(max_input_chars=120)

    with pytest.raises(lifecycle_mod.InputGuardError):
        guard.check_and_sanitize("   \n\t  ")

    with pytest.raises(lifecycle_mod.InputGuardError):
        guard.check_and_sanitize("A" * 121)

    raw = "Leaked sk-live-9876543210abcdef and Bearer tok_abcdefghijklm99 for user 1098765432"
    sanitized, count = guard.check_and_sanitize(raw)
    assert count == 3
    assert "sk-live-" not in sanitized
    assert "tok_abcdefghijklm99" not in sanitized
    assert "1098765432" not in sanitized
    assert sanitized.count("[REDACTED_SECRET]") == 3


def test_openai_responses_vcr_transport_and_telemetry_math(
    lifecycle_mod: Any, cassette_path: Path
) -> None:
    """OpenAIResponsesAdapter must send real httpx POST to /v1/responses and compute exact USD cost."""
    with lifecycle_mod.recorded_vcr_transport(cassette_path) as router:
        adapter = lifecycle_mod.OpenAIResponsesAdapter(transport_mode="OFFLINE_VCR_CASSETTE")
        pipe = lifecycle_mod.AISystemLifecyclePipeline(adapter, lifecycle_mod.PROMPT_V2)

        req = lifecycle_mod.SystemRequest(
            request_id="REQ-OAI-1",
            raw_text="API returns 503 timeout on heavy batch endpoint.",
            provider="openai",
        )
        result, telemetry = pipe.run(req)

        assert len(router.calls) == 1
        sent_body = json.loads(router.calls[0].request.content.decode("utf-8"))
        assert sent_body["model"] == "gpt-4.1-mini"
        assert "prompt_version=v2" in sent_body["instructions"]

    assert result.category == "infrastructure"
    assert result.priority == "critical"
    assert result.requires_escalation is True
    assert telemetry.status == "ok"
    assert telemetry.provider == "openai"
    assert telemetry.transport_mode == "OFFLINE_VCR_CASSETTE"
    assert telemetry.prompt_sha256 == lifecycle_mod.PROMPT_V2.sha256
    expected_cost = round((168 / 1_000_000.0) * 0.40 + (35 / 1_000_000.0) * 1.60, 8)
    assert telemetry.estimated_cost_usd == pytest.approx(expected_cost, abs=1e-9)


def test_anthropic_messages_vcr_transport_swappable_without_pipeline_changes(
    lifecycle_mod: Any, cassette_path: Path
) -> None:
    """Swapping OpenAIResponsesAdapter for AnthropicMessagesAdapter requires zero pipeline changes."""
    with lifecycle_mod.recorded_vcr_transport(cassette_path) as router:
        adapter = lifecycle_mod.AnthropicMessagesAdapter(transport_mode="OFFLINE_VCR_CASSETTE")
        pipe = lifecycle_mod.AISystemLifecyclePipeline(adapter, lifecycle_mod.PROMPT_V2)

        req = lifecycle_mod.SystemRequest(
            request_id="REQ-ANT-1",
            raw_text="انقطاع كامل في بوابة الدفع للعملاء في منطقة الرياض.",
            provider="anthropic",
        )
        result, telemetry = pipe.run(req)

        assert len(router.calls) == 1
        sent_headers = router.calls[0].request.headers
        assert "x-api-key" in sent_headers
        assert sent_headers["anthropic-version"] == "2023-06-01"

    assert result.category == "infrastructure"
    assert result.priority == "critical"
    assert result.requires_escalation is True
    assert telemetry.provider == "anthropic"
    expected_cost = round((192 / 1_000_000.0) * 3.00 + (38 / 1_000_000.0) * 15.00, 8)
    assert telemetry.estimated_cost_usd == pytest.approx(expected_cost, abs=1e-9)


def test_secret_never_reaches_outbound_http_payload(
    lifecycle_mod: Any, cassette_path: Path
) -> None:
    """Raw secrets in user tickets must be scrubbed before httpx serializes the HTTP payload."""
    secret = "sk-ant-secretvalue999888777"
    with lifecycle_mod.recorded_vcr_transport(cassette_path) as router:
        adapter = lifecycle_mod.OpenAIResponsesAdapter(transport_mode="OFFLINE_VCR_CASSETTE")
        pipe = lifecycle_mod.AISystemLifecyclePipeline(adapter, lifecycle_mod.PROMPT_V2)

        req = lifecycle_mod.SystemRequest(
            request_id="REQ-SEC-1",
            raw_text=f"تسريب مفتاح {secret} في ملف الإعدادات.",
            provider="openai",
        )
        result, telemetry = pipe.run(req)
        wire_payload = router.calls[0].request.content.decode("utf-8")

    assert secret not in wire_payload
    assert "[REDACTED_SECRET]" in wire_payload
    assert result.category == "security"
    assert telemetry.secrets_redacted == 1


def test_output_contract_error_and_upstream_503_recorded_in_telemetry(
    lifecycle_mod: Any, cassette_path: Path
) -> None:
    """Schema violations and HTTP 503 provider failures must raise typed errors and log telemetry."""
    with lifecycle_mod.recorded_vcr_transport(cassette_path):
        adapter = lifecycle_mod.OpenAIResponsesAdapter(transport_mode="OFFLINE_VCR_CASSETTE")
        pipe = lifecycle_mod.AISystemLifecyclePipeline(adapter, lifecycle_mod.PROMPT_V2)

        with pytest.raises(lifecycle_mod.OutputContractError):
            pipe.run(
                lifecycle_mod.SystemRequest(
                    request_id="REQ-BAD-SCHEMA",
                    raw_text="trigger_invalid_schema probe",
                )
            )

        with pytest.raises(lifecycle_mod.ProviderTransportError):
            pipe.run(
                lifecycle_mod.SystemRequest(
                    request_id="REQ-UPSTREAM-503",
                    raw_text="trigger_upstream_503 probe",
                )
            )

        with pytest.raises(lifecycle_mod.InputGuardError):
            pipe.run(
                lifecycle_mod.SystemRequest(
                    request_id="REQ-EMPTY",
                    raw_text="   ",
                )
            )

    statuses = [rec.status for rec in pipe.telemetry_log]
    assert statuses == ["validation_error", "provider_error", "guard_rejected"]
    assert pipe.telemetry_log[0].input_tokens == 150
    assert pipe.telemetry_log[1].input_tokens == 0
    assert pipe.telemetry_log[2].error_detail is not None


def test_golden_check_harness_rejects_prompt_v1_and_approves_prompt_v2(
    lifecycle_mod: Any, cassette_path: Path
) -> None:
    """Offline golden suite must fail under PROMPT_V1 (missed outages) and pass 100% under PROMPT_V2."""
    with lifecycle_mod.recorded_vcr_transport(cassette_path):
        oai = lifecycle_mod.OpenAIResponsesAdapter(transport_mode="OFFLINE_VCR_CASSETTE")
        v1_res = lifecycle_mod.run_golden_check(
            lifecycle_mod.AISystemLifecyclePipeline(oai, lifecycle_mod.PROMPT_V1),
            lifecycle_mod.DEFAULT_GOLDEN_CASES,
        )
        v2_res = lifecycle_mod.run_golden_check(
            lifecycle_mod.AISystemLifecyclePipeline(oai, lifecycle_mod.PROMPT_V2),
            lifecycle_mod.DEFAULT_GOLDEN_CASES,
        )

    assert v1_res.passed is False
    assert v1_res.passed_cases == 2
    assert v1_res.pass_rate == pytest.approx(0.5)

    assert v2_res.passed is True
    assert v2_res.passed_cases == 4
    assert v2_res.pass_rate == pytest.approx(1.0)
    assert v1_res.prompt_sha256 != v2_res.prompt_sha256


def test_live_mode_guard_and_runtime_banner_honesty(
    lifecycle_mod: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Live adapters must fail fast without credentials and banners must reflect actual key presence."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    assert lifecycle_mod.resolve_api_key("OPENAI_API_KEY") is None
    assert "MODE=OFFLINE_VCR_CASSETTE" in lifecycle_mod.build_runtime_mode_banner("openai")

    with pytest.raises(lifecycle_mod.ProviderTransportError):
        lifecycle_mod.OpenAIResponsesAdapter(transport_mode="LIVE_API")

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-env-resolution-key")
    assert lifecycle_mod.resolve_api_key("OPENAI_API_KEY") == "sk-test-env-resolution-key"
    assert "MODE=LIVE_API" in lifecycle_mod.build_runtime_mode_banner("openai")
    assert "MODE=OFFLINE_VCR_CASSETTE" in lifecycle_mod.build_runtime_mode_banner(
        "openai", force_offline=True
    )
