"""Proof-of-Build Checkpoint tests for Station Zero / Module 07 (APIs, httpx & Pydantic v2)."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError


def test_401_and_422_fail_fast_without_retrying(api_mod: Any) -> None:
    with api_mod.running_mock_server(rate_limit_failures=0, server_error_failures=0) as (base_url, server):
        with pytest.raises(api_mod.APIRequestError) as exc_401:
            api_mod.post_triage_with_retries(base_url, {"text": "hello"}, token="invalid-token", max_retries=4)
        assert exc_401.value.status_code == 401
        assert exc_401.value.attempts == 1
        assert server.received_attempts == 1

        with pytest.raises(api_mod.APIRequestError) as exc_422:
            api_mod.post_triage_with_retries(base_url, {"text": "   "}, token=api_mod.VALID_TOKEN, max_retries=4)
        assert exc_422.value.status_code == 422
        assert exc_422.value.attempts == 1
        assert server.received_attempts == 2


def test_429_retry_after_and_500_transient_recovery_with_arabic_utf8_roundtrip(api_mod: Any) -> None:
    arabic_msg = "مراجعة فاتورة الاشتراك السنوي وضريبة القيمة المضافة"
    with api_mod.running_mock_server(
        rate_limit_failures=1,
        server_error_failures=1,
        retry_after_seconds=0.02,
    ) as (base_url, server):
        result = api_mod.post_triage_with_retries(
            base_url,
            {"text": arabic_msg, "channel": "mobile"},
            token=api_mod.VALID_TOKEN,
            max_retries=4,
            base_backoff=0.01,
        )
        assert result.status_code == 200
        assert result.attempts == 3
        assert server.received_attempts == 3
        assert len(result.retry_delays) == 2
        assert result.retry_delays[0] == 0.02  # honored Retry-After header from 429
        assert result.response.language == "ar"
        assert result.response.category == "billing"
        assert result.response.char_count == len(arabic_msg)
        assert "فاتورة" in result.response.summary
        assert "فاتورة" in result.raw_json  # ensure_ascii=False preserved raw Arabic UTF-8
        assert "\\u06" not in result.raw_json


def test_exhausted_retries_raises_api_request_error(api_mod: Any) -> None:
    with api_mod.running_mock_server(rate_limit_failures=5, server_error_failures=0, retry_after_seconds=0.01) as (
        base_url,
        _server,
    ):
        with pytest.raises(api_mod.APIRequestError) as exc_info:
            api_mod.post_triage_with_retries(
                base_url,
                {"text": "retry exhaustion test"},
                token=api_mod.VALID_TOKEN,
                max_retries=2,
            )
        assert exc_info.value.status_code == 429
        assert exc_info.value.attempts == 2


def test_manual_strict_int_rejects_bool_disguised_as_int(api_mod: Any) -> None:
    assert api_mod.validate_strict_int(3, "priority", min_value=1) == 3

    for bad_val in (True, False, "3", 3.0):
        with pytest.raises(TypeError, match="strict int"):
            api_mod.validate_strict_int(bad_val, "priority")

    with pytest.raises(ValueError, match=">="):
        api_mod.validate_strict_int(-1, "tokens", min_value=0)


def test_pydantic_v2_strict_schema_rejects_bool_for_int_and_unknown_extra_fields(api_mod: Any) -> None:
    valid_payload = {
        "request_id": "req-0042",
        "language": "ar",
        "category": "security",
        "priority": 1,
        "confidence": 0.95,
        "char_count": 28,
        "summary": "تنبيه أمني عاجل لمفتاح مسرب",
        "usage": {"input_tokens": 12, "output_tokens": 18, "cached_tokens": 4},
    }
    parsed = api_mod.validate_triage_payload(valid_payload)
    assert parsed.priority == 1
    assert parsed.usage.input_tokens == 12

    # 1. Must reject Python bool disguised as int (True -> 1 trap!)
    bool_priority = {**valid_payload, "priority": True}
    with pytest.raises(ValidationError):
        api_mod.validate_triage_payload(bool_priority)

    bool_chars = {**valid_payload, "char_count": True}
    with pytest.raises(ValidationError):
        api_mod.validate_triage_payload(bool_chars)

    bool_tokens = {**valid_payload, "usage": {"input_tokens": True, "output_tokens": 10, "cached_tokens": 0}}
    with pytest.raises(ValidationError):
        api_mod.validate_triage_payload(bool_tokens)

    bool_confidence = {**valid_payload, "confidence": True}
    with pytest.raises(ValidationError):
        api_mod.validate_triage_payload(bool_confidence)

    # 2. Must reject unknown extra fields (extra="forbid" catches silent schema drift)
    with_extra = {**valid_payload, "unexpected_legacy_choices": []}
    with pytest.raises(ValidationError):
        api_mod.validate_triage_payload(with_extra)

    # 3. Must reject string-to-int coercion under strict=True
    str_priority = {**valid_payload, "priority": "1"}
    with pytest.raises(ValidationError):
        api_mod.validate_triage_payload(str_priority)
