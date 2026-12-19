"""Proof-of-Build Checkpoint for Track 01 / Station 04 (AI UX, SSE Streaming & Resilience).

Pass Criteria:
- True TTFT measured at first SSE token delta strictly < total_latency_ms on multi-token streams
- Positive ITL / TPOT calculation separate from TTFT
- Tenacity exponential backoff + full jitter retries transient 429/503 errors cleanly
- Permanent client errors (400 / 401) NEVER retried (exact attempt count == 1) and never trip circuit
- Explicit Circuit Breaker transitions CLOSED -> OPEN -> HALF_OPEN -> CLOSED (and HALF_OPEN -> OPEN on probe fail)
- Safe Arabic user error messages with zero leakage of internal hostnames/secrets
- Graceful client mid-stream cancellation (token abort + asyncio.CancelledError)
"""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest
from pydantic import ValidationError


async def test_fastapi_sse_measures_true_ttft_distinct_from_total_latency_and_itl(
    ux_mod: Any, sse_scenarios: dict[str, Any]
) -> None:
    """True TTFT captures prefill delay at token #1 and is strictly smaller than total stream duration."""
    app = ux_mod.create_sse_gateway_app(sse_scenarios)
    async with httpx.AsyncClient(transport=ux_mod.StreamingASGITransport(app=app), base_url="http://local-sse") as client:
        runner = ux_mod.ResilientStreamingClient(client)
        req = ux_mod.StreamRequest(
            prompt=sse_scenarios["streams"]["ar_env_setup"]["prompt"],
            scenario_id="ar_env_setup",
            prefill_delay_s=0.025,
            token_delay_s=0.008,
        )
        metrics = await runner.stream_with_resilience(req)

    assert metrics.provider == "primary"
    assert metrics.token_count == len(sse_scenarios["streams"]["ar_env_setup"]["primary_tokens"])
    assert metrics.ttft_ms >= 15.0
    assert metrics.total_latency_ms > metrics.ttft_ms + 40.0
    assert len(metrics.itl_samples_ms) == metrics.token_count - 1
    assert metrics.mean_itl_ms >= 3.0
    assert metrics.tpot_ms >= 3.0
    assert metrics.tokens_per_second > 0.0
    assert "uv venv" in metrics.text


async def test_tenacity_retries_transient_429_with_jitter_and_succeeds(
    ux_mod: Any, sse_scenarios: dict[str, Any]
) -> None:
    """Two transient 429 rate-limit responses followed by 200 succeed on attempt 3 with zero fallback."""
    app = ux_mod.create_sse_gateway_app(sse_scenarios, primary_status_sequence=[429, 429, 200])
    async with httpx.AsyncClient(transport=ux_mod.StreamingASGITransport(app=app), base_url="http://local-sse") as client:
        runner = ux_mod.ResilientStreamingClient(
            client, max_attempts=3, backoff_initial_s=0.005, backoff_max_s=0.02, backoff_jitter_s=0.005
        )
        req = ux_mod.StreamRequest(
            prompt="Explain SSE latency",
            scenario_id="en_sse_explain",
            prefill_delay_s=0.005,
            token_delay_s=0.001,
        )
        metrics = await runner.stream_with_resilience(req)

    assert app.state.primary_calls == 3
    assert app.state.fallback_calls == 0
    assert metrics.attempts == 3
    assert metrics.provider == "primary"
    assert metrics.fallback_used is False
    assert runner.breaker.state == ux_mod.CircuitState.CLOSED


@pytest.mark.parametrize("status_code", [400, 401])
async def test_permanent_client_errors_400_and_401_are_never_retried(
    ux_mod: Any, sse_scenarios: dict[str, Any], status_code: int
) -> None:
    """Permanent 400/401 errors must fail immediately on attempt 1 without retrying or tripping circuit."""
    app = ux_mod.create_sse_gateway_app(sse_scenarios, primary_status_sequence=[status_code, 200, 200])
    async with httpx.AsyncClient(transport=ux_mod.StreamingASGITransport(app=app), base_url="http://local-sse") as client:
        runner = ux_mod.ResilientStreamingClient(client, max_attempts=4)
        req = ux_mod.StreamRequest(prompt="auth check", prefill_delay_s=0.001, token_delay_s=0.001)
        with pytest.raises(ux_mod.ProviderHTTPError) as exc_info:
            await runner.stream_with_resilience(req)

    assert exc_info.value.status_code == status_code
    assert app.state.primary_calls == 1
    assert app.state.fallback_calls == 0
    assert runner.breaker.state == ux_mod.CircuitState.CLOSED
    assert "node-eu-3" not in str(exc_info.value)
    assert "sk-internal" not in str(exc_info.value)


async def test_circuit_breaker_full_lifecycle_closed_open_half_open_closed(
    ux_mod: Any, sse_scenarios: dict[str, Any]
) -> None:
    """Repeated 503 outages trip OPEN, bypass primary via fallback, then recover through HALF_OPEN to CLOSED."""
    clock_now = [100.0]
    breaker = ux_mod.CircuitBreaker(failure_threshold=2, cooldown_s=5.0, clock=lambda: clock_now[0])
    # 2 failures x 2 retries = 4 upstream 503 calls, followed by healthy 200 on HALF_OPEN probe
    app = ux_mod.create_sse_gateway_app(sse_scenarios, primary_status_sequence=[503, 503, 503, 503, 200])
    req = ux_mod.StreamRequest(prompt="outage test", prefill_delay_s=0.002, token_delay_s=0.001)

    async with httpx.AsyncClient(transport=ux_mod.StreamingASGITransport(app=app), base_url="http://local-sse") as client:
        runner = ux_mod.ResilientStreamingClient(
            client, breaker=breaker, max_attempts=2, backoff_initial_s=0.001, backoff_max_s=0.005, backoff_jitter_s=0.001
        )
        m1 = await runner.stream_with_resilience(req)
        assert m1.fallback_used is True and breaker.state == ux_mod.CircuitState.CLOSED

        m2 = await runner.stream_with_resilience(req)
        assert m2.fallback_used is True and breaker.state == ux_mod.CircuitState.OPEN
        assert app.state.primary_calls == 4

        # While OPEN before cooldown elapses, primary MUST NOT be called at all (fast-fail to fallback)
        m3 = await runner.stream_with_resilience(req)
        assert m3.fallback_used is True
        assert app.state.primary_calls == 4
        assert m3.user_notice == ux_mod.map_error_to_user_message("circuit_open")

        # Advance clock past cooldown -> HALF_OPEN probe succeeds -> CLOSED
        clock_now[0] += 5.5
        m4 = await runner.stream_with_resilience(req)
        assert m4.provider == "primary" and m4.fallback_used is False
        assert breaker.state == ux_mod.CircuitState.CLOSED
        assert app.state.primary_calls == 5

    assert breaker.transitions == [
        ("CLOSED", "OPEN"),
        ("OPEN", "HALF_OPEN"),
        ("HALF_OPEN", "CLOSED"),
    ]


async def test_half_open_probe_failure_reopens_circuit_immediately(
    ux_mod: Any, sse_scenarios: dict[str, Any]
) -> None:
    """If the single HALF_OPEN probe fails with 503, the circuit immediately re-opens without waiting for threshold."""
    clock_now = [0.0]
    breaker = ux_mod.CircuitBreaker(failure_threshold=1, cooldown_s=2.0, clock=lambda: clock_now[0])
    app = ux_mod.create_sse_gateway_app(sse_scenarios, primary_status_sequence=[503, 503])
    req = ux_mod.StreamRequest(prompt="probe fail", prefill_delay_s=0.001, token_delay_s=0.001)

    async with httpx.AsyncClient(transport=ux_mod.StreamingASGITransport(app=app), base_url="http://local-sse") as client:
        runner = ux_mod.ResilientStreamingClient(client, breaker=breaker, max_attempts=1)
        await runner.stream_with_resilience(req)
        assert breaker.state == ux_mod.CircuitState.OPEN

        clock_now[0] += 2.5
        await runner.stream_with_resilience(req)
        assert breaker.state == ux_mod.CircuitState.OPEN

    assert breaker.transitions == [
        ("CLOSED", "OPEN"),
        ("OPEN", "HALF_OPEN"),
        ("HALF_OPEN", "OPEN"),
    ]


async def test_graceful_mid_stream_cancellation_preserves_partial_tokens_and_cancels_task(
    ux_mod: Any, sse_scenarios: dict[str, Any]
) -> None:
    """Both controlled token-limit abort and external asyncio.Task.cancel() stop cleanly."""
    app = ux_mod.create_sse_gateway_app(sse_scenarios)
    async with httpx.AsyncClient(transport=ux_mod.StreamingASGITransport(app=app), base_url="http://local-sse") as client:
        runner = ux_mod.ResilientStreamingClient(client)
        req = ux_mod.StreamRequest(
            prompt="cancel test",
            scenario_id="en_sse_explain",
            prefill_delay_s=0.005,
            token_delay_s=0.01,
        )

        # (a) Controlled client-side stop after 3 tokens
        partial = await runner.stream_with_resilience(req, cancel_after_tokens=3)
        assert partial.cancelled is True
        assert partial.token_count == 3
        assert partial.user_notice == ux_mod.map_error_to_user_message("cancelled")

        # (b) External asyncio.CancelledError mid-stream
        received: list[str] = []
        stop_event = asyncio.Event()

        def _on_tok(tok: str) -> None:
            received.append(tok)
            if len(received) >= 2:
                stop_event.set()

        task = asyncio.create_task(runner.stream_with_resilience(req, on_token=_on_tok))
        await asyncio.wait_for(stop_event.wait(), timeout=2.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(received) >= 2


def test_pydantic_strict_contracts_and_safe_error_mapping(ux_mod: Any) -> None:
    """Strict Pydantic v2 schemas reject unknown fields, and user notices never leak internal details."""
    with pytest.raises(ValidationError):
        ux_mod.StreamRequest(prompt="hello", unexpected_extra="boom")

    with pytest.raises(ValidationError):
        ux_mod.StreamRequest(prompt="")

    for code in (400, 401, 403, 429, 503, 504, "circuit_open", "cancelled", "timeout"):
        msg = ux_mod.map_error_to_user_message(code)
        assert isinstance(msg, str) and len(msg) > 10
        assert "Traceback" not in msg and "sk-" not in msg


def test_live_adapter_headers_and_mode_banner_contract(ux_mod: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Dual-mode banner accurately reflects offline vs live key presence, and live adapter builds Bearer headers."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    offline_banner = ux_mod.build_runtime_mode_banner(force_offline=True)
    assert "MODE=OFFLINE_LOCAL_ASGI_SSE" in offline_banner

    client = ux_mod.LiveOpenAISSEClient(api_key="sk-test-unit-only", model="gpt-4.1-mini")
    headers = client.build_request_headers()
    assert headers["Authorization"] == "Bearer sk-test-unit-only"
    assert headers["Accept"] == "text/event-stream"
