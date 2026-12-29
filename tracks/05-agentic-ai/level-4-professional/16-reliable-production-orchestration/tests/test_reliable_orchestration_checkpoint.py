"""Proof-of-Build checkpoint tests for Station 16 (Reliable Production Orchestration)."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest
import respx
from pydantic import ValidationError


def test_circuit_breaker_fsm_transitions_with_injectable_clock(sdc_t05_s16_mod: Any) -> None:
    clock = sdc_t05_s16_mod.FakeClock(start=500.0)
    cfg = sdc_t05_s16_mod.CircuitBreakerConfig(failure_threshold=2, recovery_timeout_s=15.0)
    cb = sdc_t05_s16_mod.CircuitBreaker(cfg, clock=clock)

    assert cb.state == "CLOSED" and cb.allow_request() is True
    cb.record_failure()
    assert cb.state == "CLOSED"
    cb.record_failure()
    assert cb.state == "OPEN" and cb.opened_at == 500.0
    assert cb.allow_request() is False

    clock.advance(14.9)
    assert cb.state == "OPEN" and cb.allow_request() is False

    clock.advance(0.1)
    assert cb.state == "HALF_OPEN"
    assert cb.allow_request() is True
    # Concurrent second probe is rejected while first half-open probe is in flight
    assert cb.allow_request() is False

    cb.record_success()
    assert cb.state == "CLOSED" and cb.consecutive_failures == 0 and cb.opened_at is None


def test_circuit_breaker_half_open_probe_failure_reopens_with_fresh_timestamp(
    sdc_t05_s16_mod: Any,
) -> None:
    clock = sdc_t05_s16_mod.FakeClock(start=100.0)
    cb = sdc_t05_s16_mod.CircuitBreaker(
        sdc_t05_s16_mod.CircuitBreakerConfig(failure_threshold=1, recovery_timeout_s=10.0),
        clock=clock,
    )
    cb.record_failure()
    assert cb.state == "OPEN" and cb.opened_at == 100.0

    clock.advance(10.0)
    assert cb.allow_request() is True
    cb.record_failure()
    assert cb.state == "OPEN" and cb.opened_at == 110.0

    clock.advance(5.0)
    assert cb.allow_request() is False
    clock.advance(5.0)
    assert cb.state == "HALF_OPEN"


def test_asyncio_timeout_enforces_per_call_deadline_and_retries(sdc_t05_s16_mod: Any) -> None:
    async def _run() -> Any:
        never_set = asyncio.Event()
        calls = 0

        async def _hang_then_ok(_req: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                await never_set.wait()
            return httpx.Response(200, json={"recovered_after_timeout": True})

        with respx.mock(assert_all_called=True) as router:
            router.post("https://slow.sdc.sa/v1/infer").mock(side_effect=_hang_then_ok)
            async with httpx.AsyncClient() as client:
                orch = sdc_t05_s16_mod.ReliableAgentOrchestrator(
                    client,
                    retry_policy=sdc_t05_s16_mod.RetryPolicy(max_attempts=2, base_delay_s=0.1),
                    breaker_config=sdc_t05_s16_mod.CircuitBreakerConfig(failure_threshold=3),
                )
                return await orch.execute(
                    sdc_t05_s16_mod.OrchestratorRequest(
                        dependency="llm",
                        method="POST",
                        url="https://slow.sdc.sa/v1/infer",
                        payload={"q": "timeout test"},
                        timeout_s=0.03,
                    )
                )

    res = sdc_t05_s16_mod.run_coro(_run())
    assert res.status == "OK"
    assert res.attempts == 2
    assert len(res.backoff_delays_s) == 1
    assert res.body == {"recovered_after_timeout": True}


def test_asyncio_timeout_exhausted_returns_structured_status(sdc_t05_s16_mod: Any) -> None:
    async def _run() -> tuple[Any, int]:
        never_set = asyncio.Event()
        invocations = 0

        async def _always_hang(_req: httpx.Request) -> httpx.Response:
            nonlocal invocations
            invocations += 1
            await never_set.wait()
            return httpx.Response(200)

        with respx.mock(assert_all_called=False) as router:
            router.get("https://hang.sdc.sa/v1/data").mock(side_effect=_always_hang)
            async with httpx.AsyncClient() as client:
                orch = sdc_t05_s16_mod.ReliableAgentOrchestrator(
                    client,
                    retry_policy=sdc_t05_s16_mod.RetryPolicy(max_attempts=2, base_delay_s=0.1),
                    breaker_config=sdc_t05_s16_mod.CircuitBreakerConfig(failure_threshold=5),
                )
                result = await orch.execute(
                    sdc_t05_s16_mod.OrchestratorRequest(
                        dependency="hang",
                        method="GET",
                        url="https://hang.sdc.sa/v1/data",
                        timeout_s=0.02,
                    )
                )
                return result, invocations

    res, invocations = sdc_t05_s16_mod.run_coro(_run())
    assert res.status == "TIMEOUT_EXHAUSTED"
    assert res.attempts == 2
    assert invocations == 2


def test_bulkhead_isolates_slow_dependency_while_healthy_dependency_succeeds(
    sdc_t05_s16_mod: Any,
) -> None:
    async def _run() -> tuple[Any, Any, Any, Any, list[Any]]:
        release_billing = asyncio.Event()
        two_active = asyncio.Event()
        in_flight = 0

        async def _slow_billing(_req: httpx.Request) -> httpx.Response:
            nonlocal in_flight
            in_flight += 1
            if in_flight >= 2:
                two_active.set()
            await release_billing.wait()
            return httpx.Response(200, json={"ok": True})

        with respx.mock(assert_all_called=False) as router:
            router.post("https://billing.sdc.sa/v1/pay").mock(side_effect=_slow_billing)
            router.get("https://search.sdc.sa/v1/query").mock(
                return_value=httpx.Response(200, json={"results": ["doc-1"]})
            )
            async with httpx.AsyncClient() as client:
                orch = sdc_t05_s16_mod.ReliableAgentOrchestrator(
                    client,
                    dependency_limits={"billing": 2, "search": 4},
                    bulkhead_timeout_s=0.0,
                )
                t1 = asyncio.create_task(
                    orch.execute(
                        sdc_t05_s16_mod.OrchestratorRequest(
                            dependency="billing",
                            method="POST",
                            url="https://billing.sdc.sa/v1/pay",
                            payload={"id": 1},
                        )
                    )
                )
                t2 = asyncio.create_task(
                    orch.execute(
                        sdc_t05_s16_mod.OrchestratorRequest(
                            dependency="billing",
                            method="POST",
                            url="https://billing.sdc.sa/v1/pay",
                            payload={"id": 2},
                        )
                    )
                )
                await two_active.wait()
                saturated = await orch.execute(
                    sdc_t05_s16_mod.OrchestratorRequest(
                        dependency="billing",
                        method="POST",
                        url="https://billing.sdc.sa/v1/pay",
                        payload={"id": 3},
                    )
                )
                healthy = await orch.execute(
                    sdc_t05_s16_mod.OrchestratorRequest(
                        dependency="search",
                        method="GET",
                        url="https://search.sdc.sa/v1/query",
                    )
                )
                release_billing.set()
                r1, r2 = await asyncio.gather(t1, t2)
                return r1, r2, saturated, healthy, orch.bulkhead.stats()

    r1, r2, saturated, healthy, stats = sdc_t05_s16_mod.run_coro(_run())
    assert r1.status == "OK" and r2.status == "OK"
    assert saturated.status == "BULKHEAD_SATURATED" and saturated.attempts == 0
    assert healthy.status == "OK" and healthy.body == {"results": ["doc-1"]}
    billing_stat = next(s for s in stats if s.dependency == "billing")
    assert billing_stat.peak_active == 2 and billing_stat.rejected == 1 and billing_stat.active == 0


def test_sha256_idempotency_cache_deduplicates_and_detects_payload_conflict(
    sdc_t05_s16_mod: Any,
) -> None:
    d1 = sdc_t05_s16_mod.compute_idempotency_digest(
        "orders", "POST", "https://orders.sdc.sa/v1", {"b": 2, "a": 1}
    )
    d2 = sdc_t05_s16_mod.compute_idempotency_digest(
        "orders", "POST", "https://orders.sdc.sa/v1", {"a": 1, "b": 2}
    )
    assert d1 == d2 and len(d1) == 64

    async def _run() -> tuple[Any, Any, Any, int]:
        hits = 0

        def _handler(_req: httpx.Request) -> httpx.Response:
            nonlocal hits
            hits += 1
            return httpx.Response(201, json={"order_id": f"ORD-{hits}"})

        with respx.mock(assert_all_called=True) as router:
            router.post("https://orders.sdc.sa/v1").mock(side_effect=_handler)
            async with httpx.AsyncClient() as client:
                orch = sdc_t05_s16_mod.ReliableAgentOrchestrator(client)
                req = sdc_t05_s16_mod.OrchestratorRequest(
                    dependency="orders",
                    method="POST",
                    url="https://orders.sdc.sa/v1",
                    payload={"item": "gpu", "qty": 1},
                    idempotency_key="order-key-001",
                )
                first = await orch.execute(req)
                replay = await orch.execute(req)
                conflict = await orch.execute(
                    req.model_copy(update={"payload": {"item": "gpu", "qty": 99}})
                )
                return first, replay, conflict, hits

    first, replay, conflict, hits = sdc_t05_s16_mod.run_coro(_run())
    assert hits == 1
    assert first.status == "OK" and first.cached is False and first.attempts == 1
    assert replay.status == "OK" and replay.cached is True and replay.attempts == 0
    assert replay.body == {"order_id": "ORD-1"}
    assert conflict.status == "IDEMPOTENCY_CONFLICT" and conflict.attempts == 0


def test_respx_429_retry_after_header_parsed_and_capped(sdc_t05_s16_mod: Any) -> None:
    recorded: list[float] = []

    async def _capture_sleep(delay_s: float) -> None:
        recorded.append(delay_s)

    async def _run() -> Any:
        with respx.mock(assert_all_called=True) as router:
            router.post("https://api.sdc.sa/v1/chat").mock(
                side_effect=[
                    httpx.Response(429, headers={"Retry-After": "4"}, text="rate limit"),
                    httpx.Response(429, headers={"Retry-After": "999"}, text="still limited"),
                    httpx.Response(200, json={"reply": "ok"}),
                ]
            )
            async with httpx.AsyncClient() as client:
                orch = sdc_t05_s16_mod.ReliableAgentOrchestrator(
                    client,
                    retry_policy=sdc_t05_s16_mod.RetryPolicy(
                        max_attempts=3, max_retry_after_s=10.0
                    ),
                    breaker_config=sdc_t05_s16_mod.CircuitBreakerConfig(failure_threshold=5),
                    sleep_fn=_capture_sleep,
                )
                return await orch.execute(
                    sdc_t05_s16_mod.OrchestratorRequest(
                        dependency="llm",
                        method="POST",
                        url="https://api.sdc.sa/v1/chat",
                        payload={"msg": "hi"},
                    )
                )

    res = sdc_t05_s16_mod.run_coro(_run())
    assert res.status == "OK" and res.attempts == 3
    assert res.backoff_delays_s == [4.0, 10.0]
    assert recorded == [4.0, 10.0]


@pytest.mark.parametrize("transient_code", [502, 503, 504])
def test_respx_502_503_504_tenacity_full_jitter_retry_recovery(
    sdc_t05_s16_mod: Any,
    transient_code: int,
) -> None:
    async def _run() -> Any:
        with respx.mock(assert_all_called=True) as router:
            router.post("https://gw.sdc.sa/v1/run").mock(
                side_effect=[
                    httpx.Response(transient_code, text="transient gateway error"),
                    httpx.Response(transient_code, text="still recovering"),
                    httpx.Response(200, json={"code_recovered_from": transient_code}),
                ]
            )
            async with httpx.AsyncClient() as client:
                orch = sdc_t05_s16_mod.ReliableAgentOrchestrator(
                    client,
                    retry_policy=sdc_t05_s16_mod.RetryPolicy(
                        max_attempts=3,
                        base_delay_s=0.5,
                        max_delay_s=4.0,
                        seed=123,
                    ),
                    breaker_config=sdc_t05_s16_mod.CircuitBreakerConfig(failure_threshold=5),
                )
                return await orch.execute(
                    sdc_t05_s16_mod.OrchestratorRequest(
                        dependency="gateway",
                        method="POST",
                        url="https://gw.sdc.sa/v1/run",
                        payload={"x": transient_code},
                    )
                )

    res = sdc_t05_s16_mod.run_coro(_run())
    assert res.status == "OK" and res.attempts == 3
    assert len(res.backoff_delays_s) == 2
    # Full Jitter bounds: attempt 1 in [0, 0.5], attempt 2 in [0, 1.0]
    assert 0.0 <= res.backoff_delays_s[0] <= 0.5
    assert 0.0 <= res.backoff_delays_s[1] <= 1.0


@pytest.mark.parametrize("client_code", [400, 401, 403, 404, 422])
def test_respx_4xx_terminal_client_errors_fail_fast_without_tripping_breaker(
    sdc_t05_s16_mod: Any,
    client_code: int,
) -> None:
    async def _run() -> tuple[Any, Any]:
        with respx.mock(assert_all_called=True) as router:
            route = router.post("https://api.sdc.sa/v1/resource").mock(
                return_value=httpx.Response(client_code, text=f"client error {client_code}")
            )
            async with httpx.AsyncClient() as client:
                orch = sdc_t05_s16_mod.ReliableAgentOrchestrator(
                    client,
                    retry_policy=sdc_t05_s16_mod.RetryPolicy(max_attempts=4),
                    breaker_config=sdc_t05_s16_mod.CircuitBreakerConfig(failure_threshold=1),
                )
                res = await orch.execute(
                    sdc_t05_s16_mod.OrchestratorRequest(
                        dependency="resource",
                        method="POST",
                        url="https://api.sdc.sa/v1/resource",
                        payload={"bad": client_code},
                    )
                )
                return res, route.call_count

    res, call_count = sdc_t05_s16_mod.run_coro(_run())
    assert res.status == "TERMINAL_CLIENT_ERROR"
    assert res.http_status == client_code
    assert res.attempts == 1
    assert call_count == 1
    assert res.backoff_delays_s == []
    assert res.breaker_state == "CLOSED"


def test_breaker_stops_retrying_mid_loop_once_open(sdc_t05_s16_mod: Any) -> None:
    async def _run() -> tuple[Any, int]:
        with respx.mock(assert_all_called=True) as router:
            route = router.post("https://down.sdc.sa/v1").mock(
                return_value=httpx.Response(503, text="outage")
            )
            async with httpx.AsyncClient() as client:
                orch = sdc_t05_s16_mod.ReliableAgentOrchestrator(
                    client,
                    retry_policy=sdc_t05_s16_mod.RetryPolicy(max_attempts=5),
                    breaker_config=sdc_t05_s16_mod.CircuitBreakerConfig(failure_threshold=2),
                )
                res = await orch.execute(
                    sdc_t05_s16_mod.OrchestratorRequest(
                        dependency="down",
                        method="POST",
                        url="https://down.sdc.sa/v1",
                    )
                )
                return res, route.call_count

    res, call_count = sdc_t05_s16_mod.run_coro(_run())
    assert res.status == "RETRY_EXHAUSTED"
    assert res.breaker_state == "OPEN"
    assert call_count == 2  # Stopped immediately upon tripping OPEN instead of hammering 5x


def test_hex_safe_redaction_masks_secrets_and_saudi_pii_while_preserving_hashes(
    sdc_t05_s16_mod: Any,
) -> None:
    trace_hex = "4bf92f3577b34da6a3ce929d0e0e4736"
    sha_hex = "a" * 32 + "1023456789" + "b" * 22
    raw = (
        f"trace={trace_hex} sha={sha_hex} openai=sk-proj-AbCdEf1234567890 "
        f"anthropic=sk-ant-XyZ987654321000 gh=ghp_1234567890abcdefghij "
        f"hf=hf_abcdef123456789012 nid=1098765432 mob=+966512345678 "
        f"iban=SA1234567890123456789012"
    )
    cleaned, hits = sdc_t05_s16_mod.redact_orchestrator_error(raw)
    assert hits == 7
    assert trace_hex in cleaned
    assert sha_hex in cleaned
    assert "sk-proj-" not in cleaned
    assert "sk-ant-" not in cleaned
    assert "ghp_" not in cleaned
    assert "hf_" not in cleaned
    assert "1098765432" not in cleaned
    assert "+966512345678" not in cleaned
    assert "SA1234567890123456789012" not in cleaned


def test_pydantic_extra_forbid_and_openai_strict_schema(sdc_t05_s16_mod: Any) -> None:
    with pytest.raises(ValidationError):
        sdc_t05_s16_mod.RetryPolicy(max_attempts=3, unknown_field=True)
    with pytest.raises(ValidationError):
        sdc_t05_s16_mod.RetryPolicy(base_delay_s=5.0, max_delay_s=1.0)

    schema = sdc_t05_s16_mod.enforce_openai_strict_schema(
        sdc_t05_s16_mod.OrchestratorReport.model_json_schema()
    )
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"].keys())
    for def_schema in schema.get("$defs", {}).values():
        assert def_schema["additionalProperties"] is False
        assert "default" not in str(def_schema)


def test_main_entrypoint_passes_cleanly(sdc_t05_s16_mod: Any) -> None:
    assert sdc_t05_s16_mod.main() == 0
