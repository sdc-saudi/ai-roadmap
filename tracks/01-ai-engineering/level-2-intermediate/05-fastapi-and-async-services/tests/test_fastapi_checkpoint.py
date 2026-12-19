"""Proof-of-Build Checkpoint for Track 01 / Station 05 (FastAPI & Async AI Services).

Pass Criteria:
- FastAPI lifespan initializes a single pooled httpx.AsyncClient, reuses it across requests, and closes cleanly
- /health (liveness) vs /ready (readiness) correctly reflect uninitialized pool, ready state, and degraded mode
- /v1/infer returns strict Pydantic v2 InferenceResponse backed by respx recorded upstream cassette
- asyncio.Semaphore strictly bounds peak concurrency <= max_concurrency under concurrent load
- Saturated Semaphore fails fast with structured HTTP 503 ErrorEnvelope and Retry-After header
- Upstream timeout returns structured HTTP 504 ErrorEnvelope and releases semaphore cleanly
- /v1/batch-infer runs bounded asyncio.gather fan-out and isolates per-item timeout/upstream failures
- /v1/stream emits real SSE (`text/event-stream`) frames and releases concurrency slot on completion
- Strict Pydantic v2 (`extra="forbid"`) returns structured HTTP 422 ErrorEnvelope on invalid payloads
- Dual-mode runtime banner & live Authorization header builder work cleanly with zero dead env vars
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest


async def test_lifespan_initializes_reuses_and_closes_pooled_httpx_client(
    sdc_t01_s05_service_mod: Any, sdc_t01_s05_cassette_path: Path
) -> None:
    """Lifespan creates exactly one shared httpx.AsyncClient, reuses it across calls, and closes it on exit."""
    mod = sdc_t01_s05_service_mod
    app = mod.create_async_ai_app(
        mod.ServiceConfig(
            max_concurrency=3,
            offline_upstream_delay_s=0.005,
            cassette_path=sdc_t01_s05_cassette_path,
            force_offline=True,
        )
    )
    assert app.state.http_client is None
    assert app.state.client_creations == 0

    async with mod.running_asgi_client(app) as client:
        pool_client = app.state.http_client
        assert pool_client is not None and not pool_client.is_closed
        pool_id = id(pool_client)

        r1 = await client.post("/v1/infer", json={"prompt": "Explain lifespan"})
        r2 = await client.post("/v1/infer", json={"prompt": "Explain semaphore"})
        assert r1.status_code == 200 and r2.status_code == 200
        assert id(app.state.http_client) == pool_id
        assert app.state.client_creations == 1
        assert app.state.pool_requests_total == 2
        assert len(app.state.cassette_router.calls) == 2

    assert app.state.http_client.is_closed is True
    assert app.state.lifespan_closed is True


async def test_health_liveness_and_ready_readiness_probes_distinguish_pool_and_degraded_state(
    sdc_t01_s05_service_mod: Any, sdc_t01_s05_cassette_path: Path
) -> None:
    """/health stays 200 when degraded or before lifespan, whereas /ready returns structured 503 ErrorEnvelope."""
    mod = sdc_t01_s05_service_mod
    app = mod.create_async_ai_app(
        mod.ServiceConfig(cassette_path=sdc_t01_s05_cassette_path, offline_upstream_delay_s=0.002)
    )

    # Before lifespan starts, /health is alive (200) while /ready rejects traffic (503)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://sdc-test") as raw_client:
        h0 = await raw_client.get("/health")
        r0 = await raw_client.get("/ready")
        assert h0.status_code == 200 and h0.json()["status"] == "alive"
        assert r0.status_code == 503
        env0 = mod.ErrorEnvelope.model_validate(r0.json())
        assert env0.error_code == "SERVICE_NOT_READY" and env0.retryable is True

    # Inside lifespan, both /health and /ready return 200; setting degraded=True flips ONLY /ready to 503
    async with mod.running_asgi_client(app) as client:
        r_ok = await client.get("/ready")
        assert r_ok.status_code == 200
        ready_data = mod.ReadinessResponse.model_validate(r_ok.json())
        assert ready_data.ready is True and ready_data.pool_initialized is True and ready_data.degraded is False

        app.state.degraded = True
        h_deg = await client.get("/health")
        r_deg = await client.get("/ready")
        assert h_deg.status_code == 200
        assert r_deg.status_code == 503
        env_deg = mod.ErrorEnvelope.model_validate(r_deg.json())
        assert env_deg.error_code == "SERVICE_NOT_READY"
        assert "Retry-After" in r_deg.headers


async def test_single_infer_returns_strict_contract_and_request_id_header(
    sdc_t01_s05_service_mod: Any, sdc_t01_s05_cassette_path: Path
) -> None:
    """POST /v1/infer returns strict InferenceResponse with Arabic output and echoed X-Request-ID."""
    mod = sdc_t01_s05_service_mod
    app = mod.create_async_ai_app(
        mod.ServiceConfig(cassette_path=sdc_t01_s05_cassette_path, offline_upstream_delay_s=0.005)
    )
    async with mod.running_asgi_client(app) as client:
        resp = await client.post(
            "/v1/infer",
            headers={"X-Request-ID": "req_custom_ar_01"},
            json={"prompt": "اشرح فائدة lifespan", "scenario_id": "ar_fastapi_lifespan"},
        )
    assert resp.status_code == 200
    assert resp.headers["X-Request-ID"] == "req_custom_ar_01"
    parsed = mod.InferenceResponse.model_validate(resp.json())
    assert parsed.request_id == "req_custom_ar_01"
    assert parsed.mode == "OFFLINE_VCR_CASSETTE"
    assert "lifespan" in parsed.output_text
    assert parsed.input_tokens > 0 and parsed.output_tokens > 0


async def test_semaphore_strictly_bounds_peak_concurrency_under_parallel_load(
    sdc_t01_s05_service_mod: Any, sdc_t01_s05_cassette_path: Path
) -> None:
    """Six parallel /v1/infer requests against max_concurrency=2 never exceed peak_concurrency == 2."""
    mod = sdc_t01_s05_service_mod
    app = mod.create_async_ai_app(
        mod.ServiceConfig(
            max_concurrency=2,
            acquire_timeout_s=1.0,
            offline_upstream_delay_s=0.025,
            cassette_path=sdc_t01_s05_cassette_path,
        )
    )
    async with mod.running_asgi_client(app) as client:
        responses = await asyncio.gather(
            *(client.post("/v1/infer", json={"prompt": f"concurrent call #{i}"}) for i in range(6))
        )
        ready_snap = (await client.get("/ready")).json()

    assert all(r.status_code == 200 for r in responses)
    assert app.state.limiter.peak_concurrency == 2
    assert app.state.limiter.active_concurrency == 0
    assert ready_snap["peak_concurrency"] == 2
    assert ready_snap["active_concurrency"] == 0


async def test_saturated_semaphore_returns_503_backpressure_error_envelope(
    sdc_t01_s05_service_mod: Any, sdc_t01_s05_cassette_path: Path
) -> None:
    """When max_concurrency=1 is occupied longer than acquire_timeout_s, overflow gets HTTP 503 ErrorEnvelope."""
    mod = sdc_t01_s05_service_mod
    app = mod.create_async_ai_app(
        mod.ServiceConfig(
            max_concurrency=1,
            acquire_timeout_s=0.015,
            offline_upstream_delay_s=0.08,
            cassette_path=sdc_t01_s05_cassette_path,
        )
    )
    async with mod.running_asgi_client(app) as client:
        responses = await asyncio.gather(
            client.post("/v1/infer", json={"prompt": "req-1"}),
            client.post("/v1/infer", json={"prompt": "req-2"}),
            client.post("/v1/infer", json={"prompt": "req-3"}),
        )

    codes = [r.status_code for r in responses]
    assert 200 in codes
    assert 503 in codes
    assert app.state.limiter.rejected_backpressure_total >= 1
    assert app.state.limiter.active_concurrency == 0

    for r in responses:
        if r.status_code == 503:
            env = mod.ErrorEnvelope.model_validate(r.json())
            assert env.error_code == "SERVICE_SATURATED"
            assert env.retryable is True
            assert "Retry-After" in r.headers


async def test_upstream_timeout_returns_504_envelope_and_releases_slot(
    sdc_t01_s05_service_mod: Any, sdc_t01_s05_cassette_path: Path
) -> None:
    """Slow upstream call exceeding timeout_s returns HTTP 504 ErrorEnvelope without leaking a Semaphore slot."""
    mod = sdc_t01_s05_service_mod
    app = mod.create_async_ai_app(
        mod.ServiceConfig(
            max_concurrency=1,
            acquire_timeout_s=0.2,
            upstream_timeout_s=2.0,
            offline_upstream_delay_s=0.015,
            cassette_path=sdc_t01_s05_cassette_path,
        )
    )
    async with mod.running_asgi_client(app) as client:
        slow_resp = await client.post(
            "/v1/infer",
            json={"prompt": "[SIMULATE_SLOW] force timeout", "timeout_s": 0.03},
        )
        assert slow_resp.status_code == 504
        env = mod.ErrorEnvelope.model_validate(slow_resp.json())
        assert env.error_code == "UPSTREAM_TIMEOUT" and env.retryable is True
        assert app.state.limiter.active_concurrency == 0

        # Next healthy request immediately acquires the released slot
        ok_resp = await client.post("/v1/infer", json={"prompt": "healthy follow-up"})
        assert ok_resp.status_code == 200


async def test_batch_infer_bounded_gather_and_per_item_error_isolation(
    sdc_t01_s05_service_mod: Any, sdc_t01_s05_cassette_path: Path
) -> None:
    """/v1/batch-infer bounds fan-out concurrency and isolates individual timeout/503 errors cleanly."""
    mod = sdc_t01_s05_service_mod
    app = mod.create_async_ai_app(
        mod.ServiceConfig(
            max_concurrency=3,
            acquire_timeout_s=1.0,
            offline_upstream_delay_s=0.015,
            cassette_path=sdc_t01_s05_cassette_path,
        )
    )
    payload = {
        "max_concurrency": 2,
        "items": [
            {"item_id": "ok-1", "prompt": "Explain lifespan"},
            {"item_id": "ok-2", "prompt": "Explain semaphore"},
            {"item_id": "slow-3", "prompt": "[SIMULATE_SLOW] too slow", "timeout_s": 0.03},
            {"item_id": "err-4", "prompt": "[SIMULATE_503] transient outage"},
            {"item_id": "ok-5", "prompt": "Explain batch gather"},
        ],
    }
    async with mod.running_asgi_client(app) as client:
        resp = await client.post("/v1/batch-infer", json=payload)

    assert resp.status_code == 200
    batch = mod.BatchInferenceResponse.model_validate(resp.json())
    assert batch.total_items == 5
    assert batch.succeeded == 3
    assert batch.failed == 2
    assert batch.effective_concurrency_limit == 2
    assert 1 <= batch.peak_concurrency_observed <= 2

    by_id = {r.item_id: r for r in batch.results}
    assert by_id["ok-1"].status == "ok" and by_id["ok-1"].output_text
    assert by_id["slow-3"].status == "timeout" and by_id["slow-3"].error_code == "UPSTREAM_TIMEOUT"
    assert by_id["err-4"].status == "upstream_error" and by_id["err-4"].error_code == "UPSTREAM_HTTP_503"
    assert app.state.limiter.active_concurrency == 0


async def test_stream_endpoint_emits_real_sse_events_and_releases_semaphore(
    sdc_t01_s05_service_mod: Any, sdc_t01_s05_cassette_path: Path
) -> None:
    """POST /v1/stream returns real text/event-stream SSE frames (meta, token..., done) and frees slot."""
    mod = sdc_t01_s05_service_mod
    app = mod.create_async_ai_app(
        mod.ServiceConfig(max_concurrency=2, cassette_path=sdc_t01_s05_cassette_path, offline_upstream_delay_s=0.005)
    )
    events: list[tuple[str, dict[str, Any]]] = []
    async with (
        mod.running_asgi_client(app) as client,
        client.stream(
            "POST",
            "/v1/stream",
            json={"prompt": "اشرح فائدة lifespan", "scenario_id": "ar_fastapi_lifespan", "token_delay_s": 0.001},
        ) as resp,
    ):
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        current_event = "message"
        async for raw_line in resp.aiter_lines():
            line = raw_line.strip()
            if line.startswith("event:"):
                current_event = line.removeprefix("event:").strip()
            elif line.startswith("data:"):
                events.append((current_event, json.loads(line.removeprefix("data:").strip())))

    event_types = [ev for ev, _ in events]
    assert event_types[0] == "meta"
    assert event_types[-1] == "done"
    token_events = [data["delta"] for ev, data in events if ev == "token"]
    assert len(token_events) >= 5
    assert "lifespan" in "".join(token_events)
    assert app.state.limiter.active_concurrency == 0


async def test_strict_pydantic_v2_rejects_extra_fields_with_422_error_envelope(
    sdc_t01_s05_service_mod: Any, sdc_t01_s05_cassette_path: Path
) -> None:
    """Unknown fields or empty prompts trigger FastAPI RequestValidationError -> structured 422 ErrorEnvelope."""
    mod = sdc_t01_s05_service_mod
    app = mod.create_async_ai_app(mod.ServiceConfig(cassette_path=sdc_t01_s05_cassette_path))
    async with mod.running_asgi_client(app) as client:
        r_extra = await client.post("/v1/infer", json={"prompt": "valid", "undeclared_field": 123})
        r_empty = await client.post("/v1/infer", json={"prompt": ""})

    for resp in (r_extra, r_empty):
        assert resp.status_code == 422
        env = mod.ErrorEnvelope.model_validate(resp.json())
        assert env.error_code == "VALIDATION_ERROR"
        assert env.retryable is False
        assert env.details and len(env.details) >= 1
        assert resp.headers["X-Request-ID"] == env.request_id


def test_dual_mode_banner_and_live_headers_contract(
    sdc_t01_s05_service_mod: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit dual-mode banner accurately separates LIVE_API vs OFFLINE_VCR_CASSETTE."""
    mod = sdc_t01_s05_service_mod
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert "MODE=OFFLINE_VCR_CASSETTE" in mod.build_runtime_mode_banner(force_offline=False)

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-unit-05-only")
    assert "MODE=LIVE_API" in mod.build_runtime_mode_banner(force_offline=False)
    assert "MODE=OFFLINE_VCR_CASSETTE" in mod.build_runtime_mode_banner(force_offline=True)

    headers = mod.build_live_upstream_headers("sk-test-unit-05-only")
    assert headers["Authorization"] == "Bearer sk-test-unit-05-only"
