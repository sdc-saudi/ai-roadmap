"""Proof-of-Build checkpoint tests for Track 01 / Station 15 (Architecture & Scalability)."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest


def test_tiktoken_token_counter_and_budget_estimation(sdc_t01_s15_mod: Any) -> None:
    prompt = "Design a resilient FastAPI gateway with dual RPM and TPM quotas."
    toks = sdc_t01_s15_mod.count_tokens(prompt)
    assert toks >= 8
    budget = sdc_t01_s15_mod.estimate_request_tokens(prompt, max_output_tokens=128)
    assert budget == toks + 128
    assert sdc_t01_s15_mod.count_tokens("") == 0


def test_token_bucket_deterministic_refill_without_sleep(
    sdc_t01_s15_mod: Any, sdc_t01_s15_fake_clock: list[float]
) -> None:
    bucket = sdc_t01_s15_mod.TokenBucket(
        capacity=10.0,
        refill_per_sec=2.0,
        clock=lambda: sdc_t01_s15_fake_clock[0],
    )
    assert bucket.consume(7.0) is True
    assert bucket.remaining() == pytest.approx(3.0)
    assert bucket.consume(5.0) is False
    assert bucket.retry_after_seconds(5.0) == 1  # deficit=2.0 / 2.0/s = 1s

    # Advance deterministic clock by 2.5 seconds -> +5.0 tokens -> 8.0 available
    sdc_t01_s15_fake_clock[0] += 2.5
    assert bucket.remaining() == pytest.approx(8.0)
    assert bucket.consume(5.0) is True
    assert bucket.remaining() == pytest.approx(3.0)


@pytest.mark.asyncio
async def test_dual_rpm_rate_limiting_returns_429_and_headers(
    sdc_t01_s15_mod: Any, sdc_t01_s15_fake_clock: list[float]
) -> None:
    cfg = sdc_t01_s15_mod.ScalabilityConfig(
        rpm_capacity=2,
        rpm_refill_per_sec=0.5,
        tpm_capacity=5000,
        tpm_refill_per_sec=100.0,
        force_offline=True,
        clock=lambda: sdc_t01_s15_fake_clock[0],
    )
    app = sdc_t01_s15_mod.create_app(cfg)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client,
    ):
        r1 = await client.post(
            "/v1/generate", headers={"X-Tenant-Id": "t-rpm"}, json={"prompt": "Hello", "max_output_tokens": 32}
        )
        r2 = await client.post(
            "/v1/generate", headers={"X-Tenant-Id": "t-rpm"}, json={"prompt": "Hello again", "max_output_tokens": 32}
        )
        r3 = await client.post(
            "/v1/generate", headers={"X-Tenant-Id": "t-rpm"}, json={"prompt": "Third burst", "max_output_tokens": 32}
        )

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert int(r1.headers["x-ratelimit-remaining-requests"]) == 1
    assert int(r2.headers["x-ratelimit-remaining-requests"]) == 0
    assert r3.status_code == 429
    assert int(r3.headers["retry-after"]) >= 1
    assert r3.headers["x-ratelimit-limit-type"] == "rpm"
    assert "x-ratelimit-remaining-tokens" in r3.headers


@pytest.mark.asyncio
async def test_dual_tpm_rate_limiting_blocks_oversized_token_budget_atomically(
    sdc_t01_s15_mod: Any, sdc_t01_s15_fake_clock: list[float]
) -> None:
    cfg = sdc_t01_s15_mod.ScalabilityConfig(
        rpm_capacity=10,
        rpm_refill_per_sec=1.0,
        tpm_capacity=150,
        tpm_refill_per_sec=10.0,
        force_offline=True,
        clock=lambda: sdc_t01_s15_fake_clock[0],
    )
    app = sdc_t01_s15_mod.create_app(cfg)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client,
    ):
        r1 = await client.post(
            "/v1/generate",
            headers={"X-Tenant-Id": "t-tpm"},
            json={"prompt": "Short query", "max_output_tokens": 100},
        )
        r2 = await client.post(
            "/v1/generate",
            headers={"X-Tenant-Id": "t-tpm"},
            json={"prompt": "Another query exceeding remaining tokens", "max_output_tokens": 100},
        )

    assert r1.status_code == 200
    assert r2.status_code == 429
    assert r2.headers["x-ratelimit-limit-type"] == "tpm"
    assert int(r2.headers["retry-after"]) >= 1
    # Atomic rejection: RPM remaining stayed at 9 (not decremented by rejected TPM request)
    assert int(r2.headers["x-ratelimit-remaining-requests"]) == 9


@pytest.mark.asyncio
async def test_tenant_isolation_prevents_noisy_neighbor_starvation(
    sdc_t01_s15_mod: Any, sdc_t01_s15_fake_clock: list[float]
) -> None:
    cfg = sdc_t01_s15_mod.ScalabilityConfig(
        rpm_capacity=1,
        rpm_refill_per_sec=0.0,
        tpm_capacity=500,
        tpm_refill_per_sec=0.0,
        force_offline=True,
        clock=lambda: sdc_t01_s15_fake_clock[0],
    )
    app = sdc_t01_s15_mod.create_app(cfg)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client,
    ):
        a1 = await client.post(
            "/v1/generate", headers={"X-Tenant-Id": "tenant-a"}, json={"prompt": "A1", "max_output_tokens": 32}
        )
        a2 = await client.post(
            "/v1/generate", headers={"X-Tenant-Id": "tenant-a"}, json={"prompt": "A2", "max_output_tokens": 32}
        )
        b1 = await client.post(
            "/v1/generate", headers={"X-Tenant-Id": "tenant-b"}, json={"prompt": "B1", "max_output_tokens": 32}
        )

    assert a1.status_code == 200
    assert a2.status_code == 429
    assert b1.status_code == 200


@pytest.mark.asyncio
async def test_bounded_concurrency_sheds_load_with_503_and_retry_after(sdc_t01_s15_mod: Any) -> None:
    entered = asyncio.Event()
    release = asyncio.Event()
    cfg = sdc_t01_s15_mod.ScalabilityConfig(
        rpm_capacity=20,
        tpm_capacity=10_000,
        max_concurrent=1,
        max_waiting=0,
        force_offline=True,
        inflight_entered_event=entered,
        inflight_release_event=release,
    )
    app = sdc_t01_s15_mod.create_app(cfg)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client,
    ):
        inflight_task = asyncio.create_task(
            client.post(
                "/v1/generate",
                headers={"X-Tenant-Id": "t-conc"},
                json={"prompt": "Hold slot 1", "max_output_tokens": 32},
            )
        )
        await entered.wait()

        # Slot 1 is deterministically occupied -> second request must shed immediately with 503
        r_shed = await client.post(
            "/v1/generate",
            headers={"X-Tenant-Id": "t-conc"},
            json={"prompt": "Overflow request", "max_output_tokens": 32},
        )
        release.set()
        r_first = await inflight_task

    assert r_first.status_code == 200
    assert r_shed.status_code == 503
    assert int(r_shed.headers["retry-after"]) >= 1
    assert r_shed.headers["x-load-shed-reason"] == "concurrency_saturated"


@pytest.mark.asyncio
@pytest.mark.parametrize("primary_code", ["503", "429"])
async def test_provider_failover_routes_to_secondary_on_503_and_429(
    sdc_t01_s15_mod: Any, primary_code: str
) -> None:
    cfg = sdc_t01_s15_mod.ScalabilityConfig(force_offline=True, primary_behavior="ok")
    app = sdc_t01_s15_mod.create_app(cfg)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client,
    ):
        resp = await client.post(
            "/v1/generate",
            headers={"X-Tenant-Id": "t-failover"},
            json={
                "prompt": "Trigger failover cassette",
                "max_output_tokens": 64,
                "primary_behavior": primary_code,
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["provider"] == "secondary"
    assert body["fallback_used"] is True
    assert body["failover_reason"] == f"primary_{primary_code}"
    assert app.state.provider_client.last_fallback_called is True


@pytest.mark.asyncio
async def test_provider_fails_fast_on_401_without_calling_fallback(sdc_t01_s15_mod: Any) -> None:
    cfg = sdc_t01_s15_mod.ScalabilityConfig(force_offline=True, primary_behavior="ok")
    app = sdc_t01_s15_mod.create_app(cfg)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client,
    ):
        resp = await client.post(
            "/v1/generate",
            headers={"X-Tenant-Id": "t-auth"},
            json={
                "prompt": "Invalid credentials probe",
                "max_output_tokens": 32,
                "primary_behavior": "401",
            },
        )

    assert resp.status_code == 401
    assert resp.headers["x-failover-skipped"] == "auth_error"
    assert app.state.provider_client.last_fallback_called is False


@pytest.mark.asyncio
async def test_async_ingest_returns_202_and_lifespan_worker_completes_job(sdc_t01_s15_mod: Any) -> None:
    cfg = sdc_t01_s15_mod.ScalabilityConfig(ingest_queue_maxsize=4, force_offline=True)
    app = sdc_t01_s15_mod.create_app(cfg)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client,
    ):
        r_acc = await client.post(
            "/v1/ingest",
            json={
                "doc_id": "policy-sa-2026",
                "tenant_id": "tenant-gov",
                "content": "Saudi PDPL compliance requires strict tenant isolation and audit logging. " * 5,
                "chunk_size_chars": 100,
            },
        )
        assert r_acc.status_code == 202
        job_id = r_acc.json()["job_id"]
        await asyncio.wait_for(cfg.jobs_completed_events[job_id].wait(), timeout=2.0)

        r_status = await client.get(f"/v1/jobs/{job_id}")
        r_missing = await client.get("/v1/jobs/job_nonexistent")

    assert r_status.status_code == 200
    data = r_status.json()
    assert data["status"] == "completed"
    assert data["doc_id"] == "policy-sa-2026"
    assert data["chunk_count"] >= 3
    assert data["total_tokens"] > 20
    assert r_missing.status_code == 404


@pytest.mark.asyncio
async def test_async_ingest_returns_503_when_bounded_queue_is_full(sdc_t01_s15_mod: Any) -> None:
    worker_gate = asyncio.Event()  # Initially unset -> worker paused deterministically
    cfg = sdc_t01_s15_mod.ScalabilityConfig(
        ingest_queue_maxsize=1,
        force_offline=True,
        ingest_worker_gate=worker_gate,
    )
    app = sdc_t01_s15_mod.create_app(cfg)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client,
    ):
        r1 = await client.post(
            "/v1/ingest",
            json={"doc_id": "doc-1", "tenant_id": "t1", "content": "Queued item 1"},
        )
        r2 = await client.post(
            "/v1/ingest",
            json={"doc_id": "doc-2", "tenant_id": "t1", "content": "Overflow item 2"},
        )
        worker_gate.set()
        await asyncio.wait_for(cfg.jobs_completed_events[r1.json()["job_id"]].wait(), timeout=2.0)

    assert r1.status_code == 202
    assert r2.status_code == 503
    assert int(r2.headers["retry-after"]) >= 1
    assert r2.headers["x-load-shed-reason"] == "ingest_queue_full"


@pytest.mark.asyncio
async def test_health_endpoint_and_dual_mode_banner(sdc_t01_s15_mod: Any) -> None:
    banner = sdc_t01_s15_mod.build_runtime_mode_banner(force_offline=True)
    assert "MODE=OFFLINE_VCR_CASSETTE" in banner

    app = sdc_t01_s15_mod.create_app(sdc_t01_s15_mod.ScalabilityConfig(force_offline=True))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client,
    ):
        r_health = await client.get("/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert body["mode"] == "OFFLINE_VCR_CASSETTE"
    assert body["max_concurrent"] == 4


def test_end_to_end_demo_script_passes(sdc_t01_s15_mod: Any) -> None:
    assert sdc_t01_s15_mod.main() == 0
