"""Proof-of-Build tests for Track 08 / Station 10: Cloud Deployment & Progressive Delivery."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx
import pytest


def test_sdc_t08_s10_probes_ready_vs_unready(sdc_t08_s10_mod: Any) -> None:
    """Startup, readiness, and liveness probes distinguish booting vs ready revisions."""
    ready_handle = sdc_t08_s10_mod.create_revision_handle(
        sdc_t08_s10_mod.RevisionSpec(version="v1.0.0", startup_complete=True, ready=True)
    )
    booting_handle = sdc_t08_s10_mod.create_revision_handle(
        sdc_t08_s10_mod.RevisionSpec(version="v2.0.0-boot", startup_complete=False, ready=False)
    )

    p_ready = asyncio.run(sdc_t08_s10_mod.probe_revision(ready_handle))
    p_boot = asyncio.run(sdc_t08_s10_mod.probe_revision(booting_handle))

    assert p_ready.can_receive_traffic is True
    assert (p_ready.startup_status, p_ready.readiness_status, p_ready.liveness_status) == (200, 200, 200)
    assert p_boot.can_receive_traffic is False
    assert p_boot.startup_status == 503
    assert p_boot.readiness_status == 503
    assert p_boot.liveness_status == 200


def test_sdc_t08_s10_graceful_drain_flips_readyz_and_completes_inflight(sdc_t08_s10_mod: Any) -> None:
    """Draining marks /readyz 503 while completing already admitted in-flight requests with 0 drops."""
    handle = sdc_t08_s10_mod.create_revision_handle(sdc_t08_s10_mod.RevisionSpec(version="v1.0.0"))
    in_flight = sdc_t08_s10_mod.build_synthetic_requests(5, seed=77)
    drained_ok, dropped = asyncio.run(sdc_t08_s10_mod.drain_revision(handle, in_flight))

    assert handle.state.draining is True
    assert drained_ok == 5
    assert dropped == 0
    assert handle.state.drained_requests == 5


def test_sdc_t08_s10_blue_green_healthy_cutover(sdc_t08_s10_mod: Any) -> None:
    """Healthy Green revision passes probes, takes 100% traffic, and drains Blue with 0 drops."""
    v1 = sdc_t08_s10_mod.RevisionSpec(version="v1.0.0")
    v2 = sdc_t08_s10_mod.RevisionSpec(version="v2.0.0")
    report = asyncio.run(sdc_t08_s10_mod.run_blue_green_rollout(v1, v2, traffic_count=20, in_flight_at_cutover=4))

    assert report.strategy == "blue_green"
    assert report.active_version == "v2.0.0"
    assert report.rolled_back is False
    assert report.dropped_requests == 0
    assert report.drained_requests == 4
    assert report.metrics_summary["v2.0.0"]["total_served"] == 10.0


def test_sdc_t08_s10_blue_green_aborts_when_green_unready(sdc_t08_s10_mod: Any) -> None:
    """Unready Green is blocked by probes; zero traffic touches Green and 0 requests drop."""
    v1 = sdc_t08_s10_mod.RevisionSpec(version="v1.0.0")
    v2_bad = sdc_t08_s10_mod.RevisionSpec(version="v2.1.0-bad", startup_complete=False, ready=False)
    report = asyncio.run(sdc_t08_s10_mod.run_blue_green_rollout(v1, v2_bad, traffic_count=20))

    assert report.active_version == "v1.0.0"
    assert report.rolled_back is True
    assert report.rollback_reason == "green_probe_not_ready"
    assert report.dropped_requests == 0
    assert report.metrics_summary["v2.1.0-bad"]["total_served"] == 0.0
    assert report.metrics_summary["v2.1.0-bad"]["unready_rejections"] == 0.0


def test_sdc_t08_s10_rolling_update_healthy_zero_drops(sdc_t08_s10_mod: Any) -> None:
    """Rolling update replaces 3 live replicas sequentially with maxUnavailable=0 and 0 drops."""
    v1 = sdc_t08_s10_mod.RevisionSpec(version="v1.0.0")
    v2 = sdc_t08_s10_mod.RevisionSpec(version="v2.0.0")
    report = asyncio.run(sdc_t08_s10_mod.run_rolling_update(v1, v2, replicas=3, requests_per_wave=9))

    assert report.strategy == "rolling"
    assert report.active_version == "v2.0.0"
    assert report.rolled_back is False
    assert report.dropped_requests == 0
    assert report.drained_requests == 6


def test_sdc_t08_s10_rolling_update_halts_on_unready_surge(sdc_t08_s10_mod: Any) -> None:
    """Unready surge pod halts rolling update immediately while old pods serve with 0 drops."""
    v1 = sdc_t08_s10_mod.RevisionSpec(version="v1.0.0")
    v2_bad = sdc_t08_s10_mod.RevisionSpec(version="v2.1.0-bad", startup_complete=True, ready=False)
    report = asyncio.run(sdc_t08_s10_mod.run_rolling_update(v1, v2_bad, replicas=3, requests_per_wave=9))

    assert report.active_version == "v1.0.0"
    assert report.rolled_back is True
    assert report.rollback_reason == "surge_pod_probe_failed"
    assert report.dropped_requests == 0


def test_sdc_t08_s10_rolling_rejects_single_replica(sdc_t08_s10_mod: Any) -> None:
    """Rolling update enforces high availability (replicas >= 2)."""
    v1 = sdc_t08_s10_mod.RevisionSpec(version="v1.0.0")
    v2 = sdc_t08_s10_mod.RevisionSpec(version="v2.0.0")
    with pytest.raises(ValueError, match="replicas >= 2"):
        asyncio.run(sdc_t08_s10_mod.run_rolling_update(v1, v2, replicas=1))


def test_sdc_t08_s10_shadow_and_canary_healthy_promotion(sdc_t08_s10_mod: Any) -> None:
    """Shadow mirroring has 0 user impact and healthy Canary advances through all weights to 100%."""
    v1 = sdc_t08_s10_mod.RevisionSpec(version="v1.0.0", weights=[0.85, 0.45, -0.60, 0.70])
    v2 = sdc_t08_s10_mod.RevisionSpec(version="v2.0.0", weights=[0.88, 0.48, -0.58, 0.72])
    report = asyncio.run(
        sdc_t08_s10_mod.run_canary_and_shadow_rollout(
            v1, v2, weights=(10, 50, 100), shadow_requests=15, requests_per_stage=20, max_p95_ms=50.0
        )
    )

    assert report.active_version == "v2.0.0"
    assert report.rolled_back is False
    assert report.dropped_requests == 0
    assert report.shadow_report is not None
    assert report.shadow_report.total_mirrored == 15
    assert report.shadow_report.user_impacted_requests == 0
    assert report.shadow_report.max_score_divergence > 0.0
    assert [s.weight_pct for s in report.canary_stages] == [10, 50, 100]
    assert all(s.passed_slo for s in report.canary_stages)


def test_sdc_t08_s10_canary_auto_rollback_on_error_rate_breach(sdc_t08_s10_mod: Any) -> None:
    """Error-prone canary triggers automatic rollback at the first stage before reaching 50%."""
    v1 = sdc_t08_s10_mod.RevisionSpec(version="v1.0.0")
    v2_err = sdc_t08_s10_mod.RevisionSpec(version="v2.2.0-err", fail_every_n=4)
    report = asyncio.run(
        sdc_t08_s10_mod.run_canary_and_shadow_rollout(
            v1, v2_err, weights=(10, 50, 100), shadow_requests=12, requests_per_stage=40, max_error_rate=0.05, max_p95_ms=50.0
        )
    )

    assert report.active_version == "v1.0.0"
    assert report.rolled_back is True
    assert report.rollback_reason is not None and "error_rate_breach" in report.rollback_reason
    assert report.shadow_report is not None
    assert report.shadow_report.shadow_errors > 0
    assert report.shadow_report.user_impacted_requests == 0
    assert len(report.canary_stages) == 1
    assert report.canary_stages[0].weight_pct == 10


def test_sdc_t08_s10_canary_auto_rollback_on_p95_latency_breach(sdc_t08_s10_mod: Any) -> None:
    """High-compute slow canary breaches numpy.percentile p95 SLO and auto-rolls back without sleep()."""
    v1 = sdc_t08_s10_mod.RevisionSpec(version="v1.0.0")
    v2_slow = sdc_t08_s10_mod.RevisionSpec(version="v2.3.0-slow", extra_compute_iters=140)
    report = asyncio.run(
        sdc_t08_s10_mod.run_canary_and_shadow_rollout(
            v1, v2_slow, weights=(10, 50, 100), shadow_requests=6, requests_per_stage=20, max_error_rate=0.05, max_p95_ms=0.5
        )
    )

    assert report.active_version == "v1.0.0"
    assert report.rolled_back is True
    assert report.rollback_reason is not None and "p95_latency_breach" in report.rollback_reason
    assert report.canary_stages[0].canary_p95_ms > 0.5


def test_sdc_t08_s10_isolated_prometheus_registries_per_revision(sdc_t08_s10_mod: Any) -> None:
    """Each FastAPI revision exposes its own isolated Prometheus CollectorRegistry at /metrics."""
    h1 = sdc_t08_s10_mod.create_revision_handle(sdc_t08_s10_mod.RevisionSpec(version="v1-iso"))
    h2 = sdc_t08_s10_mod.create_revision_handle(sdc_t08_s10_mod.RevisionSpec(version="v2-iso"))
    assert h1.registry is not h2.registry

    async def _exercise() -> tuple[str, str]:
        async with h1.make_client() as c1, h2.make_client() as c2:
            r1 = await c1.post("/v1/predict", json={"request_id": "iso-1", "features": [0.2, 0.3, 0.4, 0.5]})
            assert r1.status_code == 200
            m1 = (await c1.get("/metrics")).text
            m2 = (await c2.get("/metrics")).text
            return m1, m2

    m1_text, m2_text = asyncio.run(_exercise())
    assert 'revision="v1-iso"' in m1_text
    assert 'revision="v2-iso"' not in m1_text
    assert 'revision="v2-iso"' in m2_text
    assert 'revision="v1-iso"' not in m2_text


def test_sdc_t08_s10_predict_rejects_malformed_payload_422(sdc_t08_s10_mod: Any) -> None:
    """Pydantic v2 extra='forbid' and feature length bounds return 422 on invalid input."""
    handle = sdc_t08_s10_mod.create_revision_handle(sdc_t08_s10_mod.RevisionSpec(version="v1-val"))

    async def _bad_call() -> int:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=handle.app), base_url="http://test.internal"
        ) as client:
            resp = await client.post(
                "/v1/predict",
                json={"request_id": "bad-1", "features": [0.1, 0.2], "unexpected": True},
            )
            return resp.status_code

    assert asyncio.run(_bad_call()) == 422


def test_sdc_t08_s10_wilson_upper_bound_monotonic(sdc_t08_s10_mod: Any) -> None:
    """Wilson upper bound is tighter on larger samples and higher when error counts rise."""
    small_zero = sdc_t08_s10_mod.wilson_upper_bound(0, 10)
    large_zero = sdc_t08_s10_mod.wilson_upper_bound(0, 500)
    with_errors = sdc_t08_s10_mod.wilson_upper_bound(3, 10)

    assert large_zero < small_zero < with_errors <= 1.0


def test_sdc_t08_s10_no_sleep_mock_theater_in_module(sdc_t08_s10_station_dir: Path) -> None:
    """Progressive delivery engine uses real ASGI + compute latency with zero sleep() mock theater."""
    src = (sdc_t08_s10_station_dir / "examples" / "cloud_deploy_sim.py").read_text(encoding="utf-8")
    assert "time.sleep(" not in src
    assert "asyncio.sleep(" not in src
