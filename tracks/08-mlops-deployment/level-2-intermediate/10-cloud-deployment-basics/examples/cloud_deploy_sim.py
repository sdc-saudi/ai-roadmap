#!/usr/bin/env python3
"""Station 10: Progressive Delivery & Traffic Router over Live ASGI FastAPI Revisions.

Implements real Rolling, Blue/Green, and Shadow (Dark-Launch) + Weighted Canary rollouts
over live FastAPI model revisions (`v1` vs `v2`) using `httpx.AsyncClient(transport=httpx.ASGITransport(...))`.

Key production mechanics exercised without any `time.sleep` / `asyncio.sleep` mock theater:
- Startup (`/startupz`), Readiness (`/readyz`), and Liveness (`/healthz`) probe gating.
- Graceful in-flight request draining (`draining=True` -> `/readyz == 503` -> zero dropped requests).
- Shadow (Dark-Launch) mirroring comparing live `v1` vs shadow `v2` predictions with zero user impact.
- Statistical error-rate & `numpy.percentile` p95 latency canary analysis with automatic SLO-breach rollback.
- Per-revision isolated `prometheus_client.CollectorRegistry` metrics exposed at `/metrics`.
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
import numpy as np
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(..., min_length=1, max_length=64)
    features: list[float] = Field(..., min_length=4, max_length=4)


class PredictResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str
    revision: str
    risk_score: float
    predicted_label: int
    compute_ms: float


class ProbeStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    revision: str
    startup_status: int
    readiness_status: int
    liveness_status: int

    @property
    def can_receive_traffic(self) -> bool:
        return self.startup_status == 200 and self.readiness_status == 200 and self.liveness_status == 200


class RevisionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str
    weights: list[float] = Field(default_factory=lambda: [0.85, 0.45, -0.60, 0.70])
    bias: float = -0.35
    startup_complete: bool = True
    ready: bool = True
    fail_every_n: int = 0
    extra_compute_iters: int = 0


class ShadowReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_mirrored: int
    primary_errors: int
    shadow_errors: int
    shadow_error_rate: float
    max_score_divergence: float
    mean_score_divergence: float
    user_impacted_requests: int


class CanaryStageReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    weight_pct: int
    total_requests: int
    stable_requests: int
    canary_requests: int
    canary_errors: int
    canary_error_rate: float
    canary_error_wilson_upper: float
    canary_p95_ms: float
    passed_slo: bool
    breach_reason: str | None = None


class RolloutReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    strategy: str
    active_version: str
    rolled_back: bool
    rollback_reason: str | None
    dropped_requests: int
    drained_requests: int
    shadow_report: ShadowReport | None = None
    canary_stages: list[CanaryStageReport] = Field(default_factory=list)
    events: list[str] = Field(default_factory=list)
    metrics_summary: dict[str, dict[str, float]] = Field(default_factory=dict)


@dataclass
class RevisionRuntimeState:
    spec: RevisionSpec
    startup_complete: bool
    ready: bool
    draining: bool = False
    in_flight: int = 0
    total_served: int = 0
    total_errors: int = 0
    drained_requests: int = 0
    call_counter: int = 0
    unready_rejections: int = 0
    latencies_ms: list[float] = field(default_factory=list)


def wilson_upper_bound(errors: int, total: int, z: float = 1.96) -> float:
    """Compute upper Wilson score interval bound for binary error rate."""
    if total <= 0:
        return 0.0
    p_hat = errors / total
    denom = 1.0 + (z * z) / total
    center = p_hat + (z * z) / (2.0 * total)
    margin = z * math.sqrt((p_hat * (1.0 - p_hat) + (z * z) / (4.0 * total)) / total)
    return min(1.0, (center + margin) / denom)


def _deterministic_inference(
    features: list[float],
    weights: list[float],
    bias: float,
    extra_compute_iters: int,
) -> float:
    """Run deterministic linear+sigmoid inference with optional real NumPy matrix work."""
    x = np.asarray(features, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    logit = float(np.dot(x, w) + bias)
    if extra_compute_iters > 0:
        # Genuine CPU compute work (never sleep()) to simulate heavier unoptimized model graphs
        mat = np.full((64, 64), 0.015625, dtype=np.float64)
        vec = np.ones((64, 64), dtype=np.float64)
        acc = 0.0
        for _ in range(extra_compute_iters):
            vec = mat @ vec
            acc += float(vec[0, 0])
        logit += 0.0 * acc
    return float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit)))))


def create_model_revision_app(
    spec: RevisionSpec,
    registry: CollectorRegistry | None = None,
) -> tuple[FastAPI, RevisionRuntimeState, CollectorRegistry]:
    """Create a live ASGI FastAPI model revision with isolated Prometheus metrics and probes."""
    reg = registry if registry is not None else CollectorRegistry()
    state = RevisionRuntimeState(
        spec=spec,
        startup_complete=spec.startup_complete,
        ready=spec.ready,
    )

    req_counter = Counter(
        "ml_revision_requests_total",
        "Total prediction requests received by revision",
        ["revision", "status"],
        registry=reg,
    )
    err_counter = Counter(
        "ml_revision_errors_total",
        "Total failed prediction requests by revision",
        ["revision"],
        registry=reg,
    )
    latency_hist = Histogram(
        "ml_revision_latency_ms",
        "Observed prediction latency in milliseconds",
        ["revision"],
        buckets=(0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0),
        registry=reg,
    )
    in_flight_gauge = Gauge(
        "ml_revision_in_flight",
        "Currently executing in-flight requests",
        ["revision"],
        registry=reg,
    )
    ready_gauge = Gauge(
        "ml_revision_ready",
        "1 when revision passes startup and readiness probes and is not draining",
        ["revision"],
        registry=reg,
    )

    def _sync_ready_gauge() -> None:
        is_ready = state.startup_complete and state.ready and not state.draining
        ready_gauge.labels(revision=spec.version).set(1.0 if is_ready else 0.0)

    _sync_ready_gauge()
    app = FastAPI(title=f"ML Model Revision {spec.version}", version=spec.version)

    @app.get("/startupz")
    async def startupz() -> dict[str, Any]:
        _sync_ready_gauge()
        if not state.startup_complete:
            raise HTTPException(status_code=503, detail=f"{spec.version}: weights still loading")
        return {"status": "started", "revision": spec.version}

    @app.get("/readyz")
    async def readyz() -> dict[str, Any]:
        _sync_ready_gauge()
        if not state.startup_complete or not state.ready or state.draining:
            raise HTTPException(
                status_code=503,
                detail=f"{spec.version}: not ready (startup={state.startup_complete}, ready={state.ready}, draining={state.draining})",
            )
        return {"status": "ready", "revision": spec.version, "in_flight": state.in_flight}

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "alive", "revision": spec.version}

    @app.post("/v1/predict", response_model=PredictResponse)
    async def predict(payload: PredictRequest) -> PredictResponse:
        if not state.startup_complete or not state.ready:
            state.unready_rejections += 1
            req_counter.labels(revision=spec.version, status="503").inc()
            err_counter.labels(revision=spec.version).inc()
            raise HTTPException(status_code=503, detail="revision unready")

        t0 = time.perf_counter()
        state.in_flight += 1
        in_flight_gauge.labels(revision=spec.version).set(float(state.in_flight))
        try:
            state.call_counter += 1
            if spec.fail_every_n > 0 and (state.call_counter % spec.fail_every_n == 0):
                state.total_errors += 1
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                state.latencies_ms.append(elapsed_ms)
                req_counter.labels(revision=spec.version, status="500").inc()
                err_counter.labels(revision=spec.version).inc()
                latency_hist.labels(revision=spec.version).observe(elapsed_ms)
                raise HTTPException(status_code=500, detail=f"{spec.version}: simulated runtime fault")

            score = _deterministic_inference(
                payload.features,
                spec.weights,
                spec.bias,
                spec.extra_compute_iters,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            state.total_served += 1
            if state.draining:
                state.drained_requests += 1
            state.latencies_ms.append(elapsed_ms)
            req_counter.labels(revision=spec.version, status="200").inc()
            latency_hist.labels(revision=spec.version).observe(elapsed_ms)
            return PredictResponse(
                request_id=payload.request_id,
                revision=spec.version,
                risk_score=round(score, 6),
                predicted_label=1 if score >= 0.5 else 0,
                compute_ms=round(elapsed_ms, 4),
            )
        finally:
            state.in_flight -= 1
            in_flight_gauge.labels(revision=spec.version).set(float(state.in_flight))

    @app.get("/metrics")
    async def metrics() -> Response:
        _sync_ready_gauge()
        return Response(content=generate_latest(reg), media_type=CONTENT_TYPE_LATEST)

    return app, state, reg


def build_synthetic_requests(count: int, seed: int = 42) -> list[dict[str, Any]]:
    """Generate deterministic inference payloads for rollout benchmarking."""
    rng = np.random.default_rng(seed)
    feats = rng.uniform(0.05, 0.95, size=(count, 4))
    return [
        {"request_id": f"req-{idx:04d}", "features": [round(float(v), 4) for v in row]}
        for idx, row in enumerate(feats)
    ]


@dataclass
class LiveRevisionHandle:
    app: FastAPI
    state: RevisionRuntimeState
    registry: CollectorRegistry

    @property
    def version(self) -> str:
        return self.state.spec.version

    def make_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app),
            base_url=f"http://{self.version}.internal",
        )


def create_revision_handle(spec: RevisionSpec) -> LiveRevisionHandle:
    app, state, reg = create_model_revision_app(spec)
    return LiveRevisionHandle(app=app, state=state, registry=reg)


async def probe_revision(handle: LiveRevisionHandle) -> ProbeStatus:
    """Query /startupz, /readyz, and /healthz on a live ASGI FastAPI revision."""
    async with handle.make_client() as client:
        s_resp = await client.get("/startupz")
        r_resp = await client.get("/readyz")
        h_resp = await client.get("/healthz")
    return ProbeStatus(
        revision=handle.version,
        startup_status=s_resp.status_code,
        readiness_status=r_resp.status_code,
        liveness_status=h_resp.status_code,
    )


async def drain_revision(
    handle: LiveRevisionHandle,
    in_flight_payloads: list[dict[str, Any]] | None = None,
) -> tuple[int, int]:
    """Mark revision draining, verify /readyz == 503, and cleanly finish in-flight requests."""
    handle.state.draining = True
    async with handle.make_client() as client:
        ready_after = await client.get("/readyz")
        if ready_after.status_code != 503:
            raise RuntimeError(f"Expected 503 from /readyz while draining {handle.version}, got {ready_after.status_code}")

        drained_ok = 0
        dropped = 0
        if in_flight_payloads:
            # Complete requests already admitted before SIGTERM / preStop cutover
            responses = await asyncio.gather(
                *[client.post("/v1/predict", json=p) for p in in_flight_payloads]
            )
            for resp in responses:
                if resp.status_code == 200:
                    drained_ok += 1
                else:
                    dropped += 1
    return drained_ok, dropped


def _collect_metrics_summary(handles: list[LiveRevisionHandle]) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for handle in handles:
        lats = handle.state.latencies_ms
        p95 = float(np.percentile(lats, 95)) if lats else 0.0
        summary[handle.version] = {
            "total_served": float(handle.state.total_served),
            "total_errors": float(handle.state.total_errors),
            "unready_rejections": float(handle.state.unready_rejections),
            "p95_latency_ms": round(p95, 4),
        }
    return summary


async def run_blue_green_rollout(
    blue_spec: RevisionSpec,
    green_spec: RevisionSpec,
    traffic_count: int = 24,
    in_flight_at_cutover: int = 4,
) -> RolloutReport:
    """Execute probe-gated Blue/Green deployment with zero-drop graceful Blue drain."""
    blue = create_revision_handle(blue_spec)
    green = create_revision_handle(green_spec)
    events: list[str] = []
    dropped = 0
    drained = 0

    blue_probe = await probe_revision(blue)
    if not blue_probe.can_receive_traffic:
        raise RuntimeError(f"Baseline Blue revision {blue.version} is not ready")
    events.append(f"Blue ({blue.version}) probes OK -> serving initial live traffic")

    payloads = build_synthetic_requests(traffic_count, seed=101)
    async with blue.make_client() as b_client:
        for p in payloads[: traffic_count // 2]:
            resp = await b_client.post("/v1/predict", json=p)
            if resp.status_code != 200:
                dropped += 1

    green_probe = await probe_revision(green)
    if not green_probe.can_receive_traffic:
        events.append(
            f"Green ({green.version}) blocked by probes "
            f"(startup={green_probe.startup_status}, ready={green_probe.readiness_status}) -> keep 100% Blue"
        )
        async with blue.make_client() as b_client:
            for p in payloads[traffic_count // 2 :]:
                resp = await b_client.post("/v1/predict", json=p)
                if resp.status_code != 200:
                    dropped += 1
        return RolloutReport(
            strategy="blue_green",
            active_version=blue.version,
            rolled_back=True,
            rollback_reason="green_probe_not_ready",
            dropped_requests=dropped,
            drained_requests=drained,
            events=events,
            metrics_summary=_collect_metrics_summary([blue, green]),
        )

    events.append(f"Green ({green.version}) probes PASSED -> atomic 100% cutover + drain Blue")
    drain_payloads = build_synthetic_requests(in_flight_at_cutover, seed=102)
    drained_ok, drain_dropped = await drain_revision(blue, drain_payloads)
    drained += drained_ok
    dropped += drain_dropped

    async with green.make_client() as g_client:
        for p in payloads[traffic_count // 2 :]:
            resp = await g_client.post("/v1/predict", json=p)
            if resp.status_code != 200:
                dropped += 1

    return RolloutReport(
        strategy="blue_green",
        active_version=green.version,
        rolled_back=False,
        rollback_reason=None,
        dropped_requests=dropped,
        drained_requests=drained,
        events=events,
        metrics_summary=_collect_metrics_summary([blue, green]),
    )


async def run_rolling_update(
    old_spec: RevisionSpec,
    new_spec: RevisionSpec,
    replicas: int = 3,
    requests_per_wave: int = 9,
) -> RolloutReport:
    """Execute maxUnavailable=0, maxSurge=1 Rolling Update over live ASGI pod replicas."""
    if replicas < 2:
        raise ValueError("High-availability rolling update requires replicas >= 2")

    pool: list[LiveRevisionHandle] = [
        create_revision_handle(old_spec.model_copy(update={"version": f"{old_spec.version}-pod{i}"}))
        for i in range(replicas)
    ]
    all_handles: list[LiveRevisionHandle] = list(pool)
    events: list[str] = [f"Rolling update {old_spec.version} -> {new_spec.version} (replicas={replicas}, maxUnavailable=0)"]
    dropped = 0
    drained = 0

    for wave in range(replicas):
        surge = create_revision_handle(new_spec.model_copy(update={"version": f"{new_spec.version}-pod{wave}"}))
        all_handles.append(surge)
        surge_probe = await probe_revision(surge)
        if not surge_probe.can_receive_traffic:
            events.append(
                f"Wave {wave + 1}/{replicas}: surge pod {surge.version} failed probes "
                f"(startup={surge_probe.startup_status}, ready={surge_probe.readiness_status}) -> halt rolling update"
            )
            # Route remaining live wave traffic strictly to ready pool
            wave_payloads = build_synthetic_requests(requests_per_wave, seed=200 + wave)
            for idx, p in enumerate(wave_payloads):
                target = pool[idx % len(pool)]
                async with target.make_client() as client:
                    resp = await client.post("/v1/predict", json=p)
                    if resp.status_code != 200:
                        dropped += 1
            return RolloutReport(
                strategy="rolling",
                active_version=old_spec.version,
                rolled_back=True,
                rollback_reason="surge_pod_probe_failed",
                dropped_requests=dropped,
                drained_requests=drained,
                events=events,
                metrics_summary=_collect_metrics_summary(all_handles),
            )

        pool.append(surge)
        wave_payloads = build_synthetic_requests(requests_per_wave, seed=200 + wave)
        for idx, p in enumerate(wave_payloads):
            target = pool[idx % len(pool)]
            async with target.make_client() as client:
                resp = await client.post("/v1/predict", json=p)
                if resp.status_code != 200:
                    dropped += 1

        old_pod = next(h for h in pool if h.version.startswith(f"{old_spec.version}-"))
        pool.remove(old_pod)
        d_ok, d_drop = await drain_revision(old_pod, build_synthetic_requests(2, seed=300 + wave))
        drained += d_ok
        dropped += d_drop
        events.append(f"Wave {wave + 1}/{replicas}: {surge.version} ready -> drained & removed {old_pod.version}")

    return RolloutReport(
        strategy="rolling",
        active_version=new_spec.version,
        rolled_back=False,
        rollback_reason=None,
        dropped_requests=dropped,
        drained_requests=drained,
        events=events,
        metrics_summary=_collect_metrics_summary(all_handles),
    )


async def run_canary_and_shadow_rollout(
    stable_spec: RevisionSpec,
    canary_spec: RevisionSpec,
    weights: tuple[int, ...] = (10, 25, 50, 100),
    shadow_requests: int = 20,
    requests_per_stage: int = 40,
    max_error_rate: float = 0.05,
    max_p95_ms: float = 15.0,
) -> RolloutReport:
    """Execute Shadow (Dark-Launch) mirroring followed by weighted Canary + SLO auto-rollback."""
    stable = create_revision_handle(stable_spec)
    canary = create_revision_handle(canary_spec)
    events: list[str] = []
    dropped = 0
    drained = 0

    stable_probe = await probe_revision(stable)
    if not stable_probe.can_receive_traffic:
        raise RuntimeError(f"Stable revision {stable.version} failed readiness")

    canary_probe = await probe_revision(canary)
    if not canary_probe.can_receive_traffic:
        events.append(
            f"Canary ({canary.version}) blocked before shadow "
            f"(startup={canary_probe.startup_status}, ready={canary_probe.readiness_status})"
        )
        return RolloutReport(
            strategy="canary_shadow",
            active_version=stable.version,
            rolled_back=True,
            rollback_reason="canary_probe_not_ready",
            dropped_requests=0,
            drained_requests=0,
            events=events,
            metrics_summary=_collect_metrics_summary([stable, canary]),
        )

    # Phase 1: Shadow (Dark-Launch) mirroring — user ALWAYS receives stable response
    shadow_payloads = build_synthetic_requests(shadow_requests, seed=401)
    primary_errors = 0
    shadow_errors = 0
    divergences: list[float] = []
    async with stable.make_client() as s_client, canary.make_client() as c_client:
        for payload in shadow_payloads:
            s_resp, c_resp = await asyncio.gather(
                s_client.post("/v1/predict", json=payload),
                c_client.post("/v1/predict", json=payload),
            )
            if s_resp.status_code != 200:
                primary_errors += 1
                dropped += 1
            if c_resp.status_code != 200:
                shadow_errors += 1
            elif s_resp.status_code == 200:
                s_score = float(s_resp.json()["risk_score"])
                c_score = float(c_resp.json()["risk_score"])
                divergences.append(abs(s_score - c_score))

    shadow_report = ShadowReport(
        total_mirrored=shadow_requests,
        primary_errors=primary_errors,
        shadow_errors=shadow_errors,
        shadow_error_rate=round(shadow_errors / max(1, shadow_requests), 4),
        max_score_divergence=round(max(divergences) if divergences else 0.0, 6),
        mean_score_divergence=round(float(np.mean(divergences)) if divergences else 0.0, 6),
        user_impacted_requests=primary_errors,
    )
    events.append(
        f"Shadow phase complete: mirrored={shadow_requests}, shadow_err={shadow_report.shadow_error_rate:.2%}, "
        f"max_div={shadow_report.max_score_divergence:.4f}, user_impacted={primary_errors}"
    )

    # Phase 2: Weighted Canary stages with real error-rate & numpy.percentile p95 SLO gate
    stages: list[CanaryStageReport] = []
    async with stable.make_client() as s_client, canary.make_client() as c_client:
        for stage_idx, pct in enumerate(weights):
            stage_payloads = build_synthetic_requests(requests_per_stage, seed=500 + stage_idx)
            canary_target = max(1, round(requests_per_stage * pct / 100.0)) if pct > 0 else 0
            stable_count = 0
            canary_count = 0
            canary_errors = 0
            stage_canary_lats: list[float] = []

            for req_idx, payload in enumerate(stage_payloads):
                route_to_canary = req_idx < canary_target
                if route_to_canary:
                    canary_count += 1
                    t0 = time.perf_counter()
                    resp = await c_client.post("/v1/predict", json=payload)
                    stage_canary_lats.append((time.perf_counter() - t0) * 1000.0)
                    if resp.status_code != 200:
                        canary_errors += 1
                else:
                    stable_count += 1
                    resp = await s_client.post("/v1/predict", json=payload)
                    if resp.status_code != 200:
                        dropped += 1

            err_rate = canary_errors / max(1, canary_count)
            wilson_hi = wilson_upper_bound(canary_errors, canary_count)
            p95_ms = float(np.percentile(stage_canary_lats, 95)) if stage_canary_lats else 0.0

            breach_reason: str | None = None
            if err_rate > max_error_rate:
                breach_reason = f"error_rate_breach ({err_rate:.2%} > {max_error_rate:.2%})"
            elif p95_ms > max_p95_ms:
                breach_reason = f"p95_latency_breach ({p95_ms:.2f}ms > {max_p95_ms:.2f}ms)"

            stage_report = CanaryStageReport(
                weight_pct=pct,
                total_requests=requests_per_stage,
                stable_requests=stable_count,
                canary_requests=canary_count,
                canary_errors=canary_errors,
                canary_error_rate=round(err_rate, 4),
                canary_error_wilson_upper=round(wilson_hi, 4),
                canary_p95_ms=round(p95_ms, 4),
                passed_slo=breach_reason is None,
                breach_reason=breach_reason,
            )
            stages.append(stage_report)
            events.append(
                f"Canary {pct}%: err={err_rate:.2%} (wilson_hi={wilson_hi:.2%}), p95={p95_ms:.2f}ms -> "
                f"{'PASS' if breach_reason is None else 'ROLLBACK: ' + breach_reason}"
            )

            if breach_reason is not None:
                d_ok, d_drop = await drain_revision(canary)
                drained += d_ok
                dropped += d_drop
                return RolloutReport(
                    strategy="canary_shadow",
                    active_version=stable.version,
                    rolled_back=True,
                    rollback_reason=breach_reason,
                    dropped_requests=dropped,
                    drained_requests=drained,
                    shadow_report=shadow_report,
                    canary_stages=stages,
                    events=events,
                    metrics_summary=_collect_metrics_summary([stable, canary]),
                )

    d_ok, d_drop = await drain_revision(stable, build_synthetic_requests(3, seed=600))
    drained += d_ok
    dropped += d_drop
    events.append(f"Canary 100% complete -> promoted {canary.version} and drained {stable.version}")
    return RolloutReport(
        strategy="canary_shadow",
        active_version=canary.version,
        rolled_back=False,
        rollback_reason=None,
        dropped_requests=dropped,
        drained_requests=drained,
        shadow_report=shadow_report,
        canary_stages=stages,
        events=events,
        metrics_summary=_collect_metrics_summary([stable, canary]),
    )


async def run_all_scenarios() -> dict[str, RolloutReport]:
    """Run all five progressive delivery scenarios over live ASGI FastAPI revisions."""
    v1 = RevisionSpec(version="v1.0.0", weights=[0.85, 0.45, -0.60, 0.70])
    v2_good = RevisionSpec(version="v2.0.0", weights=[0.88, 0.48, -0.58, 0.72])
    v2_unready = RevisionSpec(version="v2.1.0-unready", startup_complete=False, ready=False)
    v2_buggy = RevisionSpec(version="v2.2.0-errors", fail_every_n=4)
    v2_slow = RevisionSpec(version="v2.3.0-slow", extra_compute_iters=140)

    return {
        "blue_green_pass": await run_blue_green_rollout(v1, v2_good),
        "blue_green_probe_abort": await run_blue_green_rollout(v1, v2_unready),
        "rolling_pass": await run_rolling_update(v1, v2_good, replicas=3),
        "rolling_probe_halt": await run_rolling_update(v1, v2_unready, replicas=3),
        "canary_shadow_pass": await run_canary_and_shadow_rollout(v1, v2_good, max_p95_ms=50.0),
        "canary_error_rollback": await run_canary_and_shadow_rollout(
            v1, v2_buggy, max_error_rate=0.05, max_p95_ms=50.0
        ),
        "canary_latency_rollback": await run_canary_and_shadow_rollout(
            v1, v2_slow, max_error_rate=0.05, max_p95_ms=0.5
        ),
    }


def main() -> int:
    results = asyncio.run(run_all_scenarios())
    summary = {
        name: {
            "active_version": rep.active_version,
            "rolled_back": rep.rolled_back,
            "rollback_reason": rep.rollback_reason,
            "dropped_requests": rep.dropped_requests,
            "drained_requests": rep.drained_requests,
        }
        for name, rep in results.items()
    }
    print(json.dumps(summary, indent=2))
    assert not results["blue_green_pass"].rolled_back
    assert results["blue_green_pass"].dropped_requests == 0
    assert results["blue_green_probe_abort"].rolled_back
    assert not results["rolling_pass"].rolled_back
    assert results["rolling_probe_halt"].rolled_back
    assert not results["canary_shadow_pass"].rolled_back
    assert results["canary_error_rollback"].rolled_back
    assert results["canary_latency_rollback"].rolled_back
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
