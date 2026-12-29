#!/usr/bin/env python3
"""Station 16 Lab: GPU/ML Cold-Start Autoscaling, FastAPI Bounded-Queue Load Shedding & K8s HPA/KEDA Audit."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Coroutine
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np
import yaml
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# 1. Deterministic Injectable Virtual Clock (Zero Wall-Clock Sleeps)
# ---------------------------------------------------------------------------


class VirtualClock:
    """Monotonic virtual clock for cold-start and stabilization-window simulation."""

    def __init__(self, initial_s: float = 0.0) -> None:
        self._now_s = float(initial_s)

    def now(self) -> float:
        return self._now_s

    def advance(self, delta_s: float) -> float:
        if delta_s < 0:
            raise ValueError("VirtualClock cannot move backwards")
        self._now_s += float(delta_s)
        return self._now_s


# ---------------------------------------------------------------------------
# 2. GPU Cold-Start Autoscaling Engine (CPU% vs In-Flight Concurrency / KV Queue)
# ---------------------------------------------------------------------------


class DynamicMicroBatcher(BaseModel):
    """Models per-replica dynamic micro-batching and queueing latency on GPU inference."""

    model_config = ConfigDict(extra="forbid")

    max_batch_size: int = Field(default=8, ge=1)
    max_wait_ms: float = Field(default=12.0, ge=0.0)
    base_dispatch_ms: float = Field(default=26.0, gt=0.0)
    per_item_ms: float = Field(default=4.5, gt=0.0)
    replica_rps_capacity: float = Field(default=40.0, gt=0.0)
    kv_slots_per_replica: int = Field(default=32, ge=1)

    def evaluate_step(self, incoming_rps: float, ready_replicas: int) -> dict[str, float]:
        effective_replicas = max(1, ready_replicas)
        total_capacity = effective_replicas * self.replica_rps_capacity
        gpu_utilization = incoming_rps / total_capacity
        # GPU-bound LLM serving leaves host CPU lightly loaded (~22%..38%) even when GPU saturates!
        host_cpu_utilization = min(0.38, 0.18 + 0.16 * min(gpu_utilization, 1.25))

        load_per_replica = incoming_rps / effective_replicas
        effective_batch = min(self.max_batch_size, max(1, round(load_per_replica / 4.5)))
        batch_wait_ms = (
            self.max_wait_ms
            if effective_batch < self.max_batch_size
            else round(self.max_wait_ms * 0.55, 2)
        )
        queue_depth = max(0.0, incoming_rps - total_capacity)
        # In-flight concurrency scales with load + excess queued requests waiting for KV slots
        inflight_per_replica = (
            min(self.kv_slots_per_replica, load_per_replica * 0.65)
            + (queue_depth / effective_replicas)
        )
        overload_penalty_ms = max(0.0, (gpu_utilization - 0.72) * 320.0) + queue_depth * 1.4
        exec_ms = self.base_dispatch_ms + effective_batch * self.per_item_ms
        p95_ms = round(batch_wait_ms + exec_ms + overload_penalty_ms, 2)

        return {
            "gpu_utilization": round(gpu_utilization, 3),
            "host_cpu_utilization": round(host_cpu_utilization, 3),
            "inflight_per_replica": round(inflight_per_replica, 2),
            "queue_depth": round(queue_depth, 2),
            "effective_batch": float(effective_batch),
            "p95_ms": p95_ms,
        }


class ScalingStepRecord(BaseModel):
    """Single deterministic control-loop observation."""

    model_config = ConfigDict(extra="forbid")

    step: int
    timestamp_s: float
    incoming_rps: float
    ready_replicas: int
    pending_cold_start_replicas: int
    desired_replicas: int
    action: Literal["HOLD", "SCALE_UP", "SCALE_DOWN", "STABILIZATION_HOLD"]
    gpu_utilization: float
    host_cpu_utilization: float
    inflight_per_replica: float
    queue_depth: float
    p95_ms: float
    slo_met: bool


class AutoscalingSimulationReport(BaseModel):
    """Aggregated capacity & SLO report for one autoscaling policy."""

    model_config = ConfigDict(extra="forbid")

    policy: Literal["cpu_percent", "concurrency_kv_queue"]
    cold_start_seconds: float
    min_replicas: int
    max_replicas: int
    slo_p95_ms: float
    total_steps: int
    slo_met_steps: int
    slo_compliance_pct: float
    peak_ready_replicas: int
    final_ready_replicas: int
    scale_up_events: int
    scale_down_events: int
    p50_latency_ms: float
    p95_latency_ms: float
    max_latency_ms: float
    history: list[ScalingStepRecord]


@dataclass
class GPUAutoscalingController:
    """Simulates HPA/KEDA control loops with realistic container/weight cold-start delays."""

    policy: Literal["cpu_percent", "concurrency_kv_queue"] = "concurrency_kv_queue"
    min_replicas: int = 2
    max_replicas: int = 12
    cold_start_seconds: float = 30.0
    step_seconds: float = 15.0
    target_cpu_utilization: float = 0.70
    target_inflight_per_replica: float = 18.0
    scale_up_stabilization_s: float = 0.0
    scale_down_stabilization_s: float = 60.0
    slo_p95_ms: float = 180.0
    batcher: DynamicMicroBatcher = field(default_factory=DynamicMicroBatcher)

    def simulate(
        self,
        traffic_rps: list[float],
        clock: VirtualClock | None = None,
    ) -> AutoscalingSimulationReport:
        if not (15.0 <= self.cold_start_seconds <= 60.0):
            raise ValueError("cold_start_seconds must model realistic 15-60s GPU startup delays")
        vclock = clock if clock is not None else VirtualClock(0.0)
        ready_replicas = self.min_replicas
        pending_ready_at: list[float] = []
        last_scale_up_s = -1e9
        last_scale_down_s = -1e9
        scale_ups = 0
        scale_downs = 0
        history: list[ScalingStepRecord] = []

        for step_idx, rps in enumerate(traffic_rps):
            now_s = vclock.now()
            # Promote replicas whose container pull + weight load cold-start finished
            newly_ready = [t for t in pending_ready_at if t <= now_s]
            if newly_ready:
                ready_replicas = min(self.max_replicas, ready_replicas + len(newly_ready))
                pending_ready_at = [t for t in pending_ready_at if t > now_s]

            metrics = self.batcher.evaluate_step(incoming_rps=rps, ready_replicas=ready_replicas)
            provisioned = ready_replicas + len(pending_ready_at)

            if self.policy == "cpu_percent":
                ratio = metrics["host_cpu_utilization"] / self.target_cpu_utilization
                desired = math.ceil(provisioned * ratio)
            else:
                # In-flight concurrency + KV-cache queue-depth signal
                total_inflight = metrics["inflight_per_replica"] * ready_replicas
                queue_pressure = metrics["queue_depth"] * 1.15
                desired = math.ceil((total_inflight + queue_pressure) / self.target_inflight_per_replica)

            desired = max(self.min_replicas, min(self.max_replicas, desired))
            action: Literal["HOLD", "SCALE_UP", "SCALE_DOWN", "STABILIZATION_HOLD"] = "HOLD"

            if desired > provisioned:
                if (now_s - last_scale_up_s) >= self.scale_up_stabilization_s:
                    to_add = desired - provisioned
                    pending_ready_at.extend([now_s + self.cold_start_seconds] * to_add)
                    last_scale_up_s = now_s
                    scale_ups += 1
                    action = "SCALE_UP"
                else:
                    action = "STABILIZATION_HOLD"
            elif desired < provisioned:
                # Respect scale-down stabilization window since last scale-up or scale-down
                cool_ref = max(last_scale_up_s, last_scale_down_s)
                if (now_s - cool_ref) >= self.scale_down_stabilization_s:
                    to_remove = provisioned - desired
                    # Cancel pending cold-start pods first, then terminate ready replicas
                    cancel_pending = min(len(pending_ready_at), to_remove)
                    if cancel_pending > 0:
                        pending_ready_at = pending_ready_at[:-cancel_pending]
                        to_remove -= cancel_pending
                    if to_remove > 0:
                        ready_replicas = max(self.min_replicas, ready_replicas - to_remove)
                    last_scale_down_s = now_s
                    scale_downs += 1
                    action = "SCALE_DOWN"
                else:
                    action = "STABILIZATION_HOLD"

            history.append(
                ScalingStepRecord(
                    step=step_idx,
                    timestamp_s=round(now_s, 2),
                    incoming_rps=rps,
                    ready_replicas=ready_replicas,
                    pending_cold_start_replicas=len(pending_ready_at),
                    desired_replicas=desired,
                    action=action,
                    gpu_utilization=metrics["gpu_utilization"],
                    host_cpu_utilization=metrics["host_cpu_utilization"],
                    inflight_per_replica=metrics["inflight_per_replica"],
                    queue_depth=metrics["queue_depth"],
                    p95_ms=metrics["p95_ms"],
                    slo_met=metrics["p95_ms"] <= self.slo_p95_ms,
                )
            )
            vclock.advance(self.step_seconds)

        latencies = np.array([h.p95_ms for h in history], dtype=float)
        slo_met = sum(1 for h in history if h.slo_met)
        return AutoscalingSimulationReport(
            policy=self.policy,
            cold_start_seconds=self.cold_start_seconds,
            min_replicas=self.min_replicas,
            max_replicas=self.max_replicas,
            slo_p95_ms=self.slo_p95_ms,
            total_steps=len(history),
            slo_met_steps=slo_met,
            slo_compliance_pct=round(slo_met / max(1, len(history)) * 100.0, 2),
            peak_ready_replicas=max(h.ready_replicas for h in history),
            final_ready_replicas=history[-1].ready_replicas,
            scale_up_events=scale_ups,
            scale_down_events=scale_downs,
            p50_latency_ms=round(float(np.percentile(latencies, 50)), 2),
            p95_latency_ms=round(float(np.percentile(latencies, 95)), 2),
            max_latency_ms=round(float(np.max(latencies)), 2),
            history=history,
        )


def compare_cpu_vs_concurrency_scaling(
    traffic_rps: list[float],
    cold_start_seconds: float = 30.0,
    min_replicas: int = 2,
    max_replicas: int = 12,
    slo_p95_ms: float = 180.0,
) -> dict[str, AutoscalingSimulationReport]:
    """Prove why CPU% HPA fails on GPU inference vs in-flight concurrency / KV-queue scaling."""
    cpu_ctrl = GPUAutoscalingController(
        policy="cpu_percent",
        min_replicas=min_replicas,
        max_replicas=max_replicas,
        cold_start_seconds=cold_start_seconds,
        slo_p95_ms=slo_p95_ms,
    )
    kv_ctrl = GPUAutoscalingController(
        policy="concurrency_kv_queue",
        min_replicas=min_replicas,
        max_replicas=max_replicas,
        cold_start_seconds=cold_start_seconds,
        slo_p95_ms=slo_p95_ms,
    )
    return {
        "cpu_percent": cpu_ctrl.simulate(traffic_rps, clock=VirtualClock(0.0)),
        "concurrency_kv_queue": kv_ctrl.simulate(traffic_rps, clock=VirtualClock(0.0)),
    }


# ---------------------------------------------------------------------------
# 3. Real FastAPI Bounded-Queue Load-Shedding Middleware (503 + Retry-After)
# ---------------------------------------------------------------------------


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1)
    max_tokens: int = Field(default=16, ge=1, le=256)


class LoadSheddingStats(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_concurrent: int
    max_queue_depth: int
    accepted: int
    shed_503: int
    in_flight: int
    queued: int


def create_load_shedding_app(
    max_concurrent: int = 2,
    max_queue_depth: int = 2,
    retry_after_seconds: int = 3,
    release_gate: asyncio.Event | None = None,
) -> tuple[FastAPI, dict[str, int]]:
    """Build a FastAPI app enforcing bounded concurrency + bounded queue with HTTP 503 + Retry-After.

    ``release_gate`` (when provided) lets deterministic tests pause in-flight workers with zero
    wall-clock sleeps while verifying burst admission vs load shedding.
    """
    app = FastAPI(title="SDC Bounded-Queue GPU Inference Service")
    sem = asyncio.Semaphore(max_concurrent)
    state: dict[str, int] = {
        "max_concurrent": max_concurrent,
        "max_queue_depth": max_queue_depth,
        "accepted": 0,
        "shed_503": 0,
        "in_flight": 0,
        "queued": 0,
    }
    max_total_admitted = max_concurrent + max_queue_depth

    @app.middleware("http")
    async def bounded_queue_load_shedding(request: Request, call_next: Any) -> Any:
        if request.url.path != "/v1/generate":
            return await call_next(request)

        # Immediately shed excess burst traffic beyond (max_concurrent + max_queue_depth)
        if (state["in_flight"] + state["queued"]) >= max_total_admitted:
            state["shed_503"] += 1
            return JSONResponse(
                status_code=503,
                content={
                    "error": "overloaded_queue_full",
                    "in_flight": state["in_flight"],
                    "queued": state["queued"],
                    "retry_after_seconds": retry_after_seconds,
                },
                headers={
                    "Retry-After": str(retry_after_seconds),
                    "X-Load-Shed-Reason": "bounded_queue_saturated",
                },
            )

        state["queued"] += 1
        try:
            await sem.acquire()
        except BaseException:  # pragma: no cover
            state["queued"] -= 1
            raise
        state["queued"] -= 1
        state["in_flight"] += 1
        state["accepted"] += 1
        try:
            return await call_next(request)
        finally:
            state["in_flight"] -= 1
            sem.release()

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/stats")
    async def stats() -> LoadSheddingStats:
        return LoadSheddingStats(**state)

    @app.post("/v1/generate")
    async def generate(req: GenerateRequest) -> dict[str, Any]:
        if release_gate is not None:
            await release_gate.wait()
        else:
            await asyncio.sleep(0)
        return {
            "status": "ok",
            "tokens_generated": req.max_tokens,
            "prompt_chars": len(req.prompt),
        }

    return app, state


async def run_burst_load_shedding_probe(
    burst_size: int = 8,
    max_concurrent: int = 2,
    max_queue_depth: int = 2,
) -> dict[str, Any]:
    """Fire a deterministic concurrent burst over httpx.ASGITransport and verify 200 vs 503 + Retry-After."""
    gate = asyncio.Event()
    app, state = create_load_shedding_app(
        max_concurrent=max_concurrent,
        max_queue_depth=max_queue_depth,
        retry_after_seconds=4,
        release_gate=gate,
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://serving.local",
    ) as client:
        tasks = [
            asyncio.create_task(
                client.post(
                    "/v1/generate",
                    json={"prompt": f"burst request {i}", "max_tokens": 12},
                )
            )
            for i in range(burst_size)
        ]
        # Yield event-loop turns until all burst requests either enter queue/in-flight or shed 503
        for _ in range(burst_size * 3):
            await asyncio.sleep(0)
            if (state["in_flight"] + state["queued"] + state["shed_503"]) >= burst_size:
                break
        peak_inflight = state["in_flight"]
        peak_queued = state["queued"]
        gate.set()
        responses = await asyncio.gather(*tasks)

    ok_200 = [r for r in responses if r.status_code == 200]
    shed_503 = [r for r in responses if r.status_code == 503]
    retry_headers = [r.headers.get("retry-after") for r in shed_503]

    return {
        "burst_size": burst_size,
        "accepted_200": len(ok_200),
        "shed_503": len(shed_503),
        "peak_in_flight": peak_inflight,
        "peak_queued": peak_queued,
        "retry_after_headers": retry_headers,
        "final_in_flight": state["in_flight"],
    }


# ---------------------------------------------------------------------------
# 4. PyYAML Kubernetes HPA (autoscaling/v2) + KEDA ScaledObject Manifest Auditor
# ---------------------------------------------------------------------------


class ManifestAuditReport(BaseModel):
    """Structured policy audit of Deployment + HPA + KEDA ScaledObject manifests."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    kinds_found: list[str]
    hpa_metrics: list[str]
    keda_triggers: list[str]
    violations: list[str]


def audit_autoscaling_manifests(yaml_text: str) -> ManifestAuditReport:
    """Validate K8s Deployment, HPA (autoscaling/v2), and KEDA ScaledObject (keda.sh/v1alpha1)."""
    docs = [d for d in yaml.safe_load_all(yaml_text) if isinstance(d, dict)]
    kinds: list[str] = []
    hpa_metrics: list[str] = []
    keda_triggers: list[str] = []
    violations: list[str] = []

    for doc in docs:
        kind = str(doc.get("kind", "Unknown"))
        api_version = str(doc.get("apiVersion", ""))
        name = str(doc.get("metadata", {}).get("name", "unnamed"))
        kinds.append(kind)
        spec = doc.get("spec") or {}

        if kind == "Deployment":
            containers = (
                spec.get("template", {}).get("spec", {}).get("containers", [])
            )
            for c in containers:
                image = str(c.get("image", ""))
                if not image or image.endswith(":latest") or (":" not in image and "@sha256:" not in image):
                    violations.append(f"Deployment/{name}:unpinned_or_latest_image:{image}")
                limits = c.get("resources", {}).get("limits", {})
                if "nvidia.com/gpu" not in limits:
                    violations.append(f"Deployment/{name}:missing_gpu_limit")
                if not c.get("startupProbe") or not c.get("readinessProbe"):
                    violations.append(f"Deployment/{name}:missing_startup_or_readiness_probe")

        elif kind == "HorizontalPodAutoscaler":
            if api_version != "autoscaling/v2":
                violations.append(f"HPA/{name}:must_use_autoscaling/v2")
            min_r = int(spec.get("minReplicas", 0))
            max_r = int(spec.get("maxReplicas", 0))
            if min_r < 1 or max_r <= min_r:
                violations.append(f"HPA/{name}:invalid_replica_bounds:{min_r}..{max_r}")
            metrics_list = spec.get("metrics") or []
            only_cpu = True
            for m in metrics_list:
                m_type = m.get("type")
                if m_type == "Resource":
                    r_name = m.get("resource", {}).get("name", "")
                    hpa_metrics.append(f"Resource:{r_name}")
                elif m_type in {"Pods", "External", "Object"}:
                    only_cpu = False
                    key = m_type.lower()
                    m_name = m.get(key, {}).get("metric", {}).get("name", "unknown")
                    hpa_metrics.append(f"{m_type}:{m_name}")
            if not metrics_list or only_cpu:
                violations.append(f"HPA/{name}:cpu_only_scaling_forbidden_for_gpu_inference")
            behavior = spec.get("behavior") or {}
            down_win = int(behavior.get("scaleDown", {}).get("stabilizationWindowSeconds", 0))
            up_policy = behavior.get("scaleUp")
            if down_win < 60:
                violations.append(f"HPA/{name}:scaleDown_stabilization_below_60s")
            if not up_policy:
                violations.append(f"HPA/{name}:missing_scaleUp_behavior")

        elif kind == "ScaledObject":
            if api_version != "keda.sh/v1alpha1":
                violations.append(f"ScaledObject/{name}:must_use_keda.sh/v1alpha1")
            min_r = int(spec.get("minReplicaCount", 0))
            max_r = int(spec.get("maxReplicaCount", 0))
            cooldown = int(spec.get("cooldownPeriod", 0))
            if min_r < 1:
                violations.append(f"ScaledObject/{name}:minReplicaCount_below_1_causes_cold_start_breach")
            if max_r <= min_r:
                violations.append(f"ScaledObject/{name}:maxReplicaCount_must_exceed_minReplicaCount")
            if cooldown < 60:
                violations.append(f"ScaledObject/{name}:cooldownPeriod_below_60s")
            triggers = spec.get("triggers") or []
            if not triggers:
                violations.append(f"ScaledObject/{name}:missing_triggers")
            for trig in triggers:
                t_type = str(trig.get("type", ""))
                keda_triggers.append(t_type)
                meta = trig.get("metadata") or {}
                if t_type == "prometheus" and (not meta.get("query") or not meta.get("threshold")):
                    violations.append(f"ScaledObject/{name}:prometheus_trigger_missing_query_or_threshold")

    if "HorizontalPodAutoscaler" not in kinds:
        violations.append("missing_HorizontalPodAutoscaler_document")
    if "ScaledObject" not in kinds:
        violations.append("missing_KEDA_ScaledObject_document")

    return ManifestAuditReport(
        passed=len(violations) == 0,
        kinds_found=kinds,
        hpa_metrics=hpa_metrics,
        keda_triggers=keda_triggers,
        violations=violations,
    )


def default_k8s_manifest_path() -> Path:
    return Path(__file__).resolve().parent / "k8s" / "hpa-keda-gpu.yaml"


def _run_async(coro: Coroutine[Any, Any, Any]) -> Any:
    """Run an async coroutine cleanly from both sync CLI/pytest and active Jupyter/Colab loops."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def run_autoscaling_lab(manifest_path: Path | None = None) -> dict[str, Any]:
    """Run the complete Station 16 autoscaling, load-shedding, and K8s/KEDA audit suite."""
    # 16-step burst wave (each step = 15s -> 4 minutes total)
    traffic_wave = [
        45.0, 55.0, 95.0, 160.0, 230.0, 285.0, 310.0, 290.0,
        240.0, 180.0, 120.0, 85.0, 65.0, 55.0, 50.0, 45.0,
    ]
    comparison = compare_cpu_vs_concurrency_scaling(
        traffic_wave,
        cold_start_seconds=30.0,
        min_replicas=2,
        max_replicas=12,
        slo_p95_ms=180.0,
    )
    burst_probe = _run_async(
        run_burst_load_shedding_probe(burst_size=8, max_concurrent=2, max_queue_depth=2)
    )
    yaml_file = manifest_path if manifest_path is not None else default_k8s_manifest_path()
    manifest_audit = audit_autoscaling_manifests(yaml_file.read_text(encoding="utf-8"))

    return {
        "cpu_report": comparison["cpu_percent"],
        "concurrency_report": comparison["concurrency_kv_queue"],
        "burst_probe": burst_probe,
        "manifest_audit": manifest_audit,
    }


def main() -> int:
    res = run_autoscaling_lab()
    cpu_r = res["cpu_report"]
    kv_r = res["concurrency_report"]
    print(
        f"CPU% Policy           : SLO={cpu_r.slo_compliance_pct:5.1f}% | "
        f"peak_ready={cpu_r.peak_ready_replicas} | p95={cpu_r.p95_latency_ms}ms"
    )
    print(
        f"Concurrency/KV Policy : SLO={kv_r.slo_compliance_pct:5.1f}% | "
        f"peak_ready={kv_r.peak_ready_replicas} | p95={kv_r.p95_latency_ms}ms"
    )
    print("FastAPI Load Shedding :", res["burst_probe"])
    print("K8s HPA + KEDA Audit  :", res["manifest_audit"].model_dump())

    assert kv_r.slo_compliance_pct > cpu_r.slo_compliance_pct
    assert kv_r.p95_latency_ms < cpu_r.p95_latency_ms
    assert res["burst_probe"]["accepted_200"] == 4
    assert res["burst_probe"]["shed_503"] == 4
    assert res["manifest_audit"].passed is True
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
