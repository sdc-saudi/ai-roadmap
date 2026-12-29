"""Proof-of-Build checkpoint tests for Track 08 / Station 16 (Scalable Serving & Autoscaling)."""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path
from typing import Any

import pytest


def test_cpu_percent_scaling_fails_on_gpu_inference_while_concurrency_kv_queue_scales(
    sdc_t08_s16_lab_result: dict[str, Any],
) -> None:
    cpu_r = sdc_t08_s16_lab_result["cpu_report"]
    kv_r = sdc_t08_s16_lab_result["concurrency_report"]

    # Host CPU% stays low on GPU inference -> CPU HPA never scales up!
    assert cpu_r.peak_ready_replicas == cpu_r.min_replicas
    assert cpu_r.scale_up_events == 0
    assert cpu_r.slo_compliance_pct < 50.0

    # Concurrency / KV-queue policy scales up cleanly and dramatically reduces latency
    assert kv_r.peak_ready_replicas >= 8
    assert kv_r.scale_up_events >= 1
    assert kv_r.slo_compliance_pct > cpu_r.slo_compliance_pct
    assert kv_r.p95_latency_ms < cpu_r.p95_latency_ms


def test_cold_start_delay_keeps_new_replicas_pending_before_serving(
    sdc_t08_s16_mod: Any,
) -> None:
    ctrl = sdc_t08_s16_mod.GPUAutoscalingController(
        policy="concurrency_kv_queue",
        min_replicas=2,
        max_replicas=10,
        cold_start_seconds=30.0,
        step_seconds=15.0,
    )
    # Immediate surge at step 0 -> replicas requested at t=0s, still pending at t=15s, ready at t=30s
    report = ctrl.simulate([220.0, 220.0, 220.0, 220.0], clock=sdc_t08_s16_mod.VirtualClock(0.0))
    assert report.history[0].action == "SCALE_UP"
    assert report.history[0].ready_replicas == 2
    assert report.history[0].pending_cold_start_replicas > 0
    # At t=15s (step 1), cold start (30s) has NOT finished yet
    assert report.history[1].ready_replicas == 2
    assert report.history[1].pending_cold_start_replicas > 0
    # At t=30s (step 2), cold-started replicas enter service!
    assert report.history[2].ready_replicas > 2


def test_cold_start_bounds_reject_unrealistic_instant_gpu_boot(sdc_t08_s16_mod: Any) -> None:
    ctrl = sdc_t08_s16_mod.GPUAutoscalingController(cold_start_seconds=0.0)
    with pytest.raises(ValueError, match="15-60s"):
        ctrl.simulate([50.0, 100.0])


def test_scale_down_stabilization_window_prevents_flapping(sdc_t08_s16_mod: Any) -> None:
    ctrl = sdc_t08_s16_mod.GPUAutoscalingController(
        policy="concurrency_kv_queue",
        min_replicas=2,
        max_replicas=10,
        cold_start_seconds=15.0,
        step_seconds=15.0,
        scale_down_stabilization_s=60.0,
    )
    # Spike, brief 1-step dip, then sustained low traffic
    wave = [200.0, 200.0, 40.0, 200.0, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0]
    report = ctrl.simulate(wave, clock=sdc_t08_s16_mod.VirtualClock(0.0))
    # Brief dip at step 2 MUST hold rather than flapping down immediately
    assert report.history[2].action == "STABILIZATION_HOLD"
    # Sustained low traffic eventually scales down once 60s window elapses
    assert report.scale_down_events >= 1
    assert report.final_ready_replicas < report.peak_ready_replicas


def test_max_replicas_cap_respected_under_extreme_surge(sdc_t08_s16_mod: Any) -> None:
    ctrl = sdc_t08_s16_mod.GPUAutoscalingController(
        policy="concurrency_kv_queue",
        min_replicas=2,
        max_replicas=6,
        cold_start_seconds=15.0,
        step_seconds=15.0,
    )
    report = ctrl.simulate([700.0, 700.0, 700.0, 700.0], clock=sdc_t08_s16_mod.VirtualClock(0.0))
    assert report.peak_ready_replicas == 6
    assert all(h.desired_replicas <= 6 for h in report.history)
    assert all(h.ready_replicas <= 6 for h in report.history)


def test_fastapi_bounded_queue_load_shedding_returns_503_with_retry_after(
    sdc_t08_s16_mod: Any,
) -> None:
    res = asyncio.run(
        sdc_t08_s16_mod.run_burst_load_shedding_probe(
            burst_size=10, max_concurrent=2, max_queue_depth=3
        )
    )
    assert res["accepted_200"] == 5
    assert res["shed_503"] == 5
    assert res["peak_in_flight"] <= 2
    assert res["peak_queued"] <= 3
    assert res["final_in_flight"] == 0
    assert all(hdr == "4" for hdr in res["retry_after_headers"])


def test_fastapi_healthz_never_shed_even_under_saturation(sdc_t08_s16_mod: Any) -> None:
    import httpx

    gate = asyncio.Event()
    app, _state = sdc_t08_s16_mod.create_load_shedding_app(
        max_concurrent=1, max_queue_depth=0, release_gate=gate
    )

    async def _run() -> tuple[int, int, int]:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://serving.local",
        ) as client:
            t1 = asyncio.create_task(
                client.post("/v1/generate", json={"prompt": "hold slot", "max_tokens": 4})
            )
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            r_shed = await client.post("/v1/generate", json={"prompt": "shed me", "max_tokens": 4})
            r_health = await client.get("/healthz")
            gate.set()
            r_ok = await t1
            return r_ok.status_code, r_shed.status_code, r_health.status_code

    c_ok, c_shed, c_health = asyncio.run(_run())
    assert c_ok == 200
    assert c_shed == 503
    assert c_health == 200


def test_k8s_hpa_and_keda_manifest_passes_strict_pyyaml_audit(
    sdc_t08_s16_lab_result: dict[str, Any],
) -> None:
    audit = sdc_t08_s16_lab_result["manifest_audit"]
    assert audit.passed is True
    assert "Deployment" in audit.kinds_found
    assert "HorizontalPodAutoscaler" in audit.kinds_found
    assert "ScaledObject" in audit.kinds_found
    assert any("vllm_num_requests" in m for m in audit.hpa_metrics)
    assert "prometheus" in audit.keda_triggers
    assert audit.violations == []


def test_manifest_auditor_blocks_latest_tag_cpu_only_hpa_and_zero_min_keda(
    sdc_t08_s16_mod: Any,
) -> None:
    bad_yaml = """
apiVersion: apps/v1
kind: Deployment
metadata:
  name: bad-gpu
spec:
  template:
    spec:
      containers:
        - name: llm
          image: ghcr.io/org/vllm:latest
          resources:
            limits:
              cpu: "4"
---
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: bad-hpa
spec:
  minReplicas: 2
  maxReplicas: 6
  metrics:
    - type: Resource
      resource:
        name: cpu
        target:
          type: Utilization
          averageUtilization: 70
  behavior:
    scaleDown:
      stabilizationWindowSeconds: 10
---
apiVersion: keda.sh/v1alpha1
kind: ScaledObject
metadata:
  name: bad-keda
spec:
  minReplicaCount: 0
  maxReplicaCount: 6
  cooldownPeriod: 15
  triggers:
    - type: prometheus
      metadata:
        serverAddress: http://prom:9090
"""
    res = sdc_t08_s16_mod.audit_autoscaling_manifests(bad_yaml)
    assert res.passed is False
    joined = " ".join(res.violations)
    assert "unpinned_or_latest_image" in joined
    assert "missing_gpu_limit" in joined
    assert "cpu_only_scaling_forbidden_for_gpu_inference" in joined
    assert "scaleDown_stabilization_below_60s" in joined
    assert "minReplicaCount_below_1" in joined
    assert "prometheus_trigger_missing_query_or_threshold" in joined


def test_locustfile_reference_is_clean_valid_python_ast(sdc_t08_s16_mod: Any) -> None:
    locust_path = Path(sdc_t08_s16_mod.__file__).resolve().parent / "locustfile.reference.py"
    assert locust_path.is_file()
    tree = ast.parse(locust_path.read_text(encoding="utf-8"))
    class_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}
    assert {"GPUInferenceUser", "BurstWaveShape"}.issubset(class_names)


def test_dynamic_micro_batcher_increases_batch_size_with_load(sdc_t08_s16_mod: Any) -> None:
    batcher = sdc_t08_s16_mod.DynamicMicroBatcher(max_batch_size=8)
    low = batcher.evaluate_step(incoming_rps=10.0, ready_replicas=2)
    high = batcher.evaluate_step(incoming_rps=75.0, ready_replicas=2)
    assert high["effective_batch"] > low["effective_batch"]
    assert high["gpu_utilization"] > low["gpu_utilization"]


def test_run_autoscaling_lab_end_to_end(sdc_t08_s16_lab_result: dict[str, Any]) -> None:
    assert sdc_t08_s16_lab_result["concurrency_report"].total_steps == 16
    assert sdc_t08_s16_lab_result["burst_probe"]["accepted_200"] == 4
    assert sdc_t08_s16_lab_result["burst_probe"]["shed_503"] == 4
    assert sdc_t08_s16_lab_result["manifest_audit"].passed is True
