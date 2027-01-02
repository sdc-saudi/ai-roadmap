"""Bounded drop-oldest ring-buffer backpressure engine and FastAPI ASGI Vision Platform
instrumented with OpenTelemetry spans and isolated Prometheus CollectorRegistry metrics.
"""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import math
import tempfile
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Response
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from .inference import (
     checkpoint_safetensors_and_export_onnx,
    decode_skew_free_rgb,
    infer_sahi_tiled_onnx,
    train_platform_detector,
)
from .privacy_drift import (
    compute_reference_luminance_hist,
    evaluate_visual_drift,
    redact_pdpl_irreversible,
    sign_c2pa_provenance_receipt,
)
from .schemas import RingBufferBackpressureSummary, VisionInspectRequest, VisionInspectResponse


def _run_coro_sync(coro: Any) -> Any:
    """Run async coroutine safely from sync scripts OR inside active Jupyter/pytest event loops."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil((pct / 100.0) * len(s))) - 1))
    return float(s[idx])


@dataclass(frozen=True)
class QueuedStreamFrame:
    frame_id: int
    arrival_ms: float
    payload: Any


class BoundedFrameRingBuffer:
    """Bounded drop-oldest ring buffer absorbing high-FPS camera bursts without OOM lag buildup."""

    def __init__(self, capacity: int = 2) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self._buf: deque[QueuedStreamFrame] = deque()
        self.enqueued_total = 0
        self.dropped_oldest_total = 0
        self.max_observed_depth = 0

    def push(self, packet: QueuedStreamFrame) -> bool:
        """Push packet; if full, evict oldest stale frame (`drop_oldest`) and return True if dropped."""
        self.enqueued_total += 1
        dropped = False
        if len(self._buf) >= self.capacity:
            self._buf.popleft()
            self.dropped_oldest_total += 1
            dropped = True
        self._buf.append(packet)
        self.max_observed_depth = max(self.max_observed_depth, len(self._buf))
        return dropped

    def pop_oldest(self) -> QueuedStreamFrame | None:
        return self._buf.popleft() if self._buf else None

    def __len__(self) -> int:
        return len(self._buf)


def simulate_stream_backpressure(
    num_frames: int = 24,
    camera_fps: float = 50.0,
    worker_ms: float = 32.0,
    ring_capacity: int = 2,
) -> RingBufferBackpressureSummary:
    """Deterministic arrival/service clock simulation comparing drop_oldest ring vs unbounded FIFO."""
    interval_ms = 1000.0 / camera_fps
    arrivals = [QueuedStreamFrame(frame_id=i, arrival_ms=i * interval_ms, payload=i) for i in range(num_frames)]

    # 1) Unbounded FIFO baseline
    unbounded_lags: list[float] = []
    clock_u = 0.0
    for pkt in arrivals:
        start_u = max(clock_u, pkt.arrival_ms)
        clock_u = start_u + worker_ms
        unbounded_lags.append(clock_u - pkt.arrival_ms)

    # 2) Bounded drop-oldest ring buffer
    ring = BoundedFrameRingBuffer(capacity=ring_capacity)
    bounded_lags: list[float] = []
    processed = 0
    idx = 0
    clock_b = 0.0

    while idx < len(arrivals) or len(ring) > 0:
        if len(ring) == 0 and idx < len(arrivals):
            clock_b = max(clock_b, arrivals[idx].arrival_ms)
            ring.push(arrivals[idx])
            idx += 1
        while idx < len(arrivals) and arrivals[idx].arrival_ms <= clock_b:
            ring.push(arrivals[idx])
            idx += 1

        cur = ring.pop_oldest()
        if cur is None:
            continue
        start_b = max(clock_b, cur.arrival_ms)
        finish_b = start_b + worker_ms
        # Enqueue frames arriving during worker execution
        while idx < len(arrivals) and arrivals[idx].arrival_ms <= finish_b:
            ring.push(arrivals[idx])
            idx += 1
        clock_b = finish_b
        processed += 1
        bounded_lags.append(finish_b - cur.arrival_ms)

    b_p95 = round(_percentile(bounded_lags, 95.0), 3)
    u_p95 = round(_percentile(unbounded_lags, 95.0), 3)
    return RingBufferBackpressureSummary(
        ring_capacity=ring_capacity,
        total_produced=num_frames,
        processed_count=processed,
        dropped_oldest_count=ring.dropped_oldest_total,
        max_observed_depth=ring.max_observed_depth,
        bounded_p95_lag_ms=b_p95,
        unbounded_p95_lag_ms=u_p95,
        freshness_lag_reduction_ms=round(u_p95 - b_p95, 3),
    )


@dataclass
class PlatformRuntimeContext:
    ort_session: ort.InferenceSession
    weights_sha256: str
    ref_hist: np.ndarray
    tile_size: int = 64
    tile_overlap: float = 0.25
    laplacian_floor: float = 35.0
    psi_threshold: float = 0.25
    ring_capacity: int = 2
    seed: int = 42


def create_platform_app(
    ctx: PlatformRuntimeContext,
) -> tuple[FastAPI, CollectorRegistry, InMemorySpanExporter]:
    """Create isolated FastAPI ASGI vision service with OpenTelemetry & Prometheus instrumentation."""
    registry = CollectorRegistry()
    req_counter = Counter(
        "platform_inspect_requests_total",
        "Total vision platform /v1/inspect requests handled",
        ["camera_id"],
        registry=registry,
    )
    drop_counter = Counter(
        "platform_ring_dropped_frames_total",
        "Total stale frames evicted by bounded drop_oldest ring buffer",
        registry=registry,
    )
    det_counter = Counter(
        "platform_sahi_detections_total",
        "Total SAHI batched_nms detections emitted",
        ["class_name"],
        registry=registry,
    )
    pdpl_counter = Counter(
        "platform_pdpl_redactions_total",
        "Total PII regions irreversibly anonymized under Saudi PDPL",
        registry=registry,
    )
    drift_counter = Counter(
        "platform_drift_alerts_total",
        "Total visual quality/illumination drift alerts",
        ["kind"],
        registry=registry,
    )
    stage_hist = Histogram(
        "platform_stage_duration_seconds",
        "Per-stage execution duration in seconds",
        ["stage"],
        registry=registry,
    )
    ring_gauge = Gauge("platform_ring_buffer_depth", "Current bounded ring-buffer occupancy", registry=registry)
    psi_gauge = Gauge("platform_illumination_psi", "Latest illumination PSI drift score", registry=registry)
    lap_gauge = Gauge("platform_laplacian_variance", "Latest Laplacian focus variance", registry=registry)

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("sdc.t06.p4.vision_platform")

    ring_buffer = BoundedFrameRingBuffer(capacity=ctx.ring_capacity)
    app = FastAPI(title="SDC Track 06 L4 Production Vision Platform", version="1.0.0")
    app.state.ring_buffer = ring_buffer
    app.state.drop_counter = drop_counter
    app.state.ring_gauge = ring_gauge

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "alive", "service": "sdc-t06-p4-vision-platform"}

    @app.get("/readyz")
    async def readyz() -> dict[str, Any]:
        return {
            "status": "ready",
            "ready": True,
            "weights_sha256": ctx.weights_sha256,
            "onnx_providers": ctx.ort_session.get_providers(),
            "ring_capacity": ctx.ring_capacity,
        }

    @app.post("/v1/inspect", response_model=VisionInspectResponse)
    async def inspect_frame(req: VisionInspectRequest) -> VisionInspectResponse:
        stage_ms: dict[str, float] = {}
        with tracer.start_as_current_span("vision.platform.inspect") as root_sp:
            root_sp.set_attribute("vision.frame_id", req.frame_id)
            root_sp.set_attribute("vision.camera_id", req.camera_id)

            # Bounded ring-buffer admission (never logs raw image_b64 or pixel PII!)
            evicted = ring_buffer.push(
                QueuedStreamFrame(frame_id=req.frame_id, arrival_ms=req.arrival_ms, payload=req.camera_id)
            )
            if evicted:
                drop_counter.inc()
            _ = ring_buffer.pop_oldest()
            ring_gauge.set(float(len(ring_buffer)))

            with tracer.start_as_current_span("vision.platform.exif_ingest") as sp_ing:
                t0 = time.perf_counter()
                try:
                    raw_bytes = base64.b64decode(req.image_b64, validate=True)
                    rgb, exif_changed, orig_orient = decode_skew_free_rgb(raw_bytes)
                except Exception as exc:
                    raise HTTPException(status_code=400, detail=f"Corrupt or invalid image payload: {exc}") from exc
                dt = time.perf_counter() - t0
                stage_hist.labels(stage="exif_ingest").observe(dt)
                stage_ms["exif_ingest"] = round(dt * 1000.0, 4)
                sp_ing.set_attribute("vision.exif_orientation", orig_orient)
                sp_ing.set_attribute("vision.exif_transposed", exif_changed)

            with tracer.start_as_current_span("vision.platform.sahi_onnx_nms") as sp_inf:
                t1 = time.perf_counter()
                dets = infer_sahi_tiled_onnx(
                    rgb,
                    ctx.ort_session,
                    tile_size=ctx.tile_size,
                    overlap=ctx.tile_overlap,
                )
                dt = time.perf_counter() - t1
                stage_hist.labels(stage="sahi_onnx_nms").observe(dt)
                stage_ms["sahi_onnx_nms"] = round(dt * 1000.0, 4)
                sp_inf.set_attribute("vision.detections_count", len(dets))
                for d in dets:
                    det_counter.labels(class_name=d.class_name).inc()

            with tracer.start_as_current_span("vision.platform.pdpl_redact") as sp_red:
                t2 = time.perf_counter()
                redacted_rgb, pii_boxes = redact_pdpl_irreversible(rgb, seed=ctx.seed + req.frame_id)
                dt = time.perf_counter() - t2
                stage_hist.labels(stage="pdpl_redact").observe(dt)
                stage_ms["pdpl_redact"] = round(dt * 1000.0, 4)
                pdpl_counter.inc(len(pii_boxes))
                sp_red.set_attribute("vision.pdpl_redacted_regions", len(pii_boxes))

            with tracer.start_as_current_span("vision.platform.drift_c2pa") as sp_drf:
                t3 = time.perf_counter()
                drift = evaluate_visual_drift(
                    rgb,
                    ref_hist=ctx.ref_hist,
                    laplacian_floor=ctx.laplacian_floor,
                    psi_threshold=ctx.psi_threshold,
                )
                c2pa_receipt = sign_c2pa_provenance_receipt(redacted_rgb, weights_sha256=ctx.weights_sha256)
                dt = time.perf_counter() - t3
                stage_hist.labels(stage="drift_c2pa").observe(dt)
                stage_ms["drift_c2pa"] = round(dt * 1000.0, 4)
                psi_gauge.set(drift["illumination_psi"])
                lap_gauge.set(drift["laplacian_variance"])
                if drift["blur_alert"]:
                    drift_counter.labels(kind="defocus_blur").inc()
                if drift["illumination_drift_alert"]:
                    drift_counter.labels(kind="illumination_psi").inc()
                sp_drf.set_attribute("vision.drift_alert", drift["drift_alert"])
                sp_drf.set_attribute("vision.c2pa_frame_sha256", c2pa_receipt.redacted_frame_sha256)

            req_counter.labels(camera_id=req.camera_id).inc()
            trace_hex = f"{root_sp.get_span_context().trace_id:032x}"

        return VisionInspectResponse(
            frame_id=req.frame_id,
            camera_id=req.camera_id,
            width=int(rgb.shape[1]),
            height=int(rgb.shape[0]),
            exif_transposed=exif_changed,
            detections=dets,
            pdpl_redacted_regions=len(pii_boxes),
            laplacian_variance=drift["laplacian_variance"],
            illumination_psi=drift["illumination_psi"],
            blur_alert=drift["blur_alert"],
            illumination_drift_alert=drift["illumination_drift_alert"],
            drift_alert=drift["drift_alert"],
            c2pa_receipt=c2pa_receipt,
            stage_ms=stage_ms,
            trace_id=trace_hex,
        )

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(content=generate_latest(registry), media_type="text/plain; version=0.0.4")

    return app, registry, exporter


def create_default_app() -> FastAPI:
    """Uvicorn `--factory` entrypoint booting a self-contained deterministic CPU ONNX Runtime app."""
    art_dir = Path(tempfile.mkdtemp(prefix="sdc_t06_p4_runtime_"))
    model = train_platform_detector(tile_size=64, steps=20, seed=42)
    exported = checkpoint_safetensors_and_export_onnx(model, art_dir, tile_size=64, seed=42)
    baseline_frame = np.full((160, 160, 3), (46, 52, 62), dtype=np.uint8)
    ref_hist = compute_reference_luminance_hist([baseline_frame])
    ctx = PlatformRuntimeContext(
        ort_session=exported.ort_session,
        weights_sha256=exported.safetensors_sha256,
        ref_hist=ref_hist,
    )
    app, _, _ = create_platform_app(ctx)
    return app
