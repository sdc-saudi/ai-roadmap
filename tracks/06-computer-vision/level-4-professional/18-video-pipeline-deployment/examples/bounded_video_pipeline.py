#!/usr/bin/env python3
"""Track 06 / Station 18 — Real-Time Video Pipeline Deployment, Bounded Ring-Buffer
Backpressure, Skew-Free FastAPI Vision ASGI Service, Prometheus & OpenTelemetry Telemetry.

Strictly offline using OpenCV (real frame synthesis & JPEG codec), Pillow (ImageOps.exif_transpose),
PyTorch (compact GroupNorm spatial vision model), FastAPI, httpx (ASGITransport),
Pydantic v2, prometheus_client (isolated CollectorRegistry), opentelemetry-sdk (InMemorySpanExporter),
NumPy, and Matplotlib.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import concurrent.futures
import io
import math
import os
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")

import cv2
import httpx
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException, Response
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from PIL import Image, ImageOps
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

cv2.setNumThreads(1)
torch.set_num_threads(1)

VISION_CLASSES = ("normal_flow", "conveyor_alert", "obstruction_alert")


@dataclass(frozen=True)
class VideoPipelineConfig:
    """Deterministic configuration for Track 06 / Station 18 Video Pipeline Lab."""

    seed: int = 42
    num_frames: int = 36
    frame_size: int = 64
    camera_fps: float = 50.0        # 20.0 ms arrival interval
    worker_process_ms: float = 32.0  # 31.25 FPS worker throughput
    ring_capacity: int = 2
    fast: bool = False


def set_deterministic_seed(seed: int) -> None:
    """Seed NumPy and PyTorch deterministically."""
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# 1. Real Multi-Frame OpenCV Video Synthesis & Compact PyTorch Vision Model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EncodedVideoFrame:
    """A real JPEG-encoded OpenCV RGB frame packet with deterministic arrival clock."""

    frame_id: int
    arrival_ms: float
    jpeg_bytes: bytes
    expected_class: int


def synthesize_cv2_video_stream(
    num_frames: int = 36,
    frame_size: int = 64,
    camera_fps: float = 50.0,
    seed: int = 42,
) -> list[EncodedVideoFrame]:
    """Synthesize a real multi-frame OpenCV video stream encoded as JPEG bytes."""
    rng = np.random.default_rng(seed)
    interval_ms = 1000.0 / camera_fps
    frames: list[EncodedVideoFrame] = []

    for idx in range(num_frames):
        canvas = np.full((frame_size, frame_size, 3), (34, 38, 44), dtype=np.uint8)
        cx = 10 + ((idx * 5) % (frame_size - 20))
        cy = frame_size // 2 + int(6 * math.sin(idx * 0.4))
        cls_id = idx % len(VISION_CLASSES)

        if cls_id == 0:
            cv2.circle(canvas, (cx, cy), 8, (50, 210, 95), thickness=-1)
        elif cls_id == 1:
            cv2.rectangle(canvas, (cx - 9, cy - 9), (cx + 9, cy + 9), (235, 160, 40), thickness=-1)
        else:
            cv2.line(canvas, (8, 8), (frame_size - 8, frame_size - 8), (235, 55, 65), thickness=5)
            cv2.line(canvas, (frame_size - 8, 8), (8, frame_size - 8), (235, 55, 65), thickness=5)

        noise = rng.normal(0.0, 3.0, size=canvas.shape)
        rgb = np.clip(canvas.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            raise RuntimeError(f"OpenCV JPEG encode failed at frame {idx}")
        frames.append(
            EncodedVideoFrame(
                frame_id=idx,
                arrival_ms=round(idx * interval_ms, 3),
                jpeg_bytes=enc.tobytes(),
                expected_class=cls_id,
            )
        )
    return frames


class CompactStreamVisionNet(nn.Module):
    """Lightweight GroupNorm PyTorch vision classifier for low-latency frame inspection."""

    def __init__(self, num_classes: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 12, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, 12),
            nn.ReLU(inplace=True),
            nn.Conv2d(12, 24, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, 24),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(24, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# 2. Bounded Ring-Buffer Backpressure Engine (Deterministic Clock + Real cv2/Torch Work)
# ---------------------------------------------------------------------------


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.ceil((pct / 100.0) * len(s))) - 1))
    return round(float(s[idx]), 2)


def run_video_queue_policy(
    frames: list[EncodedVideoFrame],
    model: CompactStreamVisionNet,
    policy: str = "drop_oldest",
    max_queue_size: int | None = 2,
    worker_process_ms: float = 32.0,
    execute_real_cv: bool = True,
) -> dict[str, Any]:
    """Process real cv2 JPEG frames through unbounded FIFO, drop_oldest, or drop_newest buffer."""
    if policy not in {"unbounded_fifo", "drop_oldest", "drop_newest"}:
        raise ValueError(f"Unsupported queue policy: {policy}")
    cap = None if policy == "unbounded_fifo" else max_queue_size

    q: deque[EncodedVideoFrame] = deque()
    next_idx = 0
    worker_free_at = 0.0
    dropped = 0
    max_depth = 0

    lags_ms: list[float] = []
    processed_ids: list[int] = []
    freshness_gaps: list[int] = []  # latest arrived frame_id - processed frame_id at start
    real_infer_ms: list[float] = []

    n = len(frames)
    while next_idx < n or q:
        if next_idx < n and (not q or frames[next_idx].arrival_ms <= worker_free_at):
            pkt = frames[next_idx]
            next_idx += 1
            if cap is not None and len(q) >= cap:
                if policy == "drop_oldest":
                    q.popleft()
                    dropped += 1
                else:
                    dropped += 1
                    continue
            q.append(pkt)
            max_depth = max(max_depth, len(q))
        else:
            pkt = q.popleft()
            start_ms = max(worker_free_at, pkt.arrival_ms)
            latest_arrived_id = max(0, next_idx - 1)
            freshness_gaps.append(max(0, latest_arrived_id - pkt.frame_id))

            if execute_real_cv:
                t0 = time.perf_counter()
                arr = np.frombuffer(pkt.jpeg_bytes, dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                with torch.no_grad():
                    _ = model(x)
                real_infer_ms.append((time.perf_counter() - t0) * 1000.0)

            finish_ms = start_ms + worker_process_ms
            worker_free_at = finish_ms
            lags_ms.append(round(finish_ms - pkt.arrival_ms, 2))
            processed_ids.append(pkt.frame_id)

    total_time_s = max(1e-6, worker_free_at / 1000.0)
    return {
        "policy": policy,
        "produced": n,
        "processed": len(processed_ids),
        "dropped": dropped,
        "drop_rate": round(dropped / max(1, n), 4),
        "max_queue_depth": max_depth,
        "mean_e2e_lag_ms": round(sum(lags_ms) / max(1, len(lags_ms)), 2),
        "p95_e2e_lag_ms": _percentile(lags_ms, 95.0),
        "p99_e2e_lag_ms": _percentile(lags_ms, 99.0),
        "max_e2e_lag_ms": max(lags_ms) if lags_ms else 0.0,
        "final_frame_lag_ms": lags_ms[-1] if lags_ms else 0.0,
        "mean_freshness_gap_frames": round(sum(freshness_gaps) / max(1, len(freshness_gaps)), 2),
        "effective_fps": round(len(processed_ids) / total_time_s, 2),
        "mean_real_cv_infer_ms": round(sum(real_infer_ms) / max(1, len(real_infer_ms)), 3),
        "lags_series": lags_ms,
        "processed_ids": processed_ids,
    }


def sweep_incoming_fps_backpressure(
    model: CompactStreamVisionNet,
    fps_grid: tuple[float, ...] = (20.0, 30.0, 45.0, 60.0, 90.0),
    worker_process_ms: float = 32.0,
    seed: int = 42,
) -> list[dict[str, float]]:
    """Sweep incoming camera FPS to quantify effective throughput & drop-rate saturation."""
    rows: list[dict[str, float]] = []
    # Reuse encoded payloads with rescaled arrival timestamps for fast deterministic sweeps
    base_frames = synthesize_cv2_video_stream(num_frames=30, frame_size=64, camera_fps=50.0, seed=seed)
    for fps in fps_grid:
        interval = 1000.0 / fps
        timed = [
            EncodedVideoFrame(
                frame_id=f.frame_id,
                arrival_ms=round(f.frame_id * interval, 3),
                jpeg_bytes=f.jpeg_bytes,
                expected_class=f.expected_class,
            )
            for f in base_frames
        ]
        res = run_video_queue_policy(
            timed,
            model,
            policy="drop_oldest",
            max_queue_size=2,
            worker_process_ms=worker_process_ms,
            execute_real_cv=False,
        )
        rows.append(
            {
                "incoming_fps": float(fps),
                "effective_fps": float(res["effective_fps"]),
                "drop_rate_pct": round(float(res["drop_rate"]) * 100.0, 2),
                "p95_lag_ms": float(res["p95_e2e_lag_ms"]),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# 3. Skew-Free FastAPI Vision Service + Prometheus + OpenTelemetry SDK
# ---------------------------------------------------------------------------


class FrameInspectRequest(BaseModel):
    """Pydantic v2 contract for single-frame vision inspection."""

    frame_id: int = Field(ge=0)
    camera_id: str = Field(min_length=1, max_length=64)
    image_b64: str = Field(min_length=8)


class FrameInspectResponse(BaseModel):
    """Pydantic v2 response with spatial metadata, EXIF parity flag, and trace ID."""

    frame_id: int
    camera_id: str
    predicted_class: str
    confidence: float = Field(ge=0.0, le=1.0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    exif_transposed: bool
    stage_ms: dict[str, float]
    trace_id: str


def create_vision_service(
    model: CompactStreamVisionNet | None = None,
) -> tuple[FastAPI, CollectorRegistry, InMemorySpanExporter]:
    """Build a skew-free FastAPI vision ASGI app with isolated Prometheus & OpenTelemetry."""
    vision_model = (model or CompactStreamVisionNet()).eval()
    registry = CollectorRegistry()
    frames_processed = Counter(
        "vision_frames_processed_total",
        "Total frames processed by the vision API",
        ["camera_id"],
        registry=registry,
    )
    frames_dropped = Counter(
        "vision_frames_dropped_total",
        "Total frames dropped due to queue backpressure",
        ["policy"],
        registry=registry,
    )
    stage_latency = Histogram(
        "vision_stage_latency_seconds",
        "Per-stage vision pipeline latency in seconds",
        ["stage"],
        registry=registry,
    )
    queue_depth = Gauge(
        "vision_ring_queue_depth",
        "Current bounded ring buffer depth",
        registry=registry,
    )
    queue_depth.set(0.0)

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("sdc.t06.s18.vision_service")

    app = FastAPI(title="SDC Vision Pipeline Service", version="1.0.0")
    app.state.frames_dropped_counter = frames_dropped
    app.state.queue_depth_gauge = queue_depth

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "service": "vision-pipeline"}

    @app.get("/readyz")
    async def readyz() -> dict[str, Any]:
        params = sum(p.numel() for p in vision_model.parameters())
        return {"ready": True, "model_params": params}

    @app.post("/v1/frame/inspect", response_model=FrameInspectResponse)
    async def inspect_frame(req: FrameInspectRequest) -> FrameInspectResponse:
        stage_ms: dict[str, float] = {}
        with tracer.start_as_current_span("vision.request") as root_span:
            root_span.set_attribute("vision.frame_id", req.frame_id)
            root_span.set_attribute("vision.camera_id", req.camera_id)

            # Stage 1: Decode + EXIF orientation normalization via Pillow
            with tracer.start_as_current_span("vision.decode") as sp_dec:
                t0 = time.perf_counter()
                try:
                    raw = base64.b64decode(req.image_b64, validate=True)
                    pil_img = Image.open(io.BytesIO(raw))
                    orig_orientation = pil_img.getexif().get(274, 1)  # 274 = EXIF Orientation
                    transposed = ImageOps.exif_transpose(pil_img)
                    rgb_img = transposed.convert("RGB")
                except Exception as exc:
                    raise HTTPException(status_code=400, detail=f"Invalid image payload: {exc}") from exc
                dt_dec = time.perf_counter() - t0
                stage_latency.labels(stage="decode").observe(dt_dec)
                stage_ms["decode"] = round(dt_dec * 1000.0, 4)
                exif_changed = orig_orientation != 1
                sp_dec.set_attribute("vision.exif_transposed", exif_changed)

            # Stage 2: Canonical RGB resize & float32 scaling
            with tracer.start_as_current_span("vision.preprocess"):
                t1 = time.perf_counter()
                resized = rgb_img.resize((64, 64), resample=Image.Resampling.BILINEAR)
                arr = np.asarray(resized, dtype=np.float32) / 255.0
                tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
                dt_pre = time.perf_counter() - t1
                stage_latency.labels(stage="preprocess").observe(dt_pre)
                stage_ms["preprocess"] = round(dt_pre * 1000.0, 4)

            # Stage 3: PyTorch spatial inference
            with tracer.start_as_current_span("vision.infer"):
                t2 = time.perf_counter()
                with torch.no_grad():
                    logits = vision_model(tensor)
                dt_inf = time.perf_counter() - t2
                stage_latency.labels(stage="infer").observe(dt_inf)
                stage_ms["infer"] = round(dt_inf * 1000.0, 4)

            # Stage 4: Softmax confidence & schema response
            with tracer.start_as_current_span("vision.postprocess"):
                t3 = time.perf_counter()
                probs = torch.softmax(logits[0], dim=0)
                pred_idx = int(torch.argmax(probs).item())
                conf = float(probs[pred_idx].item())
                dt_post = time.perf_counter() - t3
                stage_latency.labels(stage="postprocess").observe(dt_post)
                stage_ms["postprocess"] = round(dt_post * 1000.0, 4)

            frames_processed.labels(camera_id=req.camera_id).inc()
            trace_hex = f"{root_span.get_span_context().trace_id:032x}"

        return FrameInspectResponse(
            frame_id=req.frame_id,
            camera_id=req.camera_id,
            predicted_class=VISION_CLASSES[pred_idx],
            confidence=round(conf, 4),
            width=rgb_img.width,
            height=rgb_img.height,
            exif_transposed=exif_changed,
            stage_ms=stage_ms,
            trace_id=trace_hex,
        )

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(content=generate_latest(registry), media_type="text/plain; version=0.0.4")

    return app, registry, exporter


def make_exif_rotated_jpeg(width: int = 80, height: int = 48) -> bytes:
    """Create a JPEG with EXIF Orientation=6 (90° CW) so ImageOps.exif_transpose swaps dims."""
    img = Image.new("RGB", (width, height), color=(40, 140, 220))
    exif = Image.Exif()
    exif[274] = 6  # Rotate 90 CW -> transposed dimensions become (height, width) = (48, 80)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    return buf.getvalue()


async def _exercise_vision_asgi_service(
    frames: list[EncodedVideoFrame],
    model: CompactStreamVisionNet,
    drop_oldest_drops: int,
) -> dict[str, Any]:
    """Exercise all FastAPI ASGI routes offline via httpx.ASGITransport."""
    app, _, exporter = create_vision_service(model=model)
    app.state.frames_dropped_counter.labels(policy="drop_oldest").inc(drop_oldest_drops)
    app.state.queue_depth_gauge.set(2.0)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://vision.local") as client:
        r_health = await client.get("/healthz")
        r_ready = await client.get("/readyz")

        responses: list[dict[str, Any]] = []
        for pkt in frames[:4]:
            payload = {
                "frame_id": pkt.frame_id,
                "camera_id": "cam-line-01",
                "image_b64": base64.b64encode(pkt.jpeg_bytes).decode("ascii"),
            }
            resp = await client.post("/v1/frame/inspect", json=payload)
            responses.append({"status": resp.status_code, "body": resp.json()})

        # EXIF orientation test (80x48 with Orientation=6 -> transposed 48x80)
        exif_bytes = make_exif_rotated_jpeg(width=80, height=48)
        r_exif = await client.post(
            "/v1/frame/inspect",
            json={
                "frame_id": 99,
                "camera_id": "cam-mobile-02",
                "image_b64": base64.b64encode(exif_bytes).decode("ascii"),
            },
        )
        # Invalid payload rejection test (HTTP 400)
        r_bad = await client.post(
            "/v1/frame/inspect",
            json={"frame_id": 100, "camera_id": "cam-bad", "image_b64": "not-valid-base64!!!"},
        )
        r_metrics = await client.get("/metrics")

    spans = exporter.get_finished_spans()
    span_names = [s.name for s in spans]
    # Extract waterfall durations (ms) for the first completed trace
    stage_waterfall_ms: dict[str, float] = {}
    for stage_name in ("vision.decode", "vision.preprocess", "vision.infer", "vision.postprocess"):
        matching = [
            (s.end_time - s.start_time) / 1e6
            for s in spans
            if s.name == stage_name and s.end_time is not None and s.start_time is not None
        ]
        stage_waterfall_ms[stage_name] = round(sum(matching) / max(1, len(matching)), 4)

    return {
        "healthz_status": r_health.status_code,
        "readyz_status": r_ready.status_code,
        "readyz_body": r_ready.json(),
        "inspect_statuses": [r["status"] for r in responses],
        "sample_response": responses[0]["body"],
        "exif_response": r_exif.json(),
        "invalid_payload_status": r_bad.status_code,
        "metrics_status": r_metrics.status_code,
        "metrics_text": r_metrics.text,
        "otel_span_count": len(spans),
        "otel_unique_span_names": sorted(set(span_names)),
        "otel_stage_waterfall_ms": stage_waterfall_ms,
    }


def _run_coro_sync(coro: Any) -> Any:
    """Execute an async coroutine safely from either sync scripts or running Jupyter event loops."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def run_video_pipeline_lab(config: VideoPipelineConfig | None = None) -> dict[str, Any]:
    """Run complete backpressure comparison + FPS sweep + FastAPI ASGI/Prometheus/OTel verification."""
    cfg = config or VideoPipelineConfig()
    n_frames = 24 if cfg.fast else cfg.num_frames
    set_deterministic_seed(cfg.seed)

    model = CompactStreamVisionNet(num_classes=len(VISION_CLASSES)).eval()
    frames = synthesize_cv2_video_stream(
        num_frames=n_frames,
        frame_size=cfg.frame_size,
        camera_fps=cfg.camera_fps,
        seed=cfg.seed,
    )

    unbounded = run_video_queue_policy(
        frames, model, policy="unbounded_fifo", max_queue_size=None, worker_process_ms=cfg.worker_process_ms
    )
    drop_oldest = run_video_queue_policy(
        frames, model, policy="drop_oldest", max_queue_size=cfg.ring_capacity, worker_process_ms=cfg.worker_process_ms
    )
    drop_newest = run_video_queue_policy(
        frames, model, policy="drop_newest", max_queue_size=cfg.ring_capacity, worker_process_ms=cfg.worker_process_ms
    )
    fps_sweep = sweep_incoming_fps_backpressure(
        model, worker_process_ms=cfg.worker_process_ms, seed=cfg.seed
    )
    service_report = _run_coro_sync(
        _exercise_vision_asgi_service(frames, model, drop_oldest_drops=int(drop_oldest["dropped"]))
    )

    return {
        "policies": {
            "unbounded_fifo": unbounded,
            "drop_oldest": drop_oldest,
            "drop_newest": drop_newest,
        },
        "fps_sweep": fps_sweep,
        "asgi_service": service_report,
    }


def render_diagnostic_figure(report: dict[str, Any], out_path: Path | None = None) -> plt.Figure:
    """Create 3-panel diagnostic PNG: Backpressure Lag Curve, OTel Waterfall, FPS vs Drop Rate."""
    pol = report["policies"]
    svc = report["asgi_service"]
    sweep = report["fps_sweep"]

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.5), dpi=130)
    fig.patch.set_facecolor("#ffffff")

    # Panel 1: End-to-End Frame Lag Curve
    ax0 = axes[0]
    ax0.plot(pol["unbounded_fifo"]["processed_ids"], pol["unbounded_fifo"]["lags_series"], color="#dc2626", linewidth=2.0, label="Unbounded FIFO (OOM/Lag)")
    ax0.plot(pol["drop_newest"]["processed_ids"], pol["drop_newest"]["lags_series"], color="#d97706", linewidth=1.9, linestyle="--", label="Bounded Drop-Newest")
    ax0.plot(pol["drop_oldest"]["processed_ids"], pol["drop_oldest"]["lags_series"], color="#059669", linewidth=2.2, label="Bounded Drop-Oldest (Fresh)")
    ax0.set_xlabel("Frame ID", fontsize=9)
    ax0.set_ylabel("End-to-End Lag (ms)", fontsize=9)
    ax0.set_title("Ring-Buffer Backpressure: Freshness vs Lag", fontsize=10.2, fontweight="bold")
    ax0.grid(alpha=0.3)
    ax0.legend(frameon=False, fontsize=8)

    # Panel 2: OpenTelemetry Per-Stage Span Waterfall
    ax1 = axes[1]
    wf = svc["otel_stage_waterfall_ms"]
    stages = ["vision.decode", "vision.preprocess", "vision.infer", "vision.postprocess"]
    durations = [wf.get(st, 0.0) for st in stages]
    starts = np.cumsum([0.0] + durations[:-1])
    y_pos = np.arange(len(stages))
    colors = ["#0284c7", "#7c3aed", "#059669", "#ea580c"]
    ax1.barh(y_pos, durations, left=starts, color=colors, height=0.55)
    for y_i, s_i, d_i in zip(y_pos, starts, durations, strict=True):
        ax1.text(s_i + d_i + max(0.05, sum(durations) * 0.02), y_i, f"{d_i:.2f} ms", va="center", fontsize=8.5)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([s.replace("vision.", "") for s in stages], fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel("Elapsed Trace Timeline (ms)", fontsize=9)
    ax1.set_title(f"OpenTelemetry Span Waterfall ({svc['otel_span_count']} spans)", fontsize=10, fontweight="bold")
    ax1.grid(axis="x", alpha=0.3)

    # Panel 3: Effective Throughput & Drop Rate vs Incoming FPS
    ax2 = axes[2]
    in_fps = [r["incoming_fps"] for r in sweep]
    eff_fps = [r["effective_fps"] for r in sweep]
    drop_pct = [r["drop_rate_pct"] for r in sweep]
    ax2.plot(in_fps, eff_fps, marker="o", color="#2563eb", linewidth=2.0, label="Effective FPS")
    ax2.set_xlabel("Incoming Camera FPS", fontsize=9)
    ax2.set_ylabel("Effective Throughput (FPS)", color="#2563eb", fontsize=9)
    ax2.grid(alpha=0.3)
    ax2_r = ax2.twinx()
    ax2_r.plot(in_fps, drop_pct, marker="s", color="#dc2626", linestyle="--", linewidth=1.8, label="Drop Rate (%)")
    ax2_r.set_ylabel("Frame Drop Rate (%)", color="#dc2626", fontsize=9)
    ax2.set_title("Saturation: Throughput & Drop Rate vs FPS", fontsize=10, fontweight="bold")

    fig.suptitle("Video Pipeline Deployment: Bounded Backpressure, FastAPI ASGI & Telemetry", fontsize=11.8, fontweight="bold")
    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, format="png", dpi=130)
    return fig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Track 06 / Station 18 Video Pipeline & ASGI Telemetry Lab")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--out", type=Path, default=None, help="Optional PNG output path")
    args = parser.parse_args(argv)

    cfg = VideoPipelineConfig(seed=args.seed, fast=args.fast)
    report = run_video_pipeline_lab(cfg)
    pol = report["policies"]
    svc = report["asgi_service"]

    for name in ("unbounded_fifo", "drop_oldest", "drop_newest"):
        p = pol[name]
        print(
            f"Policy={name:14s} | processed={p['processed']:2d}/{p['produced']} | dropped={p['dropped']:2d} | "
            f"max_depth={p['max_queue_depth']:2d} | p95_lag={p['p95_e2e_lag_ms']:6.2f}ms | "
            f"fresh_gap={p['mean_freshness_gap_frames']:.2f}"
        )
    print(
        f"FastAPI ASGI: /healthz={svc['healthz_status']} | /readyz={svc['readyz_status']} | "
        f"EXIF(80x48->transposed)={svc['exif_response']['width']}x{svc['exif_response']['height']} | "
        f"OTel spans={svc['otel_span_count']} | Prometheus=/metrics({svc['metrics_status']})"
    )

    if args.out is not None:
        fig = render_diagnostic_figure(report, out_path=args.out)
        plt.close(fig)
        print(f"Saved diagnostic PNG -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
