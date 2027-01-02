"""Proof-of-build checkpoint tests for Track 06 / Station 18 (Video Backpressure, FastAPI & OTel)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import torch

cv2.setNumThreads(1)
torch.set_num_threads(1)


def test_cv2_frame_ring_buffer_backpressure_policies_and_freshness(
    sdc_t06_s18_report: dict[str, Any],
) -> None:
    """Verify drop_oldest caps queue depth & lag and beats drop_newest & unbounded FIFO on freshness."""
    pol = sdc_t06_s18_report["policies"]
    unb = pol["unbounded_fifo"]
    old = pol["drop_oldest"]
    new = pol["drop_newest"]

    assert unb["dropped"] == 0
    assert unb["max_queue_depth"] >= 8
    assert unb["p95_e2e_lag_ms"] > 250.0

    assert old["max_queue_depth"] <= 2
    assert old["dropped"] > 0
    assert old["p95_e2e_lag_ms"] < 100.0
    assert old["p95_e2e_lag_ms"] < new["p95_e2e_lag_ms"]
    assert old["mean_freshness_gap_frames"] < new["mean_freshness_gap_frames"]
    assert old["mean_freshness_gap_frames"] < unb["mean_freshness_gap_frames"]

    # Incoming FPS sweep shows drop rate rising strictly once camera exceeds worker throughput
    sweep = sdc_t06_s18_report["fps_sweep"]
    assert sweep[0]["drop_rate_pct"] == 0.0
    assert sweep[-1]["drop_rate_pct"] > 50.0


def test_fastapi_vision_asgi_exif_prometheus_and_otel_spans(
    sdc_t06_s18_report: dict[str, Any],
) -> None:
    """Verify offline FastAPI ASGI endpoints, Pillow EXIF transposition, Prometheus metrics, and OTel spans."""
    svc = sdc_t06_s18_report["asgi_service"]
    assert svc["healthz_status"] == 200
    assert svc["readyz_status"] == 200
    assert svc["readyz_body"]["ready"] is True
    assert svc["inspect_statuses"] == [200, 200, 200, 200]
    assert svc["invalid_payload_status"] == 400

    # EXIF Orientation=6 JPEG (80x48) must transpose cleanly to 48x80
    exif_resp = svc["exif_response"]
    assert exif_resp["exif_transposed"] is True
    assert exif_resp["width"] == 48
    assert exif_resp["height"] == 80
    assert len(exif_resp["trace_id"]) == 32

    # Isolated Prometheus metrics text contains frame counters & latency histogram
    assert svc["metrics_status"] == 200
    metrics_txt = svc["metrics_text"]
    assert "vision_frames_processed_total" in metrics_txt
    assert "vision_frames_dropped_total" in metrics_txt
    assert "vision_stage_latency_seconds_bucket" in metrics_txt

    # OpenTelemetry InMemorySpanExporter recorded all 4 pipeline stages
    assert svc["otel_span_count"] >= 20
    for expected_span in ("vision.decode", "vision.preprocess", "vision.infer", "vision.postprocess"):
        assert expected_span in svc["otel_unique_span_names"]


def test_diagnostic_figure_export_produces_valid_png(
    sdc_t06_s18_mod: Any,
    sdc_t06_s18_report: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Verify 3-panel diagnostic PNG renders cleanly from cached report."""
    out_png = tmp_path / "s18_video_pipeline.png"
    fig = sdc_t06_s18_mod.render_diagnostic_figure(sdc_t06_s18_report, out_path=out_png)
    plt.close(fig)
    raw = out_png.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(raw) > 10_000
