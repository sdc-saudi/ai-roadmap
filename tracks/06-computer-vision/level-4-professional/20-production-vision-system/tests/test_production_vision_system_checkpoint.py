"""Proof-of-Build tests for Track 06 / Station 20 — Production Vision System."""

from __future__ import annotations

import asyncio
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")

import cv2
import pytest
import torch

cv2.setNumThreads(1)
torch.set_num_threads(1)

STATION_DIR = Path(__file__).resolve().parent.parent
MODULE_PATH = STATION_DIR / "examples" / "production_vision_system.py"


@pytest.fixture(scope="module")
def s20_mod() -> Any:
    spec = importlib.util.spec_from_file_location("sdc_t06_s20_prod_vision", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def s20_report(s20_mod: Any) -> dict[str, Any]:
    cfg = s20_mod.ProductionVisionConfig(seed=42, fast=True)
    return s20_mod.run_production_vision_lab(cfg)


def test_onnx_parity_and_sahi_small_object_recall_gain(s20_report: dict[str, Any]) -> None:
    """Verify GroupNorm PyTorch -> ONNX Runtime parity (<1e-4) and SAHI batched_nms recall gain."""
    assert s20_report["onnx_max_abs_diff"] < 1e-4
    assert s20_report["sahi_small_object_recall"] >= 0.85
    assert s20_report["sahi_small_object_recall"] > s20_report["naive_downscale_recall"] + 0.25
    assert s20_report["release_status"] == "APPROVED"


def test_fastapi_asgi_exif_pdpl_drift_otel_and_prometheus(s20_report: dict[str, Any]) -> None:
    """Verify FastAPI ASGI endpoints, EXIF transpose, PDPL redaction, Laplacian/PSI drift, OTel & Prometheus."""
    asgi = s20_report["asgi"]
    assert asgi["healthz_status"] == 200
    assert asgi["readyz_status"] == 200
    assert asgi["readyz_body"]["ready"] is True
    assert asgi["invalid_status"] == 400
    assert asgi["metrics_status"] == 200

    # EXIF Orientation=6 (90 CW) swaps 128x96 -> 96x128
    exif_resp = asgi["exif_response"]
    assert exif_resp["exif_transposed"] is True
    assert exif_resp["width"] == 96 and exif_resp["height"] == 128

    # Nominal vs Defocus Blur vs Low-Light PSI Drift frames
    by_cond: dict[str, list[dict[str, Any]]] = {"nominal": [], "defocus_blur": [], "low_light_drift": []}
    for rep in asgi["frame_reports"]:
        by_cond[rep["condition"]].append(rep)

    assert all(r["drift_alert"] is False for r in by_cond["nominal"])
    assert all(r["pdpl_redacted_regions"] >= 2 for r in by_cond["nominal"])
    assert all(r["drift_alert"] is True and r["laplacian_variance"] < 35.0 for r in by_cond["defocus_blur"])
    assert all(r["drift_alert"] is True and r["illumination_psi"] >= 0.25 for r in by_cond["low_light_drift"])

    # OpenTelemetry spans & Prometheus metrics exposition
    expected_spans = {
        "vision.inspect",
        "vision.exif_ingest",
        "vision.sahi_onnx_nms",
        "vision.pdpl_redact",
        "vision.drift_monitor",
    }
    assert expected_spans.issubset(set(asgi["otel_unique_spans"]))
    assert asgi["otel_span_count"] >= 35
    metrics_txt = asgi["metrics_text"]
    assert "vision_inspect_requests_total" in metrics_txt
    assert "vision_pdpl_redactions_total" in metrics_txt
    assert "vision_visual_drift_alerts_total" in metrics_txt


def test_run_coro_sync_inside_running_event_loop_and_diagnostic_png(
    s20_mod: Any,
    s20_report: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Verify _run_coro_sync works cleanly inside a running asyncio loop (Jupyter/nbclient) and saves PNG."""

    async def _sample_async_add(a: int, b: int) -> int:
        await asyncio.sleep(0)
        return a + b

    async def _outer_running_loop() -> int:
        return int(s20_mod._run_coro_sync(_sample_async_add(19, 23)))

    assert asyncio.run(_outer_running_loop()) == 42

    out_png = tmp_path / "s20_diag.png"
    fig = s20_mod.render_diagnostic_figure(s20_report, out_path=out_png)
    import matplotlib.pyplot as plt

    plt.close(fig)
    assert out_png.is_file() and out_png.stat().st_size > 15_000
