"""End-to-end Proof-of-Build acceptance tests for Track 06 Level 4 Graduation Capstone."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import cv2
import httpx
import torch

cv2.setNumThreads(1)
torch.set_num_threads(1)


def test_safetensors_sha256_onnx_parity_and_sahi_batched_nms_recall(
    sdc_t06_p4_bundle: tuple[Any, Any],
) -> None:
    """Verify SafeTensors SHA-256 (<1e-6 parity), ONNX Runtime (<1e-4 parity), and SAHI recall boost."""
    report, _ = sdc_t06_p4_bundle
    cp = report.checkpoint_parity

    assert re.fullmatch(r"[0-9a-f]{64}", cp.safetensors_sha256)
    assert re.fullmatch(r"[0-9a-f]{64}", cp.onnx_sha256)
    assert cp.safetensors_bytes > 500
    assert cp.onnx_bytes > 500
    assert cp.safetensors_reload_max_diff < 1e-6
    assert cp.onnx_ort_max_diff < 1e-4
    assert cp.sahi_small_object_recall >= 0.85
    assert cp.sahi_small_object_recall > cp.naive_downscale_recall + 0.25


def test_pdpl_irreversible_redaction_drift_monitor_and_c2pa_provenance(
    sdc_t06_p4_bundle: tuple[Any, Any],
) -> None:
    """Verify automated OpenCV PDPL redaction, Laplacian/PSI drift alerts, and C2PA tamper rejection."""
    report, _ = sdc_t06_p4_bundle
    pd = report.privacy_and_drift

    assert pd.nominal_min_pdpl_redactions >= 2
    assert pd.naive_8x8_reid_leak_ncc > 0.70
    assert pd.irreversible_mask_reid_ncc < 0.35
    assert pd.clean_drift_alerts == 0
    assert pd.defocus_blur_detected is True
    assert pd.low_light_psi_detected is True
    assert pd.c2pa_valid_verified is True
    assert pd.c2pa_tamper_rejected is True


def test_ring_buffer_backpressure_fastapi_asgi_otel_and_prometheus(
    sdc_t06_p4_pkg: Any,
    sdc_t06_p4_bundle: tuple[Any, Any],
) -> None:
    """Verify drop_oldest ring-buffer backpressure, FastAPI ASGI routes, OTel spans & isolated Prometheus."""
    report, ctx = sdc_t06_p4_bundle
    bp = report.backpressure
    tel = report.telemetry

    assert bp.ring_capacity == 2
    assert bp.max_observed_depth <= 2
    assert bp.dropped_oldest_count >= 5
    assert bp.bounded_p95_lag_ms < bp.unbounded_p95_lag_ms
    assert bp.freshness_lag_reduction_ms > 150.0

    assert tel.healthz_status == 200
    assert tel.readyz_status == 200
    assert tel.exif_transposed_dimensions == [96, 128]
    assert tel.invalid_payload_status == 400
    assert tel.metrics_status == 200
    assert tel.otel_span_count >= 35
    assert tel.zero_pii_in_otel_spans is True
    assert tel.prometheus_series_verified is True

    # Direct ASGI schema check (extra="forbid" -> 422) via sync runner
    app, _, _ = sdc_t06_p4_pkg.create_platform_app(ctx)

    async def _probe_ready_and_422() -> tuple[int, int]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r_ready = await client.get("/readyz")
            r_422 = await client.post(
                "/v1/inspect",
                json={"frame_id": 1, "camera_id": "cam", "image_b64": "AAAAAAAAAAAAAAAA", "extra_bad": True},
            )
            return r_ready.status_code, r_422.status_code

    from sdc_t06_p4_vision_platform.app import _run_coro_sync

    st_ready, st_422 = _run_coro_sync(_probe_ready_and_422())
    assert st_ready == 200 and st_422 == 422


def test_cli_pydantic_json_release_gate_exit_zero_and_one(
    sdc_t06_p4_pkg: Any,
    tmp_path: Path,
) -> None:
    """Verify CLI writes Pydantic v2 JSON and exits 0 on pass and 1 when strict threshold fails."""
    pass_json = tmp_path / "p4_pass.json"
    fail_json = tmp_path / "p4_fail.json"

    rc_pass = sdc_t06_p4_pkg.main(
        [
            "--seed",
            "42",
            "--train-steps",
            "18",
            "--artifact-dir",
            str(tmp_path / "art_ok"),
            "--out-json",
            str(pass_json),
        ]
    )
    rc_fail = sdc_t06_p4_pkg.main(
        [
            "--seed",
            "42",
            "--train-steps",
            "18",
            "--min-sahi-recall",
            "1.05",
            "--artifact-dir",
            str(tmp_path / "art_fail"),
            "--out-json",
            str(fail_json),
        ]
    )

    assert rc_pass == 0
    assert rc_fail == 1
    assert json.loads(pass_json.read_text(encoding="utf-8"))["status"] == "APPROVED"
    fail_data = json.loads(fail_json.read_text(encoding="utf-8"))
    assert fail_data["status"] == "BLOCKED"
    assert any("sahi_recall_below_gate" in msg for msg in fail_data["gate_failures"])


def test_production_dockerfile_and_pyproject_cpu_headless_hardening() -> None:
    """Verify multi-stage uv CPU Dockerfile, opencv-python-headless (zero GUI/CUDA), UID 10001, /readyz."""
    project_dir = Path(__file__).resolve().parent.parent
    df_path = project_dir / "starter" / "Dockerfile"
    pyproject_path = project_dir / "starter" / "pyproject.toml"
    assert df_path.is_file() and pyproject_path.is_file()
    assert not (project_dir / "starter" / "realtime_vision_app.py").exists()

    df = df_path.read_text(encoding="utf-8")
    pyproject = pyproject_path.read_text(encoding="utf-8")

    # Multi-stage uv + CPU PyTorch index + non-root UID 10001 + /readyz HTTP HEALTHCHECK + uvicorn factory
    assert "ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder" in df
    assert "FROM python:3.12-slim-bookworm AS runtime" in df
    assert "https://download.pytorch.org/whl/cpu" in df
    assert "USER 10001:10001" in df
    assert "HEALTHCHECK" in df and "/readyz" in df
    assert "uvicorn" in df and "sdc_t06_p4_vision_platform.app:create_default_app" in df and "--factory" in df
    assert "print('ok')" not in df and 'print("ok")' not in df
    assert "cuda" not in df.lower().split("#")[0]  # zero CUDA runtime dependencies

    # Headless OpenCV only — zero GUI opencv-python or CUDA packages
    assert "opencv-python-headless" in pyproject
    assert re.search(r'"opencv-python[><= ]', pyproject) is None
    assert "nvidia-" not in pyproject and "cuda" not in pyproject.lower()
