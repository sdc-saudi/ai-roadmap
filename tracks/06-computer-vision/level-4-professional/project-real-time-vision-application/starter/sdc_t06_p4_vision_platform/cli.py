"""End-to-end Production Computer Vision Platform Release Gate & CLI (`exit 0` / `exit 1`)."""

from __future__ import annotations

import argparse
import base64
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np

from .app import (
    PlatformRuntimeContext,
    _run_coro_sync,
    create_platform_app,
    simulate_stream_backpressure,
)
from .inference import (
    Box,
    checkpoint_safetensors_and_export_onnx,
    compute_scene_recall,
    draw_industrial_target,
    encode_rgb_jpeg,
    infer_naive_downscale_onnx,
    infer_sahi_tiled_onnx,
    set_platform_seed,
    train_platform_detector,
)
from .privacy_drift import (
    compare_depixelation_ncc,
    compute_reference_luminance_hist,
    draw_pii_face_and_plate,
    redact_pdpl_irreversible,
    sign_c2pa_provenance_receipt,
    verify_c2pa_provenance_receipt,
)
from .schemas import (
    ModelCheckpointParityReport,
    PrivacyAndDriftAuditSummary,
    TelemetrySloSummary,
    VisionPlatformReleaseReport,
)


@dataclass(frozen=True)
class PlatformEvalConfig:
    seed: int = 42
    scene_size: int = 160
    tile_size: int = 64
    tile_overlap: float = 0.25
    train_steps: int = 20
    ring_capacity: int = 2
    min_sahi_recall: float = 0.85
    max_safetensors_diff: float = 1e-6
    max_onnx_diff: float = 1e-4
    min_pdpl_per_nominal: int = 2


@dataclass(frozen=True)
class SyntheticPlatformFrame:
    frame_id: int
    condition: str
    rgb: np.ndarray
    jpeg_bytes: bytes
    gt_targets: list[tuple[int, Box]]


def synthesize_platform_validation_stream(
    scene_size: int = 160,
    seed: int = 42,
) -> list[SyntheticPlatformFrame]:
    """Synthesize 6 multi-object 160x160 industrial scenes (3 nominal, 1 defocus blur, 2 low-light drift)."""
    rng = np.random.default_rng(seed)
    conditions = ("nominal", "nominal", "nominal", "defocus_blur", "low_light_drift", "low_light_drift")
    frames: list[SyntheticPlatformFrame] = []

    for idx, cond in enumerate(conditions):
        canvas = np.full((scene_size, scene_size, 3), (46, 52, 62), dtype=np.uint8)
        cv2.line(canvas, (10, 82), (scene_size - 10, 82), (62, 70, 82), thickness=1)

        coords = [
            (0, 20 + ((idx * 2) % 3) * 8, 28 + (idx % 3) * 8),
            (1, 52 + (idx % 3) * 8, 52 + ((idx * 2) % 3) * 8),
            (0, 116 + (idx % 3) * 8, 108 + ((idx * 2) % 2) * 8),
        ]
        gt: list[tuple[int, Box]] = []
        for cid, cx, cy in coords:
            gt.append((cid, draw_industrial_target(canvas, cid, cx, cy)))

        draw_pii_face_and_plate(
            canvas,
            fx=116 - (idx % 3) * 4,
            fy=16 + (idx % 2) * 4,
            px=16 + (idx % 3) * 6,
            py=126 + (idx % 2) * 4,
        )

        noisy = np.clip(canvas.astype(np.float32) + rng.normal(0.0, 2.5, size=canvas.shape), 0, 255).astype(np.uint8)
        if cond == "defocus_blur":
            noisy = cv2.GaussianBlur(noisy, (15, 15), sigmaX=5.2)
        elif cond == "low_light_drift":
            noisy = np.clip(noisy.astype(np.float32) * 0.28 + 6.0, 0, 255).astype(np.uint8)

        frames.append(
            SyntheticPlatformFrame(
                frame_id=idx,
                condition=cond,
                rgb=noisy,
                jpeg_bytes=encode_rgb_jpeg(noisy, quality=92),
                gt_targets=gt,
            )
        )
    return frames


async def _exercise_platform_asgi(
    ctx: PlatformRuntimeContext,
    stream: list[SyntheticPlatformFrame],
    dropped_frames: int,
) -> dict[str, Any]:
    app, _, exporter = create_platform_app(ctx)
    app.state.drop_counter.inc(dropped_frames)

    transport = httpx.ASGITransport(app=app)
    inspect_bodies: list[dict[str, Any]] = []
    sent_b64_prefixes: list[str] = []

    async with httpx.AsyncClient(transport=transport, base_url="http://vision-platform.local") as client:
        r_health = await client.get("/healthz")
        r_ready = await client.get("/readyz")

        for pkt in stream:
            b64_str = base64.b64encode(pkt.jpeg_bytes).decode("ascii")
            sent_b64_prefixes.append(b64_str[:24])
            resp = await client.post(
                "/v1/inspect",
                json={
                    "frame_id": pkt.frame_id,
                    "camera_id": "plant-cam-01",
                    "arrival_ms": float(pkt.frame_id * 20.0),
                    "image_b64": b64_str,
                },
            )
            data = resp.json()
            data["condition"] = pkt.condition
            inspect_bodies.append(data)

        # EXIF Orientation=6 (90 CW) on 128x96 image -> transposed 96x128
        rect_img = np.full((96, 128, 3), (46, 52, 62), dtype=np.uint8)
        exif_jpg = encode_rgb_jpeg(rect_img, exif_orientation=6)
        r_exif = await client.post(
            "/v1/inspect",
            json={
                "frame_id": 88,
                "camera_id": "handheld-cam-02",
                "arrival_ms": 250.0,
                "image_b64": base64.b64encode(exif_jpg).decode("ascii"),
            },
        )
        # Corrupt base64 -> HTTP 400; extra illegal schema field -> HTTP 422
        r_bad400 = await client.post(
            "/v1/inspect",
            json={"frame_id": 89, "camera_id": "bad-cam", "image_b64": "not-valid-base64***"},
        )
        r_bad422 = await client.post(
            "/v1/inspect",
            json={"frame_id": 90, "camera_id": "bad-cam", "image_b64": "AAAAAAAAAAAAAAAA", "illegal_extra": 1},
        )
        r_metrics = await client.get("/metrics")

    spans = exporter.get_finished_spans()
    # Verify zero raw base64 / pixel PII leaked into any OTel span attribute
    zero_pii_spans = True
    for sp in spans:
        attrs_blob = str(dict(sp.attributes or {}))
        if any(pref in attrs_blob for pref in sent_b64_prefixes):
            zero_pii_spans = False
            break

    return {
        "healthz_status": r_health.status_code,
        "readyz_status": r_ready.status_code,
        "inspect_bodies": inspect_bodies,
        "exif_body": r_exif.json(),
        "bad400_status": r_bad400.status_code,
        "bad422_status": r_bad422.status_code,
        "metrics_status": r_metrics.status_code,
        "metrics_text": r_metrics.text,
        "otel_span_count": len(spans),
        "otel_span_names": sorted({s.name for s in spans}),
        "zero_pii_spans": zero_pii_spans,
    }


def run_platform_release_evaluation(
    cfg: PlatformEvalConfig | None = None,
    artifact_dir: Path | None = None,
) -> tuple[VisionPlatformReleaseReport, PlatformRuntimeContext]:
    """Execute complete L4 capstone verification across SafeTensors, ONNX SAHI, PDPL, C2PA, Drift & ASGI."""
    conf = cfg or PlatformEvalConfig()
    set_platform_seed(conf.seed)

    own_tmp = artifact_dir is None
    work_dir = Path(tempfile.mkdtemp(prefix="sdc_t06_p4_eval_")) if own_tmp else Path(artifact_dir)  # type: ignore[arg-type]
    work_dir.mkdir(parents=True, exist_ok=True)

    model = train_platform_detector(tile_size=conf.tile_size, steps=conf.train_steps, seed=conf.seed)
    exported = checkpoint_safetensors_and_export_onnx(model, work_dir, tile_size=conf.tile_size, seed=conf.seed)

    stream = synthesize_platform_validation_stream(scene_size=conf.scene_size, seed=conf.seed)
    nominal_frames = [f for f in stream if f.condition == "nominal"]
    ref_hist = compute_reference_luminance_hist([f.rgb for f in nominal_frames])

    sahi_recalls = [
        compute_scene_recall(
            infer_sahi_tiled_onnx(f.rgb, exported.ort_session, tile_size=conf.tile_size, overlap=conf.tile_overlap),
            f.gt_targets,
        )
        for f in nominal_frames
    ]
    naive_recalls = [
        compute_scene_recall(
            infer_naive_downscale_onnx(f.rgb, exported.ort_session, tile_size=conf.tile_size),
            f.gt_targets,
        )
        for f in nominal_frames
    ]
    mean_sahi = round(float(np.mean(sahi_recalls)), 4)
    mean_naive = round(float(np.mean(naive_recalls)), 4)

    # Privacy irreversibility + C2PA tamper check
    face_roi = nominal_frames[0].rgb[16:42, 116:142]
    ncc_8x8, ncc_irrev = compare_depixelation_ncc(face_roi, seed=conf.seed)
    redacted_sample, _ = redact_pdpl_irreversible(nominal_frames[0].rgb, seed=conf.seed)
    c2pa_rec = sign_c2pa_provenance_receipt(redacted_sample, weights_sha256=exported.safetensors_sha256)
    c2pa_valid = verify_c2pa_provenance_receipt(redacted_sample, c2pa_rec)
    tampered_frame = redacted_sample.copy()
    tampered_frame[0, 0, 0] = np.uint8((int(tampered_frame[0, 0, 0]) + 17) % 256)
    c2pa_tamper_rejected = not verify_c2pa_provenance_receipt(tampered_frame, c2pa_rec)

    # Bounded drop-oldest ring-buffer backpressure simulation
    bp_summary = simulate_stream_backpressure(
        num_frames=24, camera_fps=50.0, worker_ms=32.0, ring_capacity=conf.ring_capacity
    )

    ctx = PlatformRuntimeContext(
        ort_session=exported.ort_session,
        weights_sha256=exported.safetensors_sha256,
        ref_hist=ref_hist,
        tile_size=conf.tile_size,
        tile_overlap=conf.tile_overlap,
        ring_capacity=conf.ring_capacity,
        seed=conf.seed,
    )
    asgi = _run_coro_sync(_exercise_platform_asgi(ctx, stream, dropped_frames=bp_summary.dropped_oldest_count))

    nom_bodies = [b for b in asgi["inspect_bodies"] if b["condition"] == "nominal"]
    blur_bodies = [b for b in asgi["inspect_bodies"] if b["condition"] == "defocus_blur"]
    psi_bodies = [b for b in asgi["inspect_bodies"] if b["condition"] == "low_light_drift"]

    min_pdpl = min((int(b["pdpl_redacted_regions"]) for b in nom_bodies), default=0)
    clean_alerts = sum(1 for b in nom_bodies if b["drift_alert"])
    blur_ok = all(bool(b["blur_alert"]) for b in blur_bodies)
    psi_ok = all(bool(b["illumination_drift_alert"]) for b in psi_bodies)

    m_txt = asgi["metrics_text"]
    prom_ok = all(
        series in m_txt
        for series in (
            "platform_inspect_requests_total",
            "platform_ring_dropped_frames_total",
            "platform_pdpl_redactions_total",
            "platform_drift_alerts_total",
            "platform_stage_duration_seconds",
        )
    )

    failures: list[str] = []
    if exported.safetensors_reload_max_diff >= conf.max_safetensors_diff:
        failures.append(f"safetensors_parity_exceeded:{exported.safetensors_reload_max_diff:.2e}")
    if exported.onnx_ort_max_diff >= conf.max_onnx_diff:
        failures.append(f"onnx_parity_exceeded:{exported.onnx_ort_max_diff:.2e}")
    if mean_sahi < conf.min_sahi_recall:
        failures.append(f"sahi_recall_below_gate:{mean_sahi:.3f}<{conf.min_sahi_recall:.3f}")
    if mean_sahi <= mean_naive + 0.25:
        failures.append("sahi_did_not_outperform_naive_downscale")
    if min_pdpl < conf.min_pdpl_per_nominal:
        failures.append(f"pdpl_redactions_insufficient:{min_pdpl}<{conf.min_pdpl_per_nominal}")
    if ncc_irrev >= 0.35 or ncc_8x8 <= 0.70:
        failures.append("depixelation_irreversibility_contrast_invalid")
    if clean_alerts > 0 or not blur_ok or not psi_ok:
        failures.append("visual_drift_detector_misclassification")
    if not (c2pa_valid and c2pa_tamper_rejected):
        failures.append("c2pa_provenance_verification_failed")
    if bp_summary.bounded_p95_lag_ms >= bp_summary.unbounded_p95_lag_ms or bp_summary.dropped_oldest_count < 1:
        failures.append("ring_buffer_backpressure_failed")
    if not (
        asgi["healthz_status"] == 200
        and asgi["readyz_status"] == 200
        and asgi["bad400_status"] == 400
        and asgi["bad422_status"] == 422
        and asgi["exif_body"]["width"] == 96
        and asgi["exif_body"]["height"] == 128
        and asgi["zero_pii_spans"]
        and prom_ok
    ):
        failures.append("asgi_telemetry_or_exif_contract_failed")

    approved = len(failures) == 0
    report = VisionPlatformReleaseReport(
        status="APPROVED" if approved else "BLOCKED",
        exit_code=0 if approved else 1,
        checkpoint_parity=ModelCheckpointParityReport(
            safetensors_sha256=exported.safetensors_sha256,
            onnx_sha256=exported.onnx_sha256,
            safetensors_bytes=exported.safetensors_bytes,
            onnx_bytes=exported.onnx_bytes,
            safetensors_reload_max_diff=round(exported.safetensors_reload_max_diff, 9),
            onnx_ort_max_diff=round(exported.onnx_ort_max_diff, 8),
            sahi_small_object_recall=mean_sahi,
            naive_downscale_recall=mean_naive,
            sahi_recall_gain=round(mean_sahi - mean_naive, 4),
        ),
        privacy_and_drift=PrivacyAndDriftAuditSummary(
            nominal_min_pdpl_redactions=min_pdpl,
            naive_8x8_reid_leak_ncc=ncc_8x8,
            irreversible_mask_reid_ncc=ncc_irrev,
            clean_drift_alerts=clean_alerts,
            defocus_blur_detected=blur_ok,
            low_light_psi_detected=psi_ok,
            c2pa_valid_verified=c2pa_valid,
            c2pa_tamper_rejected=c2pa_tamper_rejected,
        ),
        backpressure=bp_summary,
        telemetry=TelemetrySloSummary(
            healthz_status=asgi["healthz_status"],
            readyz_status=asgi["readyz_status"],
            exif_transposed_dimensions=[int(asgi["exif_body"]["width"]), int(asgi["exif_body"]["height"])],
            invalid_payload_status=asgi["bad400_status"],
            metrics_status=asgi["metrics_status"],
            otel_span_count=asgi["otel_span_count"],
            zero_pii_in_otel_spans=asgi["zero_pii_spans"],
            prometheus_series_verified=prom_ok,
        ),
        gate_failures=failures,
    )
    return report, ctx


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Track 06 Level 4 Graduation Capstone — Production Vision Platform Release Gate"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-steps", type=int, default=20)
    parser.add_argument("--min-sahi-recall", type=float, default=0.85)
    parser.add_argument("--artifact-dir", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)

    cfg = PlatformEvalConfig(
        seed=args.seed,
        train_steps=args.train_steps,
        min_sahi_recall=args.min_sahi_recall,
    )
    report, _ = run_platform_release_evaluation(cfg, artifact_dir=args.artifact_dir)
    json_payload = report.model_dump_json(indent=2)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json_payload, encoding="utf-8")

    cp = report.checkpoint_parity
    bp = report.backpressure
    print(
        f"Vision Platform Release Gate: {report.status} (exit={report.exit_code}) | "
        f"SafeTensors diff={cp.safetensors_reload_max_diff:.2e} | ONNX diff={cp.onnx_ort_max_diff:.2e} | "
        f"SAHI recall={cp.sahi_small_object_recall:.2f} (vs naive={cp.naive_downscale_recall:.2f}) | "
        f"Ring p95 lag={bp.bounded_p95_lag_ms:.1f}ms (vs FIFO={bp.unbounded_p95_lag_ms:.1f}ms) | "
        f"OTel spans={report.telemetry.otel_span_count}"
    )
    if report.gate_failures:
        print("Gate Failures:", "; ".join(report.gate_failures))
    return int(report.exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
