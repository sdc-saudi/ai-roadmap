"""Strict Pydantic v2 contracts for Track 06 Level 4 Production Vision Platform."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class DetectedObjectSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    class_id: int = Field(ge=0)
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    box: list[float] = Field(min_length=4, max_length=4)


class C2paProvenanceReceipt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_generator: str
    weights_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    redacted_frame_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    manifest_hmac_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    verified: bool


class VisionInspectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    frame_id: int = Field(ge=0)
    camera_id: str = Field(min_length=2, max_length=64)
    arrival_ms: float = Field(default=0.0, ge=0.0)
    image_b64: str = Field(min_length=16)


class VisionInspectResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    frame_id: int
    camera_id: str
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    exif_transposed: bool
    detections: list[DetectedObjectSchema]
    pdpl_redacted_regions: int = Field(ge=0)
    laplacian_variance: float = Field(ge=0.0)
    illumination_psi: float = Field(ge=0.0)
    blur_alert: bool
    illumination_drift_alert: bool
    drift_alert: bool
    c2pa_receipt: C2paProvenanceReceipt
    stage_ms: dict[str, float]
    trace_id: str = Field(min_length=16)


class ModelCheckpointParityReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    safetensors_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    onnx_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    safetensors_bytes: int = Field(ge=100)
    onnx_bytes: int = Field(ge=100)
    safetensors_reload_max_diff: float = Field(ge=0.0)
    onnx_ort_max_diff: float = Field(ge=0.0)
    sahi_small_object_recall: float = Field(ge=0.0, le=1.0)
    naive_downscale_recall: float = Field(ge=0.0, le=1.0)
    sahi_recall_gain: float


class PrivacyAndDriftAuditSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    nominal_min_pdpl_redactions: int = Field(ge=0)
    naive_8x8_reid_leak_ncc: float = Field(ge=-1.0, le=1.0)
    irreversible_mask_reid_ncc: float = Field(ge=-1.0, le=1.0)
    clean_drift_alerts: int = Field(ge=0)
    defocus_blur_detected: bool
    low_light_psi_detected: bool
    c2pa_valid_verified: bool
    c2pa_tamper_rejected: bool


class RingBufferBackpressureSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ring_capacity: int = Field(ge=1)
    total_produced: int = Field(ge=1)
    processed_count: int = Field(ge=1)
    dropped_oldest_count: int = Field(ge=0)
    max_observed_depth: int = Field(ge=1)
    bounded_p95_lag_ms: float = Field(ge=0.0)
    unbounded_p95_lag_ms: float = Field(ge=0.0)
    freshness_lag_reduction_ms: float


class TelemetrySloSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    healthz_status: int
    readyz_status: int
    exif_transposed_dimensions: list[int] = Field(min_length=2, max_length=2)
    invalid_payload_status: int
    metrics_status: int
    otel_span_count: int = Field(ge=1)
    zero_pii_in_otel_spans: bool
    prometheus_series_verified: bool


class VisionPlatformReleaseReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["APPROVED", "BLOCKED"]
    exit_code: Literal[0, 1]
    checkpoint_parity: ModelCheckpointParityReport
    privacy_and_drift: PrivacyAndDriftAuditSummary
    backpressure: RingBufferBackpressureSummary
    telemetry: TelemetrySloSummary
    gate_failures: list[str]
