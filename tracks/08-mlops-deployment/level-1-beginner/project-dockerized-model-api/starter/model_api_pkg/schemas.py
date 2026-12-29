"""Strict Pydantic v2 request/response, manifest, and container audit schemas."""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ArtifactManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_version: str
    onnx_filename: str
    sha256: str
    numeric_features: list[str]
    allowed_regions: list[str]
    opset_version: int
    training_seed: int
    eval_accuracy: float


class RiskFeatureRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    debt_ratio: float = Field(..., ge=0.0, le=1.5)
    late_payments: float = Field(..., ge=0.0, le=24.0)
    income_norm: float = Field(..., ge=-4.0, le=6.0)
    credit_utilization: float = Field(..., ge=0.0, le=1.0)
    region: str = Field(..., min_length=2, max_length=32)

    @field_validator("debt_ratio", "late_payments", "income_norm", "credit_utilization")
    @classmethod
    def check_finite_float(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Feature value must be finite (no NaN or Inf)")
        return float(value)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(..., min_length=1, max_length=64)
    instances: list[RiskFeatureRow] = Field(..., min_length=1, max_length=256)

    @field_validator("request_id")
    @classmethod
    def check_non_blank_request_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("request_id must not be blank")
        return cleaned


class PredictionItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: int
    risk_probability: float
    risk_tier: str


class PredictResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str
    model_version: str
    batch_size: int
    predictions: list[PredictionItem]
    inference_latency_ms: float


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str


class ReadinessResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str
    model_version: str
    artifact_sha256_prefix: str
    warmed_up: bool


class ParityReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_abs_diff: float
    allclose: bool
    label_agreement: float
    samples_checked: int


class ContainerAuditReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dockerfile_issues: list[str]
    dockerignore_issues: list[str]
    compose_issues: list[str]
    ok: bool
