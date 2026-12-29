"""Pydantic v2 contracts for Level 2 Capstone ML CI/CD & Progressive Delivery."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class PredictionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    debt_ratio: float = Field(..., ge=0.0, le=5.0)
    late_payments: float = Field(..., ge=0.0, le=30.0)
    income_norm: float = Field(..., ge=0.0, le=10.0)
    credit_utilization: float = Field(..., ge=0.0, le=2.0)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(..., min_length=1, max_length=64)
    record: PredictionRecord


class PredictResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str
    served_by_alias: str
    served_by_version: str
    risk_probability: float
    predicted_label: int
    latency_ms: float
    shadow_dispatched: bool = False


class ArtifactProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_name: str
    version: str
    alias: str
    run_id: str
    git_sha: str
    dataset_sha256: str
    onnx_sha256: str
    onnx_path: str
    signature_inputs: list[str]
    val_f1: float
    parity_max_diff: float


class PromotionGateDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_name: str
    challenger_version: str
    previous_champion_version: str | None
    active_champion_version: str | None
    rollback_version: str | None
    promoted: bool
    challenger_f1: float
    champion_f1: float | None
    challenger_p95_ms: float
    max_p95_ms: float
    schema_valid: bool
    reason: str


class CanaryStageSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stage_name: str
    canary_weight_pct: int
    total_requests: int
    canary_requests: int
    canary_errors: int
    canary_error_rate: float
    canary_p95_ms: float
    shadow_max_divergence: float
    passed_slo: bool
    breach_reason: str | None = None


class RouterDeploymentReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    active_alias: str
    active_version: str
    rolled_back: bool
    rollback_reason: str | None
    dropped_requests: int
    stages: list[CanaryStageSummary] = Field(default_factory=list)


class InfraAuditSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dockerfile_ok: bool
    dockerignore_ok: bool
    github_workflow_ok: bool
    k8s_manifest_ok: bool
    issues: list[str] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return (
            self.dockerfile_ok
            and self.dockerignore_ok
            and self.github_workflow_ok
            and self.k8s_manifest_ok
            and not self.issues
        )
