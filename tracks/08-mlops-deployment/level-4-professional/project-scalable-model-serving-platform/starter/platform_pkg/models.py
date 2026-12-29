"""Pydantic v2 API and governance contracts for the L4 Scalable Model Serving Platform."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

FEATURE_NAMES: tuple[str, ...] = ("income_k", "debt_ratio", "credit_age_yr", "missed_payments")


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=2)
    user_id: str = Field(min_length=2)
    features: list[float] = Field(min_length=4, max_length=4)
    note: str = ""
    simulate_canary_error: bool = False


class PredictResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str
    routed_alias: Literal["champion", "challenger"]
    model_version: str
    default_probability: float
    predicted_label: int
    shadow_executed: bool
    shadow_prob_delta: float | None = None
    canary_rolled_back: bool = False
    scrubbed_note: str = ""


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = "qwen3-8b-instruct-fp8"
    messages: list[ChatMessage] = Field(min_length=1)
    max_tokens: int = Field(default=16, ge=1, le=256)
    stream: bool = True


class DriftEvaluateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feature_name: str = Field(min_length=1)
    reference_values: list[float] = Field(min_length=20)
    production_values: list[float] = Field(min_length=20)


class DriftEvaluateResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feature_name: str
    psi: float
    ks_statistic: float
    ks_pvalue: float
    status: Literal["HEALTHY", "WARNING", "CRITICAL"]


class ReleaseGateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_version: str = Field(min_length=1)
    prod_f1: float = Field(ge=0.0, le=1.0)
    candidate_f1: float = Field(ge=0.0, le=1.0)
    critical_cves: int = Field(ge=0)
    baseline_psi: float = Field(ge=0.0)
    ks_statistic: float = Field(ge=0.0, le=1.0)
    pdpl_region: str = "me-central-1"
    rollback_target_version: str = "1"
    promote_if_approved: bool = True


class ReleaseGateResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_version: str
    decision: Literal["APPROVE", "BLOCK"]
    blockers: list[str]
    promoted_to_champion: bool
    champion_version: str | None
    rollback_version: str | None
    artifact_sha256_verified: bool
