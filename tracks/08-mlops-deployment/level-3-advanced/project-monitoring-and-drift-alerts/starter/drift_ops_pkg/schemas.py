"""Pydantic v2 API contracts and Pandera DataFrame validation schemas for Level 3 Capstone."""

from __future__ import annotations

from typing import Any, Literal

import pandas as pd
import pandera.pandas as pa
from pydantic import BaseModel, ConfigDict, Field

FEATURE_COLUMNS: tuple[str, ...] = ("income_k", "debt_ratio", "credit_age_yr", "missed_payments")
TARGET_COLUMN = "default_flag"


def build_training_batch_schema() -> pa.DataFrameSchema:
    """Strict Pandera DataFrameSchema enforcing production training data quality."""
    return pa.DataFrameSchema(
        {
            "income_k": pa.Column(float, checks=[pa.Check.ge(5.0), pa.Check.le(500.0)], nullable=False),
            "debt_ratio": pa.Column(float, checks=[pa.Check.ge(0.0), pa.Check.le(1.5)], nullable=False),
            "credit_age_yr": pa.Column(float, checks=[pa.Check.ge(0.0), pa.Check.le(60.0)], nullable=False),
            "missed_payments": pa.Column(float, checks=[pa.Check.ge(0.0), pa.Check.le(24.0)], nullable=False),
            "default_flag": pa.Column(int, checks=pa.Check.isin([0, 1]), nullable=False),
        },
        strict=True,
        coerce=True,
    )


def validate_batch_dataframe(df: pd.DataFrame) -> tuple[bool, list[str]]:
    """Validate a candidate retraining batch via Pandera (lazy=True) without raising."""
    schema = build_training_batch_schema()
    try:
        schema.validate(df, lazy=True)
        return True, []
    except pa.errors.SchemaErrors as exc:
        failures = [
            f"{row.get('column', 'schema')}:{row.get('check', 'failed')}"
            for row in exc.failure_cases.to_dict(orient="records")
        ]
        return False, failures[:10]


class MonitorEvaluateRequest(BaseModel):
    """Input payload for /v1/monitor/evaluate."""

    model_config = ConfigDict(extra="forbid")

    model_id: str = Field(min_length=1)
    entity_id: str = Field(default="acct-10")
    feature_name: str = Field(default="spend_7d")
    now_ts: int
    reference_scores: list[float] = Field(min_length=20)
    current_scores: list[float] = Field(min_length=20)
    reference_categories: list[str] | None = None
    current_categories: list[str] | None = None
    debug_note: str = ""


class DriftMetricsReport(BaseModel):
    """Multi-signal statistical drift snapshot."""

    model_config = ConfigDict(extra="forbid")

    psi: float
    ks_statistic: float
    ks_pvalue: float
    js_distance: float
    chi2_pvalue: float | None = None
    feature_fresh: bool


class AlertRecord(BaseModel):
    """Scrubbed alert emitted to JSONL / webhook sink."""

    model_config = ConfigDict(extra="forbid")

    alert_id: str
    model_id: str
    severity: Literal["HEALTHY", "WARNING", "CRITICAL"]
    route: Literal["log_only", "slack_ticket", "pagerduty_and_retrain"]
    reason: str
    deduplicated: bool
    scrubbed_note: str
    emitted_at: float


class MonitorEvaluateResponse(BaseModel):
    """Response payload for /v1/monitor/evaluate."""

    model_config = ConfigDict(extra="forbid")

    model_id: str
    severity: Literal["HEALTHY", "WARNING", "CRITICAL"]
    metrics: DriftMetricsReport
    alert: AlertRecord
    retrain_recommended: bool


class RetrainTriggerRequest(BaseModel):
    """Input payload for /v1/retrain/trigger."""

    model_config = ConfigDict(extra="forbid")

    model_name: str = Field(default="credit-risk-l3")
    reason: str = Field(default="critical_drift")
    records: list[dict[str, Any]] | None = None
    seed: int = 101
    inject_corrupt_batch: bool = False


class RetrainTriggerResponse(BaseModel):
    """Structured outcome of the automated Pandera -> sklearn -> ONNX -> MLflow 3.x retraining pipeline."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["promoted", "rejected_by_gate", "quarantined"]
    model_name: str
    version: str | None = None
    champion_version: str | None = None
    rollback_version: str | None = None
    f1_score: float | None = None
    onnx_parity_max_diff: float | None = None
    onnx_sha256: str | None = None
    quarantine_reasons: list[str] = Field(default_factory=list)
    gate_reason: str = ""


class HealthResponse(BaseModel):
    """Liveness / readiness response."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "ready"]
    champion_version: str | None = None
    alerts_emitted: int = 0
