"""Strict Pydantic v2 contracts and recursive OpenAI `strict: true` JSON Schema helper."""

from __future__ import annotations

import copy
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

RuntimeMode = Literal["LIVE_API", "OFFLINE_VCR_CASSETTE"]
CircuitBreakerState = Literal["OK", "SOFT_ALERT", "DEGRADE_TO_FAST_MODEL", "HARD_CAP_BLOCK"]
SeverityLevel = Literal["OK", "SEV2", "SEV1"]
AlertSeverity = Literal["SEV1", "SEV2"]


def _enforce_openai_strict_node(node: Any) -> Any:
    """Recursively enforce OpenAI `strict: true` invariants: additionalProperties=false, all required, 0 defaults."""
    if isinstance(node, list):
        return [_enforce_openai_strict_node(item) for item in node]
    if not isinstance(node, dict):
        return node

    out: dict[str, Any] = {}
    for key, value in node.items():
        if key == "default":
            continue
        out[key] = _enforce_openai_strict_node(value)

    if out.get("type") == "object" or "properties" in out:
        props = out.get("properties", {})
        if isinstance(props, dict):
            out["properties"] = {k: _enforce_openai_strict_node(v) for k, v in props.items()}
            out["required"] = list(out["properties"].keys())
        out["additionalProperties"] = False

    if "$defs" in out and isinstance(out["$defs"], dict):
        out["$defs"] = {k: _enforce_openai_strict_node(v) for k, v in out["$defs"].items()}

    return out


def to_openai_strict_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
    """Generate a strict OpenAI Structured Outputs JSON Schema with zero `default` keys."""
    raw = copy.deepcopy(model_cls.model_json_schema())
    return _enforce_openai_strict_node(raw)


class UserPrincipal(BaseModel):
    """Authenticated caller identity enforced at DB-level Qdrant pre-filtering."""

    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(..., min_length=1)
    tenant_id: str = Field(..., min_length=1)
    roles: list[str] = Field(..., min_length=1)
    max_clearance: int = Field(default=1, ge=1, le=3)


class PolicyChunk(BaseModel):
    """Tenant-scoped knowledge chunk stored in Qdrant + Arabic BM25 index."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(..., min_length=1)
    tenant_id: str = Field(..., min_length=1)
    allowed_roles: list[str] = Field(..., min_length=1)
    clearance_level: int = Field(..., ge=1, le=3)
    title: str
    text: str
    source_ref: str


class RetrievedEvidence(BaseModel):
    """Single retrieved & reranked document hit."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    source_ref: str
    title: str
    text: str
    rrf_score: float
    rerank_score: float
    quarantined_injection: bool = False


class StructuredGroundedAnswer(BaseModel):
    """Strict structured output payload enforced via OpenAI `strict: true` JSON Schema."""

    model_config = ConfigDict(extra="forbid")

    answer: str
    cited_sources: list[str]
    abstained: bool
    confidence: float = Field(..., ge=0.0, le=1.0)


class QueryRequest(BaseModel):
    """Incoming request envelope for POST /v1/query."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=2, max_length=4000)
    principal: UserPrincipal
    top_k: int = Field(default=3, ge=1, le=10)
    prefer_pro_model: bool = False
    simulate_primary_failure: bool = False


class QueryResponse(BaseModel):
    """Auditable production response returned by POST /v1/query."""

    model_config = ConfigDict(extra="forbid")

    trace_id: str
    mode: RuntimeMode
    model_used: str
    provider_used: str
    prompt_version: str
    answer: str
    cited_sources: list[str]
    citation_valid: bool
    abstained: bool
    safety_blocked: bool
    spend_cap_state: CircuitBreakerState
    input_tokens: int
    output_tokens: int
    cost_usd: float
    ttft_ms: float
    e2e_ms: float


class TenantBudgetPolicy(BaseModel):
    """Progressive tenant spend-cap circuit-breaker policy."""

    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(..., min_length=1)
    monthly_budget_usd: float = Field(..., gt=0.0)
    soft_alert_ratio: float = Field(default=0.80, gt=0.0, lt=1.0)
    degrade_ratio: float = Field(default=0.90, gt=0.0, lt=1.0)
    hard_cap_ratio: float = Field(default=1.00, gt=0.0)
    primary_model: str = Field(default="gpt-4.1")
    fast_model: str = Field(default="gpt-4.1-mini")

    @model_validator(mode="after")
    def _check_order(self) -> TenantBudgetPolicy:
        if not (self.soft_alert_ratio < self.degrade_ratio < self.hard_cap_ratio):
            raise ValueError("Budget thresholds must be strictly increasing.")
        return self


class SpendCapDecision(BaseModel):
    """Result of evaluating a tenant's spend against their budget policy."""

    model_config = ConfigDict(extra="forbid")

    tenant_id: str
    current_spend_usd: float
    monthly_budget_usd: float
    utilization_pct: float
    state: CircuitBreakerState
    allow_request: bool
    routed_model: str | None


class ReleaseConfig(BaseModel):
    """Active or last-known-good prompt & model configuration."""

    model_config = ConfigDict(extra="forbid")

    prompt_version: str = Field(..., min_length=1)
    model: str = Field(..., min_length=1)


class ExportedSpanRecord(BaseModel):
    """Station-14/19 compatible OpenTelemetry GenAI JSONL span record."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "otel_genai_jsonl_v1"
    trace_id: str = Field(..., min_length=32, max_length=32)
    span_id: str = Field(..., min_length=16, max_length=16)
    parent_span_id: str | None = None
    name: str
    kind: str
    status: str
    start_time_unix_nano: int
    end_time_unix_nano: int
    duration_ms: float = Field(..., ge=0.0)
    service_name: str
    attributes: dict[str, Any]


class IncidentAlert(BaseModel):
    """Structured SEV1/SEV2 alert."""

    model_config = ConfigDict(extra="forbid")

    severity: AlertSeverity
    code: str
    observed_value: float
    threshold_value: float
    message: str
    mitigation: str


class RollbackDecision(BaseModel):
    """Deterministic rollback trigger decision."""

    model_config = ConfigDict(extra="forbid")

    should_rollback: bool
    reason: str
    from_config: ReleaseConfig
    target_config: ReleaseConfig
    trigger_codes: list[str]


class IncidentWindowReport(BaseModel):
    """Aggregated SLO, online-eval metrics, alerts, and rollback status."""

    model_config = ConfigDict(extra="forbid")

    window_label: str
    trace_count: int
    overall_severity: SeverityLevel
    error_rate: float
    ttft_p95_ms: float
    e2e_p95_ms: float
    abstention_rate: float
    citation_failure_rate: float
    safety_trigger_rate: float
    burn_rate_status: str
    alerts: list[IncidentAlert]
    rollback: RollbackDecision


class SanitizedRegressionCase(BaseModel):
    """PII/secret-sanitized golden regression case exported from failing traces."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "golden_regression_case_v1"
    case_id: str
    origin_trace_id: str
    tenant_id: str
    failure_modes: list[str]
    sanitized_query: str
    regressed_prompt_version: str
    regressed_model: str
    expected_assertions: dict[str, Any]


class OpsStatusResponse(BaseModel):
    """Live operations status returned by GET /v1/ops/status."""

    model_config = ConfigDict(extra="forbid")

    service_status: str
    mode: RuntimeMode
    active_release: ReleaseConfig
    last_known_good: ReleaseConfig
    total_exported_spans: int
    tenant_spend_usd: dict[str, float]
    latest_incident_severity: SeverityLevel
    active_alerts: list[IncidentAlert]
