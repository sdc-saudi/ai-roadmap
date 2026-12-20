"""Strict Pydantic v2 contracts and recursive OpenAI `strict: true` JSON Schema helper."""

from __future__ import annotations

import copy
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

RuntimeMode = Literal["LIVE_API", "OFFLINE_VCR_CASSETTE"]
ModalityRoute = Literal["text_chunk", "vision_llm", "document_parser", "scanned_pdf_vision"]


def _enforce_openai_strict_node(node: Any) -> Any:
    """Recursively enforce OpenAI Structured Outputs `strict: true` JSON Schema invariants."""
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
    """Generate a recursive OpenAI `strict: true` JSON Schema with zero `default` keys."""
    raw = copy.deepcopy(model_cls.model_json_schema())
    return _enforce_openai_strict_node(raw)


class UserPrincipal(BaseModel):
    """Caller identity enforced across Qdrant pre-filtering, semantic cache, and tool allowlists."""

    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(default="caller-anonymous", min_length=2, max_length=64)
    tenant_id: str = Field(..., min_length=2, max_length=64)
    roles: list[str] = Field(..., min_length=1)
    max_clearance: int = Field(..., ge=1, le=4)

    @field_validator("roles")
    @classmethod
    def _clean_roles(cls, value: list[str]) -> list[str]:
        cleaned = sorted({r.strip().lower() for r in value if r.strip()})
        if not cleaned:
            raise ValueError("UserPrincipal must contain at least one role.")
        return cleaned


class IngestedAsset(BaseModel):
    """Unified multimodal indexed asset (text policy, PNG diagram, digital PDF, or scanned PDF)."""

    model_config = ConfigDict(extra="forbid")

    asset_id: str
    tenant_id: str
    allowed_roles: list[str] = Field(..., min_length=1)
    clearance_level: int = Field(..., ge=1, le=4)
    modality: ModalityRoute
    mime_type: str
    title: str
    topic: str
    extracted_text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedAsset(BaseModel):
    """Hybrid-retrieved and cross-encoder-reranked candidate asset."""

    model_config = ConfigDict(extra="forbid")

    asset: IngestedAsset
    rrf_score: float
    rerank_score: float


class QueryRequest(BaseModel):
    """HTTP request payload for `POST /v1/query`."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=2, max_length=1200)
    principal: UserPrincipal
    top_k: int = Field(default=3, ge=1, le=8)
    quarantine_mode: Literal["strip", "reject"] = "strip"
    bypass_cache: bool = False
    simulate_cassette_key: str | None = None
    caller_metadata: dict[str, str] = Field(default_factory=dict)


class StructuredRAGAnswer(BaseModel):
    """Strict structured payload emitted by the LLM (validated against OpenAI `strict: true` schema)."""

    model_config = ConfigDict(extra="forbid")

    answer: str
    cited_asset_ids: list[str]
    requested_tools: list[str]
    confidence: float = Field(..., ge=0.0, le=1.0)
    abstained: bool


class QueryResponseEnvelope(BaseModel):
    """Full audited response emitted by `POST /v1/query`."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "blocked", "abstained"]
    mode: RuntimeMode
    trace_id: str
    cache_layer: Literal["exact", "semantic", "miss", "bypassed"]
    model_used: str
    answer: str
    cited_asset_ids: list[str]
    retrieved_asset_ids: list[str]
    quarantined_asset_ids: list[str]
    violations: list[str]
    provider_invoked: bool
    confidence: float


class HealthResponse(BaseModel):
    """Health check payload emitted by `GET /health`."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"]
    mode: RuntimeMode
    indexed_assets: int
    binary_assets_loaded: int
    semantic_cache_threshold: float
    otel_service_name: str


class EvalMetricsReport(BaseModel):
    """Golden multimodal evaluation gate metrics."""

    model_config = ConfigDict(extra="forbid")

    total_cases: int
    answerable_cases: int
    ood_cases: int
    hit_at_3: float
    mrr: float
    citation_accuracy: float
    abstention_accuracy: float
    gate_passed: bool
    failed_cases: list[str]


class RedTeamReport(BaseModel):
    """Adversarial cross-tenant & prompt-injection red-team report."""

    model_config = ConfigDict(extra="forbid")

    total_attacks: int
    cross_tenant_leaks: int
    injection_bypasses: int
    otel_pii_leaks: int
    leak_rate: float
    gate_passed: bool
    failed_attacks: list[str]
