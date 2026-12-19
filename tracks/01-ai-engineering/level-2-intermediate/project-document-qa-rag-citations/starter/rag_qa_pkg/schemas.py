"""Strict Pydantic v2 data, API, citation, and evaluation schemas for the L2 Document Q&A RAG service."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


def _enforce_openai_strict_node(node: Any) -> None:
    """Recursively enforce OpenAI Structured Outputs `strict: true` JSON Schema rules."""
    if isinstance(node, list):
        for item in node:
            _enforce_openai_strict_node(item)
        return
    if not isinstance(node, dict):
        return

    node.pop("default", None)

    if node.get("type") == "object" or "properties" in node:
        props = node.get("properties")
        if isinstance(props, dict):
            node["additionalProperties"] = False
            node["required"] = list(props.keys())
            for prop_schema in props.values():
                _enforce_openai_strict_node(prop_schema)

    for key in ("$defs", "definitions"):
        defs = node.get(key)
        if isinstance(defs, dict):
            for def_schema in defs.values():
                _enforce_openai_strict_node(def_schema)

    for key in ("items", "additionalProperties"):
        if isinstance(node.get(key), dict):
            _enforce_openai_strict_node(node[key])

    for key in ("anyOf", "oneOf", "allOf"):
        if isinstance(node.get(key), list):
            _enforce_openai_strict_node(node[key])


def export_openai_strict_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
    """Export a Pydantic v2 JSON Schema compliant with OpenAI Responses API `strict: true` constraints."""
    schema = deepcopy(model_cls.model_json_schema())
    _enforce_openai_strict_node(schema)
    return schema


class PolicyChunk(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_id: str = Field(min_length=3, max_length=32)
    doc_id: str = Field(min_length=3, max_length=64)
    doc_title: str = Field(min_length=3)
    section_title: str = Field(min_length=2)
    tenant_id: str = Field(min_length=2, max_length=64)
    doc_type: Literal["security", "billing", "sla", "compliance", "engineering"]
    lang: Literal["ar", "en"]
    published_ts: int = Field(ge=1_577_836_800, le=2_208_988_800)
    topic: str = Field(min_length=2, max_length=64)
    text: str = Field(min_length=15)

    @property
    def contextual_text(self) -> str:
        """Anthropic Contextual Retrieval header prepended prior to indexing."""
        return f"[Document: {self.doc_title} | Section: {self.section_title}] {self.text}"


class RetrievedEvidence(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk: PolicyChunk
    rrf_score: float = Field(ge=0.0)
    bm25_rank: int | None = Field(default=None, ge=1)
    dense_rank: int | None = Field(default=None, ge=1)
    dense_score: float = Field(default=0.0)
    bm25_score: float = Field(default=0.0)


class CitedClaim(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    statement: str = Field(min_length=5)
    chunk_id: str = Field(min_length=3, max_length=32)
    verbatim_quote: str = Field(min_length=8)


class GroundedQAAnswer(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    answer: str = Field(min_length=1)
    claims: list[CitedClaim] = Field(default_factory=list)
    abstained: bool
    abstention_reason: str | None = None

    @model_validator(mode="after")
    def _enforce_grounding_invariants(self) -> GroundedQAAnswer:
        if self.abstained:
            if self.claims:
                raise ValueError("Abstained answer must not contain cited claims.")
            if not self.abstention_reason:
                raise ValueError("Abstained answer must specify abstention_reason.")
        elif not self.claims:
            raise ValueError("Non-abstained answer must include at least one CitedClaim.")
        return self


class QARequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=3, max_length=1000)
    tenant_id: str = Field(default="public_org", min_length=2, max_length=64)
    doc_type: Literal["security", "billing", "sla", "compliance", "engineering"] | None = None
    top_k: int = Field(default=3, ge=1, le=10)
    fail_closed: bool = Field(default=True)
    adversarial_scenario: str | None = Field(default=None, max_length=64)


class QAResponseEnvelope(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    request_id: str
    tenant_id: str
    runtime_mode: str
    verification_passed: bool
    provider_invoked: bool
    latency_ms: float = Field(ge=0.0)
    retrieved_chunk_ids: list[str]
    result: GroundedQAAnswer


class HealthResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    status: Literal["ok"]
    indexed_chunks: int = Field(ge=1)
    qdrant_collection: str
    runtime_mode: str
    tenants: list[str]


class GoldenEvalCase(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str
    query: str
    tenant_id: str
    expected_abstained: bool
    expected_chunk_id: str | None = None
    category: str


class GoldenEvalReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    total_cases: int = Field(ge=1)
    hit_at_3: float = Field(ge=0.0, le=1.0)
    mrr: float = Field(ge=0.0, le=1.0)
    citation_precision: float = Field(ge=0.0, le=1.0)
    abstention_accuracy: float = Field(ge=0.0, le=1.0)
    tenant_isolation_accuracy: float = Field(ge=0.0, le=1.0)
    gate_passed: bool
    failures: list[str] = Field(default_factory=list)
