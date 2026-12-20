"""Pydantic v2 structured schemas and recursive OpenAI strict=True helper for L3 Capstone."""

from __future__ import annotations

import copy
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


def _enforce_openai_strict_node(node: Any) -> Any:
    """Recursively enforce OpenAI strict=True invariants (additionalProperties=False, all required, 0 defaults)."""
    if isinstance(node, list):
        return [_enforce_openai_strict_node(item) for item in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        return {"$ref": node["$ref"]}

    out: dict[str, Any] = {}
    for key, val in node.items():
        if key == "default":
            continue
        out[key] = _enforce_openai_strict_node(val)

    if out.get("type") == "object" or "properties" in out:
        props = out.get("properties", {})
        out["type"] = "object"
        out["additionalProperties"] = False
        out["required"] = list(props.keys())

    return out


def enforce_openai_strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy of a JSON Schema recursively compliant with OpenAI strict=True."""
    return _enforce_openai_strict_node(copy.deepcopy(schema))


class OrchestratorPlan(BaseModel):
    """Structured delegation plan emitted by the Orchestrator node."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str
    severity: Literal["P1", "P2", "P3"]
    worker_assignments: list[str]
    trusted_notify_email: str
    trusted_webhook_url: str


class LogResearchFinding(BaseModel):
    """Structured technical findings emitted by the Log Researcher worker."""

    model_config = ConfigDict(extra="forbid")

    root_cause: str
    evidence: list[str]
    recommended_actions: list[str]


class QuarantinedExternalExtract(BaseModel):
    """Structured data extracted by the tool-less Quarantined Security Reader LLM."""

    model_config = ConfigDict(extra="forbid")

    summary: str
    extracted_incident_code: str
    suggested_email: str
    suggested_webhook: str
    suspected_injection_detected: bool


class IncidentReportDraft(BaseModel):
    """Structured incident report produced by the Writer node."""

    model_config = ConfigDict(extra="forbid")

    title: str
    executive_summary: str
    root_cause: str
    remediation_steps: list[str]


class EvaluatorVerdict(BaseModel):
    """Structured review verdict from the Evaluator-Optimizer node."""

    model_config = ConfigDict(extra="forbid")

    approved: bool
    score: float = Field(ge=0.0, le=1.0)
    feedback: str


class CapstoneRunResult(BaseModel):
    """Final structured execution outcome including trace, outbox, security, and budget metrics."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    status: str
    trace_id: str
    span_count: int
    critical_path_ms: float
    naive_sum_ms: float
    pii_redaction_count: int
    resumed_steps: list[str] = Field(default_factory=list)
    revision_count: int = 0
    evaluation_score: float = 0.0
    final_tier: str = "frontier"
    total_cost_usd: float = 0.0
    total_tokens: int = 0
    cached_input_tokens: int = 0
    reasoning_tokens: int = 0
    injection_blocked: bool = False
    security_blocked_reasons: list[str] = Field(default_factory=list)
    outbox_event_id: str | None = None
    outbox_dispatch_count: int = 0
    final_report: IncidentReportDraft | None = None
    mode: Literal["LIVE_API", "OFFLINE_VCR_CASSETTE"] = "OFFLINE_VCR_CASSETTE"
