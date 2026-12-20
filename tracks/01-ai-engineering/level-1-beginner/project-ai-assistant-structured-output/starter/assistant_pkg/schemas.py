"""Strict Pydantic v2 data contracts and JSON Schema exporter for the Level 1 Capstone."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

TicketCategory = Literal["billing", "technical", "account", "security", "general"]
TicketPriority = Literal["low", "medium", "high", "urgent"]
TicketLanguage = Literal["ar", "en", "mixed"]


class TicketInput(BaseModel):
    """Inbound raw support ticket payload validated before prompt assembly."""

    model_config = ConfigDict(extra="forbid")

    ticket_id: str = Field(..., min_length=2, max_length=64)
    text: str = Field(..., min_length=3, max_length=6000)
    channel: Literal["web", "mobile", "email", "api"] = "web"

    @field_validator("text")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if len(cleaned) < 3:
            raise ValueError("Ticket text must contain at least 3 non-whitespace characters.")
        return cleaned


class StructuredTicketExtraction(BaseModel):
    """Strict structured output contract enforced on LLM extraction responses."""

    model_config = ConfigDict(extra="forbid")

    category: TicketCategory
    priority: TicketPriority
    language: TicketLanguage
    summary: str = Field(..., min_length=8, max_length=280)
    suggested_reply: str = Field(..., min_length=12, max_length=600)
    escalation_team: str | None = Field(default=None, min_length=2, max_length=80)
    amount_sar: float | None = Field(default=None, ge=0.0, le=1_000_000.0)
    confidence: float = Field(..., ge=0.0, le=1.0)

    @field_validator("summary", "suggested_reply")
    @classmethod
    def _non_blank_strings(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be blank.")
        return cleaned

    @model_validator(mode="after")
    def _enforce_urgent_escalation_invariant(self) -> StructuredTicketExtraction:
        if self.priority == "urgent" and not self.escalation_team:
            raise ValueError("Urgent tickets MUST specify a non-empty escalation_team.")
        if self.category == "security" and self.priority in {"low", "medium"}:
            raise ValueError("Security tickets must be triaged as high or urgent priority.")
        return self


class RefusalOutcome(BaseModel):
    """Typed refusal returned when the model explicitly refuses an out-of-policy or unsafe ticket."""

    model_config = ConfigDict(extra="forbid")

    refused: Literal[True] = True
    reason: str = Field(..., min_length=5, max_length=400)
    safe_user_message: str = Field(..., min_length=10, max_length=400)


class TelemetrySummary(BaseModel):
    """Per-request cost, token budget, latency, and resilience telemetry."""

    model_config = ConfigDict(extra="forbid")

    prompt_id: str
    prompt_version: str
    model_used: str
    fallback_used: bool = False
    attempts: int = Field(..., ge=1)
    repair_attempts: int = Field(default=0, ge=0)
    input_tokens_estimated: int = Field(..., ge=0)
    input_tokens_actual: int = Field(..., ge=0)
    cached_input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(..., ge=0)
    estimated_cost_usd: float = Field(..., ge=0.0)
    latency_ms: float = Field(..., ge=0.0)
    redacted_secrets: int = Field(default=0, ge=0)


class AssistantResult(BaseModel):
    """Top-level union result wrapping either a validated extraction or an explicit refusal."""

    model_config = ConfigDict(extra="forbid")

    ticket_id: str
    extraction: StructuredTicketExtraction | None = None
    refusal: RefusalOutcome | None = None
    telemetry: TelemetrySummary
    user_notice: str | None = None

    @model_validator(mode="after")
    def _exactly_one_outcome(self) -> AssistantResult:
        if (self.extraction is None) == (self.refusal is None):
            raise ValueError("AssistantResult must contain either extraction OR refusal (not both/neither).")
        return self


class GoldenCase(BaseModel):
    """Single labeled bilingual evaluation record loaded from golden_cases.jsonl."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    ticket_text: str
    expected_category: TicketCategory | None = None
    expected_priority: TicketPriority | None = None
    expected_language: TicketLanguage | None = None
    expect_refusal: bool = False
    must_require_escalation: bool = False


class GoldenCaseOutcome(BaseModel):
    """Per-case audit verdict from running the golden evaluation gate."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    passed: bool
    reason: str
    model_used: str
    input_tokens: int


class GoldenEvalReport(BaseModel):
    """Aggregated CI gate metrics over the 15-case bilingual golden suite."""

    model_config = ConfigDict(extra="forbid")

    total_cases: int = Field(..., ge=1)
    passed_cases: int = Field(..., ge=0)
    pass_rate: float = Field(..., ge=0.0, le=1.0)
    category_accuracy: float = Field(..., ge=0.0, le=1.0)
    priority_accuracy: float = Field(..., ge=0.0, le=1.0)
    language_accuracy: float = Field(..., ge=0.0, le=1.0)
    refusal_accuracy: float = Field(..., ge=0.0, le=1.0)
    min_pass_rate: float = Field(..., ge=0.0, le=1.0)
    gate_passed: bool
    outcomes: list[GoldenCaseOutcome]


def _enforce_strict_schema_node(node: Any) -> Any:
    """Recursively ensure all object schemas declare additionalProperties=false and required keys."""
    if isinstance(node, dict):
        out = {k: _enforce_strict_schema_node(v) for k, v in node.items()}
        if out.get("type") == "object" and "properties" in out:
            out["additionalProperties"] = False
            out["required"] = list(out["properties"].keys())
        return out
    if isinstance(node, list):
        return [_enforce_strict_schema_node(item) for item in node]
    return node


def export_strict_json_schema(model_cls: type[BaseModel] = StructuredTicketExtraction) -> dict[str, Any]:
    """Export an OpenAI Responses API compatible strict JSON Schema object."""
    raw = model_cls.model_json_schema()
    strict_schema = _enforce_strict_schema_node(raw)
    return {
        "type": "json_schema",
        "name": model_cls.__name__,
        "strict": True,
        "schema": strict_schema,
    }
