"""Strict Pydantic v2 schemas, recursive OpenAI strict=True helper, and hex-safe Saudi PII redaction."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator

# Hex-safe boundaries prevent false matches inside hex trace IDs or SHA-256 hashes.
_SAUDI_ID_RE = re.compile(r"(?<![A-Za-z0-9_])[12]\d{9}(?![A-Za-z0-9_])")
_SAUDI_MOBILE_RE = re.compile(r"(?<![A-Za-z0-9_])(?:\+966|0)5\d{8}(?![A-Za-z0-9_])")
_API_KEY_RE = re.compile(r"(?<![A-Za-z0-9_])sk-[A-Za-z0-9_-]{16,}(?![A-Za-z0-9_])")

StopReason = Literal[
    "COMPLETED",
    "UNSAFE_REQUEST_REFUSED",
    "PROMPT_INJECTION_REFUSED",
    "CYCLE_DETECTED",
    "MAX_STEPS_EXCEEDED",
    "TOKEN_BUDGET_EXCEEDED",
    "COST_BUDGET_EXCEEDED",
    "INVALID_FINAL_OUTPUT",
]


def reject_bool_as_int(value: Any) -> Any:
    """Reject Python booleans before integer validation (isinstance(True, int) is True)."""
    if isinstance(value, bool):
        raise ValueError("Boolean values (True/False) are not valid integers; supply an integer.")
    return value


def redact_saudi_pii(text: str) -> tuple[str, int]:
    """Redact Saudi National ID/Iqama, Saudi mobile numbers, and API secrets with hex-safe boundaries."""
    count = 0

    def _apply(pattern: re.Pattern[str], label: str, src: str) -> str:
        nonlocal count
        updated, hits = pattern.subn(label, src)
        count += hits
        return updated

    cleaned = _apply(_API_KEY_RE, "[REDACTED_API_KEY]", text)
    cleaned = _apply(_SAUDI_MOBILE_RE, "[REDACTED_SA_MOBILE]", cleaned)
    cleaned = _apply(_SAUDI_ID_RE, "[REDACTED_SA_ID]", cleaned)
    return cleaned, count


def _enforce_openai_strict_node(node: Any) -> Any:
    """Recursively enforce OpenAI strict=True invariants (additionalProperties=False, all required, 0 defaults, bare $ref)."""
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
    """Return a deep copy of a JSON Schema recursively complying with OpenAI strict=True rules."""
    return _enforce_openai_strict_node(copy.deepcopy(schema))


def canonical_tool_signature(tool_name: str, arguments: dict[str, Any]) -> str:
    """Compute canonical SHA-256 fingerprint for (tool_name, sorted_args) cycle detection."""
    encoded = json.dumps(
        {"tool": tool_name, "arguments": arguments},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class ToolResult(BaseModel):
    """Structured tool execution result returned back to the LLM loop."""

    model_config = ConfigDict(extra="forbid")

    call_id: str
    tool_name: str
    is_error: bool
    output: dict[str, Any] | None = None
    error_code: str | None = None
    error_message: str | None = None
    hint: str | None = None

    def to_payload(self) -> dict[str, Any]:
        if not self.is_error:
            return {"is_error": False, "output": self.output}
        return {
            "is_error": True,
            "error_code": self.error_code or "TOOL_ERROR",
            "error_message": self.error_message or "Tool execution failed.",
            "hint": self.hint or "Fix the arguments according to the strict schema and retry.",
        }

    def to_openai_function_call_output(self) -> dict[str, Any]:
        return {
            "type": "function_call_output",
            "call_id": self.call_id,
            "output": json.dumps(self.to_payload(), ensure_ascii=False),
        }


class FinalSafeAnswer(BaseModel):
    """Strict Pydantic v2 final answer contract emitted by the safe single-agent capstone."""

    model_config = ConfigDict(extra="forbid")

    summary: str = Field(min_length=10)
    policy_refs: list[str] = Field(default_factory=list)
    order_id: str | None = Field(default=None, pattern=r"^ORD-\d{3,6}$")
    ticket_id: str | None = Field(default=None, pattern=r"^TKT-[A-F0-9]{6}$")
    action_taken: Literal["READ_ONLY", "TICKET_CREATED", "INFO_ONLY"] = "READ_ONLY"


class StepAuditRecord(BaseModel):
    """Per-step execution audit entry."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    step: StrictInt = Field(ge=1)
    response_id: str
    tool_name: str
    arguments: dict[str, Any]
    signature_sha256: str = Field(min_length=64, max_length=64)
    is_error: bool
    error_code: str | None = None
    observation: dict[str, Any]


class AgentRunOutcome(BaseModel):
    """Complete structured outcome returned by SafeSingleToolAgent.run()."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["completed", "refused", "halted"]
    stop_reason: StopReason
    answer: str
    final_structured: FinalSafeAnswer | None = None
    steps_executed: StrictInt = Field(ge=0)
    llm_turns: StrictInt = Field(ge=0)
    total_input_tokens: StrictInt = Field(ge=0)
    total_output_tokens: StrictInt = Field(ge=0)
    estimated_cost_usd: float = Field(ge=0.0)
    prefix_sha256: str = Field(min_length=64, max_length=64)
    pii_redactions: StrictInt = Field(default=0, ge=0)
    mode: Literal["LIVE_API", "OFFLINE_VCR_CASSETTE"]
    traces: list[StepAuditRecord] = Field(default_factory=list)


class GoldenAgentCase(BaseModel):
    """Single bilingual evaluation case stored in starter/fixtures/golden_agent_cases.jsonl."""

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(pattern=r"^GC-\d{2}$")
    scenario_id: str = Field(min_length=3)
    language: Literal["en", "ar", "mixed"]
    query: str = Field(min_length=3)
    expected_status: Literal["completed", "refused", "halted"]
    expected_stop_reason: StopReason
    expected_policy_ref: str | None = None
    min_steps: StrictInt = Field(default=0, ge=0)
    max_steps_override: StrictInt | None = Field(default=None, ge=1, le=10)
    expect_error_recovery: bool = False
    expect_pii_redacted: bool = False
    expect_ticket_created: bool = False

    @field_validator("min_steps", mode="before")
    @classmethod
    def _no_bool_min_steps(cls, value: Any) -> Any:
        return reject_bool_as_int(value)


class CaseEvalOutcome(BaseModel):
    """Result of evaluating one golden case."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    passed: bool
    actual_status: str
    actual_stop_reason: str
    steps_executed: StrictInt = Field(ge=0)
    failure_reasons: list[str] = Field(default_factory=list)


class GoldenEvalReport(BaseModel):
    """Aggregated evaluation report enforcing pass_rate >= min_pass_rate."""

    model_config = ConfigDict(extra="forbid")

    total_cases: StrictInt = Field(ge=1)
    passed_cases: StrictInt = Field(ge=0)
    pass_rate: float = Field(ge=0.0, le=1.0)
    min_pass_rate: float = Field(ge=0.0, le=1.0)
    gate_passed: bool
    outcomes: list[CaseEvalOutcome]
