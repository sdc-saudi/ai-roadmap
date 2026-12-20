"""Track 05 Level 1 Capstone Package: Bounded Single-Agent ReAct Workflow with Safe & Idempotent Tools."""

from __future__ import annotations

from .agent import SafeSingleToolAgent
from .context import FrozenPrefix, SafeContextWindow, TokenAccountant, TurnMessage
from .evaluator import DEFAULT_GOLDEN_CASES_PATH, evaluate_golden_suite, load_golden_cases
from .provider import (
    DEFAULT_CASSETTE_PATH,
    DEFAULT_MODEL,
    OPENAI_RESPONSES_URL,
    build_runtime_mode_banner,
    load_cassette,
    mount_capstone_vcr,
    resolve_api_key,
)
from .schemas import (
    AgentRunOutcome,
    CaseEvalOutcome,
    FinalSafeAnswer,
    GoldenAgentCase,
    GoldenEvalReport,
    StepAuditRecord,
    StopReason,
    ToolResult,
    canonical_tool_signature,
    enforce_openai_strict_schema,
    redact_saudi_pii,
    reject_bool_as_int,
)
from .tools import (
    CheckOrderRecordArgs,
    CreateSupportTicketArgs,
    GetServiceSlaArgs,
    SafeLookupPolicyArgs,
    SafeToolRegistry,
    ToolDefinition,
    ToolDomainError,
    classify_unsafe_request,
)

__all__ = [
    "AgentRunOutcome",
    "CaseEvalOutcome",
    "CheckOrderRecordArgs",
    "CreateSupportTicketArgs",
    "DEFAULT_CASSETTE_PATH",
    "DEFAULT_GOLDEN_CASES_PATH",
    "DEFAULT_MODEL",
    "FinalSafeAnswer",
    "FrozenPrefix",
    "GetServiceSlaArgs",
    "GoldenAgentCase",
    "GoldenEvalReport",
    "OPENAI_RESPONSES_URL",
    "SafeContextWindow",
    "SafeLookupPolicyArgs",
    "SafeSingleToolAgent",
    "SafeToolRegistry",
    "StepAuditRecord",
    "StopReason",
    "TokenAccountant",
    "ToolDefinition",
    "ToolDomainError",
    "ToolResult",
    "TurnMessage",
    "build_runtime_mode_banner",
    "canonical_tool_signature",
    "classify_unsafe_request",
    "enforce_openai_strict_schema",
    "evaluate_golden_suite",
    "load_cassette",
    "load_golden_cases",
    "mount_capstone_vcr",
    "redact_saudi_pii",
    "reject_bool_as_int",
    "resolve_api_key",
]
