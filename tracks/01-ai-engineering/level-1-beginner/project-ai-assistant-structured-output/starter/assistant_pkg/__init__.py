"""Modular bilingual Structured AI Support Assistant package (Track 01 / Level 1 Capstone)."""

from __future__ import annotations

from .pipeline import StructuredAssistantPipeline, evaluate_golden_dataset
from .providers import (
    OpenAIResponsesProvider,
    ProviderHTTPError,
    RecordedVCRRouter,
    build_runtime_mode_banner,
    resolve_api_key,
)
from .resilience import CircuitBreaker, CircuitState, map_error_to_arabic_notice
from .schemas import (
    AssistantResult,
    GoldenCase,
    GoldenEvalReport,
    RefusalOutcome,
    StructuredTicketExtraction,
    TelemetrySummary,
    TicketCategory,
    TicketInput,
    TicketLanguage,
    TicketPriority,
    export_strict_json_schema,
)
from .tokenizer import TokenBudgetError, TokenBudgetGuard, TokenBudgetPolicy, sanitize_and_redact

__all__ = [
    "AssistantResult",
    "CircuitBreaker",
    "CircuitState",
    "GoldenCase",
    "GoldenEvalReport",
    "OpenAIResponsesProvider",
    "ProviderHTTPError",
    "RecordedVCRRouter",
    "RefusalOutcome",
    "StructuredAssistantPipeline",
    "StructuredTicketExtraction",
    "TelemetrySummary",
    "TicketCategory",
    "TicketInput",
    "TicketLanguage",
    "TicketPriority",
    "TokenBudgetError",
    "TokenBudgetGuard",
    "TokenBudgetPolicy",
    "build_runtime_mode_banner",
    "evaluate_golden_dataset",
    "export_strict_json_schema",
    "map_error_to_arabic_notice",
    "resolve_api_key",
    "sanitize_and_redact",
]
