"""Level 4 Graduation Capstone: Production-Ready AI Service with Monitoring (`prod_ai_pkg`)."""

from __future__ import annotations

from .app import ProductionServiceState, create_app
from .evaluator import run_golden_and_redteam_eval, verify_container_and_ci_contracts
from .gateway import DualModeProviderGateway, TenantFinOpsLedger, resolve_api_key
from .incident import (
    evaluate_multi_window_burn_rate,
    evaluate_production_window,
    export_sanitized_regressions,
)
from .rate_limit import ConcurrencyLoadShedder, DualRPMTPMRateLimiter, estimate_tokens
from .retriever import HybridACLRetriever
from .schemas import (
    ExportedSpanRecord,
    IncidentAlert,
    IncidentWindowReport,
    OpsStatusResponse,
    PolicyChunk,
    QueryRequest,
    QueryResponse,
    ReleaseConfig,
    RollbackDecision,
    SanitizedRegressionCase,
    SpendCapDecision,
    StructuredGroundedAnswer,
    TenantBudgetPolicy,
    UserPrincipal,
    to_openai_strict_schema,
)
from .security import (
    apply_nonce_spotlighting,
    contains_sensitive_data,
    detect_direct_injection,
    guard_output_text,
    quarantine_indirect_injection,
    redact_sensitive_text,
)
from .telemetry import (
    JsonlGenAISpanExporter,
    PIISecretRedactingSpanProcessor,
    ServiceTelemetry,
)

__all__ = [
    "ConcurrencyLoadShedder",
    "DualModeProviderGateway",
    "DualRPMTPMRateLimiter",
    "ExportedSpanRecord",
    "HybridACLRetriever",
    "IncidentAlert",
    "IncidentWindowReport",
    "JsonlGenAISpanExporter",
    "OpsStatusResponse",
    "PIISecretRedactingSpanProcessor",
    "PolicyChunk",
    "ProductionServiceState",
    "QueryRequest",
    "QueryResponse",
    "ReleaseConfig",
    "RollbackDecision",
    "SanitizedRegressionCase",
    "ServiceTelemetry",
    "SpendCapDecision",
    "StructuredGroundedAnswer",
    "TenantBudgetPolicy",
    "TenantFinOpsLedger",
    "UserPrincipal",
    "apply_nonce_spotlighting",
    "contains_sensitive_data",
    "create_app",
    "detect_direct_injection",
    "estimate_tokens",
    "evaluate_multi_window_burn_rate",
    "evaluate_production_window",
    "export_sanitized_regressions",
    "guard_output_text",
    "quarantine_indirect_injection",
    "redact_sensitive_text",
    "resolve_api_key",
    "run_golden_and_redteam_eval",
    "to_openai_strict_schema",
    "verify_container_and_ci_contracts",
]
