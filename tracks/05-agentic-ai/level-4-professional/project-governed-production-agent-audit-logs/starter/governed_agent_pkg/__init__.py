"""Track 05 Level 4 Graduation Capstone: Governed Production Agent Package."""

from __future__ import annotations

from .agent import GovernedMCPClient, GovernedProductionAgent
from .app import create_app
from .audit_telemetry import (
    GENESIS_HASH,
    GovernedTelemetry,
    LedgerCheckpoint,
    PDPLRedactingSpanProcessor,
    SignedGovernedAuditLedger,
)
from .cli import run_offline_demo, run_redteam_suite, verify_container_and_ci_contracts
from .hitl_killswitch import DurableGovernanceStore, canonical_tool_digest
from .provider import (
    DualModeGovernedProvider,
    GovernedAgentPlan,
    build_openai_strict_schema,
    resolve_api_key,
)
from .resilience import (
    BulkheadRejectedError,
    CircuitBreaker,
    CircuitOpenError,
    DependencyBulkhead,
    DeterministicClock,
    TransientUpstreamError,
    execute_with_resilience,
)
from .security import (
    SecurityViolationError,
    TaintedValue,
    WorkspaceJail,
    assert_clean_control_flow,
    compute_mcp_manifest_digest,
    redact_pdpl_pii_and_secrets,
    scan_mcp_tools_for_poisoning,
    spotlight_untrusted_text,
    tainted_format,
    validate_outbound_url_ssrf,
    verify_mcp_manifest_pin,
)

__all__ = [
    "BulkheadRejectedError",
    "CircuitBreaker",
    "CircuitOpenError",
    "DependencyBulkhead",
    "DeterministicClock",
    "DualModeGovernedProvider",
    "DurableGovernanceStore",
    "GENESIS_HASH",
    "GovernedAgentPlan",
    "GovernedMCPClient",
    "GovernedProductionAgent",
    "GovernedTelemetry",
    "LedgerCheckpoint",
    "PDPLRedactingSpanProcessor",
    "SecurityViolationError",
    "SignedGovernedAuditLedger",
    "TaintedValue",
    "TransientUpstreamError",
    "WorkspaceJail",
    "assert_clean_control_flow",
    "build_openai_strict_schema",
    "canonical_tool_digest",
    "compute_mcp_manifest_digest",
    "create_app",
    "execute_with_resilience",
    "redact_pdpl_pii_and_secrets",
    "resolve_api_key",
    "run_offline_demo",
    "run_redteam_suite",
    "scan_mcp_tools_for_poisoning",
    "spotlight_untrusted_text",
    "tainted_format",
    "validate_outbound_url_ssrf",
    "verify_container_and_ci_contracts",
    "verify_mcp_manifest_pin",
]
