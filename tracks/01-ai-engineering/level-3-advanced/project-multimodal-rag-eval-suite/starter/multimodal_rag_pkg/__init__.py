"""Level 3 Capstone Package: Production Multimodal RAG Service with Security, Caching, OTel & Eval Suite."""

from __future__ import annotations

from .app import ServiceRuntime, create_app
from .cache import MIN_SEMANTIC_THRESHOLD, TenantScopedSemanticCache
from .evaluator import run_full_capstone_evaluation, run_golden_eval_suite, run_redteam_security_suite
from .ingestion import (
    DEFAULT_FIXTURES_DIR,
    DEFAULT_MANIFEST_PATH,
    MimeSpoofingError,
    ingest_binary_asset,
    load_manifest_assets,
    sniff_file_signature,
)
from .provider import DualModeRAGProvider, build_runtime_mode_banner, resolve_api_key
from .retriever import HybridACLRerankRetriever, embed_bilingual, normalize_bilingual
from .schemas import (
    EvalMetricsReport,
    HealthResponse,
    IngestedAsset,
    QueryRequest,
    QueryResponseEnvelope,
    RedTeamReport,
    StructuredRAGAnswer,
    UserPrincipal,
    to_openai_strict_schema,
)
from .security import (
    OutputAndToolGuard,
    SpotlightingQuarantine,
    detect_direct_injection,
)
from .telemetry import (
    JsonlGenAISpanExporter,
    PIISecretRedactingSpanProcessor,
    TelemetryManager,
    redact_sensitive_text,
)

__all__ = [
    "DEFAULT_FIXTURES_DIR",
    "DEFAULT_MANIFEST_PATH",
    "DualModeRAGProvider",
    "EvalMetricsReport",
    "HealthResponse",
    "HybridACLRerankRetriever",
    "IngestedAsset",
    "JsonlGenAISpanExporter",
    "MIN_SEMANTIC_THRESHOLD",
    "MimeSpoofingError",
    "OutputAndToolGuard",
    "PIISecretRedactingSpanProcessor",
    "QueryRequest",
    "QueryResponseEnvelope",
    "RedTeamReport",
    "ServiceRuntime",
    "SpotlightingQuarantine",
    "StructuredRAGAnswer",
    "TelemetryManager",
    "TenantScopedSemanticCache",
    "UserPrincipal",
    "build_runtime_mode_banner",
    "create_app",
    "detect_direct_injection",
    "embed_bilingual",
    "ingest_binary_asset",
    "load_manifest_assets",
    "normalize_bilingual",
    "redact_sensitive_text",
    "resolve_api_key",
    "run_full_capstone_evaluation",
    "run_golden_eval_suite",
    "run_redteam_security_suite",
    "sniff_file_signature",
    "to_openai_strict_schema",
]
