"""Modular bilingual Document Q&A RAG with Citations package (Track 01 / Level 2 Capstone)."""

from __future__ import annotations

from .app import DEFAULT_CORPUS_PATH, ServiceState, create_app
from .embeddings import (
    DeterministicPolicyFixtureEmbedder,
    OpenAIEmbeddingAdapter,
    normalize_bilingual,
    resolve_api_key,
    tokenize_bilingual,
)
from .evaluator import DEFAULT_GOLDEN_PATH, load_golden_eval_cases, run_golden_eval_gate
from .provider import (
    DEFAULT_CASSETTE_PATH,
    GroundedLLMProvider,
    RecordedQAVCRRouter,
    build_runtime_mode_banner,
)
from .retriever import HybridTenantRetriever, load_policy_corpus, rrf_fuse
from .schemas import (
    CitedClaim,
    GoldenEvalCase,
    GoldenEvalReport,
    GroundedQAAnswer,
    HealthResponse,
    PolicyChunk,
    QARequest,
    QAResponseEnvelope,
    RetrievedEvidence,
    export_openai_strict_schema,
)
from .verifier import CitationVerificationError, extract_grounded_numbers, verify_grounded_answer

__all__ = [
    "CitationVerificationError",
    "CitedClaim",
    "DEFAULT_CASSETTE_PATH",
    "DEFAULT_CORPUS_PATH",
    "DEFAULT_GOLDEN_PATH",
    "DeterministicPolicyFixtureEmbedder",
    "GoldenEvalCase",
    "GoldenEvalReport",
    "GroundedLLMProvider",
    "GroundedQAAnswer",
    "HealthResponse",
    "HybridTenantRetriever",
    "OpenAIEmbeddingAdapter",
    "PolicyChunk",
    "QARequest",
    "QAResponseEnvelope",
    "RecordedQAVCRRouter",
    "RetrievedEvidence",
    "ServiceState",
    "build_runtime_mode_banner",
    "create_app",
    "export_openai_strict_schema",
    "extract_grounded_numbers",
    "load_golden_eval_cases",
    "load_policy_corpus",
    "normalize_bilingual",
    "resolve_api_key",
    "rrf_fuse",
    "run_golden_eval_gate",
    "tokenize_bilingual",
    "verify_grounded_answer",
]
