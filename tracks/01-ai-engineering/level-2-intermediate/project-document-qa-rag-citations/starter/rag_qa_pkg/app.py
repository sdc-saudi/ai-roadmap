"""Production-pattern FastAPI Grounded Document Q&A RAG Service with lifespan Qdrant+BM25 indexing."""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request

from .embeddings import DeterministicPolicyFixtureEmbedder, OpenAIEmbeddingAdapter
from .provider import DEFAULT_CASSETTE_PATH, GroundedLLMProvider
from .retriever import HybridTenantRetriever, load_policy_corpus
from .schemas import (
    GroundedQAAnswer,
    HealthResponse,
    QARequest,
    QAResponseEnvelope,
)
from .verifier import CitationVerificationError, verify_grounded_answer

DEFAULT_CORPUS_PATH = Path(__file__).resolve().parent.parent / "fixtures" / "policy_corpus.json"


@dataclass
class ServiceState:
    retriever: HybridTenantRetriever
    provider: GroundedLLMProvider
    http_client: httpx.AsyncClient


def create_app(
    *,
    corpus_path: Path = DEFAULT_CORPUS_PATH,
    cassette_path: Path = DEFAULT_CASSETTE_PATH,
    force_offline: bool = True,
) -> FastAPI:
    """Build the FastAPI Grounded Document Q&A service with clean async lifespan resource management."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        chunks = load_policy_corpus(corpus_path)
        http_client = httpx.AsyncClient(timeout=30.0)
        provider = GroundedLLMProvider(
            http_client=http_client,
            force_offline=force_offline,
            cassette_path=cassette_path,
        )
        embedder = (
            OpenAIEmbeddingAdapter() if provider.is_live else DeterministicPolicyFixtureEmbedder()
        )
        retriever = HybridTenantRetriever(chunks, embedder)
        provider.start()
        app.state.rag = ServiceState(retriever=retriever, provider=provider, http_client=http_client)
        try:
            yield
        finally:
            provider.stop()
            retriever.close()
            await http_client.aclose()

    app = FastAPI(
        title="SDC Document Q&A RAG Service (L2 Capstone)",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        state: ServiceState = request.app.state.rag
        return HealthResponse(
            status="ok",
            indexed_chunks=state.retriever.indexed_count,
            qdrant_collection=state.retriever.COLLECTION_NAME,
            runtime_mode=state.provider.runtime_mode,
            tenants=state.retriever.tenants,
        )

    @app.post("/v1/qa", response_model=QAResponseEnvelope)
    async def answer_qa(body: QARequest, request: Request) -> QAResponseEnvelope:
        t0 = time.perf_counter()
        state: ServiceState = request.app.state.rag
        req_id = f"req-{uuid.uuid4().hex[:10]}"

        retrieved = state.retriever.retrieve(
            body.query,
            tenant_id=body.tenant_id,
            doc_type=body.doc_type,
            top_k=body.top_k,
        )
        retrieved_ids = [ev.chunk.chunk_id for ev in retrieved]

        # Pre-generation Evidence Gate: abstain cleanly without invoking LLM when no evidence matches
        if not retrieved:
            abstain = GroundedQAAnswer(
                answer="لا تتوفر أدلة مصرح بها داخل قاعدة المعرفة لهذا المستأجر للإجابة على السؤال.",
                claims=[],
                abstained=True,
                abstention_reason="no_retrieved_evidence_above_threshold",
            )
            return QAResponseEnvelope(
                request_id=req_id,
                tenant_id=body.tenant_id,
                runtime_mode=state.provider.runtime_mode,
                verification_passed=True,
                provider_invoked=False,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                retrieved_chunk_ids=[],
                result=abstain,
            )

        candidate = await state.provider.generate_grounded(
            query=body.query,
            retrieved=retrieved,
            adversarial_scenario=body.adversarial_scenario,
        )

        try:
            verified = verify_grounded_answer(candidate, retrieved)
            verification_passed = True
        except CitationVerificationError as exc:
            if not body.fail_closed:
                raise HTTPException(
                    status_code=422,
                    detail={"error_code": exc.code, "message": str(exc)},
                ) from exc
            verified = GroundedQAAnswer(
                answer="تم حجب الإجابة تلقائياً لعدم اجتياز فحص التحقق البرمجي من الاستشهادات والأرقام.",
                claims=[],
                abstained=True,
                abstention_reason=f"verification_failed:{exc.code}",
            )
            verification_passed = False

        return QAResponseEnvelope(
            request_id=req_id,
            tenant_id=body.tenant_id,
            runtime_mode=state.provider.runtime_mode,
            verification_passed=verification_passed,
            provider_invoked=True,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            retrieved_chunk_ids=retrieved_ids,
            result=verified,
        )

    return app
