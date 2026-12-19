#!/usr/bin/env python3
"""Track 01 / Station 08: Hybrid RAG (BM25 + Qdrant Dense + RRF) with Strict Pydantic v2 Citation Verification."""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams
from rank_bm25 import BM25Okapi

# Arabic orthographic normalization (diacritics + tatweel + Alef/Ya/Ta-Marbuta unification)
ARABIC_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
TOKEN_RE = re.compile(r"[a-z0-9_]+|[\u0621-\u064A0-9]+")

# Hyphenated alphanumeric identifiers (e.g., KB-02, ERR-409, AES-256, sa-central-1) stripped before numeric checks
ALPHANUM_ID_RE = re.compile(
    r"(?<![A-Za-z0-9_-])[A-Za-z][A-Za-z0-9_]*(?:-[A-Za-z0-9_]+)*-\d+(?:-[A-Za-z0-9_]+)*(?![A-Za-z0-9_-])"
)

# Standalone numbers and percentages (including Arabic-prefixed numbers such as "و99.94%")
NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_.])\d+(?:\.\d+)?(?:%(?![A-Za-z0-9_])|(?![A-Za-z0-9_%]|\.\d))")

# Bilingual function stopwords (normalized forms) so prepositions like "إلى" or "في" never bypass BM25 abstention
BILINGUAL_STOPWORDS: frozenset[str] = frozenset(
    {
        "ما",
        "وما",
        "من",
        "الي",
        "في",
        "علي",
        "عن",
        "مع",
        "او",
        "هذا",
        "هذه",
        "هو",
        "هي",
        "هل",
        "كيف",
        "متي",
        "ومتي",
        "اين",
        "له",
        "لها",
        "بها",
        "فيها",
        "التي",
        "الذي",
        "ان",
        "كل",
        "بعد",
        "قبل",
        "دون",
        "بين",
        "عند",
        "فقط",
        "وفق",
        "قد",
        "the",
        "is",
        "are",
        "was",
        "to",
        "of",
        "in",
        "on",
        "for",
        "and",
        "or",
        "a",
        "an",
        "what",
        "how",
        "when",
        "where",
    }
)


def normalize_bilingual(text: str) -> str:
    """Normalize Arabic orthography and Latin casing for reliable lexical matching & quote verification."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = ARABIC_DIACRITICS_RE.sub("", text)
    text = text.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي"}))
    # Convert Eastern Arabic-Indic digits to ASCII digits for consistent numeric grounding checks
    text = text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    return re.sub(r"\s+", " ", text).strip()


def tokenize_bilingual(text: str) -> list[str]:
    """Tokenize bilingual Arabic/English text after orthographic normalization and stopword filtering."""
    return [tok for tok in TOKEN_RE.findall(normalize_bilingual(text)) if tok not in BILINGUAL_STOPWORDS]


def extract_grounded_numbers(text: str, known_chunk_ids: Sequence[str] = ()) -> set[str]:
    """Extract factual numeric figures while ignoring chunk IDs and hyphenated alphanumeric identifiers.

    Strips both known retrieved chunk_ids (e.g., KB-01..KB-08) and generic hyphenated identifiers
    (e.g., ERR-409, AES-256, me-central-1) prior to numeric scanning so referencing a chunk_id inside
    claim.statement never causes a false-positive numeric_mismatch, while genuine numeric drift
    (30 vs 60, 90% vs 45%, Arabic-attached "و99.94%") is strictly caught.
    """
    cleaned = normalize_bilingual(text)
    normalized_ids = sorted({normalize_bilingual(cid) for cid in known_chunk_ids if cid}, key=len, reverse=True)
    for cid_norm in normalized_ids:
        cleaned = re.sub(rf"(?<![A-Za-z0-9_-]){re.escape(cid_norm)}(?![A-Za-z0-9_-])", " ", cleaned)
    cleaned = ALPHANUM_ID_RE.sub(" ", cleaned)
    return set(NUMBER_RE.findall(cleaned))


# ---------- Strict Pydantic v2 Data & Citation Contracts ----------


class KnowledgeChunk(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_id: str = Field(min_length=2, max_length=64)
    doc_title: str = Field(min_length=2)
    section: str = Field(min_length=1)
    text: str = Field(min_length=10)
    tenant_acl: str = Field(default="public")

    @property
    def contextual_text(self) -> str:
        """Anthropic Contextual Retrieval header prepended prior to indexing."""
        return f"[Document: {self.doc_title} | Section: {self.section}] {self.text}"


class RetrievedChunk(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk: KnowledgeChunk
    rrf_score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None


class CitedClaim(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    statement: str = Field(min_length=5, description="Single factual claim answering part of the user query.")
    chunk_id: str = Field(min_length=2, description="Exact chunk_id from the retrieved context.")
    verbatim_quote: str = Field(
        min_length=8,
        description="Exact verbatim substring copied from the referenced chunk supporting this claim.",
    )


class GroundedRAGResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    answer: str = Field(min_length=1)
    claims: list[CitedClaim] = Field(default_factory=list)
    abstained: bool
    abstention_reason: str | None = None

    @model_validator(mode="after")
    def _enforce_grounding_invariants(self) -> GroundedRAGResponse:
        if self.abstained:
            if self.claims:
                raise ValueError("Abstained response must not emit cited claims.")
            if not self.abstention_reason:
                raise ValueError("Abstained response must specify abstention_reason.")
        elif not self.claims:
            raise ValueError("Non-abstained RAG response must contain at least one CitedClaim.")
        return self


class CitationVerificationError(ValueError):
    """Raised when an LLM output fails deterministic grounding or citation checks."""

    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {detail}")


# ---------- Pluggable Interfaces (Real Models in Prod/Colab; Explicit Fixtures in CI) ----------


class EmbeddingModel(Protocol):
    dim: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class StructuredLLMClient(Protocol):
    def generate_grounded(self, query: str, retrieved: Sequence[RetrievedChunk]) -> GroundedRAGResponse: ...


# ---------- Hybrid Retriever: BM25Okapi + QdrantClient(":memory:") + RRF ----------


def rrf_fuse(ranked_lists: Sequence[Sequence[str]], k: int = 60) -> dict[str, float]:
    """Compute Reciprocal Rank Fusion scores: sum(1 / (k + rank)) across retrievers."""
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank_idx, chunk_id in enumerate(ranked, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank_idx)
    return scores


class HybridQdrantRetriever:
    """Real hybrid retriever combining Arabic-normalized BM25Okapi with Qdrant dense search via RRF."""

    COLLECTION_NAME = "sdc_rag_chunks"

    def __init__(self, chunks: Sequence[KnowledgeChunk], embedder: EmbeddingModel) -> None:
        if not chunks:
            raise ValueError("Knowledge corpus cannot be empty.")
        self._chunks = {c.chunk_id: c for c in chunks}
        self._ordered_ids = [c.chunk_id for c in chunks]
        self._embedder = embedder

        # 1. Sparse BM25 index over contextualized text
        tokenized = [tokenize_bilingual(c.contextual_text) for c in chunks]
        self._bm25 = BM25Okapi(tokenized)

        # 2. Real Qdrant vector collection (in-memory for zero-infra Colab/CI; swap URL for production)
        self._qdrant = QdrantClient(":memory:")
        self._qdrant.create_collection(
            collection_name=self.COLLECTION_NAME,
            vectors_config=VectorParams(size=embedder.dim, distance=Distance.COSINE),
        )
        vectors = embedder.embed([c.contextual_text for c in chunks])
        points = [
            PointStruct(
                id=idx,
                vector=vec,
                payload={"chunk_id": chunk.chunk_id, "tenant_acl": chunk.tenant_acl},
            )
            for idx, (chunk, vec) in enumerate(zip(chunks, vectors, strict=True), start=1)
        ]
        self._qdrant.upsert(collection_name=self.COLLECTION_NAME, points=points)

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        rrf_k: int = 60,
        min_bm25_or_dense_signal: float = 0.25,
        min_bm25_score: float = 0.5,
        tenant_acl: str | None = None,
    ) -> list[RetrievedChunk]:
        q_tokens = tokenize_bilingual(query)
        bm25_scores = self._bm25.get_scores(q_tokens) if q_tokens else [0.0] * len(self._ordered_ids)
        bm25_ranked_pairs = sorted(
            (
                (float(score), cid)
                for cid, score in zip(self._ordered_ids, bm25_scores, strict=True)
                if score >= min_bm25_score and (tenant_acl is None or self._chunks[cid].tenant_acl == tenant_acl)
            ),
            reverse=True,
        )
        bm25_ids = [cid for _, cid in bm25_ranked_pairs]

        q_vec = self._embedder.embed([query])[0]
        query_filter = (
            Filter(must=[FieldCondition(key="tenant_acl", match=MatchValue(value=tenant_acl))])
            if tenant_acl is not None
            else None
        )
        dense_hits = self._qdrant.query_points(
            collection_name=self.COLLECTION_NAME,
            query=q_vec,
            query_filter=query_filter,
            limit=max(top_k * 3, 6),
        ).points
        dense_pairs = [
            (float(hit.score), str(hit.payload["chunk_id"]))
            for hit in dense_hits
            if hit.payload and float(hit.score) >= min_bm25_or_dense_signal
        ]
        dense_ids = [cid for _, cid in dense_pairs]

        if not bm25_ids and not dense_ids:
            return []

        fused = rrf_fuse([bm25_ids, dense_ids], k=rrf_k)
        bm25_pos = {cid: i for i, cid in enumerate(bm25_ids, start=1)}
        dense_pos = {cid: i for i, cid in enumerate(dense_ids, start=1)}

        ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [
            RetrievedChunk(
                chunk=self._chunks[cid],
                rrf_score=round(score, 6),
                bm25_rank=bm25_pos.get(cid),
                dense_rank=dense_pos.get(cid),
            )
            for cid, score in ranked
        ]


# ---------- Multi-Layer Programmatic Citation Grounding Verifier ----------


def verify_grounded_response(
    response: GroundedRAGResponse, retrieved: Sequence[RetrievedChunk]
) -> GroundedRAGResponse:
    """Enforce deterministic grounding beyond naive regex index checks."""
    if response.abstained:
        return response

    allowed_chunks = {item.chunk.chunk_id: item.chunk for item in retrieved}
    known_ids = list(allowed_chunks.keys())

    for claim in response.claims:
        # Layer 1: Reject fabricated chunk IDs (e.g., [doc_99] not in retrieved context)
        if claim.chunk_id not in allowed_chunks:
            raise CitationVerificationError(
                "fabricated_chunk_id",
                f"Cited chunk_id '{claim.chunk_id}' is not in retrieved set {sorted(allowed_chunks)}.",
            )

        source_norm = normalize_bilingual(allowed_chunks[claim.chunk_id].contextual_text)
        quote_norm = normalize_bilingual(claim.verbatim_quote)

        # Layer 2: Verify verbatim quote actually exists inside the cited chunk
        if len(quote_norm) < 8 or quote_norm not in source_norm:
            raise CitationVerificationError(
                "ungrounded_quote",
                f"verbatim_quote '{claim.verbatim_quote}' not found verbatim in chunk '{claim.chunk_id}'.",
            )

        # Layer 3: Verify every numeric figure in claim.statement is anchored in the cited chunk
        # (stripping known chunk_ids and hyphenated alphanumeric identifiers prior to numeric scan)
        claim_nums = extract_grounded_numbers(claim.statement, known_ids)
        source_nums = extract_grounded_numbers(source_norm, known_ids)
        ungrounded_nums = claim_nums - source_nums
        if ungrounded_nums:
            raise CitationVerificationError(
                "numeric_mismatch",
                f"Claim cites numbers {sorted(ungrounded_nums)} absent from chunk '{claim.chunk_id}'.",
            )

    return response


class GroundedRAGPipeline:
    """End-to-end grounded RAG pipeline with hybrid retrieval, structured generation, and verification."""

    def __init__(
        self,
        retriever: HybridQdrantRetriever,
        llm_client: StructuredLLMClient,
    ) -> None:
        self._retriever = retriever
        self._llm = llm_client

    def answer(
        self,
        query: str,
        top_k: int = 3,
        fail_closed_on_violation: bool = False,
        tenant_acl: str | None = None,
    ) -> GroundedRAGResponse:
        retrieved = self._retriever.retrieve(query, top_k=top_k, tenant_acl=tenant_acl)
        if not retrieved:
            return GroundedRAGResponse(
                answer="لا تتوفر أدلة كافية في قاعدة المعرفة المعتمدة للإجابة عن هذا السؤال.",
                claims=[],
                abstained=True,
                abstention_reason="no_retrieved_evidence_above_threshold",
            )

        candidate = self._llm.generate_grounded(query, retrieved)
        try:
            return verify_grounded_response(candidate, retrieved)
        except CitationVerificationError as exc:
            if fail_closed_on_violation:
                return GroundedRAGResponse(
                    answer="تعذر توثيق الإجابة من المصادر المسترجعة بدقة؛ تم إيقاف العرض منعاً للهلوسة.",
                    claims=[],
                    abstained=True,
                    abstention_reason=f"verification_failed:{exc.code}",
                )
            raise


def load_corpus_json(corpus_path: Path) -> list[KnowledgeChunk]:
    """Load and validate bilingual KnowledgeChunk records from a JSON fixture."""
    raw = json.loads(corpus_path.read_text(encoding="utf-8"))
    return [KnowledgeChunk.model_validate(item) for item in raw]


def main() -> int:
    """Run a quick self-contained CLI verification demo using the station fixtures."""
    import importlib.util

    sys.modules.setdefault("sdc_t01_s08_rag_pipeline", sys.modules[__name__])
    providers_path = Path(__file__).resolve().with_name("providers.py")
    spec = importlib.util.spec_from_file_location("sdc_t01_s08_providers", providers_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load providers from {providers_path}")
    providers_mod = importlib.util.module_from_spec(spec)
    sys.modules["sdc_t01_s08_providers"] = providers_mod
    spec.loader.exec_module(providers_mod)

    fixtures_dir = Path(__file__).resolve().parent / "fixtures"
    chunks = load_corpus_json(fixtures_dir / "kb_corpus.json")
    embedder = providers_mod.DeterministicBilingualTestEmbedder()
    cassette = providers_mod.RecordedCassetteTestProvider(fixtures_dir / "recorded_llm_cassette.json")

    print(providers_mod.build_runtime_mode_banner(force_offline=True))
    retriever = HybridQdrantRetriever(chunks, embedder)
    rag = GroundedRAGPipeline(retriever, cassette)

    ar_en_query = "ما هي سياسة تدوير مفاتيح API ومتى تُلغى تلقائياً؟"
    resp = rag.answer(ar_en_query, top_k=3, tenant_acl="public")
    print(f"[Grounded] {resp.answer}")
    print(f"           claims={len(resp.claims)}, chunk_id={resp.claims[0].chunk_id}, abstained={resp.abstained}")

    ood_resp = rag.answer("ما سعر تذكرة القطار من الرياض إلى الدمام غداً؟", top_k=3, tenant_acl="public")
    print(f"[Abstain ] abstained={ood_resp.abstained}, reason={ood_resp.abstention_reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
