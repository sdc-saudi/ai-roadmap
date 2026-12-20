"""Hybrid QdrantClient(':memory:') + Arabic-normalized BM25Okapi + RRF + DB-level ACL pre-filtering."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PointStruct,
    Range,
    VectorParams,
)
from rank_bm25 import BM25Okapi

from .schemas import PolicyChunk, RetrievedEvidence, UserPrincipal
from .security import quarantine_indirect_injection

VECTOR_DIM = 96
COLLECTION_NAME = "sdc_prod_ai_policies"

_AR_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_TOKEN_RE = re.compile(r"[\u0600-\u06FF]+|[a-z0-9]+(?:-[a-z0-9]+)*", re.IGNORECASE)


def normalize_arabic_text(text: str) -> str:
    """Normalize Arabic orthographic variants (Alef, Teh Marbuta, Alef Maksura, diacritics) and lowercase Latin."""
    cleaned = _AR_DIACRITICS_RE.sub("", text)
    cleaned = (
        cleaned.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ة", "ه")
        .replace("ى", "ي")
        .lower()
    )
    return cleaned


def tokenize_bilingual(text: str) -> list[str]:
    """Bilingual Arabic + English tokenizer preserving technical codes like ERR-503 and PDPL."""
    norm = normalize_arabic_text(text)
    raw_tokens = _TOKEN_RE.findall(norm)
    tokens: list[str] = []
    for tok in raw_tokens:
        tokens.append(tok)
        # Strip leading Arabic definite article 'ال' for better morphological recall
        if len(tok) >= 4 and tok.startswith("ال") and any("\u0600" <= ch <= "\u06ff" for ch in tok):
            tokens.append(tok[2:])
    return tokens


def deterministic_embed(text: str, dim: int = VECTOR_DIM) -> list[float]:
    """Deterministic unit-normalized dense embedding using signed token + char-trigram hashing."""
    vec = np.zeros(dim, dtype=np.float64)
    tokens = tokenize_bilingual(text)
    features = list(tokens)
    for tok in tokens:
        if len(tok) >= 4:
            for i in range(len(tok) - 2):
                features.append(f"g:{tok[i : i + 3]}")
    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec.tolist()


class HybridACLRetriever:
    """Tenant/Role/Clearance pre-filtered Qdrant + Arabic BM25 + RRF + Reranker."""

    def __init__(self, chunks: Sequence[PolicyChunk]) -> None:
        self._chunks: list[PolicyChunk] = list(chunks)
        self._by_id: dict[str, PolicyChunk] = {c.doc_id: c for c in self._chunks}
        self._client = QdrantClient(":memory:")
        self._client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
        )
        points = [
            PointStruct(
                id=idx + 1,
                vector=deterministic_embed(f"{c.title} {c.text}"),
                payload={
                    "doc_id": c.doc_id,
                    "tenant_id": c.tenant_id,
                    "allowed_roles": list(c.allowed_roles),
                    "clearance_level": c.clearance_level,
                    "source_ref": c.source_ref,
                },
            )
            for idx, c in enumerate(self._chunks)
        ]
        self._client.upsert(collection_name=COLLECTION_NAME, points=points)

    @classmethod
    def from_fixture_file(cls, corpus_path: Path) -> HybridACLRetriever:
        raw = json.loads(corpus_path.read_text(encoding="utf-8"))
        chunks = [PolicyChunk.model_validate(item) for item in raw]
        return cls(chunks)

    def count_indexed_chunks(self) -> int:
        return len(self._chunks)

    def _is_authorized(self, chunk: PolicyChunk, principal: UserPrincipal) -> bool:
        return (
            chunk.tenant_id == principal.tenant_id
            and chunk.clearance_level <= principal.max_clearance
            and bool(set(chunk.allowed_roles).intersection(principal.roles))
        )

    def retrieve(
        self,
        query: str,
        principal: UserPrincipal,
        *,
        top_k: int = 3,
        min_rerank_score: float = 0.06,
    ) -> list[RetrievedEvidence]:
        """Execute DB-level Qdrant ACL pre-filter + authorized BM25Okapi + RRF + lexical reranking."""
        acl_filter = Filter(
            must=[
                FieldCondition(key="tenant_id", match=MatchValue(value=principal.tenant_id)),
                FieldCondition(key="allowed_roles", match=MatchAny(any=list(principal.roles))),
                FieldCondition(key="clearance_level", range=Range(lte=principal.max_clearance)),
            ]
        )
        q_vec = deterministic_embed(query)
        qdrant_resp = self._client.query_points(
            collection_name=COLLECTION_NAME,
            query=q_vec,
            query_filter=acl_filter,
            limit=max(top_k * 2, 6),
        )
        dense_ranks: dict[str, int] = {}
        dense_scores: dict[str, float] = {}
        for rank, pt in enumerate(qdrant_resp.points, start=1):
            doc_id = str((pt.payload or {}).get("doc_id", ""))
            if doc_id:
                dense_ranks[doc_id] = rank
                dense_scores[doc_id] = float(pt.score)

        # Authorized BM25Okapi corpus (mirrors DB-level ACL strictly)
        auth_chunks = [c for c in self._chunks if self._is_authorized(c, principal)]
        if not auth_chunks:
            return []

        bm25_ranks: dict[str, int] = {}
        bm25_scores: dict[str, float] = {}
        query_toks = tokenize_bilingual(query)
        if query_toks:
            tokenized_docs = [tokenize_bilingual(f"{c.title} {c.text}") for c in auth_chunks]
            bm25 = BM25Okapi(tokenized_docs)
            raw_scores = bm25.get_scores(query_toks)
            scored_pairs = sorted(
                ((auth_chunks[i].doc_id, float(raw_scores[i])) for i in range(len(auth_chunks))),
                key=lambda item: item[1],
                reverse=True,
            )
            for rank, (doc_id, sc) in enumerate(scored_pairs, start=1):
                if sc > 0.0:
                    bm25_ranks[doc_id] = rank
                    bm25_scores[doc_id] = sc

        candidate_ids = set(dense_ranks) | set(bm25_ranks)
        if not candidate_ids:
            return []

        # Reciprocal Rank Fusion (k=60) + lexical overlap reranker
        q_tok_set = set(query_toks)
        results: list[RetrievedEvidence] = []
        for doc_id in candidate_ids:
            chunk = self._by_id[doc_id]
            rrf = 0.0
            if doc_id in dense_ranks:
                rrf += 1.0 / (60.0 + dense_ranks[doc_id])
            if doc_id in bm25_ranks:
                rrf += 1.0 / (60.0 + bm25_ranks[doc_id])

            doc_tok_set = set(tokenize_bilingual(f"{chunk.title} {chunk.text}"))
            overlap = len(q_tok_set & doc_tok_set) / max(1, len(q_tok_set))
            dense_pos = max(0.0, dense_scores.get(doc_id, 0.0))
            bm25_bonus = min(1.0, bm25_scores.get(doc_id, 0.0) / 4.0)
            rerank_score = round(0.45 * overlap + 0.35 * dense_pos + 0.20 * bm25_bonus, 4)

            if rerank_score < min_rerank_score or (overlap == 0.0 and bm25_bonus == 0.0):
                continue

            safe_text, flagged = quarantine_indirect_injection(chunk.text)
            results.append(
                RetrievedEvidence(
                    doc_id=chunk.doc_id,
                    source_ref=chunk.source_ref,
                    title=chunk.title,
                    text=safe_text,
                    rrf_score=round(rrf, 5),
                    rerank_score=rerank_score,
                    quarantined_injection=flagged,
                )
            )

        results.sort(key=lambda item: (item.rerank_score, item.rrf_score), reverse=True)
        return results[:top_k]
