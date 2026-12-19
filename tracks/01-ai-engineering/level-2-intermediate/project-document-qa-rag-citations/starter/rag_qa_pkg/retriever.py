"""Hybrid Tenant-Isolated Retriever: Real QdrantClient(':memory:') + Arabic-Normalized BM25Okapi + RRF."""

from __future__ import annotations

import json
import uuid
import warnings
from collections.abc import Sequence
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    HnswConfigDiff,
    MatchValue,
    PointStruct,
    SearchParams,
    VectorParams,
)
from rank_bm25 import BM25Okapi

from .embeddings import EmbeddingProvider, tokenize_bilingual
from .schemas import PolicyChunk, RetrievedEvidence


def load_policy_corpus(corpus_path: Path) -> list[PolicyChunk]:
    """Load and strictly validate bilingual policy chunks from policy_corpus.json."""
    raw = json.loads(corpus_path.read_text(encoding="utf-8"))
    return [PolicyChunk.model_validate(item) for item in raw["chunks"]]


def rrf_fuse(ranked_lists: Sequence[Sequence[str]], *, k: int = 60) -> dict[str, float]:
    """Reciprocal Rank Fusion across heterogeneous retriever rank lists."""
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank_idx, chunk_id in enumerate(ranked, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank_idx)
    return scores


class HybridTenantRetriever:
    """Combines Qdrant dense pre-filtering with Arabic-normalized BM25Okapi via RRF and strict tenant isolation."""

    COLLECTION_NAME = "sdc_l2_capstone_policies"

    def __init__(self, chunks: Sequence[PolicyChunk], embedder: EmbeddingProvider) -> None:
        if not chunks:
            raise ValueError("Policy corpus cannot be empty.")
        self._chunks = {c.chunk_id: c for c in chunks}
        self._ordered_ids = [c.chunk_id for c in chunks]
        self._embedder = embedder
        self.tenants = sorted({c.tenant_id for c in chunks})

        # 1. Sparse Arabic-normalized BM25Okapi index
        tokenized_docs = [tokenize_bilingual(c.contextual_text) for c in chunks]
        self._bm25 = BM25Okapi(tokenized_docs)

        # 2. Real QdrantClient(":memory:") index with HNSW config & payload fields
        self._qdrant = QdrantClient(":memory:")
        hnsw_diff = HnswConfigDiff(m=16, ef_construct=128)
        self._qdrant.create_collection(
            collection_name=self.COLLECTION_NAME,
            vectors_config=VectorParams(size=embedder.dim, distance=Distance.COSINE, hnsw_config=hnsw_diff),
            hnsw_config=hnsw_diff,
        )
        vectors = embedder.embed([c.contextual_text for c in chunks])
        points = [
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"sdc:capstone:{chunk.chunk_id}")),
                vector=vec,
                payload={
                    "chunk_id": chunk.chunk_id,
                    "tenant_id": chunk.tenant_id,
                    "doc_type": chunk.doc_type,
                    "published_ts": chunk.published_ts,
                },
            )
            for chunk, vec in zip(chunks, vectors, strict=True)
        ]
        self._qdrant.upsert(collection_name=self.COLLECTION_NAME, points=points)

    @property
    def indexed_count(self) -> int:
        return int(self._qdrant.count(collection_name=self.COLLECTION_NAME, exact=True).count)

    def close(self) -> None:
        self._qdrant.close()

    def retrieve(
        self,
        query: str,
        *,
        tenant_id: str,
        doc_type: str | None = None,
        top_k: int = 3,
        rrf_k: int = 60,
        min_dense_score: float = 0.25,
        min_bm25_score: float = 1.2,
    ) -> list[RetrievedEvidence]:
        """Execute strict tenant-isolated Hybrid RRF retrieval (Qdrant pre-filter + BM25 tenant mask)."""
        # 1. BM25 with strict tenant_id (+ optional doc_type) pre-mask
        q_tokens = tokenize_bilingual(query)
        raw_bm25 = self._bm25.get_scores(q_tokens) if q_tokens else [0.0] * len(self._ordered_ids)
        bm25_score_map: dict[str, float] = {}
        bm25_pairs: list[tuple[float, str]] = []
        for cid, sc in zip(self._ordered_ids, raw_bm25, strict=True):
            ch = self._chunks[cid]
            if ch.tenant_id != tenant_id:
                continue
            if doc_type is not None and ch.doc_type != doc_type:
                continue
            fsc = float(sc)
            bm25_score_map[cid] = fsc
            if fsc >= min_bm25_score:
                bm25_pairs.append((fsc, cid))
        bm25_pairs.sort(key=lambda pair: pair[0], reverse=True)
        bm25_ranked = [cid for _, cid in bm25_pairs]

        # 2. Qdrant dense pre-filtering on tenant_id (+ optional doc_type)
        must_conds = [FieldCondition(key="tenant_id", match=MatchValue(value=tenant_id))]
        if doc_type is not None:
            must_conds.append(FieldCondition(key="doc_type", match=MatchValue(value=doc_type)))
        q_filter = Filter(must=must_conds)
        q_vec = self._embedder.embed([query])[0]

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"Local mode performs exact.*search_params.*",
                category=UserWarning,
            )
            q_resp = self._qdrant.query_points(
                collection_name=self.COLLECTION_NAME,
                query=q_vec,
                limit=max(top_k * 3, 6),
                query_filter=q_filter,
                search_params=SearchParams(hnsw_ef=64),
                with_payload=True,
            )

        dense_score_map: dict[str, float] = {}
        dense_ranked: list[str] = []
        for pt in q_resp.points:
            cid = str(pt.payload["chunk_id"])
            fsc = float(pt.score)
            dense_score_map[cid] = fsc
            if fsc >= min_dense_score:
                dense_ranked.append(cid)

        if not bm25_ranked and not dense_ranked:
            return []

        fused = rrf_fuse([bm25_ranked, dense_ranked], k=rrf_k)
        bm25_pos = {cid: idx for idx, cid in enumerate(bm25_ranked, start=1)}
        dense_pos = {cid: idx for idx, cid in enumerate(dense_ranked, start=1)}

        ordered = sorted(fused.items(), key=lambda item: item[1], reverse=True)[:top_k]
        return [
            RetrievedEvidence(
                chunk=self._chunks[cid],
                rrf_score=round(score, 6),
                bm25_rank=bm25_pos.get(cid),
                dense_rank=dense_pos.get(cid),
                dense_score=round(dense_score_map.get(cid, 0.0), 6),
                bm25_score=round(bm25_score_map.get(cid, 0.0), 6),
            )
            for cid, score in ordered
        ]
