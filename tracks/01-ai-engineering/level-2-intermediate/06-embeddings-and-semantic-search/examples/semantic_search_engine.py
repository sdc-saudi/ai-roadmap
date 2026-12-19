#!/usr/bin/env python3
"""Track 01 / Station 06: Multilingual Dense Embeddings, Arabic-Normalized BM25, Hybrid RRF & Matryoshka (MRL) Benchmark.

Dual-Mode Contract:
- MODE=LIVE_API: Uses `sentence-transformers` (e.g., `BAAI/bge-m3` / `intfloat/multilingual-e5-small`) OR
  OpenAI `/v1/embeddings` via `httpx` + `resolve_api_key` (Google Colab Secrets -> env).
- MODE=OFFLINE_VERIFIED_EMBEDDING_FIXTURE: Uses an explicitly labeled, deterministic, L2-normalized 256-dim
  Matryoshka-ordered multilingual fixture (`examples/fixtures/multilingual_embeddings_fixture.json`) so CI
  and zero-key learners run reproducible benchmarks without downloading multi-GB Hugging Face weights.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Protocol

import httpx
import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from rank_bm25 import BM25Okapi

DEFAULT_FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "multilingual_embeddings_fixture.json"

# Arabic diacritics (tashkeel) + tatweel stripped during orthographic normalization
ARABIC_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*|[\u0621-\u064A0-9]+")

BILINGUAL_STOPWORDS: frozenset[str] = frozenset(
    {
        "في",
        "من",
        "الي",
        "علي",
        "عن",
        "مع",
        "او",
        "ما",
        "هي",
        "هو",
        "هل",
        "كيف",
        "متي",
        "دون",
        "عند",
        "كل",
        "التي",
        "الذي",
        "ان",
        "هذا",
        "هذه",
        "ولا",
        "اريد",
        "ارغب",
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "are",
        "was",
        "what",
        "how",
        "when",
        "of",
        "in",
        "on",
        "to",
        "a",
        "an",
    }
)


def resolve_api_key(secret_name: str = "OPENAI_API_KEY") -> str | None:
    """Resolve API credentials from Google Colab Secrets (`userdata`) first, then environment variables."""
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        val = userdata.get(secret_name)
        if val:
            return str(val).strip()
    except Exception:
        pass
    env_val = os.getenv(secret_name)
    return env_val.strip() if env_val else None


def build_runtime_mode_banner(*, force_offline: bool = False) -> str:
    """Return an explicit, honest banner separating Live Embedding API/Model from Offline Verified Fixture."""
    if not force_offline and resolve_api_key("OPENAI_API_KEY"):
        return (
            "MODE=LIVE_API (OpenAI /v1/embeddings key detected via Colab Secrets or environment; "
            "live network embedding calls enabled)"
        )
    return (
        "MODE=OFFLINE_VERIFIED_EMBEDDING_FIXTURE (deterministic L2-normalized 256-dim Matryoshka test fixture "
        "ONLY — NOT a live neural model; set OPENAI_API_KEY or run SentenceTransformerLiveEmbedder in Colab)"
    )


# ---------- Arabic Orthographic Normalization & Tokenization ----------


def normalize_arabic_text(text: str) -> str:
    """Normalize Arabic alef/yaa/taa-marbuta, remove tashkeel/tatweel, map Eastern digits, and lowercase Latin."""
    normalized = unicodedata.normalize("NFKC", text).lower()
    normalized = ARABIC_DIACRITICS_RE.sub("", normalized)
    normalized = normalized.translate(
        str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي"})
    )
    normalized = normalized.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    return re.sub(r"\s+", " ", normalized).strip()


def tokenize_bilingual(text: str) -> list[str]:
    """Tokenize bilingual Arabic/English text preserving policy/error codes (e.g., POL-409, ERR-503)."""
    return [tok for tok in TOKEN_RE.findall(normalize_arabic_text(text)) if tok not in BILINGUAL_STOPWORDS]


# ---------- Strict Pydantic v2 Data & Benchmark Schemas ----------


class DocumentRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_id: str = Field(min_length=2, max_length=32)
    lang: Literal["ar", "en"]
    domain: str = Field(min_length=2)
    title: str = Field(min_length=2)
    text: str = Field(min_length=10)

    @property
    def full_text(self) -> str:
        return f"{self.title} {self.text}"


class EvalQuery(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    query_id: str = Field(min_length=2)
    query: str = Field(min_length=2)
    category: Literal["arabic_synonym", "cross_lingual", "exact_code", "bilingual_semantic"]
    expected_doc_id: str = Field(min_length=2)


class SearchHit(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_id: str
    score: float
    rank: int = Field(ge=1)
    lang: Literal["ar", "en"]
    title: str


class CategoryMetricRow(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    category: str
    query_count: int = Field(ge=1)
    bm25_recall_at_1: float = Field(ge=0.0, le=1.0)
    dense_recall_at_1: float = Field(ge=0.0, le=1.0)
    hybrid_recall_at_1: float = Field(ge=0.0, le=1.0)
    hybrid_recall_at_3: float = Field(ge=0.0, le=1.0)
    bm25_zero_score_count: int = Field(ge=0)


class MatryoshkaDimensionReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    dim: int = Field(ge=1)
    bytes_per_vector: int = Field(ge=4)
    ram_savings_pct: float = Field(ge=0.0, le=100.0)
    recall_at_1: float = Field(ge=0.0, le=1.0)
    recall_at_3: float = Field(ge=0.0, le=1.0)
    mrr: float = Field(ge=0.0, le=1.0)


class RetrievalBenchmarkReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    runtime_mode: str
    total_documents: int = Field(ge=1)
    total_queries: int = Field(ge=1)
    overall_bm25_recall_at_1: float = Field(ge=0.0, le=1.0)
    overall_dense_recall_at_1: float = Field(ge=0.0, le=1.0)
    overall_hybrid_recall_at_1: float = Field(ge=0.0, le=1.0)
    overall_hybrid_recall_at_3: float = Field(ge=0.0, le=1.0)
    by_category: list[CategoryMetricRow]
    matryoshka_curve: list[MatryoshkaDimensionReport]


# ---------- Vector Math & Matryoshka Truncation ----------


def l2_normalize_matrix(matrix: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization to unit vectors (float32) so dot product == cosine similarity."""
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 1e-12 else arr.copy()
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return (arr / safe_norms).astype(np.float32)


def truncate_and_renormalize(vectors: np.ndarray, target_dim: int) -> np.ndarray:
    """Apply Matryoshka Representation Learning (MRL) prefix truncation followed by L2 re-normalization."""
    arr = np.asarray(vectors, dtype=np.float32)
    full_dim = arr.shape[-1]
    if target_dim <= 0 or target_dim > full_dim:
        raise ValueError(f"target_dim must be in [1, {full_dim}], got {target_dim}")
    sliced = arr[..., :target_dim]
    return l2_normalize_matrix(sliced)


# ---------- Dual-Mode Dense Encoders ----------


class DenseEmbedder(Protocol):
    dim: int
    mode_label: str

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


class OfflineFixtureMatryoshkaEmbedder:
    """Explicit offline deterministic 256-dim Matryoshka embedding fixture for zero-download CI & testing."""

    mode_label = "MODE=OFFLINE_VERIFIED_EMBEDDING_FIXTURE"

    def __init__(self, fixture_path: Path = DEFAULT_FIXTURE_PATH) -> None:
        raw = json.loads(fixture_path.read_text(encoding="utf-8"))
        self.dim = int(raw["dimension"])
        self._lookup: dict[str, np.ndarray] = {}

        for doc in raw["documents"]:
            vec = l2_normalize_matrix(np.asarray(doc["embedding_256"], dtype=np.float32))
            self._lookup[normalize_arabic_text(doc["text"])] = vec
            self._lookup[normalize_arabic_text(f"{doc['title']} {doc['text']}")] = vec
            self._lookup[normalize_arabic_text(doc["doc_id"])] = vec

        for q in raw["eval_queries"]:
            vec = l2_normalize_matrix(np.asarray(q["embedding_256"], dtype=np.float32))
            self._lookup[normalize_arabic_text(q["query"])] = vec

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        rows: list[np.ndarray] = []
        for text in texts:
            key = normalize_arabic_text(text)
            if key in self._lookup:
                rows.append(self._lookup[key])
            else:
                # Deterministic fallback for arbitrary unseen text in interactive exploration
                digest_seed = int.from_bytes(key.encode("utf-8")[:8].ljust(8, b"\0"), "little") % (2**31 - 1)
                fallback = np.random.default_rng(digest_seed).normal(0.0, 1.0, size=self.dim).astype(np.float32)
                rows.append(l2_normalize_matrix(fallback))
        return np.stack(rows, axis=0)


class OpenAIEmbeddingsClient:
    """Live HTTPX client for OpenAI-compatible `/v1/embeddings` endpoints with Matryoshka `dimensions` support."""

    mode_label = "MODE=LIVE_API"

    def __init__(
        self,
        *,
        model: str = "text-embedding-3-small",
        dimensions: int = 256,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        http_client: httpx.Client | None = None,
    ) -> None:
        resolved = api_key or resolve_api_key("OPENAI_API_KEY")
        if not resolved:
            raise RuntimeError("OPENAI_API_KEY is required for live OpenAIEmbeddingsClient.")
        self.model = model
        self.dim = dimensions
        self._api_key = resolved
        self._base_url = base_url.rstrip("/")
        self._client = http_client

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        payload = {"model": self.model, "input": list(texts), "dimensions": self.dim}
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        if self._client is not None:
            resp = self._client.post(f"{self._base_url}/embeddings", json=payload, headers=headers)
        else:
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(f"{self._base_url}/embeddings", json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        ordered = sorted(data["data"], key=lambda item: int(item["index"]))
        vectors = np.asarray([item["embedding"] for item in ordered], dtype=np.float32)
        return l2_normalize_matrix(vectors)


class SentenceTransformerLiveEmbedder:
    """Live local/Colab multilingual dense encoder (e.g., `BAAI/bge-m3` or `intfloat/multilingual-e5-small`)."""

    mode_label = "MODE=LIVE_SENTENCE_TRANSFORMER"

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small") -> None:
        from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

        self._model = SentenceTransformer(model_name)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        encoded = self._model.encode(list(texts), normalize_embeddings=True, convert_to_numpy=True)
        return l2_normalize_matrix(np.asarray(encoded, dtype=np.float32))


# ---------- Dense Cosine (NumPy), Arabic BM25, and Hybrid RRF Indexes ----------


class DenseCosineIndex:
    """Vectorized NumPy dense cosine similarity index with optional Matryoshka dimension truncation."""

    def __init__(
        self,
        docs: Sequence[DocumentRecord],
        embedder: DenseEmbedder,
        *,
        active_dim: int | None = None,
    ) -> None:
        if not docs:
            raise ValueError("Document corpus cannot be empty.")
        self.docs = list(docs)
        self.embedder = embedder
        self.active_dim = active_dim or embedder.dim
        raw_matrix = embedder.embed([d.full_text for d in self.docs])
        self.doc_matrix = truncate_and_renormalize(raw_matrix, self.active_dim)

    def search(self, query: str, *, top_k: int = 3, min_score: float = -1.0) -> list[SearchHit]:
        if top_k <= 0:
            raise ValueError("top_k must be >= 1")
        if not (-1.0 <= min_score <= 1.0):
            raise ValueError("min_score must be within [-1.0, 1.0]")
        q_raw = self.embedder.embed([query])[0]
        q_vec = truncate_and_renormalize(q_raw, self.active_dim)
        # Since both doc_matrix rows and q_vec are L2 unit-normalized, dot product == cosine similarity
        scores = self.doc_matrix @ q_vec
        order = np.argsort(-scores)
        hits: list[SearchHit] = []
        for idx in order:
            sc = float(scores[int(idx)])
            if sc < min_score:
                continue
            doc = self.docs[int(idx)]
            hits.append(SearchHit(doc_id=doc.doc_id, score=round(sc, 6), rank=len(hits) + 1, lang=doc.lang, title=doc.title))
            if len(hits) >= top_k:
                break
        return hits


class ArabicBM25Index:
    """Real BM25Okapi lexical retriever powered by Arabic orthographic normalization."""

    def __init__(self, docs: Sequence[DocumentRecord]) -> None:
        if not docs:
            raise ValueError("Document corpus cannot be empty.")
        self.docs = list(docs)
        self._id_to_idx = {doc.doc_id: idx for idx, doc in enumerate(self.docs)}
        tokenized = [tokenize_bilingual(doc.full_text) for doc in self.docs]
        self._bm25 = BM25Okapi(tokenized)

    def score_for_doc(self, query: str, doc_id: str) -> float:
        q_tokens = tokenize_bilingual(query)
        if not q_tokens or doc_id not in self._id_to_idx:
            return 0.0
        scores = self._bm25.get_scores(q_tokens)
        return round(float(scores[self._id_to_idx[doc_id]]), 6)

    def search(self, query: str, *, top_k: int = 3, min_score: float = 1e-6) -> list[SearchHit]:
        if top_k <= 0:
            raise ValueError("top_k must be >= 1")
        q_tokens = tokenize_bilingual(query)
        if not q_tokens:
            return []
        scores = self._bm25.get_scores(q_tokens)
        scored_pairs = sorted(
            ((float(sc), idx) for idx, sc in enumerate(scores) if float(sc) >= min_score),
            key=lambda item: item[0],
            reverse=True,
        )
        hits: list[SearchHit] = []
        for sc, idx in scored_pairs[:top_k]:
            doc = self.docs[idx]
            hits.append(SearchHit(doc_id=doc.doc_id, score=round(sc, 6), rank=len(hits) + 1, lang=doc.lang, title=doc.title))
        return hits


class HybridRRFSearchEngine:
    """Reciprocal Rank Fusion (RRF) combining Dense Cosine search with Arabic-normalized BM25."""

    def __init__(
        self,
        docs: Sequence[DocumentRecord],
        embedder: DenseEmbedder,
        *,
        active_dim: int | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.docs = list(docs)
        self._doc_map = {d.doc_id: d for d in self.docs}
        self.dense = DenseCosineIndex(self.docs, embedder, active_dim=active_dim)
        self.bm25 = ArabicBM25Index(self.docs)
        self.rrf_k = rrf_k

    def search(self, query: str, *, top_k: int = 3, bm25_weight: float = 1.0, dense_weight: float = 1.0) -> list[SearchHit]:
        candidate_k = len(self.docs)
        dense_hits = self.dense.search(query, top_k=candidate_k)
        bm25_hits = self.bm25.search(query, top_k=candidate_k)

        rrf_scores: dict[str, float] = {}
        for hit in dense_hits:
            rrf_scores[hit.doc_id] = rrf_scores.get(hit.doc_id, 0.0) + dense_weight / (self.rrf_k + hit.rank)
        for hit in bm25_hits:
            rrf_scores[hit.doc_id] = rrf_scores.get(hit.doc_id, 0.0) + bm25_weight / (self.rrf_k + hit.rank)

        ordered = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
        return [
            SearchHit(
                doc_id=doc_id,
                score=round(score, 6),
                rank=rank,
                lang=self._doc_map[doc_id].lang,
                title=self._doc_map[doc_id].title,
            )
            for rank, (doc_id, score) in enumerate(ordered, start=1)
        ]


# ---------- Fixture Loading & Benchmarks ----------


def load_benchmark_fixture(
    fixture_path: Path = DEFAULT_FIXTURE_PATH,
) -> tuple[list[DocumentRecord], list[EvalQuery], OfflineFixtureMatryoshkaEmbedder]:
    """Load the deterministic bilingual policy corpus, eval queries, and 256-dim Matryoshka fixture embedder."""
    raw = json.loads(fixture_path.read_text(encoding="utf-8"))
    docs = [
        DocumentRecord(
            doc_id=d["doc_id"],
            lang=d["lang"],
            domain=d["domain"],
            title=d["title"],
            text=d["text"],
        )
        for d in raw["documents"]
    ]
    queries = [
        EvalQuery(
            query_id=q["query_id"],
            query=q["query"],
            category=q["category"],
            expected_doc_id=q["expected_doc_id"],
        )
        for q in raw["eval_queries"]
    ]
    embedder = OfflineFixtureMatryoshkaEmbedder(fixture_path)
    return docs, queries, embedder


def evaluate_matryoshka_truncation(
    docs: Sequence[DocumentRecord],
    queries: Sequence[EvalQuery],
    embedder: DenseEmbedder,
    *,
    dims: Sequence[int] = (256, 128, 64, 32, 16),
    top_k: int = 3,
) -> list[MatryoshkaDimensionReport]:
    """Measure Recall@1, Recall@K, MRR, and float32 RAM savings across Matryoshka truncation dimensions."""
    semantic_queries = [q for q in queries if q.category != "exact_code"]
    if not semantic_queries:
        raise ValueError("At least one semantic/cross-lingual query is required for Matryoshka evaluation.")

    full_bytes = embedder.dim * 4
    reports: list[MatryoshkaDimensionReport] = []
    for dim in dims:
        index = DenseCosineIndex(docs, embedder, active_dim=dim)
        r1 = 0
        rk = 0
        mrr_sum = 0.0
        for q in semantic_queries:
            hits = index.search(q.query, top_k=len(docs))
            ranked_ids = [h.doc_id for h in hits]
            rank = ranked_ids.index(q.expected_doc_id) + 1
            if rank == 1:
                r1 += 1
            if rank <= top_k:
                rk += 1
            mrr_sum += 1.0 / rank

        n = len(semantic_queries)
        vec_bytes = dim * 4
        savings = round((1.0 - (vec_bytes / full_bytes)) * 100.0, 2)
        reports.append(
            MatryoshkaDimensionReport(
                dim=dim,
                bytes_per_vector=vec_bytes,
                ram_savings_pct=savings,
                recall_at_1=round(r1 / n, 4),
                recall_at_3=round(rk / n, 4),
                mrr=round(mrr_sum / n, 4),
            )
        )
    return reports


def run_side_by_side_benchmark(
    fixture_path: Path = DEFAULT_FIXTURE_PATH,
    *,
    force_offline: bool = True,
) -> RetrievalBenchmarkReport:
    """Run the full side-by-side Dense vs Arabic-BM25 vs Hybrid RRF + Matryoshka truncation benchmark."""
    docs, queries, embedder = load_benchmark_fixture(fixture_path)
    hybrid = HybridRRFSearchEngine(docs, embedder, active_dim=embedder.dim)

    categories = ("arabic_synonym", "cross_lingual", "exact_code", "bilingual_semantic")
    category_rows: list[CategoryMetricRow] = []
    tot_bm25_r1 = 0
    tot_dense_r1 = 0
    tot_hyb_r1 = 0
    tot_hyb_r3 = 0

    for cat in categories:
        cat_queries = [q for q in queries if q.category == cat]
        if not cat_queries:
            continue
        b_r1 = d_r1 = h_r1 = h_r3 = b_zero = 0
        for q in cat_queries:
            bm25_hits = hybrid.bm25.search(q.query, top_k=3)
            dense_hits = hybrid.dense.search(q.query, top_k=3)
            hyb_hits = hybrid.search(q.query, top_k=3)

            if hybrid.bm25.score_for_doc(q.query, q.expected_doc_id) == 0.0:
                b_zero += 1
            if bm25_hits and bm25_hits[0].doc_id == q.expected_doc_id:
                b_r1 += 1
            if dense_hits and dense_hits[0].doc_id == q.expected_doc_id:
                d_r1 += 1
            if hyb_hits and hyb_hits[0].doc_id == q.expected_doc_id:
                h_r1 += 1
            if any(h.doc_id == q.expected_doc_id for h in hyb_hits):
                h_r3 += 1

        tot_bm25_r1 += b_r1
        tot_dense_r1 += d_r1
        tot_hyb_r1 += h_r1
        tot_hyb_r3 += h_r3
        n = len(cat_queries)
        category_rows.append(
            CategoryMetricRow(
                category=cat,
                query_count=n,
                bm25_recall_at_1=round(b_r1 / n, 4),
                dense_recall_at_1=round(d_r1 / n, 4),
                hybrid_recall_at_1=round(h_r1 / n, 4),
                hybrid_recall_at_3=round(h_r3 / n, 4),
                bm25_zero_score_count=b_zero,
            )
        )

    mrl_curve = evaluate_matryoshka_truncation(docs, queries, embedder)
    total_q = len(queries)
    return RetrievalBenchmarkReport(
        runtime_mode=build_runtime_mode_banner(force_offline=force_offline),
        total_documents=len(docs),
        total_queries=total_q,
        overall_bm25_recall_at_1=round(tot_bm25_r1 / total_q, 4),
        overall_dense_recall_at_1=round(tot_dense_r1 / total_q, 4),
        overall_hybrid_recall_at_1=round(tot_hyb_r1 / total_q, 4),
        overall_hybrid_recall_at_3=round(tot_hyb_r3 / total_q, 4),
        by_category=category_rows,
        matryoshka_curve=mrl_curve,
    )


def main() -> int:
    report = run_side_by_side_benchmark(force_offline=True)
    print(report.runtime_mode)
    print(f"\nCorpus: {report.total_documents} bilingual docs | Eval Queries: {report.total_queries}")
    print("\n=== Dense Cosine (256d) vs Arabic-BM25 vs Hybrid RRF ===")
    print(f"{'Category':20s} | {'N':2s} | {'BM25@1':6s} | {'Dense@1':7s} | {'Hybrid@1':8s} | {'BM25==0':7s}")
    for row in report.by_category:
        print(
            f"{row.category:20s} | {row.query_count:2d} | {row.bm25_recall_at_1:6.2f} | "
            f"{row.dense_recall_at_1:7.2f} | {row.hybrid_recall_at_1:8.2f} | {row.bm25_zero_score_count:7d}"
        )
    print(
        f"OVERALL Recall@1 -> BM25={report.overall_bm25_recall_at_1:.2f} | "
        f"Dense={report.overall_dense_recall_at_1:.2f} | Hybrid={report.overall_hybrid_recall_at_1:.2f}"
    )

    print("\n=== Matryoshka Representation Learning (MRL) Truncation Curve ===")
    print(f"{'Dim':>4s} | {'Bytes/Vec':>9s} | {'RAM Saved':>9s} | {'Recall@1':>8s} | {'Recall@3':>8s} | {'MRR':>6s}")
    for row in report.matryoshka_curve:
        print(
            f"{row.dim:4d} | {row.bytes_per_vector:9d} | {row.ram_savings_pct:8.2f}% | "
            f"{row.recall_at_1:8.3f} | {row.recall_at_3:8.3f} | {row.mrr:6.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
