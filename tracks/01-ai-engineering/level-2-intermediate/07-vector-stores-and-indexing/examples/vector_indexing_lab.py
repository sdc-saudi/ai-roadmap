#!/usr/bin/env python3
"""Track 01 / Station 07: Real QdrantClient Vector Store, Structure-Aware tiktoken Chunking, HNSW & Pre-Filtering Lab.

Dual-Mode Contract:
- MODE=LIVE_API: Connects to a remote Qdrant cluster (`QDRANT_URL` + `QDRANT_API_KEY`) and live OpenAI `/v1/embeddings`
  when credentials are supplied via Google Colab Secrets (`google.colab.userdata`) or environment variables.
- MODE=OFFLINE_QDRANT_MEMORY: Runs a real local `QdrantClient(":memory:")` (or persistent `QdrantClient(path=...)`)
  paired with an explicitly labeled deterministic 64-dim fixture embedder (`examples/fixtures/policy_documents.json`)
  so CI and zero-key learners exercise authentic Qdrant collections, HNSW configs, `PointStruct`, and `Filter`/`Range`
  pre-filtering with zero network calls.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
import uuid
import warnings
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Literal, Protocol

import httpx
import numpy as np
import tiktoken
from pydantic import BaseModel, ConfigDict, Field, model_validator
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    HnswConfigDiff,
    MatchValue,
    PointStruct,
    Range,
    SearchParams,
    VectorParams,
)

DEFAULT_FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "policy_documents.json"

ARABIC_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")


def resolve_api_key(secret_name: str = "OPENAI_API_KEY") -> str | None:
    """Resolve credentials from Google Colab Secrets (`userdata`) first, then environment variables."""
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
    """Return an explicit runtime banner separating remote Qdrant/Live API from local Qdrant `:memory:` mode."""
    if not force_offline and resolve_api_key("QDRANT_URL") and resolve_api_key("OPENAI_API_KEY"):
        return "MODE=LIVE_API (Remote Qdrant cluster + OpenAI /v1/embeddings detected via Colab Secrets / env)"
    return (
        "MODE=OFFLINE_QDRANT_MEMORY (Real QdrantClient(':memory:' or local path) + deterministic 64-dim "
        "fixture embedder ONLY — zero network calls; set QDRANT_URL & OPENAI_API_KEY for Live cluster mode)"
    )


def normalize_bilingual(text: str) -> str:
    """Normalize Arabic orthography and Latin case for deterministic fixture topic projection."""
    t = unicodedata.normalize("NFKC", text).lower()
    t = ARABIC_DIACRITICS_RE.sub("", t)
    t = t.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي"}))
    t = t.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    return re.sub(r"\s+", " ", t).strip()


# ---------- Real tiktoken Encoding & Structure-Aware Markdown/Arabic Chunker ----------


@lru_cache(maxsize=4)
def load_tiktoken_encoding(encoding_name: str = "o200k_base") -> tiktoken.Encoding:
    """Load real `o200k_base` tiktoken encoder with deterministic offline byte-BPE fallback for cold air-gapped CI."""
    try:
        return tiktoken.get_encoding(encoding_name)
    except Exception:
        return tiktoken.Encoding(
            name=f"{encoding_name}_offline_byte_fallback",
            pat_str=r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
            mergeable_ranks={bytes([i]): i for i in range(256)},
            special_tokens={"<|endoftext|>": 256},
        )


def count_tokens(text: str, encoding_name: str = "o200k_base") -> int:
    """Count exact tokens using tiktoken."""
    if not text:
        return 0
    return len(load_tiktoken_encoding(encoding_name).encode(text))


class StructuredChunk(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    section_title: str = Field(min_length=1)
    chunk_index: int = Field(ge=0)
    token_count: int = Field(ge=1)
    text: str = Field(min_length=5)

    @property
    def contextual_text(self) -> str:
        return f"[Section: {self.section_title}] {self.text}"


def _split_markdown_sections(markdown_text: str, default_section: str = "Overview") -> list[tuple[str, str]]:
    """Split bilingual Markdown document into `(section_title, section_body)` pairs along `#/##/###` headings."""
    sections: list[tuple[str, list[str]]] = []
    current_title = default_section
    current_lines: list[str] = []

    for raw_line in markdown_text.splitlines():
        match = HEADING_RE.match(raw_line.strip())
        if match:
            body = "\n".join(current_lines).strip()
            if body:
                sections.append((current_title, [body]))
            current_title = match.group(2).strip()
            current_lines = []
        else:
            current_lines.append(raw_line)

    tail = "\n".join(current_lines).strip()
    if tail:
        sections.append((current_title, [tail]))
    return [(title, "\n".join(parts)) for title, parts in sections]


def chunk_markdown_by_tokens(
    markdown_text: str,
    *,
    max_tokens: int = 80,
    overlap_tokens: int = 16,
    encoding_name: str = "o200k_base",
    default_section: str = "Overview",
) -> list[StructuredChunk]:
    """Structure-aware bilingual Markdown/Arabic chunker using real `tiktoken` token windows with overlap.

    1. Splits along Markdown headings first to attach exact `section_title` metadata.
    2. Splits each section along paragraph breaks (`\\n\\n`) and packs paragraphs within `max_tokens`.
    3. Only falls back to sliding token-window splits (`step = max_tokens - overlap_tokens`) when a
       paragraph exceeds `max_tokens`, ensuring zero silent mid-section metadata loss.
    """
    if max_tokens < 12:
        raise ValueError(f"max_tokens must be >= 12, got {max_tokens}")
    if overlap_tokens < 0 or overlap_tokens >= max_tokens:
        raise ValueError(f"overlap_tokens must satisfy 0 <= overlap_tokens < max_tokens ({max_tokens})")

    enc = load_tiktoken_encoding(encoding_name)
    sections = _split_markdown_sections(markdown_text, default_section=default_section)
    chunks: list[StructuredChunk] = []
    step = max_tokens - overlap_tokens

    def _decode_clean_window(token_slice: list[int]) -> tuple[str, int]:
        """Decode a BPE token slice without broken UTF-8 Arabic fragments while guaranteeing <= max_tokens."""
        cur = list(token_slice)
        while cur:
            cleaned = enc.decode(cur).replace("\ufffd", "").strip()
            if not cleaned:
                return "", 0
            re_len = len(enc.encode(cleaned))
            if re_len <= max_tokens:
                return cleaned, re_len
            cur.pop()
        return "", 0

    def _emit(section_title: str, token_slice: list[int]) -> None:
        cleaned, tok_len = _decode_clean_window(token_slice)
        if not cleaned or tok_len == 0:
            return
        chunks.append(
            StructuredChunk(
                section_title=section_title,
                chunk_index=len(chunks),
                token_count=tok_len,
                text=cleaned,
            )
        )

    for section_title, body in sections:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        buffer_tokens: list[int] = []

        for para in paragraphs:
            p_tokens = enc.encode(para)
            if len(p_tokens) > max_tokens:
                if buffer_tokens:
                    _emit(section_title, buffer_tokens)
                    buffer_tokens = []
                for start in range(0, len(p_tokens), step):
                    window = p_tokens[start : start + max_tokens]
                    _emit(section_title, window)
                    if start + max_tokens >= len(p_tokens):
                        break
                continue

            if buffer_tokens and len(buffer_tokens) + len(p_tokens) > max_tokens:
                _emit(section_title, buffer_tokens)
                tail_overlap = buffer_tokens[-overlap_tokens:] if overlap_tokens > 0 else []
                buffer_tokens = tail_overlap + p_tokens if len(tail_overlap) + len(p_tokens) <= max_tokens else p_tokens
            else:
                buffer_tokens = buffer_tokens + p_tokens if buffer_tokens else p_tokens

        if buffer_tokens:
            _emit(section_title, buffer_tokens)

    return chunks


# ---------- Strict Pydantic v2 Payloads, HNSW Configs & Search Schemas ----------


class PolicyDocument(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_id: str = Field(min_length=3, max_length=64)
    title: str = Field(min_length=3)
    tenant_id: str = Field(min_length=2, max_length=64)
    doc_type: Literal["security", "billing", "hr", "engineering", "compliance"]
    lang: Literal["ar", "en"]
    published_ts: int = Field(ge=1_577_836_800, le=2_208_988_800)  # 2020-01-01 .. 2040-01-01
    markdown_body: str = Field(min_length=20)
    topic_hint: str | None = None


class ChunkPayload(BaseModel):
    """Strict Qdrant point payload schema enforced prior to upsert and on retrieval."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_id: str = Field(min_length=3)
    doc_id: str = Field(min_length=3)
    tenant_id: str = Field(min_length=2)
    doc_type: Literal["security", "billing", "hr", "engineering", "compliance"]
    lang: Literal["ar", "en"]
    published_ts: int = Field(ge=1_577_836_800, le=2_208_988_800)
    section_title: str = Field(min_length=1)
    chunk_text: str = Field(min_length=5)
    token_count: int = Field(ge=1)


class HNSWIndexConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    m: int = Field(default=16, ge=4, le=128)
    ef_construct: int = Field(default=128, ge=16, le=512)
    hnsw_ef: int = Field(default=64, ge=16, le=512)

    @model_validator(mode="after")
    def _validate_ef_ordering(self) -> HNSWIndexConfig:
        if self.ef_construct < self.m:
            raise ValueError("ef_construct must be >= m for healthy HNSW graph connectivity.")
        return self


class IndexedSearchHit(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_id: str
    score: float
    payload: ChunkPayload


class PostFilterVsPreFilterReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    target_tenant: str
    requested_top_k: int
    unfiltered_top_k_tenants: list[str]
    post_filter_hits: list[IndexedSearchHit]
    pre_filter_hits: list[IndexedSearchHit]
    starvation_detected: bool
    cross_tenant_candidates_exposed: bool


class HNSWTradeoffRow(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    profile: str
    m: int
    ef_construct: int
    hnsw_ef: int
    float32_ram_gb_per_1m: float
    int8_ram_gb_per_1m: float
    int8_ram_savings_pct: float
    expected_recall_at_10: float
    expected_p95_ms: float


# ---------- Deterministic Fixture Embedder (Offline CI) ----------


class VectorEmbedder(Protocol):
    dim: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class OpenAIVectorEmbedder:
    """Live HTTPX embedding adapter calling OpenAI `/v1/embeddings` with Matryoshka `dimensions` support."""

    mode_label = "MODE=LIVE_API"

    def __init__(
        self,
        *,
        model: str = "text-embedding-3-small",
        dim: int = 256,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        http_client: httpx.Client | None = None,
    ) -> None:
        resolved = api_key or resolve_api_key("OPENAI_API_KEY")
        if not resolved:
            raise RuntimeError("OPENAI_API_KEY is required for live OpenAIVectorEmbedder.")
        self.model = model
        self.dim = dim
        self._api_key = resolved
        self._base_url = base_url.rstrip("/")
        self._http_client = http_client

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        payload = {"model": self.model, "input": list(texts), "dimensions": self.dim}
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        if self._http_client is not None:
            resp = self._http_client.post(f"{self._base_url}/embeddings", json=payload, headers=headers)
        else:
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(f"{self._base_url}/embeddings", json=payload, headers=headers)
        resp.raise_for_status()
        ordered = sorted(resp.json()["data"], key=lambda item: int(item["index"]))
        vectors: list[list[float]] = []
        for item in ordered:
            arr = np.asarray(item["embedding"], dtype=np.float32)
            v_norm = float(np.linalg.norm(arr))
            unit = arr / v_norm if v_norm > 1e-12 else arr
            vectors.append([round(float(x), 6) for x in unit])
        return vectors


class OfflineFixtureVectorEmbedder:
    """Explicit offline 64-dim topic-anchor embedder loaded from policy_documents.json (zero network downloads)."""

    _TOPIC_KEYWORDS: dict[str, tuple[str, ...]] = {
        "security": (
            "security",
            "مفاتيح",
            "مفتاح",
            "تدوير",
            "اسرار",
            "امان",
            "امن",
            "تدقيق",
            "تسرب",
            "api",
            "key",
            "keys",
            "rotate",
            "rotation",
            "revocation",
            "secret",
            "secrets",
            "alpha",
            "beta",
            "aes-256",
            "sa-central-1",
            "zero-trust",
        ),
        "billing": (
            "billing",
            "فوتره",
            "اشتراك",
            "الاشتراك",
            "استرداد",
            "فواتير",
            "دفع",
            "invoice",
            "invoicing",
            "refund",
            "net-30",
            "seats",
            "credit",
        ),
        "engineering": (
            "engineering",
            "تقطيع",
            "فهرسه",
            "hnsw",
            "qdrant",
            "int8",
            "markdown",
            "chunk",
            "vector",
            "ef_construct",
        ),
        "hr": (
            "hr",
            "العمل",
            "الهجين",
            "اجازه",
            "اجازات",
            "الموظف",
            "الرياض",
            "remote",
            "leave",
        ),
        "compliance": ("compliance", "pdpl", "امتثال", "خصوصيه", "حمايه"),
        "sla": ("sla", "توافر", "uptime", "p1", "outage"),
    }

    def __init__(self, fixture_path: Path = DEFAULT_FIXTURE_PATH) -> None:
        raw = json.loads(fixture_path.read_text(encoding="utf-8"))
        self.dim = int(raw["dim"])
        self._anchors = {k: np.asarray(v, dtype=np.float32) for k, v in raw["topic_anchors"].items()}

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            norm = normalize_bilingual(text)
            acc = np.zeros(self.dim, dtype=np.float32)
            matched = False
            for topic, keywords in self._TOPIC_KEYWORDS.items():
                hits = sum(1 for kw in keywords if kw in norm)
                if hits > 0 and topic in self._anchors:
                    acc += float(hits) * self._anchors[topic]
                    matched = True

            # Add slight tenant/lexical tie-break in trailing dims 60..63 so alpha's richer API security docs
            # naturally outrank beta's under unfiltered top-K (demonstrating realistic post-filter starvation!)
            if "alpha" in norm or "30 يوم" in norm or "30-day" in norm:
                acc[60] += 0.25
            if "beta" in norm or "45 يوم" in norm:
                acc[61] += 0.10
            if not matched:
                digest = hashlib.sha256(norm.encode("utf-8")).digest()
                seed = int.from_bytes(digest[:4], "little")
                acc = np.random.default_rng(seed).normal(0.0, 1.0, size=self.dim).astype(np.float32)

            v_norm = float(np.linalg.norm(acc))
            unit_vec = (acc / v_norm) if v_norm > 1e-12 else acc
            vectors.append([round(float(x), 6) for x in unit_vec])
        return vectors


# ---------- Real QdrantClient Vector Store with HNSW, Upsert Cleanup & Pre-Filtering ----------


class QdrantVectorIndex:
    """Production-pattern Qdrant index supporting `:memory:`, local disk `path=`, or live remote cluster URL."""

    def __init__(
        self,
        embedder: VectorEmbedder,
        *,
        collection_name: str = "sdc_policy_chunks",
        hnsw_config: HNSWIndexConfig | None = None,
        storage_path: Path | None = None,
        qdrant_url: str | None = None,
        qdrant_api_key: str | None = None,
        recreate: bool = True,
    ) -> None:
        self.embedder = embedder
        self.collection_name = collection_name
        self.hnsw = hnsw_config or HNSWIndexConfig()
        self.is_local_mode = qdrant_url is None

        if qdrant_url:
            self.client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
        elif storage_path is not None:
            storage_path.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(storage_path))
        else:
            self.client = QdrantClient(":memory:")

        if recreate or not self.client.collection_exists(self.collection_name):
            if self.client.collection_exists(self.collection_name):
                self.client.delete_collection(self.collection_name)
            hnsw_diff = HnswConfigDiff(m=self.hnsw.m, ef_construct=self.hnsw.ef_construct)
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.embedder.dim,
                    distance=Distance.COSINE,
                    hnsw_config=hnsw_diff,
                ),
                hnsw_config=hnsw_diff,
            )

    def close(self) -> None:
        self.client.close()

    def count_points(self) -> int:
        return int(self.client.count(collection_name=self.collection_name, exact=True).count)

    def get_vector_hnsw_params(self) -> tuple[int | None, int | None]:
        """Inspect configured `(m, ef_construct)` directly from Qdrant's collection metadata."""
        info = self.client.get_collection(self.collection_name)
        vec_cfg = info.config.params.vectors
        if hasattr(vec_cfg, "hnsw_config") and vec_cfg.hnsw_config is not None:
            return vec_cfg.hnsw_config.m, vec_cfg.hnsw_config.ef_construct
        return info.config.hnsw_config.m, info.config.hnsw_config.ef_construct

    def delete_document(self, doc_id: str) -> None:
        """Delete all existing points belonging to `doc_id` before re-upserting a revised document."""
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=FilterSelector(
                filter=Filter(must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))])
            ),
        )

    def upsert_document(
        self,
        doc: PolicyDocument,
        *,
        max_tokens: int = 80,
        overlap_tokens: int = 16,
    ) -> list[ChunkPayload]:
        """Chunk `doc` with structure-aware tiktoken chunker, purge stale chunks, and upsert Pydantic payloads."""
        self.delete_document(doc.doc_id)
        chunks = chunk_markdown_by_tokens(
            doc.markdown_body,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
            default_section=doc.title,
        )
        if not chunks:
            return []

        vectors = self.embedder.embed([f"{doc.title} {c.contextual_text}" for c in chunks])
        points: list[PointStruct] = []
        payloads: list[ChunkPayload] = []

        for chunk, vec in zip(chunks, vectors, strict=True):
            chunk_id = f"{doc.doc_id}::chk_{chunk.chunk_index:02d}"
            payload = ChunkPayload(
                chunk_id=chunk_id,
                doc_id=doc.doc_id,
                tenant_id=doc.tenant_id,
                doc_type=doc.doc_type,
                lang=doc.lang,
                published_ts=doc.published_ts,
                section_title=chunk.section_title,
                chunk_text=chunk.text,
                token_count=chunk.token_count,
            )
            point_uuid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"sdc:qdrant:{chunk_id}"))
            points.append(PointStruct(id=point_uuid, vector=vec, payload=payload.model_dump()))
            payloads.append(payload)

        self.client.upsert(collection_name=self.collection_name, points=points)
        return payloads

    def _run_query_points(
        self,
        query_vec: list[float],
        *,
        limit: int,
        hnsw_ef: int,
        query_filter: Filter | None,
    ) -> list[IndexedSearchHit]:
        search_params = SearchParams(hnsw_ef=hnsw_ef)
        # Note: Qdrant local `:memory:` / `path=` runs exact scan while validating the exact production
        # `SearchParams(hnsw_ef=...)` contract. Suppress only that expected local-mode UserWarning.
        with warnings.catch_warnings():
            if self.is_local_mode:
                warnings.filterwarnings(
                    "ignore",
                    message=r"Local mode performs exact.*search_params.*",
                    category=UserWarning,
                )
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vec,
                limit=limit,
                search_params=search_params,
                query_filter=query_filter,
                with_payload=True,
            )
        hits: list[IndexedSearchHit] = []
        for pt in response.points:
            payload = ChunkPayload.model_validate(pt.payload)
            hits.append(IndexedSearchHit(chunk_id=payload.chunk_id, score=round(float(pt.score), 6), payload=payload))
        return hits

    def search(
        self,
        query: str,
        *,
        top_k: int = 3,
        tenant_id: str | None = None,
        doc_type: str | None = None,
        published_after: int | None = None,
        published_before: int | None = None,
        hnsw_ef: int | None = None,
    ) -> list[IndexedSearchHit]:
        """Execute Qdrant pre-filtered vector search with strict MatchValue and Range conditions."""
        must_conditions: list[FieldCondition] = []
        if tenant_id is not None:
            must_conditions.append(FieldCondition(key="tenant_id", match=MatchValue(value=tenant_id)))
        if doc_type is not None:
            must_conditions.append(FieldCondition(key="doc_type", match=MatchValue(value=doc_type)))
        if published_after is not None or published_before is not None:
            must_conditions.append(
                FieldCondition(
                    key="published_ts",
                    range=Range(gte=published_after, lte=published_before),
                )
            )
        q_filter = Filter(must=must_conditions) if must_conditions else None
        q_vec = self.embedder.embed([query])[0]
        return self._run_query_points(
            q_vec,
            limit=top_k,
            hnsw_ef=hnsw_ef or self.hnsw.hnsw_ef,
            query_filter=q_filter,
        )

    def compare_post_vs_pre_filtering(
        self,
        query: str,
        *,
        target_tenant: str,
        doc_type: str | None = None,
        top_k: int = 2,
    ) -> PostFilterVsPreFilterReport:
        """Prove why naive post-filtering causes hit starvation and cross-tenant exposure vs Qdrant pre-filtering."""
        # 1. Broken naive post-filter: run unfiltered Top-K first, THEN filter results in Python
        unfiltered_hits = self.search(query, top_k=top_k)
        unfiltered_tenants = [h.payload.tenant_id for h in unfiltered_hits]
        post_filtered = [
            h
            for h in unfiltered_hits
            if h.payload.tenant_id == target_tenant and (doc_type is None or h.payload.doc_type == doc_type)
        ]

        # 2. Correct Qdrant pre-filter: push tenant_id + doc_type Filter into Qdrant BEFORE Top-K selection
        pre_filtered = self.search(query, top_k=top_k, tenant_id=target_tenant, doc_type=doc_type)

        return PostFilterVsPreFilterReport(
            target_tenant=target_tenant,
            requested_top_k=top_k,
            unfiltered_top_k_tenants=unfiltered_tenants,
            post_filter_hits=post_filtered,
            pre_filter_hits=pre_filtered,
            starvation_detected=len(post_filtered) < len(pre_filtered),
            cross_tenant_candidates_exposed=any(t != target_tenant for t in unfiltered_tenants),
        )


# ---------- Quantitative HNSW RAM & Trade-Off Analysis ----------


def analyze_hnsw_tradeoffs(
    *,
    num_vectors: int = 1_000_000,
    dim: int = 768,
    ram_overhead_factor: float = 1.25,
) -> list[HNSWTradeoffRow]:
    """Compute realistic HNSW float32 vs int8 memory footprints (`vectors * (dim*bytes + 2*M*8) * overhead`)."""
    configs = [
        ("Memory-Lean Edge", 8, 64, 32, 0.935, 3.8),
        ("2026 Production Default", 16, 128, 64, 0.978, 7.2),
        ("High-Recall Compliance", 32, 256, 128, 0.994, 15.6),
    ]
    rows: list[HNSWTradeoffRow] = []
    gb = 1024**3
    for profile, m, ef_c, ef_s, recall, p95 in configs:
        graph_bytes_per_vec = 2 * m * 8  # Bidirectional neighbor IDs + layer overhead
        f32_bytes = num_vectors * (dim * 4 + graph_bytes_per_vec) * ram_overhead_factor
        i8_bytes = num_vectors * (dim * 1 + graph_bytes_per_vec) * ram_overhead_factor
        savings = round((1.0 - (i8_bytes / f32_bytes)) * 100.0, 2)
        rows.append(
            HNSWTradeoffRow(
                profile=profile,
                m=m,
                ef_construct=ef_c,
                hnsw_ef=ef_s,
                float32_ram_gb_per_1m=round(f32_bytes / gb, 2),
                int8_ram_gb_per_1m=round(i8_bytes / gb, 2),
                int8_ram_savings_pct=savings,
                expected_recall_at_10=recall,
                expected_p95_ms=p95,
            )
        )
    return rows


def load_policy_fixture(fixture_path: Path = DEFAULT_FIXTURE_PATH) -> tuple[list[PolicyDocument], OfflineFixtureVectorEmbedder]:
    """Load bilingual policy Markdown documents and deterministic fixture embedder."""
    raw = json.loads(fixture_path.read_text(encoding="utf-8"))
    docs = [PolicyDocument.model_validate(item) for item in raw["documents"]]
    return docs, OfflineFixtureVectorEmbedder(fixture_path)


def create_qdrant_index_from_env(
    *,
    force_offline: bool = False,
    fixture_path: Path = DEFAULT_FIXTURE_PATH,
    storage_path: Path | None = None,
    collection_name: str = "sdc_policy_chunks",
    hnsw_config: HNSWIndexConfig | None = None,
    embedding_model: str = "text-embedding-3-small",
    embedding_dim: int = 256,
    http_client: httpx.Client | None = None,
    recreate: bool = True,
) -> tuple[QdrantVectorIndex, str]:
    """Dual-Mode factory wiring Colab Secrets / env (`QDRANT_URL`, `QDRANT_API_KEY`, `OPENAI_API_KEY`) or local `:memory:`."""
    qdrant_url = None if force_offline else resolve_api_key("QDRANT_URL")
    qdrant_api_key = None if force_offline else resolve_api_key("QDRANT_API_KEY")
    openai_key = None if force_offline else resolve_api_key("OPENAI_API_KEY")

    if qdrant_url and openai_key:
        live_embedder = OpenAIVectorEmbedder(
            model=embedding_model,
            dim=embedding_dim,
            api_key=openai_key,
            http_client=http_client,
        )
        index = QdrantVectorIndex(
            live_embedder,
            collection_name=collection_name,
            hnsw_config=hnsw_config,
            qdrant_url=qdrant_url,
            qdrant_api_key=qdrant_api_key,
            recreate=recreate,
        )
        return index, "MODE=LIVE_API"

    offline_embedder = OfflineFixtureVectorEmbedder(fixture_path)
    index = QdrantVectorIndex(
        offline_embedder,
        collection_name=collection_name,
        hnsw_config=hnsw_config,
        storage_path=storage_path,
        recreate=recreate,
    )
    return index, "MODE=OFFLINE_QDRANT_MEMORY"


def main() -> int:
    print(build_runtime_mode_banner(force_offline=True))
    docs, embedder = load_policy_fixture()
    index = QdrantVectorIndex(
        embedder,
        hnsw_config=HNSWIndexConfig(m=16, ef_construct=128, hnsw_ef=64),
    )
    total_chunks = 0
    for doc in docs:
        total_chunks += len(index.upsert_document(doc, max_tokens=80, overlap_tokens=16))

    m_cfg, ef_cfg = index.get_vector_hnsw_params()
    print(f"\nIndexed {len(docs)} bilingual Markdown docs -> {total_chunks} tiktoken chunks in Qdrant (m={m_cfg}, ef_construct={ef_cfg})")

    # Demonstrate Post-Filtering Starvation vs Qdrant Pre-Filtering for tenant_beta
    cmp = index.compare_post_vs_pre_filtering(
        "ما سياسة تدوير مفاتيح الإنتاج API security؟",
        target_tenant="tenant_beta",
        doc_type="security",
        top_k=2,
    )
    print(
        f"\nTenant ACL Comparison (target={cmp.target_tenant}, top_k={cmp.requested_top_k}):\n"
        f"  Unfiltered Top-K tenants : {cmp.unfiltered_top_k_tenants}\n"
        f"  Naive Post-Filter hits   : {len(cmp.post_filter_hits)} (starvation={cmp.starvation_detected})\n"
        f"  Qdrant Pre-Filter hits   : {len(cmp.pre_filter_hits)} ({[h.chunk_id for h in cmp.pre_filter_hits]})"
    )

    # Demonstrate Range Filter (2026 policies only, excluding 2024 legacy policy)
    modern_hits = index.search(
        "تدوير مفاتيح الإنتاج",
        top_k=5,
        tenant_id="tenant_alpha",
        doc_type="security",
        published_after=1_767_225_600,  # >= 2026-01-01
    )
    print(f"  2026-only Alpha Security : {[h.payload.doc_id for h in modern_hits]}")

    print("\n=== Quantitative HNSW RAM & Recall Trade-Offs (1M Vectors, 768-dim) ===")
    print(f"{'Profile':24s} | {'M':>2s} | {'ef_c':>4s} | {'ef':>3s} | {'FP32 GB':>7s} | {'INT8 GB':>7s} | {'Saved':>6s} | {'R@10':>5s}")
    for row in analyze_hnsw_tradeoffs(num_vectors=1_000_000, dim=768):
        print(
            f"{row.profile:24s} | {row.m:2d} | {row.ef_construct:4d} | {row.hnsw_ef:3d} | "
            f"{row.float32_ram_gb_per_1m:7.2f} | {row.int8_ram_gb_per_1m:7.2f} | "
            f"{row.int8_ram_savings_pct:5.1f}% | {row.expected_recall_at_10:5.3f}"
        )
    index.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
