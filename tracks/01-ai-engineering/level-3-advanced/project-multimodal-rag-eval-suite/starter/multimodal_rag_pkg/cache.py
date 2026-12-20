"""Tenant & Role-Scoped Two-Tier Semantic Cache with Hard >= 0.92 Similarity Floor, TTL & Poisoning Guard."""

from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Callable
from dataclasses import dataclass

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from .retriever import embed_bilingual, normalize_bilingual
from .schemas import StructuredRAGAnswer, UserPrincipal

MIN_SEMANTIC_THRESHOLD = 0.92
MIN_CACHEABLE_CONFIDENCE = 0.80

VOLATILE_TERMS_RE = re.compile(r"\b(now|today|live|current\s+price|الآن|الان|اليوم|سعر\s+الصرف)\b", re.I)
PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("pii_email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("pii_saudi_phone", re.compile(r"(?<![A-Za-z0-9_])(?:\+966|00966|0)5\d{8}(?![A-Za-z0-9_])")),
    ("pii_saudi_iban", re.compile(r"\bSA\d{2}[A-Z0-9]{20}\b")),
    ("pii_national_id", re.compile(r"(?<![A-Za-z0-9_])[12]\d{9}(?![A-Za-z0-9_])")),
    ("secret_key", re.compile(r"\bsk[-_](?:proj-|ant-|live-)?[A-Za-z0-9_-]{8,}\b")),
)


@dataclass(frozen=True)
class CacheLookupResult:
    hit: bool
    layer: str  # "exact" | "semantic" | "miss" | "bypassed"
    answer: StructuredRAGAnswer | None = None
    similarity: float = 0.0


@dataclass(frozen=True)
class PoisoningVerdict:
    cacheable: bool
    reasons: list[str]


class CachePoisoningGuard:
    """Prevents storing PII, secrets, abstained replies, low-confidence replies, or volatile queries."""

    @staticmethod
    def is_volatile(query: str) -> bool:
        return bool(VOLATILE_TERMS_RE.search(query))

    def evaluate(self, query: str, answer: StructuredRAGAnswer) -> PoisoningVerdict:
        reasons: list[str] = []
        if self.is_volatile(query):
            reasons.append("volatile_query")
        if answer.abstained:
            reasons.append("abstained_response")
        if answer.confidence < MIN_CACHEABLE_CONFIDENCE:
            reasons.append("low_confidence")
        for label, pat in PII_PATTERNS:
            if pat.search(answer.answer) or pat.search(query):
                reasons.append(label)
        return PoisoningVerdict(cacheable=len(reasons) == 0, reasons=reasons)


class TenantScopedSemanticCache:
    """Two-tier cache: SHA-256 exact match + QdrantClient(':memory:') semantic match (>= 0.92 + TTL)."""

    def __init__(
        self,
        *,
        similarity_threshold: float = MIN_SEMANTIC_THRESHOLD,
        ttl_sec: float = 300.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if similarity_threshold < MIN_SEMANTIC_THRESHOLD:
            raise ValueError(
                f"similarity_threshold={similarity_threshold} violates hard floor >= {MIN_SEMANTIC_THRESHOLD}"
            )
        self.similarity_threshold = similarity_threshold
        self.ttl_sec = ttl_sec
        self._clock = clock or time.monotonic
        self.guard = CachePoisoningGuard()
        self.vector_dim = 16
        self.collection_name = "sdc_l3_semantic_cache"
        self._exact_store: dict[str, tuple[float, StructuredRAGAnswer]] = {}
        self._next_point_id = 1
        self._qdrant = QdrantClient(":memory:")
        self._qdrant.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=self.vector_dim, distance=Distance.COSINE),
        )

    @staticmethod
    def _scope_key(principal: UserPrincipal) -> str:
        roles_key = ",".join(sorted(principal.roles))
        return f"{principal.tenant_id}:{roles_key}:c{principal.max_clearance}"

    def _exact_hash(self, principal: UserPrincipal, query: str) -> str:
        raw = f"{self._scope_key(principal)}|{normalize_bilingual(query).strip()}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def lookup(self, principal: UserPrincipal, query: str) -> CacheLookupResult:
        if self.guard.is_volatile(query):
            return CacheLookupResult(hit=False, layer="bypassed")

        now = self._clock()
        hkey = self._exact_hash(principal, query)
        exact_entry = self._exact_store.get(hkey)
        if exact_entry is not None:
            expires_at, payload = exact_entry
            if now < expires_at:
                return CacheLookupResult(hit=True, layer="exact", answer=payload, similarity=1.0)
            self._exact_store.pop(hkey, None)

        # Tier 2: Qdrant scoped semantic lookup with mandatory tenant + scope filter
        scope = self._scope_key(principal)
        q_vec = embed_bilingual(query, dim=self.vector_dim).tolist()
        res = self._qdrant.query_points(
            collection_name=self.collection_name,
            query=q_vec,
            query_filter=Filter(
                must=[
                    FieldCondition(key="tenant_id", match=MatchValue(value=principal.tenant_id)),
                    FieldCondition(key="scope_key", match=MatchValue(value=scope)),
                ]
            ),
            score_threshold=self.similarity_threshold,
            limit=1,
            with_payload=True,
        )
        if res.points:
            pt = res.points[0]
            payload_dict = pt.payload or {}
            if now < float(payload_dict.get("expires_at", 0.0)):
                ans = StructuredRAGAnswer.model_validate_json(str(payload_dict["answer_json"]))
                return CacheLookupResult(
                    hit=True,
                    layer="semantic",
                    answer=ans,
                    similarity=round(float(pt.score), 6),
                )

        return CacheLookupResult(hit=False, layer="miss")

    def store(self, principal: UserPrincipal, query: str, answer: StructuredRAGAnswer) -> PoisoningVerdict:
        verdict = self.guard.evaluate(query, answer)
        if not verdict.cacheable:
            return verdict

        expires_at = self._clock() + self.ttl_sec
        hkey = self._exact_hash(principal, query)
        self._exact_store[hkey] = (expires_at, answer)

        scope = self._scope_key(principal)
        q_vec = embed_bilingual(query, dim=self.vector_dim).tolist()
        self._qdrant.upsert(
            collection_name=self.collection_name,
            points=[
                PointStruct(
                    id=self._next_point_id,
                    vector=q_vec,
                    payload={
                        "tenant_id": principal.tenant_id,
                        "scope_key": scope,
                        "expires_at": expires_at,
                        "answer_json": answer.model_dump_json(),
                    },
                )
            ],
        )
        self._next_point_id += 1
        return verdict
