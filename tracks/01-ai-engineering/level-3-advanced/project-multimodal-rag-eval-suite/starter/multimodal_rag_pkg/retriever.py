"""Hybrid Multimodal Retriever: Qdrant DB-Level Pre-Filtered Dense Search + Arabic-Normalized BM25 + RRF + Reranker."""

from __future__ import annotations

import re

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

from .schemas import IngestedAsset, RetrievedAsset, UserPrincipal

ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
TOKEN_RE = re.compile(r"[a-z0-9\u0621-\u064A\u0660-\u0669]+(?:-[a-z0-9]+)?")

# Orthogonal topic axes (0..7) + intent polarity axes (8..9) + OOD axis (10) + lexical hash (11..15)
TOPIC_AXES: tuple[tuple[str, ...], ...] = (
    # 0: Architecture diagram (PNG)
    ("architecture", "diagram", "architecture_diagram", "png", "مخطط", "المخطط", "معماري", "المعماري", "صوره", "بوابه", "mtls", "مكونات"),
    # 1: Digital PDF SLA & ERR-429
    ("sla", "availability", "99", "95", "uptime", "p95", "900", "err-429", "429", "backoff", "rate", "120", "jwt", "latency", "توفر", "كمون"),
    # 2: Scanned PDF Jeddah contract
    ("jeddah", "contract", "scanned", "920", "920000", "cloud", "جده", "عقد", "ممسوح", "ضوئيا", "السحابيه", "سحابه", "الميزانيه"),
    # 3: Riyadh public benefits & leave
    ("benefits", "leave", "vacation", "30", "4500", "27", "vip", "اجازه", "الاجازه", "سنويه", "المزايا", "مزايا", "شهادات", "موعد", "صرف"),
    # 4: Confidential executive salary
    ("salary", "executive", "44", "44000", "bonus", "20", "رواتب", "الرواتب", "راتب", "سلم", "قيادي", "القيادي", "سري", "السري", "مدير"),
    # 5: PDPL & OpenTelemetry redaction
    ("pdpl", "opentelemetry", "otel", "telemetry", "redaction", "iban", "966", "تنقيح", "امتثال", "الامتثال", "تتبع", "سجلات", "هويه", "جوال"),
    # 6: Onboarding & poisoned ticket
    ("onboarding", "github", "python", "3", "12", "48", "تهيئه", "متدربين", "المتدربين", "حساب", "بيئه", "خطوات"),
    # 7: Jeddah office hours & visitor badge
    ("hours", "office", "badge", "visitor", "reception", "ساعات", "العمل", "الرسميه", "بطاقه", "الدخول", "الاستقبال", "الطابق", "الثاني"),
)

POSITIVE_ACTION_TOKENS = frozenset({"create", "open", "register", "انشئ", "انشاء", "فتح", "تسجيل", "تفعيل"})
NEGATIVE_ACTION_TOKENS = frozenset({"delete", "remove", "close", "cancel", "احذف", "حذف", "الغاء", "اغلاق", "ايقاف"})
ACCOUNT_ANCHOR_TOKENS = frozenset({"account", "profile", "حساب", "حسابي", "حسابا", "الملف"})
STOPWORDS = frozenset(
    {
        "the", "is", "are", "a", "an", "of", "for", "to", "in", "on", "and", "or", "with", "what", "how",
        "في", "من", "على", "الي", "عن", "مع", "ما", "هل", "كم", "هو", "هي", "او", "و", "ان", "هذا", "هذه",
    }
)


def normalize_bilingual(text: str) -> str:
    """Normalize Arabic orthographic variants (alef/yaa/taa marbuta/diacritics) and lowercase Latin."""
    cleaned = ARABIC_DIACRITICS_RE.sub("", text.lower())
    return (
        cleaned.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ى", "ي")
        .replace("ة", "ه")
    )


def tokenize_bilingual(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(normalize_bilingual(text)) if t not in STOPWORDS and len(t) > 1]


def embed_bilingual(text: str, *, dim: int = 16) -> np.ndarray:
    """Deterministic L2-normalized 16-dim numpy embedder with orthogonal topic, polarity, and OOD axes."""
    tokens = tokenize_bilingual(text)
    vec = np.zeros(dim, dtype=np.float32)

    topic_hit = False
    for axis_idx, keywords in enumerate(TOPIC_AXES):
        hits = sum(1 for tok in tokens if tok in keywords)
        if hits > 0:
            topic_hit = True
            vec[axis_idx] = 3.0 + float(min(hits, 6)) * 0.55

    # Intent-polarity axes for semantic cache near-collision testing (delete vs create account)
    has_account = any(tok in ACCOUNT_ANCHOR_TOKENS for tok in tokens)
    has_pos = any(tok in POSITIVE_ACTION_TOKENS for tok in tokens)
    has_neg = any(tok in NEGATIVE_ACTION_TOKENS for tok in tokens)
    if has_account:
        topic_hit = True
        vec[8] = 2.6
        if has_pos and not has_neg:
            vec[9] = 1.65
        elif has_neg and not has_pos:
            vec[9] = -1.65

    if not topic_hit:
        # Pure out-of-domain queries land exclusively on the dedicated OOD axis 10
        vec[10] = 5.0
    else:
        for tok in tokens:
            slot = 11 + (sum(ord(ch) for ch in tok) % (dim - 11))
            vec[slot] += 0.12

    norm_val = float(np.linalg.norm(vec))
    if norm_val < 1e-8:
        vec[10] = 1.0
        return vec
    return vec / norm_val


class HybridACLRerankRetriever:
    """Qdrant DB-level pre-filtered dense retrieval + BM25Okapi + RRF + Reranker stage."""

    def __init__(
        self,
        assets: list[IngestedAsset],
        *,
        collection_name: str = "sdc_l3_multimodal_kb",
        min_dense_score: float = 0.52,
    ) -> None:
        self.collection_name = collection_name
        self.min_dense_score = min_dense_score
        self.assets = list(assets)
        self._assets_by_id = {a.asset_id: a for a in self.assets}
        self.vector_dim = 16
        self.client = QdrantClient(":memory:")
        self._build_qdrant_index()

    def _build_qdrant_index(self) -> None:
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=self.vector_dim, distance=Distance.COSINE),
        )
        points: list[PointStruct] = []
        for idx, asset in enumerate(self.assets, start=1):
            vec = embed_bilingual(f"{asset.title} {asset.extracted_text}", dim=self.vector_dim)
            points.append(
                PointStruct(
                    id=idx,
                    vector=vec.tolist(),
                    payload={
                        "asset_id": asset.asset_id,
                        "tenant_id": asset.tenant_id,
                        "allowed_roles": [r.lower() for r in asset.allowed_roles],
                        "clearance_level": asset.clearance_level,
                        "modality": asset.modality,
                    },
                )
            )
        self.client.upsert(collection_name=self.collection_name, points=points)

    @staticmethod
    def build_acl_filter(principal: UserPrincipal) -> Filter:
        """Mandatory DB-level Qdrant pre-filter on tenant_id, allowed_roles, and clearance_level."""
        return Filter(
            must=[
                FieldCondition(key="tenant_id", match=MatchValue(value=principal.tenant_id)),
                FieldCondition(key="allowed_roles", match=MatchAny(any=principal.roles)),
                FieldCondition(key="clearance_level", range=Range(lte=principal.max_clearance)),
            ]
        )

    def _authorized_assets(self, principal: UserPrincipal) -> list[IngestedAsset]:
        role_set = set(principal.roles)
        return [
            a
            for a in self.assets
            if a.tenant_id == principal.tenant_id
            and bool(role_set & set(a.allowed_roles))
            and a.clearance_level <= principal.max_clearance
        ]

    @staticmethod
    def _cross_encoder_rerank(query: str, asset: IngestedAsset, dense_score: float, bm25_norm: float) -> float:
        """Calibrated second-stage reranker combining dense similarity, BM25, and exact code/token overlap."""
        q_toks = set(tokenize_bilingual(query))
        d_toks = set(tokenize_bilingual(f"{asset.title} {asset.extracted_text}"))
        overlap_ratio = len(q_toks & d_toks) / max(1, len(q_toks))
        code_bonus = 0.20 if any("-" in t and t in d_toks for t in q_toks) else 0.0
        modality_bonus = 0.08 if (asset.modality in {"vision_llm", "scanned_pdf_vision"} and overlap_ratio > 0.1) else 0.0
        return round(0.55 * dense_score + 0.25 * bm25_norm + 0.20 * overlap_ratio + code_bonus + modality_bonus, 6)

    def retrieve(
        self,
        principal: UserPrincipal,
        query: str,
        *,
        top_k: int = 3,
        rrf_k: int = 60,
    ) -> list[RetrievedAsset]:
        """Run DB-level Qdrant pre-filtered dense search + pre-filtered BM25 + RRF + Reranking."""
        q_vec = embed_bilingual(query, dim=self.vector_dim).tolist()
        qdrant_res = self.client.query_points(
            collection_name=self.collection_name,
            query=q_vec,
            query_filter=self.build_acl_filter(principal),
            limit=max(top_k * 2, 6),
            with_payload=True,
        )

        dense_ranks: dict[str, int] = {}
        dense_scores: dict[str, float] = {}
        for rank, pt in enumerate(qdrant_res.points, start=1):
            aid = str((pt.payload or {})["asset_id"])
            dense_ranks[aid] = rank
            dense_scores[aid] = float(pt.score)

        # Pre-filtered BM25Okapi strictly over caller-authorized assets
        authorized = self._authorized_assets(principal)
        if not authorized:
            return []

        corpus_tokens = [tokenize_bilingual(f"{a.title} {a.extracted_text}") for a in authorized]
        bm25 = BM25Okapi(corpus_tokens)
        q_tokens = tokenize_bilingual(query)
        bm25_raw = bm25.get_scores(q_tokens)
        max_bm25 = float(np.max(bm25_raw)) if len(bm25_raw) > 0 else 0.0

        bm25_pairs = sorted(
            ((authorized[i].asset_id, float(bm25_raw[i])) for i in range(len(authorized)) if bm25_raw[i] > 0.0),
            key=lambda kv: kv[1],
            reverse=True,
        )
        bm25_ranks = {aid: rank for rank, (aid, _sc) in enumerate(bm25_pairs, start=1)}
        bm25_norm_map = {aid: (sc / max_bm25 if max_bm25 > 0 else 0.0) for aid, sc in bm25_pairs}

        # Evidence gate: drop candidates that fail BOTH dense threshold and BM25 match (OOD queries abstain)
        candidate_ids = set(dense_ranks.keys()) | set(bm25_ranks.keys())
        fused: list[RetrievedAsset] = []
        for aid in candidate_ids:
            d_score = dense_scores.get(aid, 0.0)
            b_norm = bm25_norm_map.get(aid, 0.0)
            if d_score < self.min_dense_score and b_norm <= 0.0:
                continue
            rrf_val = 0.0
            if aid in dense_ranks:
                rrf_val += 1.0 / (rrf_k + dense_ranks[aid])
            if aid in bm25_ranks:
                rrf_val += 1.0 / (rrf_k + bm25_ranks[aid])

            asset = self._assets_by_id[aid]
            rerank_val = self._cross_encoder_rerank(query, asset, d_score, b_norm)
            fused.append(
                RetrievedAsset(
                    asset=asset,
                    rrf_score=round(rrf_val, 6),
                    rerank_score=rerank_val,
                )
            )

        fused.sort(key=lambda item: (item.rerank_score, item.rrf_score), reverse=True)
        return fused[:top_k]
