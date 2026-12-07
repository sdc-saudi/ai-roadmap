#!/usr/bin/env python3
"""Station 12 Example: Hybrid Retrieval (BM25 + Dense) with RRF & Cross-Encoder Reranking."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass


def norm_words(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn" and c != "\u0640")
    text = text.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه"}))
    return re.findall(r"[\u0600-\u06FF]+|[a-z0-9_-]+", text.lower())


def char_3grams(text: str) -> list[str]:
    grams: list[str] = []
    for w in norm_words(text):
        grams.append(w)
        if len(w) >= 3:
            grams.extend(w[i : i + 3] for i in range(len(w) - 2))
    return grams


@dataclass(frozen=True)
class DocRecord:
    doc_id: str
    text: str


class HybridRRFEngine:
    """BM25 + Dense Char-NGram Cosine + Reciprocal Rank Fusion (RRF) + Cross-Encoder Rerank."""

    def __init__(self, docs: list[DocRecord], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.doc_tokens = [norm_words(d.text) for d in docs]
        self.avgdl = sum(len(t) for t in self.doc_tokens) / max(len(docs), 1)
        self.df: Counter[str] = Counter()
        for toks in self.doc_tokens:
            self.df.update(set(toks))
        self.dense_vecs = [self._dense_vec(d.text) for d in docs]

    @staticmethod
    def _dense_vec(text: str) -> dict[str, float]:
        c = Counter(char_3grams(text))
        norm = math.sqrt(sum(v * v for v in c.values())) or 1.0
        return {k: v / norm for k, v in c.items()}

    def bm25_scores(self, query: str) -> list[tuple[str, float]]:
        q_toks = norm_words(query)
        n_docs = len(self.docs)
        scores: list[tuple[str, float]] = []
        for doc, d_toks in zip(self.docs, self.doc_tokens):
            tf = Counter(d_toks)
            dl = len(d_toks) or 1
            s = 0.0
            for qt in q_toks:
                if qt not in tf:
                    continue
                idf = math.log((n_docs - self.df[qt] + 0.5) / (self.df[qt] + 0.5) + 1.0)
                num = tf[qt] * (self.k1 + 1.0)
                den = tf[qt] + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                s += idf * (num / den)
            scores.append((doc.doc_id, round(s, 4)))
        return sorted(scores, key=lambda x: x[1], reverse=True)

    def dense_scores(self, query: str) -> list[tuple[str, float]]:
        qv = self._dense_vec(query)
        scored = [
            (doc.doc_id, round(sum(val * dv.get(k, 0.0) for k, val in qv.items()), 4))
            for doc, dv in zip(self.docs, self.dense_vecs)
        ]
        return sorted(scored, key=lambda x: x[1], reverse=True)

    def rrf_fuse(self, query: str, rrf_k: int = 60) -> list[tuple[str, float]]:
        bm25_rank = {doc_id: idx + 1 for idx, (doc_id, _) in enumerate(self.bm25_scores(query))}
        dense_rank = {doc_id: idx + 1 for idx, (doc_id, _) in enumerate(self.dense_scores(query))}
        fused = []
        for doc in self.docs:
            score = 1.0 / (rrf_k + bm25_rank[doc.doc_id]) + 1.0 / (rrf_k + dense_rank[doc.doc_id])
            fused.append((doc.doc_id, round(score, 6)))
        return sorted(fused, key=lambda x: x[1], reverse=True)

    def cross_rerank(self, query: str, candidate_ids: list[str]) -> list[tuple[str, float]]:
        """Joint query-document cross-encoder proxy: bigram alignment + exact phrase + dense."""
        q_words = norm_words(query)
        q_bigrams = set(zip(q_words[:-1], q_words[1:]))
        doc_map = {d.doc_id: d.text for d in self.docs}
        dense_map = dict(self.dense_scores(query))
        reranked: list[tuple[str, float]] = []

        for did in candidate_ids:
            d_words = norm_words(doc_map[did])
            d_bigrams = set(zip(d_words[:-1], d_words[1:]))
            bigram_overlap = len(q_bigrams & d_bigrams) / max(len(q_bigrams), 1)
            unigram_cov = len(set(q_words) & set(d_words)) / max(len(set(q_words)), 1)
            score = 0.45 * bigram_overlap + 0.30 * unigram_cov + 0.25 * dense_map.get(did, 0.0)
            reranked.append((did, round(score, 4)))
        return sorted(reranked, key=lambda x: x[1], reverse=True)


def main() -> int:
    docs = [
        DocRecord("D-AUTH", "سياسة التوثيق تشترط رمز الخطأ ERR-401 عند فشل مفاتيح التحقق."),
        DocRecord("D-RRF", "يدمج البحث الهجين نتائج BM25 اللفظية مع المتجهات الدلالية عبر Reciprocal Rank Fusion."),
        DocRecord("D-LORA", "الضبط الدقيق بتقنية LoRA يجمّد الأوزان الأصلية ويقلل الذاكرة المطلوبة."),
        DocRecord("D-RERANK", "إعادة الترتيب Cross-Encoder تقارن الاستعلام والمقطع معاً لرفع دقة Top-1."),
        DocRecord("D-GEN", "النماذج اللغوية تحتاج قياس الهلوسة قبل النشر في بيئة الإنتاج."),
    ]

    engine = HybridRRFEngine(docs)

    q_exact_code = "ما معنى ERR-401 في سياسة التوثيق؟"
    q_semantic_rerank = "كيف ندمج BM25 والمتجهات عبر Reciprocal Rank Fusion؟"

    bm25_res = engine.bm25_scores(q_exact_code)
    dense_res = engine.dense_scores(q_exact_code)
    rrf_res = engine.rrf_fuse(q_semantic_rerank)
    top_candidates = [did for did, _ in rrf_res[:4]]
    rerank_res = engine.cross_rerank(q_semantic_rerank, top_candidates)

    print("Query 1 (Exact Code) -> BM25 Top-1:", bm25_res[0], "| Dense Top-1:", dense_res[0])
    print("Query 2 (Hybrid)     -> RRF Top-3 :", rrf_res[:3])
    print("Query 2 (Reranked)   -> Rerank Top-3:", rerank_res[:3])
    # Self-Check Assertions
    assert bm25_res[0][0] == "D-AUTH"
    assert rrf_res[0][0] == "D-RRF"
    assert rerank_res[0][0] == "D-RRF"
    assert rerank_res[0][1] > rerank_res[1][1]
    print("Station 12 checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
