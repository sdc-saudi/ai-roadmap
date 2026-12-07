#!/usr/bin/env python3
"""Station 10 Example: Hybrid retrieval combining BM25 + Vector Similarity via RRF and a two-stage Reranker."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class Doc:
    doc_id: str
    title: str
    text: str


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_-]+|[\u0600-\u06FF]+", text.lower())


def bm25_rank(query: str, docs: list[Doc], k1: float = 1.5, b: float = 0.75) -> list[str]:
    q_toks = tokenize(query)
    doc_toks = [tokenize(f"{d.title} {d.text}") for d in docs]
    avg_dl = sum(len(t) for t in doc_toks) / max(len(docs), 1)
    df: Counter[str] = Counter()
    for toks in doc_toks:
        for t in set(toks):
            df[t] += 1

    scores: list[tuple[float, str]] = []
    n = len(docs)
    for doc, toks in zip(docs, doc_toks):
        tf = Counter(toks)
        dl = len(toks)
        score = 0.0
        for qt in q_toks:
            if qt not in tf:
                continue
            idf = math.log(1 + (n - df[qt] + 0.5) / (df[qt] + 0.5))
            denom = tf[qt] + k1 * (1 - b + b * (dl / max(avg_dl, 1.0)))
            score += idf * (tf[qt] * (k1 + 1)) / denom
        scores.append((score, doc.doc_id))
    scores.sort(reverse=True)
    return [did for _, did in scores]


def vector_rank(query: str, docs: list[Doc]) -> list[str]:
    def vec(text: str) -> dict[str, float]:
        toks = tokenize(text)
        grams = [f"#{w[i:i+3]}" for w in toks if len(w) >= 3 for i in range(len(w) - 2)]
        cnt = Counter(toks + grams)
        norm = math.sqrt(sum(v * v for v in cnt.values())) or 1.0
        return {k: v / norm for k, v in cnt.items()}

    qv = vec(query)
    scores = []
    for doc in docs:
        dv = vec(f"{doc.title} {doc.text}")
        sim = sum(qv[k] * dv[k] for k in set(qv) & set(dv))
        scores.append((sim, doc.doc_id))
    scores.sort(reverse=True)
    return [did for _, did in scores]


def rrf_fuse(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Reciprocal Rank Fusion across multiple ranked doc_id lists."""
    fused: defaultdict[str, float] = defaultdict(float)
    for ranked_list in rankings:
        for rank, doc_id in enumerate(ranked_list, start=1):
            fused[doc_id] += 1.0 / (k + rank)
    return [did for did, _ in sorted(fused.items(), key=lambda item: item[1], reverse=True)]


def rerank(query: str, candidate_ids: list[str], doc_map: dict[str, Doc]) -> list[str]:
    """Stage-2 fine-grained reranker boosting exact phrase/title overlap and bigram match."""
    q_toks = tokenize(query)
    q_bigrams = set(zip(q_toks, q_toks[1:]))
    scored: list[tuple[float, str]] = []
    for base_rank, did in enumerate(candidate_ids):
        doc = doc_map[did]
        d_toks = tokenize(doc.text)
        title_toks = set(tokenize(doc.title))
        d_bigrams = set(zip(d_toks, d_toks[1:]))
        overlap = len(set(q_toks) & set(d_toks)) / max(len(set(q_toks)), 1)
        title_hit = len(set(q_toks) & title_toks) * 0.4
        bigram_hit = len(q_bigrams & d_bigrams) * 0.6
        rrf_prior = 1.0 / (1 + base_rank)
        scored.append((overlap + title_hit + bigram_hit + 0.3 * rrf_prior, did))
    scored.sort(reverse=True)
    return [did for _, did in scored]


def main() -> int:
    docs = [
        Doc("D1", "Rate Limiting Guide", "Handle HTTP 429 using bounded exponential backoff retries."),
        Doc("D2", "GitHub Copilot GH-300", "Certification path covering GitHub Copilot GH-300 and enterprise AI workflows."),
        Doc("D3", "Arabic Tokenization", "تستهلك النصوص العربية رموزاً أكثر مقارنة بالإنجليزية عند استخدام بعض النماذج."),
        Doc("D4", "Circuit Breaker", "Isolate failing upstream providers with OPEN and HALF_OPEN states."),
    ]
    doc_map = {d.doc_id: d for d in docs}

    queries = [
        ("GH-300 certification", "D2"),
        ("خطأ 429 وتجاوز الحد", "D1"),  # Mixed query hitting HTTP 429 exact token
        ("Arabic tokens consumption", "D3"),
    ]

    def mrr_of(ranker_fn) -> float:
        total = 0.0
        for q, expected in queries:
            ranked = ranker_fn(q)
            total += 1.0 / (ranked.index(expected) + 1)
        return round(total / len(queries), 4)

    mrr_vec = mrr_of(lambda q: vector_rank(q, docs))
    mrr_bm25 = mrr_of(lambda q: bm25_rank(q, docs))
    mrr_hybrid = mrr_of(lambda q: rerank(q, rrf_fuse([bm25_rank(q, docs), vector_rank(q, docs)])[:3], doc_map))

    print(f"MRR Vector Only        : {mrr_vec}")
    print(f"MRR BM25 Only          : {mrr_bm25}")
    print(f"MRR Hybrid + Reranker  : {mrr_hybrid}")

    assert mrr_hybrid >= max(mrr_vec, mrr_bm25)
    assert mrr_hybrid == 1.0
    print("All Hybrid Search + RRF + Reranking checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
