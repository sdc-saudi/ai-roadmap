#!/usr/bin/env python3
"""Station 08: Episodic + Semantic Agent Memory Store with TF-IDF & Recency Decay."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field


TOKEN_RE = re.compile(r"[A-Za-z0-9_\u0600-\u06FF]+")


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


@dataclass(frozen=True)
class MemoryRecord:
    mem_id: str
    user_id: str
    kind: str  # "episodic" | "semantic"
    text: str
    age_days: float
    importance: float = 1.0


@dataclass(frozen=True)
class ScoredMemory:
    record: MemoryRecord
    score: float
    tfidf_sim: float
    recency_weight: float


class AgentMemoryStore:
    """Hybrid episodic/semantic memory with tenant isolation, TF-IDF cosine & exponential decay."""

    def __init__(self, half_life_days: float = 14.0) -> None:
        self._records: list[MemoryRecord] = []
        self._decay_lambda = math.log(2.0) / half_life_days

    def add(self, record: MemoryRecord) -> None:
        self._records.append(record)

    def search(
        self,
        user_id: str,
        query: str,
        top_k: int = 3,
        kind: str | None = None,
    ) -> list[ScoredMemory]:
        pool = [
            r
            for r in self._records
            if r.user_id == user_id and (kind is None or r.kind == kind)
        ]
        if not pool:
            return []

        docs_tokens = [tokenize(r.text) for r in pool]
        q_tokens = tokenize(query)
        n_docs = len(pool)

        df: Counter[str] = Counter()
        for toks in docs_tokens:
            for term in set(toks):
                df[term] += 1

        def tfidf_vec(toks: list[str]) -> dict[str, float]:
            tf = Counter(toks)
            vec: dict[str, float] = {}
            for term, count in tf.items():
                idf = math.log((1.0 + n_docs) / (1.0 + df.get(term, 0))) + 1.0
                vec[term] = (1.0 + math.log(count)) * idf
            return vec

        def cosine(a: dict[str, float], b: dict[str, float]) -> float:
            if not a or not b:
                return 0.0
            dot = sum(v * b.get(k, 0.0) for k, v in a.items())
            na = math.sqrt(sum(v * v for v in a.values()))
            nb = math.sqrt(sum(v * v for v in b.values()))
            return dot / (na * nb) if na and nb else 0.0

        q_vec = tfidf_vec(q_tokens)
        scored: list[ScoredMemory] = []
        for rec, toks in zip(pool, docs_tokens):
            sim = cosine(q_vec, tfidf_vec(toks))
            recency = math.exp(-self._decay_lambda * max(0.0, rec.age_days))
            final_score = sim * (0.65 + 0.35 * recency) * rec.importance
            scored.append(
                ScoredMemory(
                    record=rec,
                    score=round(final_score, 4),
                    tfidf_sim=round(sim, 4),
                    recency_weight=round(recency, 4),
                )
            )

        scored.sort(key=lambda x: x.score, reverse=True)
        return scored[:top_k]


def main() -> int:
    store = AgentMemoryStore(half_life_days=14.0)
    records = [
        MemoryRecord("M1", "user-saad", "semantic", "Customer prefers Arabic summaries and SAR currency", age_days=2.0, importance=1.2),
        MemoryRecord("M2", "user-saad", "episodic", "Resolved Redis eviction outage on payment gateway", age_days=1.0, importance=1.1),
        MemoryRecord("M3", "user-saad", "episodic", "Old Redis eviction outage on legacy queue", age_days=45.0, importance=1.0),
        MemoryRecord("M4", "user-noura", "semantic", "Secret tenant note: Redis password rotation completed", age_days=0.5, importance=1.5),
    ]
    for rec in records:
        store.add(rec)

    hits = store.search(user_id="user-saad", query="Redis eviction outage payment", top_k=3)
    pref_hits = store.search(user_id="user-saad", query="SAR Arabic preference", kind="semantic", top_k=2)

    print("Episodic+Semantic hits for user-saad:")
    for h in hits:
        print(f"  {h.record.mem_id} | score={h.score} | sim={h.tfidf_sim} | recency={h.recency_weight} | {h.record.text}")

    assert hits[0].record.mem_id == "M2"  # fresher and matches payment
    assert all(h.record.user_id == "user-saad" for h in hits)  # strict tenant isolation
    assert pref_hits[0].record.mem_id == "M1"
    print("\nStation 08 checks passed: TF-IDF + recency decay + tenant isolation verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
