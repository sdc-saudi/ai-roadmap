#!/usr/bin/env python3
"""Station 08 Example: Grounded RAG pipeline with inline citations, verification, and abstention gate."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

CITATION_RE = re.compile(r"\[(\d+)\]")


@dataclass(frozen=True)
class SourceDoc:
    doc_id: str
    title: str
    content: str


@dataclass(frozen=True)
class RAGResponse:
    answer: str
    citations: list[dict[str, str]]
    abstained: bool


def _vec(text: str) -> dict[str, float]:
    toks = re.findall(r"[a-z0-9\u0600-\u06FF]+", text.lower())
    grams = [f"#{w[i:i+3]}" for w in toks if len(w) >= 3 for i in range(len(w) - 2)]
    cnt = Counter(toks + grams)
    norm = math.sqrt(sum(v * v for v in cnt.values())) or 1.0
    return {k: v / norm for k, v in cnt.items()}


def _sim(a: dict[str, float], b: dict[str, float]) -> float:
    return sum(a[k] * b[k] for k in (set(a) & set(b)))


def verify_citations(answer: str, num_sources: int) -> list[int]:
    """Ensure every [i] marker in the answer points to a valid 1-based retrieved source."""
    cited = [int(m) for m in CITATION_RE.findall(answer)]
    if not cited:
        raise ValueError("Non-abstained RAG answer must include at least one inline citation like [1].")
    for idx in cited:
        if idx < 1 or idx > num_sources:
            raise ValueError(f"Hallucinated citation [{idx}] outside valid range 1..{num_sources}")
    return sorted(set(cited))


class GroundedRAGPipeline:
    def __init__(self, docs: list[SourceDoc], min_similarity: float = 0.12) -> None:
        self.docs = docs
        self.doc_vecs = [_vec(d.content) for d in docs]
        self.min_similarity = min_similarity

    def retrieve(self, query: str, top_k: int = 2) -> list[tuple[float, SourceDoc]]:
        qv = _vec(query)
        scored = [(round(_sim(qv, dv), 4), doc) for doc, dv in zip(self.docs, self.doc_vecs)]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for item in scored[:top_k] if item[0] >= self.min_similarity]

    def answer(self, query: str, top_k: int = 2) -> RAGResponse:
        hits = self.retrieve(query, top_k=top_k)
        if not hits:
            return RAGResponse(
                answer="لا تتوفر معلومات كافية في المصادر المعتمدة للإجابة عن هذا السؤال بدقة.",
                citations=[],
                abstained=True,
            )

        # Grounded synthesis referencing retrieved sources explicitly by [1], [2], ...
        statements = [f"{doc.content} [{idx}]" for idx, (_, doc) in enumerate(hits, start=1)]
        synthesized = "بناءً على المصادر المسترجعة: " + " ".join(statements)
        cited_indices = verify_citations(synthesized, len(hits))
        citations = [
            {"index": str(i), "doc_id": hits[i - 1][1].doc_id, "title": hits[i - 1][1].title}
            for i in cited_indices
        ]
        return RAGResponse(answer=synthesized, citations=citations, abstained=False)


def main() -> int:
    kb = [
        SourceDoc("KB-01", "سياسة البيئات", "يجب عزل اعتماديات كل مشروع بايثون داخل بيئة venv مستقلة."),
        SourceDoc("KB-02", "سياسة الأمان", "يُمنع تخزين مفاتيح API داخل الكود ويجب استخدام Colab Secrets أو .env."),
        SourceDoc("KB-03", "معيار التقييم", "يتم قياس جودة الاسترجاع عبر Hit@K وMRR قبل إطلاق أي تعديل."),
    ]
    rag = GroundedRAGPipeline(kb, min_similarity=0.12)

    ok_resp = rag.answer("أين نحفظ مفاتيح API بأمان؟")
    print("Grounded Answer:", ok_resp.answer)
    print("Citations      :", ok_resp.citations)
    assert ok_resp.abstained is False and ok_resp.citations[0]["doc_id"] == "KB-02"

    ood_resp = rag.answer("ما هو سعر تذكرة الطيران إلى لندن غداً؟")
    print("Out-of-domain  :", ood_resp)
    assert ood_resp.abstained is True and ood_resp.citations == []

    # Verify citation checker catches hallucinated citation [4] when only 2 sources exist
    try:
        verify_citations("الإجابة موثقة هنا [4].", num_sources=2)
        raise AssertionError("Should reject hallucinated citation [4]")
    except ValueError as exc:
        print("Citation verifier caught fake ref:", exc)

    print("\nAll RAG grounding, citation & abstention checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
