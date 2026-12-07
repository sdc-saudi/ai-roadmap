#!/usr/bin/env python3
"""Station 09 Example: Overlap-Aware Chunker & Grounded RAG with Citation Verification."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field


def clean_tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn" and c != "\u0640")
    text = text.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه"}))
    words = re.findall(r"[\u0600-\u06FF]+|[a-z0-9_]+", text.lower())
    grams: list[str] = []
    for w in words:
        grams.append(w)
        if len(w) >= 4:
            grams.extend(w[i : i + 3] for i in range(len(w) - 2))
    return grams


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str


def chunk_document(doc_id: str, text: str, chunk_words: int = 16, overlap: int = 5) -> list[Chunk]:
    """Split a document into overlapping word windows preserving doc_id metadata."""
    assert overlap < chunk_words
    words = text.split()
    if not words:
        return []
    chunks: list[Chunk] = []
    step = chunk_words - overlap
    idx = 0
    part = 1
    while idx < len(words):
        segment = " ".join(words[idx : idx + chunk_words])
        chunks.append(Chunk(chunk_id=f"{doc_id}#c{part}", doc_id=doc_id, text=segment))
        if idx + chunk_words >= len(words):
            break
        idx += step
        part += 1
    return chunks


def vec_from_text(text: str) -> dict[str, float]:
    c = Counter(clean_tokens(text))
    norm = math.sqrt(sum(v * v for v in c.values())) or 1.0
    return {k: v / norm for k, v in c.items()}


def cosine_sparse(a: dict[str, float], b: dict[str, float]) -> float:
    return sum(v * b.get(k, 0.0) for k, v in a.items())


@dataclass
class GroundedRAGEngine:
    """Overlap-aware chunk retriever + citation-enforced grounded generator."""

    min_similarity: float = 0.20
    chunks: list[Chunk] = field(default_factory=list)
    vectors: list[dict[str, float]] = field(default_factory=list)

    def index_documents(self, docs: list[tuple[str, str]], chunk_words: int = 16, overlap: int = 5) -> None:
        self.chunks.clear()
        self.vectors.clear()
        for doc_id, body in docs:
            for ch in chunk_document(doc_id, body, chunk_words=chunk_words, overlap=overlap):
                self.chunks.append(ch)
                self.vectors.append(vec_from_text(ch.text))

    def retrieve(self, query: str, top_k: int = 2) -> list[tuple[Chunk, float]]:
        qv = vec_from_text(query)
        scored = [(ch, round(cosine_sparse(qv, dv), 4)) for ch, dv in zip(self.chunks, self.vectors)]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def answer(self, query: str, top_k: int = 2) -> dict[str, object]:
        hits = self.retrieve(query, top_k=top_k)
        valid_hits = [(ch, sc) for ch, sc in hits if sc >= self.min_similarity]
        if not valid_hits:
            return {
                "abstained": True,
                "answer": "لا تتوفر أدلة موثقة في قاعدة المعرفة للإجابة على هذا السؤال.",
                "citations": [],
                "citations_verified": True,
            }

        snippets = [f"{ch.text} [{ch.doc_id}]" for ch, _ in valid_hits]
        cited_docs = list(dict.fromkeys(ch.doc_id for ch, _ in valid_hits))
        reply = "استناداً إلى المصادر المسترجعة: " + " | ".join(snippets)
        found_refs = set(re.findall(r"\[([A-Za-z0-9_-]+)\]", reply))
        verified = found_refs.issubset(set(cited_docs)) and len(found_refs) > 0
        return {
            "abstained": False,
            "answer": reply,
            "citations": cited_docs,
            "top_score": valid_hits[0][1],
            "citations_verified": verified,
        }


def main() -> int:
    docs = [
        ("DOC-POL", "تلتزم أنظمة الذكاء التوليدي بالامتناع الآمن عند غياب المصدر الموثق وعدم اختلاق الحقائق في الإجابات."),
        ("DOC-CHUNK", "يُقسّم النص إلى مقاطع متداخلة مثل 16 كلمة بتداخل 5 كلمات لحماية الجمل الممتدة من الانقطاع عند الحدود."),
        ("DOC-LORA", "تقلل تقنية LoRA عدد المعاملات القابلة للتدريب عبر تفكيك التحديث إلى مصفوفتين منخفضتي الرتبة r."),
    ]

    rag = GroundedRAGEngine(min_similarity=0.20)
    rag.index_documents(docs, chunk_words=14, overlap=4)

    q1 = "لماذا نستخدم التداخل بين المقاطع في RAG؟"
    q2 = "ما هي وصفة تحضير القهوة المختصة؟"

    res1 = rag.answer(q1, top_k=2)
    res2 = rag.answer(q2, top_k=2)

    print(f"Indexed chunks: {len(rag.chunks)}")
    print("Q1 Grounded :", res1)
    print("Q2 Abstained:", res2)
    # Self-Check Assertions
    assert len(rag.chunks) >= len(docs)
    assert res1["abstained"] is False
    assert "DOC-CHUNK" in res1["citations"]
    assert res1["citations_verified"] is True
    assert res2["abstained"] is True and res2["citations"] == []
    print("Station 09 checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
