#!/usr/bin/env python3
"""Starter implementation for Level 2 Capstone: Grounded RAG Assistant with Citations & Eval."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field


def normalize_and_tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn" and c != "\u0640")
    text = text.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه"}))
    words = re.findall(r"[\u0600-\u06FF]+|[a-z0-9_]+", text.lower())
    feats = list(words)
    for w in words:
        if len(w) >= 4:
            feats.extend(w[i : i + 3] for i in range(len(w) - 2))
    return feats


@dataclass(frozen=True)
class IndexedChunk:
    chunk_id: str
    doc_id: str
    text: str
    vector: dict[str, float]


def embed_sparse(text: str) -> dict[str, float]:
    counts = Counter(normalize_and_tokenize(text))
    norm = math.sqrt(sum(v * v for v in counts.values())) or 1.0
    return {k: v / norm for k, v in counts.items()}


def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    return sum(v * b.get(k, 0.0) for k, v in a.items())


@dataclass
class GroundedRAGAssistant:
    min_score: float = 0.20
    chunks: list[IndexedChunk] = field(default_factory=list)

    def ingest(self, documents: list[tuple[str, str]], chunk_words: int = 18, overlap: int = 5) -> int:
        self.chunks.clear()
        step = chunk_words - overlap
        for doc_id, body in documents:
            words = body.split()
            idx, part = 0, 1
            while idx < len(words):
                seg = " ".join(words[idx : idx + chunk_words])
                self.chunks.append(IndexedChunk(f"{doc_id}#c{part}", doc_id, seg, embed_sparse(seg)))
                if idx + chunk_words >= len(words):
                    break
                idx += step
                part += 1
        return len(self.chunks)

    def ask(self, query: str, top_k: int = 2) -> dict[str, object]:
        qv = embed_sparse(query)
        scored = sorted(
            ((ch, round(cosine(qv, ch.vector), 4)) for ch in self.chunks),
            key=lambda x: x[1],
            reverse=True,
        )[:top_k]
        valid = [(ch, sc) for ch, sc in scored if sc >= self.min_score]
        if not valid:
            return {
                "abstained": True,
                "answer": "لا تتوفر أدلة موثقة للإجابة؛ يرجى توضيح السؤال أو تزويد مستندات إضافية.",
                "citations": [],
                "retrieved_docs": [],
            }
        cited_docs = list(dict.fromkeys(ch.doc_id for ch, _ in valid))
        answer_text = " | ".join(f"{ch.text} [{ch.doc_id}]" for ch, _ in valid)
        found_cites = set(re.findall(r"\[([A-Za-z0-9_-]+)\]", answer_text))
        assert found_cites.issubset(set(cited_docs)) and len(found_cites) > 0
        return {
            "abstained": False,
            "answer": answer_text,
            "citations": cited_docs,
            "retrieved_docs": [ch.doc_id for ch, _ in valid],
            "top_score": valid[0][1],
        }


def evaluate_assistant(assistant: GroundedRAGAssistant, eval_set: list[tuple[str, str | None]]) -> dict[str, float]:
    hits = 0
    rr_sum = 0.0
    abstention_ok = 0
    abstention_total = 0

    for query, expected_doc in eval_set:
        res = assistant.ask(query, top_k=2)
        if expected_doc is None:
            abstention_total += 1
            if res["abstained"]:
                abstention_ok += 1
        else:
            docs = list(res["retrieved_docs"])
            if expected_doc in docs:
                hits += 1
                rr_sum += 1.0 / (docs.index(expected_doc) + 1)

    answerable = sum(1 for _, exp in eval_set if exp is not None)
    return {
        "hit_at_2": round(hits / max(answerable, 1), 4),
        "mrr": round(rr_sum / max(answerable, 1), 4),
        "abstention_accuracy": round(abstention_ok / max(abstention_total, 1), 4),
    }


def main() -> int:
    kb = [
        ("KB-TOKEN", "تعتمد النماذج اللغوية على تقطيع النصوص الفرعي BPE وتطبيع الهمزات وإزالة التشكيل قبل التدريب."),
        ("KB-RAG", "يجمع نظام RAG بين التقطيع المتداخل للمستندات والاسترجاع الدلالي مع فرض الاستشهاد الصريح برقم المرجع doc_id."),
        ("KB-JSON", "تفرض واجهات LLM الحديثة مخرجات JSON مهيكلة مع التحقق من المخطط وإعادة الإصلاح التلقائي."),
    ]
    eval_cases = [
        ("كيف يفرض نظام RAG الاستشهادات وتقطيع المستندات؟", "KB-RAG"),
        ("ما فائدة تطبيع الهمزات وتقطيع BPE؟", "KB-TOKEN"),
        ("كيف نضمن صحة مخرجات JSON من الـ LLM؟", "KB-JSON"),
        ("ما هو توقع الطقس في القطب الجنوبي غداً؟", None),
    ]

    assistant = GroundedRAGAssistant(min_score=0.20)
    n_chunks = assistant.ingest(kb)
    metrics = evaluate_assistant(assistant, eval_cases)
    print(f"Indexed {n_chunks} chunks | Eval metrics: {metrics}")

    sample_ans = assistant.ask("لماذا نستخدم BPE وتطبيع النصوص؟")
    print("Sample Answer:", sample_ans)

    assert metrics["hit_at_2"] == 1.0
    assert metrics["mrr"] == 1.0
    assert metrics["abstention_accuracy"] == 1.0
    assert sample_ans["abstained"] is False and "KB-TOKEN" in sample_ans["citations"]
    print("Starter Grounded RAG Assistant checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
