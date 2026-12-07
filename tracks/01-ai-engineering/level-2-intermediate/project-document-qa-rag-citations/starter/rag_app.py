#!/usr/bin/env python3
"""Starter implementation for Level 2 Capstone: Document Q&A RAG with Citations."""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path


def _embed(text: str) -> dict[str, float]:
    toks = re.findall(r"[a-z0-9\u0600-\u06FF]+", text.lower())
    grams = [f"#{w[i:i+3]}" for w in toks if len(w) >= 3 for i in range(len(w) - 2)]
    cnt = Counter(toks + grams)
    norm = math.sqrt(sum(v * v for v in cnt.values())) or 1.0
    return {k: v / norm for k, v in cnt.items()}


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    return sum(a[k] * b[k] for k in (set(a) & set(b)))


def load_sections(doc_path: Path) -> list[dict[str, str]]:
    """Split a Markdown/text guide into clean paragraph chunks."""
    raw = doc_path.read_text(encoding="utf-8")
    blocks = [b.strip() for b in raw.split("\n\n") if b.strip() and not b.strip().startswith("# دليل")]
    return [{"chunk_id": f"{doc_path.name}::sec_{i:02d}", "text": blk} for i, blk in enumerate(blocks, start=1)]


def answer_question(query: str, chunks: list[dict[str, str]], min_score: float = 0.12) -> dict[str, object]:
    qv = _embed(query)
    scored = sorted(
        [(round(_cosine(qv, _embed(c["text"])), 4), c) for c in chunks],
        key=lambda x: x[0],
        reverse=True,
    )
    hits = [item for item in scored[:2] if item[0] >= min_score]
    if not hits:
        return {"abstained": True, "answer": "لا تتوفر أدلة كافية في المستندات للإجابة.", "citations": []}

    top_score, top_chunk = hits[0]
    return {
        "abstained": False,
        "answer": f"استناداً إلى المستندات: {top_chunk['text']} [1]",
        "citations": [{"index": 1, "chunk_id": top_chunk["chunk_id"], "score": top_score}],
    }


def main() -> int:
    doc = Path(__file__).resolve().parent / "sample_docs" / "sdc_guide.txt"
    chunks = load_sections(doc)
    res_ok = answer_question("كيف نحمي مفاتيح API ونعزل البيئة؟", chunks)
    res_ood = answer_question("ما هي تشكيلة مباراة كرة القدم اليوم؟", chunks)

    print("In-domain answer :", res_ok)
    print("Out-of-domain    :", res_ood)

    assert res_ok["abstained"] is False and "[1]" in str(res_ok["answer"])
    assert res_ood["abstained"] is True and res_ood["citations"] == []
    print("Starter RAG app checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
