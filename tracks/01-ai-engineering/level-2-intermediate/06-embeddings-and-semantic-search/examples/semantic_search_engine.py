#!/usr/bin/env python3
"""Station 06 Example: Bilingual Arabic/English TF-IDF + char n-gram cosine similarity search engine."""

from __future__ import annotations

import math
import re
from collections import Counter

AR_DIACRITICS_RE = re.compile(r"[\u064B-\u0652\u0670]")


def normalize_bilingual(text: str) -> str:
    """Normalize Arabic alef/teh-marbuta/diacritics and lowercase English text."""
    t = AR_DIACRITICS_RE.sub("", text.lower())
    t = t.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ى", "ي").replace("ة", "ه")
    return " ".join(re.findall(r"[a-z0-9\u0600-\u06FF]+", t))


def extract_features(text: str) -> list[str]:
    """Combine normalized words and 3-char subword n-grams to capture Arabic/English root variations."""
    norm = normalize_bilingual(text)
    words = norm.split()
    ngrams: list[str] = []
    for w in words:
        if len(w) >= 3:
            ngrams.extend(f"#{w[i:i+3]}" for i in range(len(w) - 2))
    return words + ngrams


def cosine_similarity(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    common = set(vec_a) & set(vec_b)
    dot = sum(vec_a[k] * vec_b[k] for k in common)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


class LocalSemanticIndex:
    """Zero-dependency sparse semantic index using TF-IDF over words + character n-grams."""

    def __init__(self, docs: list[dict[str, str]]) -> None:
        self.docs = docs
        self.idf: dict[str, float] = {}
        self.vectors: list[dict[str, float]] = []
        self._build()

    def _vectorize(self, text: str) -> dict[str, float]:
        counts = Counter(extract_features(text))
        total = sum(counts.values()) or 1
        return {tok: (cnt / total) * self.idf.get(tok, 1.0) for tok, cnt in counts.items()}

    def _build(self) -> None:
        doc_freq: Counter[str] = Counter()
        for doc in self.docs:
            for tok in set(extract_features(doc["text"])):
                doc_freq[tok] += 1
        n = len(self.docs)
        self.idf = {tok: math.log((n + 1) / (df + 1)) + 1.0 for tok, df in doc_freq.items()}
        self.vectors = [self._vectorize(d["text"]) for d in self.docs]

    def search(self, query: str, top_k: int = 2) -> list[tuple[float, dict[str, str]]]:
        q_vec = self._vectorize(query)
        scored = [(round(cosine_similarity(q_vec, d_vec), 4), doc) for doc, d_vec in zip(self.docs, self.vectors)]
        scored.sort(key=lambda item: item[0], reverse=True)
        return scored[:top_k]


def main() -> int:
    corpus = [
        {"id": "D1", "text": "خطوات عزل بيئة بايثون باستخدام venv وتثبيت الحزم من requirements"},
        {"id": "D2", "text": "حساب الرموز Tokens واقتطاع سياق المحادثة مع الحفاظ على system prompt"},
        {"id": "D3", "text": "إيقاف الاشتراك أو تجميد الحساب المالي واسترداد الفواتير المكررة"},
        {"id": "D4", "text": "FastAPI async concurrency with Semaphore and timeout guards"},
    ]
    index = LocalSemanticIndex(corpus)

    hits_ar = index.search("أريد تجميد حسابي وإيقاف الفوترة", top_k=2)
    hits_en = index.search("preventing event loop blocking in FastAPI", top_k=2)

    print("Arabic Query Hits:", hits_ar)
    print("English Query Hits:", hits_en)

    assert hits_ar[0][1]["id"] == "D3"
    assert hits_en[0][1]["id"] == "D4"
    assert hits_ar[0][0] > hits_ar[1][0]
    print("\nAll bilingual semantic search & cosine similarity checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
