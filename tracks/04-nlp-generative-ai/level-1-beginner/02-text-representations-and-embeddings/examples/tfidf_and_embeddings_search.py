#!/usr/bin/env python3
"""Station 02 Example: TF-IDF Vectorizer vs Dense Char-NGram Projection Embeddings."""

from __future__ import annotations

import math
import random
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field


def normalize_tokens(text: str) -> list[str]:
    """Normalize Arabic/English text and split into clean lexical tokens."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn" and c != "\u0640")
    text = text.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه"}))
    return re.findall(r"[\u0600-\u06FF]+|[a-z0-9_]+", text.lower())


def char_ngrams(text: str, n: int = 3) -> list[str]:
    """Generate character n-grams across cleaned words to capture Arabic morphology."""
    tokens = normalize_tokens(text)
    grams: list[str] = []
    for tok in tokens:
        padded = f"<{tok}>"
        if len(padded) <= n:
            grams.append(padded)
        else:
            grams.extend(padded[i : i + n] for i in range(len(padded) - n + 1))
    return grams


def l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm > 0 else vec


def cosine_similarity(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


@dataclass
class TfidfVectorizer:
    """Sparse-to-dense TF-IDF vectorizer with smoothed IDF and L2 normalization."""

    vocab: dict[str, int] = field(default_factory=dict)
    idf: list[float] = field(default_factory=list)

    def fit(self, docs: list[str]) -> "TfidfVectorizer":
        doc_freq: Counter[str] = Counter()
        for doc in docs:
            doc_freq.update(set(normalize_tokens(doc)))
        terms = sorted(doc_freq.keys())
        self.vocab = {t: idx for idx, t in enumerate(terms)}
        n_docs = len(docs)
        self.idf = [math.log((n_docs + 1) / (doc_freq[t] + 1)) + 1.0 for t in terms]
        return self

    def transform(self, text: str) -> list[float]:
        counts = Counter(normalize_tokens(text))
        total = max(sum(counts.values()), 1)
        vec = [0.0] * len(self.vocab)
        for term, cnt in counts.items():
            idx = self.vocab.get(term)
            if idx is not None:
                tf = cnt / total
                vec[idx] = tf * self.idf[idx]
        return l2_normalize(vec)


@dataclass
class DenseProjectionEmbedder:
    """Deterministic signed random projection embedding over character 3-grams."""

    dim: int = 48
    seed: int = 42

    def _feature_vector(self, feat: str) -> list[float]:
        # Deterministic per-feature projection seeded by feature hash + global seed
        local_seed = sum((i + 1) * ord(ch) for i, ch in enumerate(feat)) + self.seed * 1009
        rng = random.Random(local_seed)
        return [rng.choice((-1.0, 1.0)) for _ in range(self.dim)]

    def embed(self, text: str) -> list[float]:
        feats = char_ngrams(text, n=3) + normalize_tokens(text)
        if not feats:
            return [0.0] * self.dim
        acc = [0.0] * self.dim
        for feat, freq in Counter(feats).items():
            weight = 1.0 + math.log(freq)
            proj = self._feature_vector(feat)
            for i in range(self.dim):
                acc[i] += weight * proj[i]
        return l2_normalize(acc)


def main() -> int:
    docs = [
        ("D1", "تقطيع النصوص العربية وإزالة التشكيل قبل التدريب"),
        ("D2", "تحويل الكلمات إلى متجهات كثيفة للبحث الدلالي Embeddings"),
        ("D3", "قياس دقة التصنيف باستخدام مصفوفة الارتباك و F1"),
        ("D4", "الضبط الدقيق السريع للنماذج اللغوية عبر LoRA"),
        ("D5", "Semantic search uses cosine similarity over dense vectors"),
        ("D6", "Tokenization splits rare Arabic morphology into subwords"),
    ]

    tfidf = TfidfVectorizer().fit([text for _, text in docs])
    embedder = DenseProjectionEmbedder(dim=128, seed=42)

    doc_tfidf = [(doc_id, tfidf.transform(text), text) for doc_id, text in docs]
    doc_dense = [(doc_id, embedder.embed(text), text) for doc_id, text in docs]

    queries = [
        "بحث دلالي بالمتجهات Embeddings",
        "تقطيع الكلمات وتشكيلها",  # Morphologically close to D1/D6 without exact word match
    ]

    for q in queries:
        qv_tfidf = tfidf.transform(q)
        qv_dense = embedder.embed(q)
        top_tfidf = sorted(
            ((doc_id, round(cosine_similarity(qv_tfidf, dv), 4)) for doc_id, dv, _ in doc_tfidf),
            key=lambda x: x[1],
            reverse=True,
        )[:3]
        top_dense = sorted(
            ((doc_id, round(cosine_similarity(qv_dense, dv), 4)) for doc_id, dv, _ in doc_dense),
            key=lambda x: x[1],
            reverse=True,
        )[:3]
        print(f"Query: {q}")
        print(f"  TF-IDF Top-3: {top_tfidf}")
        print(f"  Dense  Top-3: {top_dense}\n")
    # Self-Check Assertions
    v_d2 = embedder.embed(docs[1][1])
    v_q1 = embedder.embed("متجهات كثيفة للبحث الدلالي")
    v_unrelated = embedder.embed("مصفوفة الارتباك")
    assert abs(math.sqrt(sum(x * x for x in v_d2)) - 1.0) < 1e-6
    assert cosine_similarity(v_q1, v_d2) > cosine_similarity(v_q1, v_unrelated)

    # Morphological similarity check where exact word TF-IDF is 0.0
    q_morph = "تقطيعها وتشكيلها"
    assert cosine_similarity(tfidf.transform(q_morph), tfidf.transform(docs[0][1])) == 0.0
    assert cosine_similarity(embedder.embed(q_morph), embedder.embed(docs[0][1])) > cosine_similarity(
        embedder.embed(q_morph), embedder.embed(docs[2][1])
    )
    assert cosine_similarity(embedder.embed(q_morph), embedder.embed(docs[0][1])) > 0.15
    assert cosine_similarity(tfidf.transform(""), v_d2) == 0.0
    print("Station 02 checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
