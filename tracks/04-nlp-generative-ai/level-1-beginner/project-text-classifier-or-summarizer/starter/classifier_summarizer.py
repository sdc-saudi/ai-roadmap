#!/usr/bin/env python3
"""Starter implementation for Level 1 Capstone: Bilingual Text Classifier & Extractive Summarizer."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field


def normalize_text(text: str) -> str:
    """Normalize Arabic and English text by stripping Tashkeel/Tatweel and unifying Alef/digits."""
    text = unicodedata.normalize("NFKC", text)
    cleaned = "".join(ch for ch in text if unicodedata.category(ch) != "Mn" and ch != "\u0640")
    cleaned = cleaned.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه"}))
    cleaned = cleaned.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    return re.sub(r"\s+", " ", cleaned.lower()).strip()


def tokenize(text: str) -> list[str]:
    return re.findall(r"[\u0600-\u06FF]+|[a-z0-9_]+", normalize_text(text))


@dataclass
class NaiveBayesTextClassifier:
    """Pure-stdlib Multinomial Naive Bayes classifier with Laplace smoothing."""

    alpha: float = 1.0
    class_doc_counts: Counter[str] = field(default_factory=Counter)
    class_word_counts: dict[str, Counter[str]] = field(default_factory=lambda: defaultdict(Counter))
    class_total_words: Counter[str] = field(default_factory=Counter)
    vocab: set[str] = field(default_factory=set)

    def fit(self, samples: list[tuple[str, str]]) -> "NaiveBayesTextClassifier":
        for text, label in samples:
            toks = tokenize(text)
            self.class_doc_counts[label] += 1
            for tok in toks:
                self.class_word_counts[label][tok] += 1
                self.class_total_words[label] += 1
                self.vocab.add(tok)
        return self

    def predict(self, text: str) -> tuple[str, dict[str, float]]:
        toks = tokenize(text)
        total_docs = sum(self.class_doc_counts.values())
        v_size = max(len(self.vocab), 1)
        log_scores: dict[str, float] = {}

        for label, doc_cnt in self.class_doc_counts.items():
            score = math.log(doc_cnt / total_docs)
            denom = self.class_total_words[label] + self.alpha * v_size
            for tok in toks:
                score += math.log((self.class_word_counts[label][tok] + self.alpha) / denom)
            log_scores[label] = score

        max_s = max(log_scores.values())
        exps = {k: math.exp(v - max_s) for k, v in log_scores.items()}
        norm = sum(exps.values())
        probs = {k: round(v / norm, 4) for k, v in exps.items()}
        best = max(probs.items(), key=lambda x: x[1])[0]
        return best, probs


def summarize_extractive(text: str, max_sentences: int = 2) -> list[str]:
    """Rank sentences by TF-IDF keyword salience + lead position bonus."""
    raw_sents = [s.strip() for s in re.split(r"[.!؟؛\n]+", text) if len(tokenize(s)) >= 3]
    if len(raw_sents) <= max_sentences:
        return raw_sents

    all_tokens = [tok for s in raw_sents for tok in tokenize(s)]
    tf = Counter(all_tokens)
    df: Counter[str] = Counter()
    for s in raw_sents:
        df.update(set(tokenize(s)))

    n_sents = len(raw_sents)
    scored: list[tuple[float, int, str]] = []
    for idx, sent in enumerate(raw_sents):
        toks = tokenize(sent)
        tfidf_sum = sum(tf[t] * (math.log((n_sents + 1) / (df[t] + 1)) + 1.0) for t in toks)
        salience = tfidf_sum / math.sqrt(len(toks))
        lead_bonus = 0.25 if idx == 0 else 0.0
        scored.append((salience + lead_bonus, idx, sent))

    top = sorted(sorted(scored, reverse=True)[:max_sentences], key=lambda x: x[1])
    return [s for _, _, s in top]


def main() -> int:
    train_data = [
        ("تطبيع النصوص العربية وإزالة التشكيل قبل تقطيع BPE", "nlp_prep"),
        ("subword tokenization and unicode normalization for arabic", "nlp_prep"),
        ("استخدام cosine similarity مع متجهات TF-IDF والبحث الدلالي", "embeddings"),
        ("dense vector embeddings rank documents by semantic similarity", "embeddings"),
        ("تقييم نماذج التلخيص باستخدام ROUGE-L و BLEU و Perplexity", "evaluation"),
        ("macro f1 and perplexity measure NLP model quality accurately", "evaluation"),
    ]

    clf = NaiveBayesTextClassifier(alpha=0.5).fit(train_data)
    test_cases = [
        ("كيف أزيل التشكيل قبل تقطيع الكلمات بـ BPE؟", "nlp_prep"),
        ("نحسب التشابه الدلالي عبر متجهات embeddings", "embeddings"),
        ("مقارنة جودة التلخيص عبر rouge و bleu", "evaluation"),
    ]

    correct = 0
    for text, expected in test_cases:
        pred, probs = clf.predict(text)
        print(f"Predict: {pred:<10} (expected={expected}) | probs={probs}")
        if pred == expected:
            correct += 1

    article = (
        "تبدأ معالجة اللغات الطبيعية بتطبيع النصوص وإزالة التشكيل وتوحيد الألف. "
        "بعد ذلك يحوّل مُقطّع BPE الكلمات إلى رموز فرعية متماسكة. "
        "اليوم في المقهى كان الجو لطيفاً والقهوة ممتازة. "
        "أخيراً نقيس جودة المخرجات عبر مقاييس مثل Macro-F1 و ROUGE-L قبل الإطلاق."
    )
    summary = summarize_extractive(article, max_sentences=2)
    print("\nExtractive Summary:")
    for line in summary:
        print(" -", line)

    assert correct == len(test_cases)
    assert len(summary) == 2
    assert "المقهى" not in " ".join(summary)
    print("\nStarter Text Classifier & Summarizer checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
