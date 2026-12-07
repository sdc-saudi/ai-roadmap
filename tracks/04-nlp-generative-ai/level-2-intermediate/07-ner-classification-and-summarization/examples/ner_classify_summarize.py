#!/usr/bin/env python3
"""Station 07 Example: BIO NER Extraction, Centroid Classification & TextRank Summarization."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

ORG_TERMS = {"sdc", "sdaia", "openai", "google", "nvidia", "سدايا", "أرامكو", "نيوم"}
LOC_TERMS = {"riyadh", "jeddah", "الرياض", "جدة", "الدمام", "السعودية"}
TECH_TERMS = {"lora", "rag", "transformer", "bert", "nlp", "llm"}


def extract_ner_bio(text: str) -> tuple[list[tuple[str, str]], list[dict[str, object]]]:
    """Tag tokens with BIO labels (ORG, LOC, TECH, DATE) and merge into entity spans."""
    raw_tokens = re.findall(r"[\u0600-\u06FF]+|[A-Za-z0-9_-]+", text)
    bio_tags: list[tuple[str, str]] = []
    prev_type: str | None = None

    for tok in raw_tokens:
        low = tok.lower()
        ent_type: str | None = None
        if low in ORG_TERMS or (tok.isupper() and len(tok) >= 3 and low not in TECH_TERMS):
            ent_type = "ORG"
        elif low in LOC_TERMS:
            ent_type = "LOC"
        elif low in TECH_TERMS:
            ent_type = "TECH"
        elif re.fullmatch(r"(?:20\d{2}|19\d{2}|Q[1-4]-20\d{2})", tok):
            ent_type = "DATE"

        if ent_type is None:
            bio_tags.append((tok, "O"))
            prev_type = None
        else:
            prefix = "I" if prev_type == ent_type else "B"
            bio_tags.append((tok, f"{prefix}-{ent_type}"))
            prev_type = ent_type

    entities: list[dict[str, object]] = []
    current_tokens: list[str] = []
    current_label: str | None = None
    start_idx = 0

    for idx, (tok, tag) in enumerate(bio_tags):
        if tag.startswith("B-"):
            if current_tokens and current_label:
                entities.append({"text": " ".join(current_tokens), "label": current_label, "span": (start_idx, idx)})
            current_tokens = [tok]
            current_label = tag[2:]
            start_idx = idx
        elif tag.startswith("I-") and current_label == tag[2:]:
            current_tokens.append(tok)
        else:
            if current_tokens and current_label:
                entities.append({"text": " ".join(current_tokens), "label": current_label, "span": (start_idx, idx)})
                current_tokens = []
                current_label = None
    if current_tokens and current_label:
        entities.append({"text": " ".join(current_tokens), "label": current_label, "span": (start_idx, len(bio_tags))})

    return bio_tags, entities


@dataclass
class CentroidTextClassifier:
    """TF-normalized centroid cosine classifier for multi-topic routing."""

    centroids: dict[str, dict[str, float]]

    @classmethod
    def fit(cls, labeled_docs: list[tuple[str, str]]) -> "CentroidTextClassifier":
        sums: dict[str, Counter[str]] = defaultdict(Counter)
        for text, label in labeled_docs:
            toks = re.findall(r"[\u0600-\u06FF]+|[a-z0-9]+", text.lower())
            sums[label].update(toks)
        centroids: dict[str, dict[str, float]] = {}
        for label, counts in sums.items():
            norm = math.sqrt(sum(v * v for v in counts.values())) or 1.0
            centroids[label] = {k: v / norm for k, v in counts.items()}
        return cls(centroids=centroids)

    def predict(self, text: str) -> str:
        toks = Counter(re.findall(r"[\u0600-\u06FF]+|[a-z0-9]+", text.lower()))
        norm = math.sqrt(sum(v * v for v in toks.values())) or 1.0
        q_vec = {k: v / norm for k, v in toks.items()}
        scores = {
            lbl: sum(val * cen.get(tok, 0.0) for tok, val in q_vec.items())
            for lbl, cen in self.centroids.items()
        }
        return max(scores.items(), key=lambda x: x[1])[0]


def textrank_summarize(text: str, top_k: int = 2, damping: float = 0.85, iters: int = 15) -> list[str]:
    """Extractive summarization via graph-based TextRank sentence centrality."""
    sents = [s.strip() for s in re.split(r"[.!؟؛\n]+", text) if len(s.split()) >= 3]
    n = len(sents)
    if n <= top_k:
        return sents

    vecs: list[dict[str, float]] = []
    for s in sents:
        c = Counter(re.findall(r"[\u0600-\u06FF]+|[a-z0-9]+", s.lower()))
        norm = math.sqrt(sum(v * v for v in c.values())) or 1.0
        vecs.append({k: v / norm for k, v in c.items()})

    sim = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                sim[i][j] = sum(vecs[i].get(k, 0.0) * vecs[j].get(k, 0.0) for k in vecs[i])

    scores = [1.0 / n] * n
    for _ in range(iters):
        new_scores = [0.0] * n
        for i in range(n):
            rank_sum = 0.0
            for j in range(n):
                out_sum = sum(sim[j])
                if out_sum > 0:
                    rank_sum += (sim[j][i] / out_sum) * scores[j]
            new_scores[i] = (1.0 - damping) / n + damping * rank_sum
        scores = new_scores

    ranked_indices = sorted(range(n), key=lambda idx: scores[idx], reverse=True)[:top_k]
    return [sents[i] for i in sorted(ranked_indices)]


def main() -> int:
    article = (
        "أطلقت سدايا في الرياض مبادرة ذكاء اصطناعي جديدة لتطوير نماذج NLP و RAG خلال 2026. "
        "وذكر فريق SDC أن نماذج Transformer تدعم اللغة العربية بدقة متصاعدة. "
        "تساعد تقنيات RAG المؤسسات على تقليل الهلوسة والاعتماد على المصادر الموثوقة. "
        "كان الجو اليوم معتدلاً أثناء الاجتماع الصباحي."
    )

    bio, entities = extract_ner_bio(article)
    print("Extracted Entities:")
    for ent in entities:
        print(" ", ent)

    clf = CentroidTextClassifier.fit([
        ("مبادرة ذكاء اصطناعي وتطوير نماذج NLP و RAG", "ai_nlp"),
        ("تشغيل خوادم السحابة والحاويات في الإنتاج", "cloud_ops"),
        ("ضوابط الفوترة والميزانية الشهرية للمشروع", "finance"),
    ])
    topic = clf.predict(article)
    summary = textrank_summarize(article, top_k=2)

    print(f"\nPredicted Topic: {topic}")
    print("TextRank Summary:")
    for line in summary:
        print(" -", line)
    # Self-Check Assertions
    labels_found = {e["label"] for e in entities}
    assert {"ORG", "LOC", "TECH", "DATE"}.issubset(labels_found)
    assert any(e["text"] == "الرياض" and e["label"] == "LOC" for e in entities)
    assert any(b[1].startswith("B-") for b in bio)
    assert topic == "ai_nlp"
    assert len(summary) == 2
    assert "الاجتماع الصباحي" not in " ".join(summary)
    print("Station 07 checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
