#!/usr/bin/env python3
"""Station 10 Example: Generation Quality Evaluation Harness (Relevance, Faithfulness, Win-Rate)."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


def norm_words(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn" and c != "\u0640")
    text = text.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه"}))
    return re.findall(r"[\u0600-\u06FF]+|[a-z0-9]+", text.lower())


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    query: str
    reference_context: str
    ideal_max_words: int


def score_response(answer: str, case: EvalCase) -> dict[str, float]:
    """Score relevance, faithfulness to reference context, and conciseness."""
    ans_toks = norm_words(answer)
    ctx_set = set(norm_words(case.reference_context))
    qry_set = set(norm_words(case.query))
    if not ans_toks:
        return {"relevance": 0.0, "faithfulness": 0.0, "conciseness": 0.0, "composite": 0.0}

    ans_set = set(ans_toks)
    relevance = len(ans_set & qry_set) / max(len(qry_set), 1)
    # Faithfulness: fraction of content tokens grounded in the retrieved reference context or query
    grounded = sum(1 for tok in ans_toks if tok in ctx_set or tok in qry_set)
    faithfulness = grounded / len(ans_toks)
    conciseness = min(1.0, case.ideal_max_words / len(ans_toks))
    composite = 0.30 * relevance + 0.50 * faithfulness + 0.20 * conciseness
    return {
        "relevance": round(relevance, 4),
        "faithfulness": round(faithfulness, 4),
        "conciseness": round(conciseness, 4),
        "composite": round(composite, 4),
    }


def evaluate_models(
    cases: list[EvalCase],
    outputs_a: dict[str, str],
    outputs_b: dict[str, str],
) -> dict[str, object]:
    """Compare System A vs System B with aggregate metrics and pairwise win-rate."""
    wins_a = wins_b = ties = 0
    scores_a: list[float] = []
    scores_b: list[float] = []
    faith_a: list[float] = []
    faith_b: list[float] = []

    for case in cases:
        sa = score_response(outputs_a[case.case_id], case)
        sb = score_response(outputs_b[case.case_id], case)
        scores_a.append(sa["composite"])
        scores_b.append(sb["composite"])
        faith_a.append(sa["faithfulness"])
        faith_b.append(sb["faithfulness"])
        if sb["composite"] > sa["composite"] + 0.02:
            wins_b += 1
        elif sa["composite"] > sb["composite"] + 0.02:
            wins_a += 1
        else:
            ties += 1

    n = len(cases)
    return {
        "system_a_avg": round(sum(scores_a) / n, 4),
        "system_b_avg": round(sum(scores_b) / n, 4),
        "system_a_faithfulness": round(sum(faith_a) / n, 4),
        "system_b_faithfulness": round(sum(faith_b) / n, 4),
        "pairwise_win_rate_b": round((wins_b + 0.5 * ties) / n, 4),
        "wins": {"A": wins_a, "B": wins_b, "ties": ties},
    }


def main() -> int:
    cases = [
        EvalCase(
            "C1",
            "كيف يقلل LoRA الذاكرة؟",
            "تقنية LoRA تثبت الأوزان الأصلية وتدرّب مصفوفتين صغيرتين فقط مما يقلل الذاكرة والمعاملات.",
            ideal_max_words=16,
        ),
        EvalCase(
            "C2",
            "ما دور التداخل في التقطيع؟",
            "يحافظ التداخل بين المقاطع في RAG على ربط الجمل الواقعة عند الحدود ويمنع فقدان السياق.",
            ideal_max_words=16,
        ),
        EvalCase(
            "C3",
            "Why use temperature near zero for JSON?",
            "Low temperature near zero makes token selection deterministic and keeps JSON schema reliable.",
            ideal_max_words=16,
        ),
    ]

    # System A: verbose and injects unsupported claims
    model_a_outputs = {
        "C1": "يقلل LoRA الذاكرة عبر حذف جميع الطبقات وإعادة تدريب الخادم السحابي بالكامل لمدة أسبوع طويل جداً دون توقف.",
        "C2": "التداخل يضاعف حجم القرص الصلب وقد يرسل البيانات للشبكة الخارجية عند التشغيل السريع في كل مكان.",
        "C3": "Low temperature keeps JSON schema reliable and also translates audio files automatically in browsers.",
    }

    # System B: concise and faithful to reference context
    model_b_outputs = {
        "C1": "تقنية LoRA تثبت الأوزان وتدرّب مصفوفتين صغيرتين مما يقلل الذاكرة.",
        "C2": "يحافظ التداخل بين المقاطع في RAG على ربط الجمل عند الحدود ويمنع فقدان السياق.",
        "C3": "Low temperature makes token selection deterministic and keeps JSON schema reliable.",
    }

    summary = evaluate_models(cases, model_a_outputs, model_b_outputs)
    print("Generation Evaluation Summary:")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    # Self-Check Assertions
    assert summary["system_b_avg"] > summary["system_a_avg"]
    assert summary["system_b_faithfulness"] > summary["system_a_faithfulness"]
    assert summary["pairwise_win_rate_b"] == 1.0
    assert score_response("", cases[0])["composite"] == 0.0
    print("Station 10 checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
