#!/usr/bin/env python3
"""Station 03 Example: NLP Evaluation Metrics (Macro-F1, BLEU-2, ROUGE-L, Perplexity)."""

from __future__ import annotations

import math
import re
from collections import Counter


def tokenize_eval(text: str) -> list[str]:
    return re.findall(r"[\u0600-\u06FF]+|[a-z0-9]+", text.lower())


def classification_metrics(y_true: list[str], y_pred: list[str]) -> dict[str, object]:
    """Compute accuracy, per-class precision/recall/F1, and Macro-F1."""
    assert len(y_true) == len(y_pred) and len(y_true) > 0
    labels = sorted(set(y_true) | set(y_pred))
    per_class: dict[str, dict[str, float]] = {}
    f1_scores: list[float] = []

    for lbl in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        per_class[lbl] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}
        f1_scores.append(f1)

    accuracy = sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true)
    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(sum(f1_scores) / len(f1_scores), 4),
        "per_class": per_class,
    }


def bleu_score(candidate: str, reference: str, max_n: int = 2) -> float:
    """Compute clipped n-gram BLEU-1/2 score with brevity penalty."""
    cand_toks = tokenize_eval(candidate)
    ref_toks = tokenize_eval(reference)
    if not cand_toks or not ref_toks:
        return 0.0

    precisions: list[float] = []
    for n in range(1, max_n + 1):
        cand_ngrams = Counter(tuple(cand_toks[i : i + n]) for i in range(max(len(cand_toks) - n + 1, 0)))
        ref_ngrams = Counter(tuple(ref_toks[i : i + n]) for i in range(max(len(ref_toks) - n + 1, 0)))
        if not cand_ngrams:
            return 0.0
        clipped = sum(min(cnt, ref_ngrams[ng]) for ng, cnt in cand_ngrams.items())
        precisions.append(clipped / sum(cand_ngrams.values()))

    if any(p == 0.0 for p in precisions):
        return 0.0
    geo_mean = math.exp(sum(math.log(p) for p in precisions) / max_n)
    bp = 1.0 if len(cand_toks) > len(ref_toks) else math.exp(1.0 - len(ref_toks) / len(cand_toks))
    return round(bp * geo_mean, 4)


def rouge_l_f1(candidate: str, reference: str) -> float:
    """Compute ROUGE-L F1 score using Longest Common Subsequence (LCS)."""
    c = tokenize_eval(candidate)
    r = tokenize_eval(reference)
    if not c or not r:
        return 0.0

    dp = [[0] * (len(r) + 1) for _ in range(len(c) + 1)]
    for i in range(1, len(c) + 1):
        for j in range(1, len(r) + 1):
            if c[i - 1] == r[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[-1][-1]
    if lcs == 0:
        return 0.0
    prec = lcs / len(c)
    rec = lcs / len(r)
    return round(2 * prec * rec / (prec + rec), 4)


def perplexity(token_probabilities: list[float]) -> float:
    """Compute language model perplexity: exp(-mean(log(p)))."""
    assert token_probabilities, "Token probabilities must not be empty"
    clamped = [max(p, 1e-12) for p in token_probabilities]
    avg_nll = -sum(math.log(p) for p in clamped) / len(clamped)
    return round(math.exp(avg_nll), 4)


def main() -> int:
    # 1. Text Classification Metrics (Imbalanced dataset test)
    y_true = ["nlp", "nlp", "nlp", "nlp", "safety", "rag"]
    y_pred = ["nlp", "nlp", "nlp", "nlp", "nlp", "rag"]
    cls_report = classification_metrics(y_true, y_pred)
    print("Classification Report:", cls_report)

    # 2. Generation / Summarization Overlap (BLEU-2 & ROUGE-L)
    ref = "تعمل نماذج اللغة الكبيرة على توليد النصوص وتلخيص المستندات بدقة"
    cand_good = "تعمل نماذج اللغة الكبيرة على تلخيص المستندات بدقة"
    cand_bad = "الطقس اليوم مشمس في مدينة الرياض"
    print(f"BLEU-2 (good vs bad) : {bleu_score(cand_good, ref)} vs {bleu_score(cand_bad, ref)}")
    print(f"ROUGE-L (good vs bad): {rouge_l_f1(cand_good, ref)} vs {rouge_l_f1(cand_bad, ref)}")

    # 3. Language Model Perplexity
    confident_probs = [0.75, 0.80, 0.65, 0.90]
    uncertain_probs = [0.20, 0.15, 0.25, 0.10]
    print(f"Perplexity (confident vs uncertain): {perplexity(confident_probs)} vs {perplexity(uncertain_probs)}")
    # Self-Check Assertions
    assert cls_report["accuracy"] == 0.8333
    assert cls_report["macro_f1"] < cls_report["accuracy"]  # Macro-F1 catches minority class miss!
    assert bleu_score(ref, ref) == 1.0
    assert rouge_l_f1(ref, ref) == 1.0
    assert rouge_l_f1(cand_good, ref) > rouge_l_f1(cand_bad, ref)
    assert perplexity([0.5, 0.5, 0.5]) == 2.0
    assert perplexity(confident_probs) < perplexity(uncertain_probs)
    print("Station 03 checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
