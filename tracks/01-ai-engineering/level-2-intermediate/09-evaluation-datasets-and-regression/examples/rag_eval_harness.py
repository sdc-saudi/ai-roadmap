#!/usr/bin/env python3
"""Station 09 Example: Golden RAG evaluation harness computing Hit@K, Recall@K, MRR, and v1-vs-v2 regression gate."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    query: str
    expected_doc_ids: tuple[str, ...]
    must_abstain: bool = False


@dataclass(frozen=True)
class EvalMetrics:
    hit_at_k: float
    recall_at_k: float
    mrr: float
    abstention_acc: float


def evaluate_predictions(
    cases: list[EvalCase],
    predictions: dict[str, tuple[list[str], bool]],
    k: int = 2,
) -> EvalMetrics:
    """Compute retrieval metrics (Hit@K, Recall@K, MRR) and abstention accuracy."""
    retrieval_cases = [c for c in cases if not c.must_abstain]
    abstain_cases = [c for c in cases if c.must_abstain]

    hits = 0
    recalls: list[float] = []
    rr_scores: list[float] = []

    for case in retrieval_cases:
        retrieved, abstained = predictions[case.case_id]
        top_k = retrieved[:k]
        expected = set(case.expected_doc_ids)
        if abstained:
            recalls.append(0.0)
            rr_scores.append(0.0)
            continue

        matched = expected & set(top_k)
        hits += int(bool(matched))
        recalls.append(len(matched) / len(expected))

        first_rr = 0.0
        for rank, doc_id in enumerate(top_k, start=1):
            if doc_id in expected:
                first_rr = 1.0 / rank
                break
        rr_scores.append(first_rr)

    abstain_correct = sum(
        1 for c in abstain_cases if predictions[c.case_id][1] is True
    )
    abstention_acc = abstain_correct / len(abstain_cases) if abstain_cases else 1.0

    n_ret = len(retrieval_cases) or 1
    return EvalMetrics(
        hit_at_k=round(hits / n_ret, 4),
        recall_at_k=round(sum(recalls) / n_ret, 4),
        mrr=round(sum(rr_scores) / n_ret, 4),
        abstention_acc=round(abstention_acc, 4),
    )


def check_regression_gate(baseline: EvalMetrics, candidate: EvalMetrics) -> tuple[bool, list[str]]:
    """Block release if candidate regresses on MRR, Hit@K, or abstention accuracy."""
    reasons: list[str] = []
    if candidate.mrr < baseline.mrr:
        reasons.append(f"MRR regressed: {candidate.mrr} < {baseline.mrr}")
    if candidate.hit_at_k < baseline.hit_at_k:
        reasons.append(f"Hit@K regressed: {candidate.hit_at_k} < {baseline.hit_at_k}")
    if candidate.abstention_acc < baseline.abstention_acc:
        reasons.append(f"Abstention accuracy regressed: {candidate.abstention_acc} < {baseline.abstention_acc}")
    return len(reasons) == 0, reasons


def main() -> int:
    golden = [
        EvalCase("E1", "How to configure Python venv?", ("KB-01",)),
        EvalCase("E2", "Where should API keys live?", ("KB-02",)),
        EvalCase("E3", "How to evaluate RAG retrieval?", ("KB-03", "KB-04")),
        EvalCase("E4", "What is today's flight price to Abha?", (), must_abstain=True),
    ]

    v1_preds = {
        "E1": (["KB-01", "KB-02"], False),
        "E2": (["KB-03", "KB-02"], False),  # Rank 2 -> RR=0.5
        "E3": (["KB-03", "KB-01"], False),  # Missing KB-04 -> Recall=0.5
        "E4": ([], True),
    }
    v2_preds = {
        "E1": (["KB-01", "KB-02"], False),
        "E2": (["KB-02", "KB-03"], False),  # Improved to Rank 1!
        "E3": (["KB-03", "KB-04"], False),  # Improved Recall=1.0!
        "E4": ([], True),
    }

    m1 = evaluate_predictions(golden, v1_preds, k=2)
    m2 = evaluate_predictions(golden, v2_preds, k=2)
    passed, reasons = check_regression_gate(m1, m2)

    print("v1 Baseline Metrics :", m1)
    print("v2 Candidate Metrics:", m2)
    print("Regression Gate     :", "PASS" if passed else f"FAIL ({reasons})")

    assert m1.mrr == round((1.0 + 0.5 + 1.0) / 3, 4)
    assert m2.mrr == 1.0 and m2.recall_at_k == 1.0
    assert passed is True

    # Ensure a regressed candidate is blocked
    bad_preds = {**v2_preds, "E4": (["KB-01"], False)}
    m_bad = evaluate_predictions(golden, bad_preds, k=2)
    bad_pass, bad_reasons = check_regression_gate(m2, m_bad)
    assert bad_pass is False and bad_reasons
    print("Blocked regressed build cleanly:", bad_reasons)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
