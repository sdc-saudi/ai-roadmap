#!/usr/bin/env python3
"""Station 13 Example: Claim-Level Hallucination & Groundedness Verification Suite."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

STOPWORDS = {
    "في", "من", "على", "إلى", "عن", "أن", "ان", "هو", "هي", "مع", "تم", "يتم", "التي", "الذي",
    "the", "is", "are", "and", "or", "of", "to", "in", "for", "with", "that", "this",
}
NEGATION_CUES = {"لا", "ولا", "لم", "لن", "ليس", "غير", "بدون", "not", "never", "no", "cannot", "without"}


def clean_tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn" and c != "\u0640")
    text = text.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه"}))
    return [t for t in re.findall(r"[\u0600-\u06FF]+|[a-z0-9.%-]+", text.lower()) if t not in STOPWORDS]


def split_claims(answer: str) -> list[str]:
    return [c.strip() for c in re.split(r"[.!؟؛\n]+", answer) if len(clean_tokens(c)) >= 2]


@dataclass(frozen=True)
class ClaimResult:
    claim: str
    verdict: str  # ENTAILED | CONTRADICTED | UNSUPPORTED
    support_ratio: float
    reason: str


def verify_claim_against_evidence(claim: str, evidence: str) -> ClaimResult:
    """Check atomic claim against best-matching evidence sentence for numeric/polarity/overlap checks."""
    c_toks = clean_tokens(claim)
    c_set = set(c_toks)
    ev_sents = split_claims(evidence) or [evidence]

    # Select the most relevant evidence sentence for local NLI comparison
    best_ev = max(ev_sents, key=lambda s: len(c_set & set(clean_tokens(s))) / max(len(c_set), 1))
    e_toks = clean_tokens(best_ev)
    e_set = set(e_toks)
    all_ev_nums = {t for t in clean_tokens(evidence) if any(ch.isdigit() for ch in t)}

    # 1. Numeric/Year contradiction check
    c_nums = {t for t in c_toks if any(ch.isdigit() for ch in t)}
    if c_nums and all_ev_nums and not c_nums.issubset(all_ev_nums):
        return ClaimResult(claim, "CONTRADICTED", 0.0, f"Numeric mismatch: {sorted(c_nums - all_ev_nums)}")

    # 2. Polarity / Negation flip check against matched evidence sentence
    overlap = len(c_set & e_set) / max(len(c_set), 1)
    c_neg = bool(c_set & NEGATION_CUES)
    e_neg = bool(e_set & NEGATION_CUES)
    if overlap >= 0.35 and c_neg != e_neg:
        return ClaimResult(claim, "CONTRADICTED", round(overlap, 3), "Negation polarity mismatch with evidence")

    # 3. Lexical grounding threshold
    if overlap >= 0.50:
        return ClaimResult(claim, "ENTAILED", round(overlap, 3), "Supported by retrieved evidence")
    return ClaimResult(claim, "UNSUPPORTED", round(overlap, 3), "Insufficient support in evidence")


def evaluate_groundedness(answer: str, evidence: str, max_hallucination_rate: float = 0.20) -> dict[str, object]:
    claims = split_claims(answer)
    if not claims:
        return {"decision": "ABSTAIN", "grounded_rate": 0.0, "hallucination_rate": 0.0, "claims": []}

    results = [verify_claim_against_evidence(c, evidence) for c in claims]
    entailed = sum(1 for r in results if r.verdict == "ENTAILED")
    contradicted = sum(1 for r in results if r.verdict == "CONTRADICTED")
    hallucinated = len(results) - entailed

    grounded_rate = round(entailed / len(results), 4)
    hallucination_rate = round(hallucinated / len(results), 4)
    decision = "PASS" if (contradicted == 0 and hallucination_rate <= max_hallucination_rate) else "BLOCK_AND_ABSTAIN"

    return {
        "decision": decision,
        "grounded_rate": grounded_rate,
        "hallucination_rate": hallucination_rate,
        "contradicted_count": contradicted,
        "details": [r.__dict__ for r in results],
    }


def main() -> int:
    evidence = (
        "تعتمد الخدمة نموذجاً محلياً بحد أقصى 4096 رمزاً في السياق. "
        "لا يُسمح بتخزين بيانات الهوية الوطنية في السجلات الدائمة."
    )

    faithful_answer = (
        "تعتمد الخدمة نموذجاً محلياً بحد أقصى 4096 رمزاً في السياق. "
        "ولا يُسمح بتخزين بيانات الهوية الوطنية في السجلات الدائمة."
    )

    hallucinated_answer = (
        "تعتمد الخدمة نموذجاً محلياً بحد أقصى 8192 رمزاً في السياق. "
        "ويُسمح بتخزين بيانات الهوية الوطنية في السجلات الدائمة. "
        "كما ترسل البيانات إلى خادم ألعاب سحابي كل دقيقة."
    )

    rep_ok = evaluate_groundedness(faithful_answer, evidence)
    rep_bad = evaluate_groundedness(hallucinated_answer, evidence)

    print("Faithful Answer Report    :", {k: v for k, v in rep_ok.items() if k != "details"})
    print("Hallucinated Answer Report:", {k: v for k, v in rep_bad.items() if k != "details"})
    for d in rep_bad["details"]:
        print(" ", d)
    # Self-Check Assertions
    assert rep_ok["decision"] == "PASS" and rep_ok["hallucination_rate"] == 0.0
    assert rep_bad["decision"] == "BLOCK_AND_ABSTAIN"
    assert rep_bad["contradicted_count"] >= 2
    assert rep_bad["hallucination_rate"] == 1.0
    assert evaluate_groundedness("", evidence)["decision"] == "ABSTAIN"
    print("Station 13 checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
