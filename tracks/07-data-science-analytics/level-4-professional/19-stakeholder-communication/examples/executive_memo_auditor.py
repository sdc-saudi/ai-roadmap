#!/usr/bin/env python3
"""Station 19 Example: Executive Decision Memo & Chart Clarity Rubric Auditor."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MemoSpec:
    title: str
    opening_two_sentences: str
    has_quantified_sar_impact: bool
    mentions_confidence_and_caveat: bool
    decision_owner_and_deadline: str | None
    chart_bar_starts_at_zero: bool
    jargon_terms_count: int


def audit_executive_memo(memo: MemoSpec) -> dict[str, object]:
    """Score a stakeholder memo out of 100 across 6 executive communication criteria."""
    score = 0
    gaps: list[str] = []

    action_verbs = ("recommend", "approve", "ship", "recovers", "saves", "cuts", "نوصي", "اعتماد", "يحقق")
    has_bluf = any(v in memo.opening_two_sentences.lower() for v in action_verbs) and any(
        ch.isdigit() for ch in memo.opening_two_sentences
    )
    if has_bluf:
        score += 25
    else:
        gaps.append("missing_bluf_recommendation_and_number_up_front")

    if memo.has_quantified_sar_impact:
        score += 20
    else:
        gaps.append("missing_quantified_business_impact")

    if memo.mentions_confidence_and_caveat:
        score += 15
    else:
        gaps.append("missing_uncertainty_or_caveat_disclosure")

    if memo.decision_owner_and_deadline and memo.decision_owner_and_deadline.strip():
        score += 15
    else:
        gaps.append("missing_explicit_decision_owner_and_deadline")

    if memo.chart_bar_starts_at_zero:
        score += 15
    else:
        gaps.append("truncated_bar_chart_baseline_misleads_reader")

    if memo.jargon_terms_count <= 2:
        score += 10
    else:
        gaps.append(f"excessive_technical_jargon({memo.jargon_terms_count}_terms)")

    grade = "READY_FOR_EXEC" if score >= 85 else "NEEDS_REVISION"
    return {"title": memo.title, "score": score, "status": grade, "gaps": gaps}


def main() -> int:
    weak_draft = MemoSpec(
        title="Statistical Modeling Output & P-Values Q3",
        opening_two_sentences=(
            "We extracted SQL logs and cleaned outliers via IQR. "
            "Then we ran Welch t-test and heteroskedastic bootstrap iterations."
        ),
        has_quantified_sar_impact=False,
        mentions_confidence_and_caveat=False,
        decision_owner_and_deadline=None,
        chart_bar_starts_at_zero=False,
        jargon_terms_count=6,
    )
    exec_brief = MemoSpec(
        title="Recommendation: Launch Guided Onboarding to Recover SAR 420k/yr",
        opening_two_sentences=(
            "Recommend shipping Guided Onboarding to all Enterprise teams this week, "
            "recovering SAR 420,000 in annual recurring revenue (95% CI: +1.1pp to +3.2pp retention)."
        ),
        has_quantified_sar_impact=True,
        mentions_confidence_and_caveat=True,
        decision_owner_and_deadline="VP Product — Decision needed by Thursday 17:00",
        chart_bar_starts_at_zero=True,
        jargon_terms_count=1,
    )

    res_weak = audit_executive_memo(weak_draft)
    res_exec = audit_executive_memo(exec_brief)

    print("=== EXECUTIVE MEMO CLARITY AUDIT ===")
    print("Weak Analyst Draft :", res_weak)
    print("Executive-Ready    :", res_exec)

    assert res_weak["score"] < 30 and res_weak["status"] == "NEEDS_REVISION"
    assert res_exec["score"] == 100 and res_exec["status"] == "READY_FOR_EXEC"
    print("\nAll stakeholder communication rubric checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
