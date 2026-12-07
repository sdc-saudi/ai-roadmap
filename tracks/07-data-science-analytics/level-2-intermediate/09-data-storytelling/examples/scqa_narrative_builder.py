#!/usr/bin/env python3
"""Station 09 Example: SCQA & Pyramid Principle Executive Data Story Generator + Title Auditor."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class InsightItem:
    topic: str
    impact_sar: float
    confidence: str
    evidence: str
    action: str


def audit_slide_title(title: str) -> tuple[bool, str]:
    """Verify title is an insight-driven Action Title rather than a passive topic label."""
    has_digit = any(ch.isdigit() for ch in title)
    action_verbs = ("drove", "reduced", "increased", "recovers", "saves", "cuts", "ارتفع", "انخفض", "يوفّر", "يرفع")
    has_verb = any(v in title.lower() for v in action_verbs)
    if len(title.split()) >= 6 and (has_digit or has_verb):
        return True, "ACTION_TITLE_OK"
    return False, "PASSIVE_LABEL_REWRITE_NEEDED"


def build_scqa_brief(
    situation: str,
    complication: str,
    question: str,
    answer: str,
    insights: list[InsightItem],
) -> str:
    """Assemble a Pyramid-Principle brief ranked by financial materiality."""
    ranked = sorted(insights, key=lambda x: x.impact_sar, reverse=True)
    ok_title, title_status = audit_slide_title(answer)
    if not ok_title:
        raise ValueError(f"Governing answer must be an action title: {title_status}")

    lines = [
        "=== EXECUTIVE BRIEF (SCQA + PYRAMID PRINCIPLE) ===",
        f"TITLE / BLUF : {answer}",
        f"SITUATION    : {situation}",
        f"COMPLICATION : {complication}",
        f"KEY QUESTION : {question}",
        "",
        "Supporting Pillars (Ranked by Financial Impact):",
    ]
    for idx, item in enumerate(ranked, 1):
        lines.append(
            f"  {idx}. [{item.topic}] Impact: SAR {item.impact_sar:,.0f}/yr | Confidence: {item.confidence}"
        )
        lines.append(f"     Evidence : {item.evidence}")
        lines.append(f"     Action   : {item.action}")
    return "\n".join(lines)


def main() -> int:
    weak_ok, weak_msg = audit_slide_title("Q3 Churn Analysis")
    strong_ok, strong_msg = audit_slide_title(
        "Guided enterprise onboarding recovers SAR 420,000/yr by cutting Day-14 churn by 35%"
    )

    brief = build_scqa_brief(
        situation="Enterprise accounts contribute 64% of recurring SaaS revenue across 180 active teams.",
        complication="Q3 net retention dipped from 97% to 91% as Day-14 setup abandonment spiked.",
        question="Which onboarding bottleneck drives the revenue loss and what recovers it fastest?",
        answer="Guided enterprise onboarding recovers SAR 420,000/yr by cutting Day-14 churn by 35%",
        insights=[
            InsightItem(
                "API Key Integration Drop-off",
                420_000.0,
                "High (A/B n=1,200, p=0.004)",
                "Accounts failing webhook setup in Week 1 churn at 3.1x baseline.",
                "Ship interactive 3-step setup checklist for all new Enterprise workspaces.",
            ),
            InsightItem(
                "Billing Reminder Timing",
                85_000.0,
                "Medium (Cohort analysis)",
                "Invoice reminders sent at 48h reduce involuntary card failures by 18%.",
                "Automate pre-expiry WhatsApp/email alert 7 days prior.",
            ),
        ],
    )

    print(f"Weak Title Check   : {weak_ok} ({weak_msg})")
    print(f"Strong Title Check : {strong_ok} ({strong_msg})\n")
    print(brief)

    assert not weak_ok and strong_ok
    assert "SAR 420,000/yr" in brief
    print("\nAll data storytelling & SCQA checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
