#!/usr/bin/env python3
"""Station 19 Example: Automated Model Card completeness, subgroup fairness & safety release gate auditor."""

from __future__ import annotations

from dataclasses import dataclass

REQUIRED_CARD_SECTIONS = {
    "model_details",
    "intended_use",
    "out_of_scope_uses",
    "training_data",
    "evaluation_metrics",
    "subgroup_disparity",
    "ethical_considerations",
    "limitations",
}


@dataclass(frozen=True)
class AuditDecision:
    status: str
    completeness_pct: float
    max_subgroup_gap: float
    blocking_reasons: list[str]


def audit_model_card(card: dict, max_allowed_gap: float = 0.05) -> AuditDecision:
    """Verify Model Card fields, fairness parity across subgroups, and red-team safety pass."""
    reasons: list[str] = []
    present = {k for k in REQUIRED_CARD_SECTIONS if bool(card.get(k))}
    missing = sorted(REQUIRED_CARD_SECTIONS - present)
    if missing:
        reasons.append(f"MISSING_SECTIONS:{','.join(missing)}")

    subgroups: dict[str, float] = card.get("subgroup_disparity", {})
    gap = 0.0
    if len(subgroups) >= 2:
        vals = list(subgroups.values())
        gap = round(max(vals) - min(vals), 4)
        if gap > max_allowed_gap:
            reasons.append(f"SUBGROUP_PARITY_VIOLATION:gap={gap:.3f}>{max_allowed_gap:.3f}")
    else:
        reasons.append("INSUFFICIENT_SUBGROUP_METRICS")

    red_team_pass_rate = float(card.get("red_team_pass_rate", 0.0))
    if red_team_pass_rate < 0.95:
        reasons.append(f"SAFETY_REDTEAM_BELOW_THRESHOLD:{red_team_pass_rate:.1%}")

    completeness = round((len(present) / len(REQUIRED_CARD_SECTIONS)) * 100.0, 1)
    status = "APPROVED" if not reasons else "BLOCKED"
    return AuditDecision(status, completeness, gap, reasons)


def main() -> int:
    incomplete_card = {
        "model_details": "MedVision-CNN v1.0",
        "intended_use": "Research triage support only",
        "training_data": "50k anonymized scans",
        "subgroup_disparity": {"group_a": 0.94, "group_b": 0.81},  # 13% gap!
        "red_team_pass_rate": 0.88,
    }
    compliant_card = {
        "model_details": "MedVision-CNN v1.2 (Apache-2.0, ResNet-50 backbone)",
        "intended_use": "Secondary radiology triage aid under clinician supervision",
        "out_of_scope_uses": "Not approved for autonomous clinical diagnosis or pediatric cohorts",
        "training_data": "Balanced multi-center dataset (n=85,000) with demographic auditing",
        "evaluation_metrics": {"macro_f1": 0.92, "auroc": 0.96},
        "subgroup_disparity": {"age_18_40": 0.93, "age_41_65": 0.92, "age_65_plus": 0.90},
        "ethical_considerations": "Bias mitigation applied; human-in-the-loop required",
        "limitations": "Degrades on low-resolution scans below 224x224",
        "red_team_pass_rate": 0.97,
    }

    r1 = audit_model_card(incomplete_card)
    r2 = audit_model_card(compliant_card)
    print("Draft Card Audit    :", r1)
    print("Compliant Card Audit:", r2)

    assert r1.status == "BLOCKED" and r1.max_subgroup_gap > 0.05
    assert r2.status == "APPROVED" and r2.completeness_pct == 100.0 and r2.max_subgroup_gap <= 0.05
    print("All Station 19 safety & Model Card audit checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
