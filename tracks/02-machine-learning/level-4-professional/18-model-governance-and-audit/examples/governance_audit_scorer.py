#!/usr/bin/env python3
"""Station 18 Example: ML Model Governance, Risk Tiering & Pre-Deployment Audit Gate Scorer."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelAuditSubmission:
    model_name: str
    risk_tier: str  # "tier_1_high", "tier_2_medium", "tier_3_low"
    dataset_sha256: str
    leakage_audit_passed: bool
    val_roc_auc: float
    brier_score: float
    fairness_tpr_gap: float
    has_model_card: bool
    has_human_override: bool
    pii_redacted_in_logs: bool
    rollback_verified: bool


def evaluate_governance_gates(sub: ModelAuditSubmission) -> dict[str, object]:
    """Evaluate 5 mandatory governance pillars for Tier-1/Tier-2 ML deployments."""
    blockers: list[str] = []
    warnings: list[str] = []

    max_fairness_gap = 0.05 if sub.risk_tier == "tier_1_high" else 0.08
    min_auc = 0.78 if sub.risk_tier == "tier_1_high" else 0.72

    if not sub.dataset_sha256.strip() or not sub.leakage_audit_passed:
        blockers.append("Gate 1 (Data Lineage & Leakage): Missing SHA-256 lineage or leakage sign-off.")
    if sub.val_roc_auc < min_auc or sub.brier_score > 0.18:
        blockers.append(
            f"Gate 2 (Quality & Calibration): ROC-AUC={sub.val_roc_auc:.3f} (min {min_auc}) or Brier={sub.brier_score:.3f} (>0.18)."
        )
    if sub.fairness_tpr_gap > max_fairness_gap:
        blockers.append(
            f"Gate 3 (Fairness Parity): Equal Opportunity TPR gap={sub.fairness_tpr_gap:.3f} exceeds {max_fairness_gap:.3f}."
        )
    if not sub.has_model_card or not sub.has_human_override:
        blockers.append("Gate 4 (Explainability & Accountability): Missing Model Card or human override path.")
    if not sub.pii_redacted_in_logs:
        blockers.append("Gate 5 (PDPL Privacy): Unredacted PII detected in inference logs.")
    if not sub.rollback_verified:
        warnings.append("Gate 5 Warning: Automated champion rollback check not yet signed off.")

    if blockers:
        decision = "BLOCKED"
    elif warnings:
        decision = "CONDITIONAL"
    else:
        decision = "APPROVED"

    return {
        "model": sub.model_name,
        "risk_tier": sub.risk_tier,
        "decision": decision,
        "blocker_count": len(blockers),
        "blockers": blockers,
        "warnings": warnings,
    }


def main() -> int:
    initial_candidate = ModelAuditSubmission(
        model_name="CreditRisk-GBDT-v1.0",
        risk_tier="tier_1_high",
        dataset_sha256="a94f3c2d81e0b771",
        leakage_audit_passed=True,
        val_roc_auc=0.84,
        brier_score=0.145,
        fairness_tpr_gap=0.11,  # Violates 0.05 Tier-1 fairness threshold!
        has_model_card=True,
        has_human_override=True,
        pii_redacted_in_logs=False,  # Violates PDPL privacy gate!
        rollback_verified=True,
    )

    remediated_candidate = ModelAuditSubmission(
        model_name="CreditRisk-GBDT-v1.1-Calibrated",
        risk_tier="tier_1_high",
        dataset_sha256="a94f3c2d81e0b771",
        leakage_audit_passed=True,
        val_roc_auc=0.835,
        brier_score=0.132,
        fairness_tpr_gap=0.032,
        has_model_card=True,
        has_human_override=True,
        pii_redacted_in_logs=True,
        rollback_verified=True,
    )

    res_init = evaluate_governance_gates(initial_candidate)
    res_rem = evaluate_governance_gates(remediated_candidate)

    print("Initial Submission Audit   :", res_init["decision"], "| Blockers:", res_init["blocker_count"])
    for b in res_init["blockers"]:
        print("  -", b)
    print("Remediated Submission Audit:", res_rem["decision"], "| Blockers:", res_rem["blocker_count"])

    assert res_init["decision"] == "BLOCKED" and res_init["blocker_count"] == 2
    assert res_rem["decision"] == "APPROVED" and res_rem["blocker_count"] == 0
    print("All ML model governance and audit gate checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
