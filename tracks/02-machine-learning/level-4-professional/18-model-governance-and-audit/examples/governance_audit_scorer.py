#!/usr/bin/env python3
"""Track 02 / Station 18: CLI Model Governance & Saudi SDAIA/PDPL Release Auditor.

Evaluates serialized JSON model-audit artifacts against 5 mandatory production release gates:
1. Golden Eval & Slice Performance Floor (ROC-AUC, PR-AUC, worst-slice recall).
2. Fairlearn Subgroup Fairness Thresholds (Equalized Odds Difference & Demographic Parity Difference).
3. Calibration & Conformal Coverage Floor (ECE & Conformal Prediction empirical coverage).
4. Saudi SDAIA / PDPL & NIST AI RMF Schema Scan (prohibited PII/proxy features, KSA data residency,
   PII log redaction, Model Card, and Human Override accountability).
5. Operational Readiness (64-char artifact SHA-256, PSI drift ceiling, and rollback verification).

Deterministic CLI exit codes:
  0 -> APPROVED (all hard gates and operational readiness checks passed)
  1 -> REJECTED (one or more mandatory hard blockers failed)
  2 -> CONDITIONAL_CAB_REVIEW (all hard blockers passed, but CAB sign-off needed for rollback/moderate drift)
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

EXIT_APPROVED = 0
EXIT_REJECTED = 1
EXIT_CONDITIONAL = 2

PROHIBITED_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("national_id_or_iqama", re.compile(r"(national_?id|iqama|nid|ssn|id_number)", re.IGNORECASE)),
    ("bank_iban_or_card", re.compile(r"(iban|saudi_?iban|account_?number|card_?number)", re.IGNORECASE)),
    ("phone_or_mobile", re.compile(r"(phone|mobile|msisdn|contact_?number)", re.IGNORECASE)),
    ("direct_identity_pii", re.compile(r"(full_?name|email|home_?address|date_?of_?birth|dob)", re.IGNORECASE)),
    ("sensitive_protected_proxy", re.compile(r"(tribe|sect|nationality|gender|ethnicity|religion|region_?proxy)", re.IGNORECASE)),
)

APPROVED_KSA_REGIONS = {"ksa-riyadh", "ksa-dammam", "ksa-jeddah", "sa-central-1"}
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


class ModelAuditArtifact(BaseModel):
    """Strict Pydantic v2 contract for serialized pre-release model audit JSON files."""

    model_config = ConfigDict(extra="forbid")

    model_name: str = Field(min_length=2)
    model_version: str = Field(min_length=1)
    risk_tier: Literal["tier_1_high", "tier_2_medium", "tier_3_low"]

    # Gate 1: Golden Eval & Slice Performance
    golden_roc_auc: float = Field(ge=0.0, le=1.0)
    golden_pr_auc: float = Field(ge=0.0, le=1.0)
    worst_slice_name: str = Field(min_length=1)
    worst_slice_recall: float = Field(ge=0.0, le=1.0)

    # Gate 2: Fairlearn Subgroup Fairness
    fairness_eod: float = Field(ge=0.0, le=1.0)
    fairness_dpd: float = Field(ge=0.0, le=1.0)

    # Gate 3: Calibration & Conformal Uncertainty
    calibration_ece: float = Field(ge=0.0, le=1.0)
    conformal_coverage: float = Field(ge=0.0, le=1.0)

    # Gate 4: Saudi SDAIA / PDPL & NIST AI RMF
    handles_saudi_personal_data: bool = True
    data_residency_region: str = Field(min_length=2)
    feature_schema: list[str] = Field(min_length=1)
    logged_fields: list[str] = Field(default_factory=list)
    pii_redacted_in_logs: bool
    has_model_card: bool
    has_human_override: bool

    # Gate 5: Operational Readiness, Provenance & Drift
    artifact_sha256: str
    dataset_sha256: str
    psi_drift: float = Field(ge=0.0)
    rollback_verified: bool


class GateResult(BaseModel):
    """Evaluation summary for one of the 5 governance pillars."""

    model_config = ConfigDict(extra="forbid")

    gate_id: str
    gate_name: str
    status: Literal["PASS", "CONDITIONAL", "FAIL"]
    findings: list[str]


class GovernanceAuditDecision(BaseModel):
    """Structured JSON decision emitted by the governance release auditor."""

    model_config = ConfigDict(extra="forbid")

    model_name: str
    model_version: str
    risk_tier: str
    decision: Literal["APPROVED", "CONDITIONAL_CAB_REVIEW", "REJECTED"]
    exit_code: int
    blocker_count: int
    conditional_count: int
    blockers: list[str]
    conditionals: list[str]
    flagged_schema_fields: list[str]
    gates: list[GateResult]


def scan_prohibited_fields(fields: list[str]) -> list[str]:
    """Scan feature or log column names for unmasked Saudi PII and prohibited sensitive proxies."""
    flagged: list[str] = []
    for col in fields:
        for category, pattern in PROHIBITED_PII_PATTERNS:
            if pattern.search(col):
                flagged.append(f"{col} ({category})")
                break
    return flagged


def evaluate_audit_artifact(artifact: ModelAuditArtifact) -> GovernanceAuditDecision:
    """Evaluate a ModelAuditArtifact against all 5 mandatory ML & PDPL governance gates."""
    blockers: list[str] = []
    conditionals: list[str] = []
    gates: list[GateResult] = []

    is_tier1 = artifact.risk_tier == "tier_1_high"
    min_roc = 0.80 if is_tier1 else 0.74
    min_pr = 0.55 if is_tier1 else 0.45
    min_slice_recall = 0.72 if is_tier1 else 0.65
    max_eod = 0.05 if is_tier1 else 0.08
    max_dpd = 0.08 if is_tier1 else 0.12
    max_ece = 0.04 if is_tier1 else 0.06
    min_cov = 0.85 if is_tier1 else 0.80

    # Gate 1: Golden Eval & Slice Performance Floor
    g1_findings: list[str] = []
    if artifact.golden_roc_auc < min_roc:
        g1_findings.append(f"golden_roc_auc={artifact.golden_roc_auc:.3f} below floor {min_roc:.2f}")
    if artifact.golden_pr_auc < min_pr:
        g1_findings.append(f"golden_pr_auc={artifact.golden_pr_auc:.3f} below floor {min_pr:.2f}")
    if artifact.worst_slice_recall < min_slice_recall:
        g1_findings.append(
            f"worst_slice '{artifact.worst_slice_name}' recall={artifact.worst_slice_recall:.3f} < {min_slice_recall:.2f}"
        )
    blockers.extend(f"Gate 1: {m}" for m in g1_findings)
    gates.append(
        GateResult(
            gate_id="G1",
            gate_name="Golden Eval & Slice Floor",
            status="FAIL" if g1_findings else "PASS",
            findings=g1_findings,
        )
    )

    # Gate 2: Fairlearn Subgroup Fairness (EOD / DPD)
    g2_findings: list[str] = []
    if artifact.fairness_eod > max_eod:
        g2_findings.append(f"Fairlearn EOD={artifact.fairness_eod:.3f} exceeds limit {max_eod:.2f}")
    if artifact.fairness_dpd > max_dpd:
        g2_findings.append(f"Fairlearn DPD={artifact.fairness_dpd:.3f} exceeds limit {max_dpd:.2f}")
    blockers.extend(f"Gate 2: {m}" for m in g2_findings)
    gates.append(
        GateResult(
            gate_id="G2",
            gate_name="Fairlearn Subgroup Fairness (EOD/DPD)",
            status="FAIL" if g2_findings else "PASS",
            findings=g2_findings,
        )
    )

    # Gate 3: Calibration ECE & Conformal Coverage Floor
    g3_findings: list[str] = []
    if artifact.calibration_ece > max_ece:
        g3_findings.append(f"calibration_ece={artifact.calibration_ece:.4f} exceeds limit {max_ece:.2f}")
    if artifact.conformal_coverage < min_cov:
        g3_findings.append(f"conformal_coverage={artifact.conformal_coverage:.3f} below floor {min_cov:.2f}")
    blockers.extend(f"Gate 3: {m}" for m in g3_findings)
    gates.append(
        GateResult(
            gate_id="G3",
            gate_name="Calibration ECE & Conformal Coverage",
            status="FAIL" if g3_findings else "PASS",
            findings=g3_findings,
        )
    )

    # Gate 4: Saudi SDAIA / PDPL & NIST AI RMF Schema + Residency + Accountability
    g4_findings: list[str] = []
    flagged_features = scan_prohibited_fields(artifact.feature_schema)
    flagged_logs = scan_prohibited_fields(artifact.logged_fields)
    all_flagged = flagged_features + [f"log:{x}" for x in flagged_logs]

    if flagged_features:
        g4_findings.append(f"Prohibited PII/proxy columns in feature_schema: {', '.join(flagged_features)}")
    if flagged_logs or not artifact.pii_redacted_in_logs:
        g4_findings.append("PDPL violation: unmasked PII detected in inference logs or pii_redacted_in_logs=False")
    if artifact.handles_saudi_personal_data and artifact.data_residency_region.lower() not in APPROVED_KSA_REGIONS:
        g4_findings.append(
            f"PDPL data-residency violation: region='{artifact.data_residency_region}' outside approved KSA regions"
        )
    if not artifact.has_model_card:
        g4_findings.append("NIST AI RMF Govern/Map violation: missing signed Model Card")
    if is_tier1 and not artifact.has_human_override:
        g4_findings.append("NIST AI RMF Manage violation: Tier-1 High-Risk model missing human override/appeal path")
    blockers.extend(f"Gate 4: {m}" for m in g4_findings)
    gates.append(
        GateResult(
            gate_id="G4",
            gate_name="Saudi SDAIA/PDPL & NIST AI RMF Compliance",
            status="FAIL" if g4_findings else "PASS",
            findings=g4_findings,
        )
    )

    # Gate 5: Operational Readiness (Artifact/Dataset SHA-256, PSI Drift, Rollback Drill)
    g5_blockers: list[str] = []
    g5_conditionals: list[str] = []
    if not SHA256_HEX_RE.match(artifact.artifact_sha256.lower()):
        g5_blockers.append("Invalid or missing 64-hex artifact_sha256")
    if not SHA256_HEX_RE.match(artifact.dataset_sha256.lower()):
        g5_blockers.append("Invalid or missing 64-hex dataset_sha256")
    if artifact.psi_drift > 0.25:
        g5_blockers.append(f"Severe population drift PSI={artifact.psi_drift:.3f} (> 0.25 hard ceiling)")
    elif artifact.psi_drift >= 0.15:
        g5_conditionals.append(f"Moderate drift PSI={artifact.psi_drift:.3f} in [0.15, 0.25]; requires CAB monitoring waiver")

    if not artifact.rollback_verified:
        g5_conditionals.append(
            "rollback_verified=False; requires automated champion rollback drill & CAB sign-off prior to cutover"
        )

    blockers.extend(f"Gate 5: {m}" for m in g5_blockers)
    conditionals.extend(f"Gate 5 CAB: {m}" for m in g5_conditionals)
    g5_status: Literal["PASS", "CONDITIONAL", "FAIL"] = (
        "FAIL" if g5_blockers else ("CONDITIONAL" if g5_conditionals else "PASS")
    )
    gates.append(
        GateResult(
            gate_id="G5",
            gate_name="Artifact SHA-256, PSI Drift & Rollback Readiness",
            status=g5_status,
            findings=g5_blockers + g5_conditionals,
        )
    )

    if blockers:
        decision: Literal["APPROVED", "CONDITIONAL_CAB_REVIEW", "REJECTED"] = "REJECTED"
        exit_code = EXIT_REJECTED
    elif conditionals:
        decision = "CONDITIONAL_CAB_REVIEW"
        exit_code = EXIT_CONDITIONAL
    else:
        decision = "APPROVED"
        exit_code = EXIT_APPROVED

    return GovernanceAuditDecision(
        model_name=artifact.model_name,
        model_version=artifact.model_version,
        risk_tier=artifact.risk_tier,
        decision=decision,
        exit_code=exit_code,
        blocker_count=len(blockers),
        conditional_count=len(conditionals),
        blockers=blockers,
        conditionals=conditionals,
        flagged_schema_fields=all_flagged,
        gates=gates,
    )


def audit_json_file(artifact_path: Path) -> GovernanceAuditDecision:
    """Load, validate with Pydantic v2, and audit a serialized model-audit JSON file."""
    raw = json.loads(artifact_path.read_text(encoding="utf-8"))
    artifact = ModelAuditArtifact.model_validate(raw)
    return evaluate_audit_artifact(artifact)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Station 18 CLI: ML Model Governance & Saudi SDAIA/PDPL Release Auditor"
    )
    parser.add_argument(
        "--artifact",
        type=Path,
        default=None,
        help="Path to a serialized model-audit JSON file (exits 0=APPROVE, 1=REJECT, 2=CONDITIONAL).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON audit decision.",
    )
    args = parser.parse_args(argv)

    if args.artifact is not None:
        decision = audit_json_file(args.artifact)
        if args.json:
            print(decision.model_dump_json(indent=2))
        else:
            print(
                f"[{decision.decision}] {decision.model_name} ({decision.model_version}, {decision.risk_tier}) "
                f"| blockers={decision.blocker_count} | conditionals={decision.conditional_count} | exit={decision.exit_code}"
            )
            for b in decision.blockers:
                print(f"  BLOCKER     : {b}")
            for c in decision.conditionals:
                print(f"  CONDITIONAL : {c}")
        return decision.exit_code

    # Default demonstration across all 3 bundled JSON fixtures in examples/artifacts/
    artifacts_dir = Path(__file__).resolve().parent / "artifacts"
    sample_files = sorted(artifacts_dir.glob("*.json"))
    decisions = [audit_json_file(p) for p in sample_files]

    if args.json:
        print(json.dumps([d.model_dump() for d in decisions], indent=2))
        return 0

    for path, dec in zip(sample_files, decisions, strict=True):
        print(
            f"{path.name:<38} -> {dec.decision:<22} "
            f"(exit={dec.exit_code}, blockers={dec.blocker_count}, conditionals={dec.conditional_count})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
