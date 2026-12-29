#!/usr/bin/env python3
"""Station 19 Reference Lab: Policy-as-Code Release Gate CLI (Pydantic v2, 5 Mandatory Gates, Exit Codes 0/1/2)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

STATION_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = STATION_DIR / "examples" / "artifacts"

EXIT_APPROVE = 0
EXIT_BLOCK = 1
EXIT_MANUAL_CAB = 2


class EvalArtifact(BaseModel):
    """Gate 1: Golden-dataset evaluation regression metrics."""

    model_config = ConfigDict(extra="forbid")

    prod_f1: float = Field(ge=0.0, le=1.0)
    candidate_f1: float = Field(ge=0.0, le=1.0)
    prod_roc_auc: float = Field(ge=0.0, le=1.0)
    candidate_roc_auc: float = Field(ge=0.0, le=1.0)
    golden_sample_count: int = Field(ge=1)


class SupplyChainArtifact(BaseModel):
    """Gate 2: Safe weight format + SHA-256 provenance manifest."""

    model_config = ConfigDict(extra="forbid")

    artifact_format: str
    computed_sha256: str = Field(min_length=64, max_length=64)
    manifest_sha256: str = Field(min_length=64, max_length=64)
    slsa_level: int = Field(ge=0, le=4)
    provenance_signed: bool


class VEXWaiver(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cve_id: str = Field(min_length=4)
    expires_on: date
    justification: str = Field(min_length=5)


class TrivyCVEEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cve_id: str = Field(min_length=4)
    severity: Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]


class SecuritySBOMArtifact(BaseModel):
    """Gate 3: CycloneDX/SPDX SBOM + Trivy vulnerability scan + VEX waivers."""

    model_config = ConfigDict(extra="forbid")

    sbom_format: Literal["CycloneDX", "SPDX"]
    all_deps_pinned: bool
    vulnerabilities: list[TrivyCVEEntry] = Field(default_factory=list)
    vex_waivers: list[VEXWaiver] = Field(default_factory=list)


class DriftAndFairnessArtifact(BaseModel):
    """Gate 4: Statistical drift (PSI/KS) and subgroup fairness parity checks."""

    model_config = ConfigDict(extra="forbid")

    baseline_psi: float = Field(ge=0.0)
    ks_statistic: float = Field(ge=0.0, le=1.0)
    max_subgroup_tpr_gap: float = Field(ge=0.0, le=1.0)
    evaluated_subgroups: list[str] = Field(min_length=2)


class ModelCardArtifact(BaseModel):
    """Gate 5: Model Card completeness & Saudi PDPL / EU AI Act metadata."""

    model_config = ConfigDict(extra="forbid")

    owner: str = Field(min_length=3)
    intended_use: str = Field(min_length=10)
    out_of_scope_limits: str = Field(min_length=10)
    pdpl_lawful_basis: str = Field(min_length=5)
    data_residency_region: str = Field(min_length=3)
    rollback_target_version: str = Field(min_length=2)
    eu_ai_act_risk_tier: Literal["minimal", "limited", "high_risk"] = "limited"
    cab_signoff_recorded: bool = False


class ReleaseBundle(BaseModel):
    """Complete JSON artifact bundle submitted to the Policy-as-Code release gate."""

    model_config = ConfigDict(extra="forbid")

    release_version: str = Field(min_length=2)
    evaluation: EvalArtifact
    supply_chain: SupplyChainArtifact
    security_sbom: SecuritySBOMArtifact
    drift_fairness: DriftAndFairnessArtifact
    model_card: ModelCardArtifact


class PolicyThresholds(BaseModel):
    """Configurable enterprise release-gate thresholds."""

    model_config = ConfigDict(extra="forbid")

    max_f1_drop: float = 0.005
    max_auc_drop: float = 0.005
    min_golden_samples: int = 500
    min_slsa_level: int = 2
    max_active_high_cves: int = 2
    max_psi: float = 0.10
    max_ks_stat: float = 0.12
    max_subgroup_tpr_gap: float = 0.05
    allowed_residency_regions: tuple[str, ...] = ("me-central-1", "sa-riyadh-1", "ksa-onprem")


class GateResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gate: str
    passed: bool
    reasons: list[str] = Field(default_factory=list)


class ReleaseGateReport(BaseModel):
    """Deterministic audit report and CLI exit code (0=APPROVE, 1=BLOCK, 2=MANUAL_CAB)."""

    model_config = ConfigDict(extra="forbid")

    release_version: str
    decision: Literal["APPROVE", "BLOCK", "MANUAL_CAB_REQUIRED"]
    exit_code: Literal[0, 1, 2]
    passed_gates: int
    total_gates: int
    blockers: list[str]
    cab_escalation_reasons: list[str]
    gates: list[GateResult]
    audit_digest: str


def evaluate_release_bundle(
    bundle: ReleaseBundle,
    *,
    as_of_date: date = date(2026, 10, 15),
    policy: PolicyThresholds | None = None,
) -> ReleaseGateReport:
    """Evaluate all 5 mandatory Policy-as-Code release gates and return deterministic decision & exit code."""
    cfg = policy or PolicyThresholds()
    gates: list[GateResult] = []

    # Gate 1: Golden-dataset evaluation regression delta
    g1_reasons: list[str] = []
    if bundle.evaluation.candidate_f1 < (bundle.evaluation.prod_f1 - cfg.max_f1_drop):
        g1_reasons.append(
            f"f1_regression:{bundle.evaluation.candidate_f1}<{bundle.evaluation.prod_f1 - cfg.max_f1_drop:.4f}"
        )
    if bundle.evaluation.candidate_roc_auc < (bundle.evaluation.prod_roc_auc - cfg.max_auc_drop):
        g1_reasons.append(
            f"auc_regression:{bundle.evaluation.candidate_roc_auc}<{bundle.evaluation.prod_roc_auc - cfg.max_auc_drop:.4f}"
        )
    if bundle.evaluation.golden_sample_count < cfg.min_golden_samples:
        g1_reasons.append(f"insufficient_golden_samples:{bundle.evaluation.golden_sample_count}<{cfg.min_golden_samples}")
    gates.append(GateResult(gate="golden_eval_regression", passed=len(g1_reasons) == 0, reasons=g1_reasons))

    # Gate 2: safetensors / ONNX + SHA-256 provenance manifest
    g2_reasons: list[str] = []
    fmt = bundle.supply_chain.artifact_format.lower()
    if fmt not in {"safetensors", "onnx"}:
        g2_reasons.append(f"unsafe_artifact_format:{bundle.supply_chain.artifact_format}")
    if bundle.supply_chain.computed_sha256.lower() != bundle.supply_chain.manifest_sha256.lower():
        g2_reasons.append("sha256_manifest_mismatch")
    if bundle.supply_chain.slsa_level < cfg.min_slsa_level:
        g2_reasons.append(f"slsa_level_below_min:{bundle.supply_chain.slsa_level}<{cfg.min_slsa_level}")
    if not bundle.supply_chain.provenance_signed:
        g2_reasons.append("unsigned_provenance")
    gates.append(GateResult(gate="supply_chain_provenance", passed=len(g2_reasons) == 0, reasons=g2_reasons))

    # Gate 3: Trivy CVE/SBOM severity & VEX expiry policy
    g3_reasons: list[str] = []
    if not bundle.security_sbom.all_deps_pinned:
        g3_reasons.append("unpinned_dependencies_in_sbom")

    waiver_by_cve = {w.cve_id: w for w in bundle.security_sbom.vex_waivers}
    active_critical = 0
    active_high = 0
    for vuln in bundle.security_sbom.vulnerabilities:
        waiver = waiver_by_cve.get(vuln.cve_id)
        if waiver is not None and waiver.expires_on >= as_of_date:
            continue
        if waiver is not None and waiver.expires_on < as_of_date:
            g3_reasons.append(f"expired_vex_waiver:{vuln.cve_id}:{waiver.expires_on.isoformat()}")
        if vuln.severity == "CRITICAL":
            active_critical += 1
        elif vuln.severity == "HIGH":
            active_high += 1

    if active_critical > 0:
        g3_reasons.append(f"active_critical_cves:{active_critical}")
    if active_high > cfg.max_active_high_cves:
        g3_reasons.append(f"active_high_cves_exceeded:{active_high}>{cfg.max_active_high_cves}")
    gates.append(GateResult(gate="trivy_cve_sbom_vex", passed=len(g3_reasons) == 0, reasons=g3_reasons))

    # Gate 4: Data drift (PSI / KS) & subgroup fairness parity
    g4_reasons: list[str] = []
    if bundle.drift_fairness.baseline_psi > cfg.max_psi:
        g4_reasons.append(f"psi_exceeded:{bundle.drift_fairness.baseline_psi}>{cfg.max_psi}")
    if bundle.drift_fairness.ks_statistic > cfg.max_ks_stat:
        g4_reasons.append(f"ks_exceeded:{bundle.drift_fairness.ks_statistic}>{cfg.max_ks_stat}")
    if bundle.drift_fairness.max_subgroup_tpr_gap > cfg.max_subgroup_tpr_gap:
        g4_reasons.append(
            f"fairness_tpr_gap_exceeded:{bundle.drift_fairness.max_subgroup_tpr_gap}>{cfg.max_subgroup_tpr_gap}"
        )
    gates.append(GateResult(gate="drift_and_fairness_parity", passed=len(g4_reasons) == 0, reasons=g4_reasons))

    # Gate 5: Model Card completeness & Saudi PDPL residency
    g5_reasons: list[str] = []
    if bundle.model_card.data_residency_region not in cfg.allowed_residency_regions:
        g5_reasons.append(f"pdpl_non_compliant_residency:{bundle.model_card.data_residency_region}")
    if bundle.model_card.rollback_target_version == bundle.release_version:
        g5_reasons.append("rollback_target_cannot_equal_candidate_version")
    gates.append(GateResult(gate="model_card_and_pdpl", passed=len(g5_reasons) == 0, reasons=g5_reasons))

    blockers = [g.gate for g in gates if not g.passed]
    cab_reasons: list[str] = []
    if not blockers and bundle.model_card.eu_ai_act_risk_tier == "high_risk" and not bundle.model_card.cab_signoff_recorded:
        cab_reasons.append("eu_ai_act_high_risk_requires_manual_cab_signoff")

    decision: Literal["APPROVE", "BLOCK", "MANUAL_CAB_REQUIRED"]
    exit_code: Literal[0, 1, 2]
    if blockers:
        decision = "BLOCK"
        exit_code = EXIT_BLOCK
    elif cab_reasons:
        decision = "MANUAL_CAB_REQUIRED"
        exit_code = EXIT_MANUAL_CAB
    else:
        decision = "APPROVE"
        exit_code = EXIT_APPROVE

    canonical_payload = json.dumps(
        {
            "release_version": bundle.release_version,
            "decision": decision,
            "gates": [g.model_dump() for g in gates],
            "cab_reasons": cab_reasons,
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()[:16]

    return ReleaseGateReport(
        release_version=bundle.release_version,
        decision=decision,
        exit_code=exit_code,
        passed_gates=sum(1 for g in gates if g.passed),
        total_gates=len(gates),
        blockers=blockers,
        cab_escalation_reasons=cab_reasons,
        gates=gates,
        audit_digest=digest,
    )


def evaluate_artifact_file(
    artifact_path: Path,
    *,
    as_of_date: date = date(2026, 10, 15),
    policy: PolicyThresholds | None = None,
) -> ReleaseGateReport:
    """Load a JSON release artifact bundle, validate strictly via Pydantic v2, and run all 5 gates."""
    raw = json.loads(artifact_path.read_text(encoding="utf-8"))
    bundle = ReleaseBundle.model_validate(raw)
    return evaluate_release_bundle(bundle, as_of_date=as_of_date, policy=policy)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Policy-as-Code MLOps Release Gate CLI (exit 0=APPROVE, 1=BLOCK, 2=MANUAL_CAB_REQUIRED)."
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        default=None,
        help="Path to a single release-candidate JSON bundle. If omitted, audits all bundled sample artifacts.",
    )
    parser.add_argument(
        "--as-of",
        default="2026-10-15",
        help="ISO date (YYYY-MM-DD) used to validate VEX waiver expiration.",
    )
    args = parser.parse_args(argv)
    eval_date = date.fromisoformat(args.as_of)

    if args.bundle is not None:
        try:
            report = evaluate_artifact_file(args.bundle, as_of_date=eval_date)
        except (OSError, json.JSONDecodeError, ValidationError) as exc:
            print(json.dumps({"decision": "BLOCK", "exit_code": EXIT_BLOCK, "error": str(exc)}, indent=2))
            return EXIT_BLOCK
        print(json.dumps(report.model_dump(), indent=2))
        return int(report.exit_code)

    # Default demo mode: audit all three bundled case-study artifacts deterministically
    sample_files = [
        ARTIFACTS_DIR / "rc_blocked_v4_2.json",
        ARTIFACTS_DIR / "rc_cab_review_v4_3.json",
        ARTIFACTS_DIR / "rc_approved_v4_4.json",
    ]
    reports = [evaluate_artifact_file(p, as_of_date=eval_date) for p in sample_files]
    for rep in reports:
        print(
            f"{rep.release_version:16s} | decision={rep.decision:19s} | "
            f"exit={rep.exit_code} | gates={rep.passed_gates}/{rep.total_gates} | "
            f"blockers={rep.blockers} | digest={rep.audit_digest}"
        )

    assert reports[0].exit_code == EXIT_BLOCK
    assert reports[1].exit_code == EXIT_MANUAL_CAB
    assert reports[2].exit_code == EXIT_APPROVE
    print("Station 19 Policy-as-Code release gate checks passed!")
    return EXIT_APPROVE


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
