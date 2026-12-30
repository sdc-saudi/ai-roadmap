"""Proof-of-Build checkpoint tests for Track 02 / Station 18 (Model Governance, Saudi PDPL & NIST AI RMF)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError


def test_format_lock_no_notebook_and_unprefilled_worksheet(
    sdc_t02_s18_station_dir: Path, sdc_t02_s18_artifacts_dir: Path
) -> None:
    """Station 18 is strictly a case_study_worksheet with zero notebook.ipynb and zero .md inside artifacts."""
    assert not (sdc_t02_s18_station_dir / "notebook.ipynb").exists()

    artifact_files = list(sdc_t02_s18_artifacts_dir.iterdir())
    assert len(artifact_files) == 3
    assert all(p.suffix == ".json" for p in artifact_files)
    assert not any(p.suffix == ".md" for p in artifact_files)

    worksheet = (sdc_t02_s18_station_dir / "worksheet.md").read_text(encoding="utf-8")
    assert "- [ ]" in worksheet
    assert "[ ... ]" in worksheet
    assert "PDPL" in worksheet
    assert "NIST AI RMF" in worksheet


def test_strict_pydantic_forbids_unknown_fields(sdc_t02_s18_mod: Any, sdc_t02_s18_artifacts_dir: Path) -> None:
    valid_payload = json.loads((sdc_t02_s18_artifacts_dir / "credit_risk_v1_2_approved.json").read_text(encoding="utf-8"))
    valid_payload["rogue_extra_field"] = "forbidden"
    with pytest.raises(ValidationError):
        sdc_t02_s18_mod.ModelAuditArtifact.model_validate(valid_payload)


def test_five_governance_gates_and_pdpl_schema_scanner(
    sdc_t02_s18_mod: Any, sdc_t02_s18_artifacts_dir: Path
) -> None:
    rej = sdc_t02_s18_mod.audit_json_file(sdc_t02_s18_artifacts_dir / "credit_risk_v1_0_rejected.json")
    cond = sdc_t02_s18_mod.audit_json_file(sdc_t02_s18_artifacts_dir / "credit_risk_v1_1_conditional.json")
    app = sdc_t02_s18_mod.audit_json_file(sdc_t02_s18_artifacts_dir / "credit_risk_v1_2_approved.json")

    assert rej.decision == "REJECTED" and rej.exit_code == 1
    assert rej.blocker_count >= 5
    # Verify PDPL scanner explicitly caught national_id, saudi_iban, region_proxy, and logged phone_number
    flagged_joined = " ".join(rej.flagged_schema_fields)
    for token in ("national_id", "saudi_iban", "region_proxy", "phone_number"):
        assert token in flagged_joined
    assert any("data-residency" in b for b in rej.blockers)

    assert cond.decision == "CONDITIONAL_CAB_REVIEW" and cond.exit_code == 2
    assert cond.blocker_count == 0
    assert cond.conditional_count == 2
    assert any("rollback_verified=False" in c for c in cond.conditionals)
    assert any("Moderate drift PSI" in c for c in cond.conditionals)

    assert app.decision == "APPROVED" and app.exit_code == 0
    assert app.blocker_count == 0 and app.conditional_count == 0
    assert len(app.gates) == 5
    assert all(g.status == "PASS" for g in app.gates)


def test_individual_gate_failures_isolated(
    sdc_t02_s18_mod: Any, sdc_t02_s18_artifacts_dir: Path
) -> None:
    base = sdc_t02_s18_mod.ModelAuditArtifact.model_validate(
        json.loads((sdc_t02_s18_artifacts_dir / "credit_risk_v1_2_approved.json").read_text(encoding="utf-8"))
    )

    # Gate 1: Slice recall below floor
    d1 = sdc_t02_s18_mod.evaluate_audit_artifact(base.model_copy(update={"worst_slice_recall": 0.60}))
    assert d1.decision == "REJECTED" and d1.gates[0].status == "FAIL"

    # Gate 2: Fairlearn EOD above 0.05 Tier-1 ceiling
    d2 = sdc_t02_s18_mod.evaluate_audit_artifact(base.model_copy(update={"fairness_eod": 0.075}))
    assert d2.decision == "REJECTED" and d2.gates[1].status == "FAIL"

    # Gate 3: Calibration ECE or conformal coverage breach
    d3 = sdc_t02_s18_mod.evaluate_audit_artifact(base.model_copy(update={"calibration_ece": 0.055}))
    assert d3.decision == "REJECTED" and d3.gates[2].status == "FAIL"

    # Gate 4: Non-KSA residency violation under Saudi PDPL
    d4 = sdc_t02_s18_mod.evaluate_audit_artifact(base.model_copy(update={"data_residency_region": "us-east-1"}))
    assert d4.decision == "REJECTED" and d4.gates[3].status == "FAIL"

    # Gate 5: Invalid SHA-256 is hard blocker; rollback_verified=False alone is CONDITIONAL (exit 2)
    d5_sha = sdc_t02_s18_mod.evaluate_audit_artifact(base.model_copy(update={"artifact_sha256": "short-hash"}))
    assert d5_sha.decision == "REJECTED" and d5_sha.gates[4].status == "FAIL"

    d5_rb = sdc_t02_s18_mod.evaluate_audit_artifact(base.model_copy(update={"rollback_verified": False}))
    assert d5_rb.decision == "CONDITIONAL_CAB_REVIEW" and d5_rb.exit_code == 2 and d5_rb.gates[4].status == "CONDITIONAL"


def test_cli_deterministic_exit_codes_0_1_2(
    sdc_t02_s18_station_dir: Path, sdc_t02_s18_artifacts_dir: Path
) -> None:
    script = sdc_t02_s18_station_dir / "examples" / "governance_audit_scorer.py"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    cases = [
        ("credit_risk_v1_2_approved.json", 0, "APPROVED"),
        ("credit_risk_v1_0_rejected.json", 1, "REJECTED"),
        ("credit_risk_v1_1_conditional.json", 2, "CONDITIONAL_CAB_REVIEW"),
    ]
    for filename, expected_rc, expected_decision in cases:
        proc = subprocess.run(
            [sys.executable, str(script), "--artifact", str(sdc_t02_s18_artifacts_dir / filename), "--json"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == expected_rc, proc.stderr
        payload = json.loads(proc.stdout)
        assert payload["decision"] == expected_decision
        assert payload["exit_code"] == expected_rc
