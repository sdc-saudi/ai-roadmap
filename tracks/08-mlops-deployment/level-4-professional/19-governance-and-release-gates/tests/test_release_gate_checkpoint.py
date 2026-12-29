"""Proof-of-Build checkpoint suite for Track 08 / Station 19: Governance & Policy-as-Code Release Gates."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any

STATION_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = STATION_DIR / "examples" / "artifacts"
CLI_PATH = STATION_DIR / "examples" / "release_gate_auditor.py"


def test_station19_format_lock_has_no_notebook_and_blank_worksheet() -> None:
    """Station 19 is strictly a case_study_worksheet: no notebook.ipynb and genuinely un-prefilled worksheet.md."""
    assert not (STATION_DIR / "notebook.ipynb").exists()
    ws = (STATION_DIR / "worksheet.md").read_text(encoding="utf-8")
    assert "- [ ]" in ws
    assert "____" in ws
    assert "بطاقة النموذج" in ws


def test_blocked_bundle_triggers_four_mandatory_gate_failures_and_exit_1(sdc_t08_s19_mod: Any) -> None:
    report = sdc_t08_s19_mod.evaluate_artifact_file(
        ARTIFACTS_DIR / "rc_blocked_v4_2.json", as_of_date=date(2026, 10, 15)
    )
    assert report.decision == "BLOCK"
    assert report.exit_code == 1
    assert set(report.blockers) == {
        "supply_chain_provenance",
        "trivy_cve_sbom_vex",
        "drift_and_fairness_parity",
        "model_card_and_pdpl",
    }
    assert report.passed_gates == 1


def test_high_risk_bundle_without_cab_signoff_returns_exit_2(sdc_t08_s19_mod: Any) -> None:
    report = sdc_t08_s19_mod.evaluate_artifact_file(
        ARTIFACTS_DIR / "rc_cab_review_v4_3.json", as_of_date=date(2026, 10, 15)
    )
    assert report.decision == "MANUAL_CAB_REQUIRED"
    assert report.exit_code == 2
    assert report.passed_gates == 5
    assert report.blockers == []
    assert "eu_ai_act_high_risk_requires_manual_cab_signoff" in report.cab_escalation_reasons


def test_approved_bundle_returns_exit_0_and_deterministic_digest(sdc_t08_s19_mod: Any) -> None:
    r1 = sdc_t08_s19_mod.evaluate_artifact_file(
        ARTIFACTS_DIR / "rc_approved_v4_4.json", as_of_date=date(2026, 10, 15)
    )
    r2 = sdc_t08_s19_mod.evaluate_artifact_file(
        ARTIFACTS_DIR / "rc_approved_v4_4.json", as_of_date=date(2026, 10, 15)
    )
    assert r1.decision == "APPROVE"
    assert r1.exit_code == 0
    assert r1.passed_gates == 5
    assert r1.audit_digest == r2.audit_digest
    assert len(r1.audit_digest) == 16


def test_expired_vex_waiver_blocks_previously_passing_bundle(sdc_t08_s19_mod: Any) -> None:
    """Advancing evaluation date past VEX waiver expiry (2026-12-31) must expose the HIGH CVE."""
    raw = json.loads((ARTIFACTS_DIR / "rc_cab_review_v4_3.json").read_text(encoding="utf-8"))
    raw["security_sbom"]["vulnerabilities"][0]["severity"] = "CRITICAL"
    bundle = sdc_t08_s19_mod.ReleaseBundle.model_validate(raw)

    before_expiry = sdc_t08_s19_mod.evaluate_release_bundle(bundle, as_of_date=date(2026, 11, 1))
    after_expiry = sdc_t08_s19_mod.evaluate_release_bundle(bundle, as_of_date=date(2027, 1, 15))
    assert before_expiry.passed_gates == 5
    assert after_expiry.decision == "BLOCK"
    assert after_expiry.exit_code == 1
    assert "trivy_cve_sbom_vex" in after_expiry.blockers


def test_eval_regression_blocks_release(sdc_t08_s19_mod: Any) -> None:
    raw = json.loads((ARTIFACTS_DIR / "rc_approved_v4_4.json").read_text(encoding="utf-8"))
    raw["evaluation"]["candidate_f1"] = 0.895
    bundle = sdc_t08_s19_mod.ReleaseBundle.model_validate(raw)
    rep = sdc_t08_s19_mod.evaluate_release_bundle(bundle)
    assert rep.decision == "BLOCK"
    assert rep.blockers == ["golden_eval_regression"]


def test_cli_subprocess_returns_exact_exit_codes_0_1_2() -> None:
    cases = [
        ("rc_approved_v4_4.json", 0, "APPROVE"),
        ("rc_blocked_v4_2.json", 1, "BLOCK"),
        ("rc_cab_review_v4_3.json", 2, "MANUAL_CAB_REQUIRED"),
    ]
    for filename, expected_rc, expected_decision in cases:
        proc = subprocess.run(
            [sys.executable, str(CLI_PATH), "--bundle", str(ARTIFACTS_DIR / filename), "--as-of", "2026-10-15"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == expected_rc, proc.stderr
        payload = json.loads(proc.stdout)
        assert payload["decision"] == expected_decision
        assert payload["exit_code"] == expected_rc


def test_cli_rejects_malformed_model_card_json(tmp_path: Path) -> None:
    bad_file = tmp_path / "missing_model_card.json"
    raw = json.loads((ARTIFACTS_DIR / "rc_approved_v4_4.json").read_text(encoding="utf-8"))
    del raw["model_card"]["pdpl_lawful_basis"]
    bad_file.write_text(json.dumps(raw), encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, str(CLI_PATH), "--bundle", str(bad_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    payload = json.loads(proc.stdout)
    assert payload["decision"] == "BLOCK"
