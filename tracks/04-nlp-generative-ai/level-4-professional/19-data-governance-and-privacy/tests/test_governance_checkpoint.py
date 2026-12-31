"""Proof-of-Build checkpoint tests for Track 04 / Station 19 (Data Governance & Privacy)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest


def test_bilingual_saudi_pdpl_pii_redaction_and_arabic_digits(sdc_t04_s19_mod: Any) -> None:
    """Scanner catches Arabic-Indic National IDs, Iqama, Saudi IBAN, +966/05 mobiles, email, and secrets."""
    keyring, _, _, _ = sdc_t04_s19_mod.default_case_study_profiles()
    raw_text = (
        "الموظف هويته ١٠٩٨٧٦٥٤٣٢ وإقامة الزميل 2123456789 ورقم الجوال +966551234567 "
        "والجوال البديل 0509876543 والبريد security@sdc.sa وحسابه SA4420000001234567891234 "
        "ومفتاح sk-prod99887766 ورمز ghp_1234567890abcdef1234."
    )
    rep = sdc_t04_s19_mod.scan_and_redact_pii("EMP-777", raw_text, keyring=keyring)

    assert rep.zero_raw_pii_remaining is True
    assert set(rep.detected_categories) == {
        "saudi_iban",
        "api_token",
        "email",
        "saudi_mobile",
        "saudi_national_id",
    }
    assert rep.total_redactions == 8
    for leaked in (
        "1098765432",
        "2123456789",
        "551234567",
        "0509876543",
        "security@sdc.sa",
        "SA4420000001234567891234",
        "sk-prod99887766",
        "ghp_1234567890abcdef1234",
    ):
        assert leaked not in rep.clean_text
    assert "[NATIONAL_ID]" in rep.clean_text
    assert "[IBAN]" in rep.clean_text
    assert "[PHONE]" in rep.clean_text
    assert "[EMAIL]" in rep.clean_text
    assert "[SECRET]" in rep.clean_text


def test_hmac_sha256_determinism_and_key_rotation_unlinkability(sdc_t04_s19_mod: Any) -> None:
    """HMAC-SHA256 is deterministic within a kid and cryptographically unlinkable across rotated kids."""
    keyring, _, _, _ = sdc_t04_s19_mod.default_case_study_profiles()

    p1_a = sdc_t04_s19_mod.pseudonymize_identifier("EMP-402", keyring=keyring, kid="k2026-q3")
    p1_b = sdc_t04_s19_mod.pseudonymize_identifier("EMP-402", keyring=keyring, kid="k2026-q3")
    p2 = sdc_t04_s19_mod.pseudonymize_identifier("EMP-402", keyring=keyring, kid="k2026-q4")

    assert p1_a.token == p1_b.token
    assert p1_a.kid == "k2026-q3"
    assert p2.kid == "k2026-q4"
    assert p1_a.digest_hex != p2.digest_hex
    assert "EMP-402" not in p2.token

    with pytest.raises(KeyError):
        sdc_t04_s19_mod.pseudonymize_identifier("EMP-402", keyring=keyring, kid="k-unknown")


def test_real_qwen2_canary_memorization_exposure(sdc_t04_s19_suite: dict[str, Any]) -> None:
    """Real Qwen2 logits show raw PII fine-tuning spikes Carlini exposure while redaction prevents it."""
    mem = sdc_t04_s19_suite["memorization"]
    base = mem["baseline"]
    raw = mem["memorized_raw_pii"]
    redacted = mem["redacted_training"]

    assert base.candidate_space_size == 64
    assert raw.canary_rank == 1
    assert raw.exposure_bits == pytest.approx(6.0, abs=1e-4)
    assert raw.exposure_bits > base.exposure_bits + 1.0
    assert raw.target_nll_nats < raw.median_candidate_nll_nats
    assert raw.gate_passed is False

    assert redacted.exposure_bits < raw.exposure_bits
    assert redacted.gate_passed is True


def test_sdaia_pdpl_and_eu_ai_act_governance_matrix(sdc_t04_s19_suite: dict[str, Any]) -> None:
    """HR-GenAI-v1.0 is BLOCKED on all 8 controls; HR-GenAI-v1.1 is APPROVED with 8/8 controls."""
    rep_bad = sdc_t04_s19_suite["report_v1_0"]
    rep_good = sdc_t04_s19_suite["report_v1_1"]

    assert rep_bad.status == "BLOCKED"
    assert rep_bad.exit_code == 1
    assert rep_bad.passed_controls == 0
    assert len(rep_bad.violations) == 8

    assert rep_good.status == "APPROVED"
    assert rep_good.exit_code == 0
    assert rep_good.passed_controls == 8
    assert rep_good.total_controls == 8
    assert rep_good.violations == []
    assert rep_good.key_rotation_unlinkable is True
    assert len(rep_good.report_sha256) == 64


def test_restricted_data_blocks_external_api_even_if_in_ksa_true(sdc_t04_s19_mod: Any, sdc_t04_s19_suite: dict[str, Any]) -> None:
    """Classified 'restricted' workloads must be BLOCKED whenever uses_external_api=True."""
    keyring, _, cfg_good, sample_prompt = sdc_t04_s19_mod.default_case_study_profiles()
    violating_cfg = cfg_good.model_copy(update={"uses_external_api": True})
    rep = sdc_t04_s19_mod.evaluate_governance_gate(
        cfg=violating_cfg,
        sample_user_id="EMP-402",
        sample_prompt=sample_prompt,
        keyring=keyring,
        canary_result=sdc_t04_s19_suite["memorization"]["redacted_training"],
    )
    assert rep.status == "BLOCKED"
    assert rep.exit_code == 1
    assert any(v.startswith("PDPL-05:") for v in rep.violations)


def test_cli_json_export_and_exit_codes(sdc_t04_s19_mod: Any, tmp_path: Path) -> None:
    """CLI emits structured Pydantic JSON and returns exit code 1 on BLOCKED and 0 on APPROVED."""
    blocked_json = tmp_path / "blocked.json"
    approved_json = tmp_path / "approved.json"

    rc_blocked = sdc_t04_s19_mod.main(["--profile", "blocked", "--out-json", str(blocked_json)])
    rc_approved = sdc_t04_s19_mod.main(["--profile", "approved", "--out-json", str(approved_json)])

    assert rc_blocked == 1
    assert rc_approved == 0

    blocked_data = json.loads(blocked_json.read_text(encoding="utf-8"))
    approved_data = json.loads(approved_json.read_text(encoding="utf-8"))
    assert blocked_data["status"] == "BLOCKED"
    assert approved_data["status"] == "APPROVED"
    assert approved_data["canary_exposure"]["gate_passed"] is True


def test_worksheet_is_unprefilled_and_no_notebook_exists() -> None:
    """Case-study worksheet must remain un-prefilled and unit 19 must not contain a notebook.ipynb."""
    station_dir = Path(__file__).resolve().parent.parent
    assert not (station_dir / "notebook.ipynb").exists()
    ws_text = (station_dir / "worksheet.md").read_text(encoding="utf-8")
    assert "________" in ws_text
    assert "- [ ]" in ws_text
    assert "0% PII" not in ws_text
    assert "opt_out = True" not in ws_text
