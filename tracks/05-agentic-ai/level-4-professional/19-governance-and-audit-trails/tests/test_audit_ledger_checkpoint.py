"""Proof-of-Build checkpoint tests for Station 19 (Governance & Audit Trails)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

KEY_RING_FIXTURE = {
    "k-2026-q1": b"key-material-2026-q1-audit-secret",
    "k-2026-q2": b"key-material-2026-q2-audit-secret",
}


def test_persisted_jsonl_append_and_fresh_instance_reload(
    sdc_t05_s19_mod: Any, tmp_path: Path
) -> None:
    ledger_path = tmp_path / "audit.jsonl"
    ledger1 = sdc_t05_s19_mod.SignedAuditLedger(ledger_path, KEY_RING_FIXTURE, "k-2026-q1")

    r1 = ledger1.append(
        timestamp="2026-12-20T10:00:00Z",
        acting_human_id="emp-1001",
        delegating_agent_id="agent-support-v2",
        tool_name="fetch_ticket",
        action="read_ticket",
        raw_summary="Reviewed SLA escalation #441",
    )
    r2 = ledger1.append(
        timestamp="2026-12-20T10:01:00Z",
        acting_human_id="hitl-mgr-02",
        delegating_agent_id="agent-billing-v2",
        tool_name="issue_refund",
        action="approve_refund",
        raw_summary="Approved 220 SAR credit",
    )

    assert r1.prev_hash == sdc_t05_s19_mod.GENESIS_HASH
    assert r2.prev_hash == r1.entry_hash

    # Fresh instance reloaded from JSONL on disk
    ledger2 = sdc_t05_s19_mod.SignedAuditLedger(ledger_path, KEY_RING_FIXTURE, "k-2026-q1")
    assert len(ledger2.records) == 2
    ver = ledger2.verify_ledger()
    assert ver.valid is True
    assert ver.verified_count == 2
    assert ver.head_hash == r2.entry_hash


def test_hmac_sha256_forgery_rejected_even_if_sha256_recomputed(
    sdc_t05_s19_mod: Any, tmp_path: Path
) -> None:
    ledger_path = tmp_path / "forged.jsonl"
    ledger = sdc_t05_s19_mod.SignedAuditLedger(ledger_path, KEY_RING_FIXTURE, "k-2026-q1")
    ledger.append(
        timestamp="2026-12-20T10:00:00Z",
        acting_human_id="emp-1001",
        delegating_agent_id="agent-billing-v2",
        tool_name="issue_refund",
        action="approve_refund",
        raw_summary="Approved 100 SAR",
    )

    # Attacker modifies summary AND recomputes SHA-256 entry_hash without knowing the HMAC key
    row = json.loads(ledger_path.read_text(encoding="utf-8").splitlines()[0])
    row["summary"] = "Approved 99999 SAR"
    canonical = sdc_t05_s19_mod._canonical_record_payload(
        seq=row["seq"],
        timestamp=row["timestamp"],
        acting_human_id=row["acting_human_id"],
        delegating_agent_id=row["delegating_agent_id"],
        tool_name=row["tool_name"],
        action=row["action"],
        summary=row["summary"],
        compliance_frameworks=row["compliance_frameworks"],
        key_id=row["key_id"],
        prev_hash=row["prev_hash"],
    )
    row["entry_hash"] = sdc_t05_s19_mod._compute_entry_hash(canonical)
    ledger_path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    ver = ledger.verify_ledger()
    assert ver.valid is False
    assert ver.failure_code == "HMAC_MISMATCH"
    assert ver.failed_seq == 1


def test_key_id_rotation_verifies_old_and_new_entries_and_rejects_unknown_key(
    sdc_t05_s19_mod: Any, tmp_path: Path
) -> None:
    ledger_path = tmp_path / "rotated.jsonl"
    ledger = sdc_t05_s19_mod.SignedAuditLedger(
        ledger_path, {"k-2026-q1": KEY_RING_FIXTURE["k-2026-q1"]}, "k-2026-q1"
    )
    r1 = ledger.append(
        timestamp="2026-12-20T08:00:00Z",
        acting_human_id="emp-1",
        delegating_agent_id="agent-a",
        tool_name="read_kb",
        action="query",
        raw_summary="Q1 record",
    )
    ledger.rotate_key("k-2026-q2", new_secret=KEY_RING_FIXTURE["k-2026-q2"])
    r2 = ledger.append(
        timestamp="2026-12-20T09:00:00Z",
        acting_human_id="emp-2",
        delegating_agent_id="agent-a",
        tool_name="update_policy",
        action="write",
        raw_summary="Q2 record after key rotation",
    )

    assert r1.key_id == "k-2026-q1"
    assert r2.key_id == "k-2026-q2"
    ver = ledger.verify_ledger()
    assert ver.valid is True and ver.verified_count == 2

    # Verifier missing k-2026-q1 must reject unknown key_id
    narrow_verifier = sdc_t05_s19_mod.SignedAuditLedger(
        ledger_path, {"k-2026-q2": KEY_RING_FIXTURE["k-2026-q2"]}, "k-2026-q2"
    )
    ver_missing = narrow_verifier.verify_ledger()
    assert ver_missing.valid is False
    assert ver_missing.failure_code == "UNKNOWN_KEY_ID"


def test_mid_chain_field_tamper_detection(sdc_t05_s19_mod: Any, tmp_path: Path) -> None:
    ledger_path = tmp_path / "tamper.jsonl"
    ledger = sdc_t05_s19_mod.SignedAuditLedger(ledger_path, KEY_RING_FIXTURE, "k-2026-q1")
    for idx in range(3):
        ledger.append(
            timestamp=f"2026-12-20T10:0{idx}:00Z",
            acting_human_id=f"emp-{idx}",
            delegating_agent_id="agent-ops",
            tool_name="run_check",
            action="check",
            raw_summary=f"Entry {idx}",
        )

    lines = ledger_path.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[1])
    tampered["summary"] = "Tampered summary"
    lines[1] = json.dumps(tampered)
    ledger_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    ver = ledger.verify_ledger()
    assert ver.valid is False
    assert ver.failure_code == "HASH_MISMATCH"
    assert ver.failed_seq == 2


def test_mid_chain_line_deletion_detection(sdc_t05_s19_mod: Any, tmp_path: Path) -> None:
    ledger_path = tmp_path / "deleted.jsonl"
    ledger = sdc_t05_s19_mod.SignedAuditLedger(ledger_path, KEY_RING_FIXTURE, "k-2026-q1")
    for idx in range(3):
        ledger.append(
            timestamp=f"2026-12-20T10:0{idx}:00Z",
            acting_human_id="emp-1",
            delegating_agent_id="agent-ops",
            tool_name="run_check",
            action="check",
            raw_summary=f"Step {idx}",
        )

    lines = ledger_path.read_text(encoding="utf-8").splitlines()
    ledger_path.write_text("\n".join([lines[0], lines[2]]) + "\n", encoding="utf-8")

    ver = ledger.verify_ledger()
    assert ver.valid is False
    assert ver.failure_code == "SEQUENCE_GAP"
    assert ver.failed_seq == 2


def test_tail_truncation_detected_via_checkpoint_and_head_hash(
    sdc_t05_s19_mod: Any, tmp_path: Path
) -> None:
    ledger_path = tmp_path / "trunc.jsonl"
    cp_path = tmp_path / "cp.json"
    ledger = sdc_t05_s19_mod.SignedAuditLedger(ledger_path, KEY_RING_FIXTURE, "k-2026-q1")
    for idx in range(4):
        ledger.append(
            timestamp=f"2026-12-20T11:0{idx}:00Z",
            acting_human_id="hitl-lead",
            delegating_agent_id="agent-fin",
            tool_name="approve_payout",
            action="payout",
            raw_summary=f"Payout #{idx}",
        )
    cp = ledger.create_checkpoint(cp_path)
    assert cp_path.is_file()

    # Truncate last 2 lines silently
    lines = ledger_path.read_text(encoding="utf-8").splitlines()
    ledger_path.write_text("\n".join(lines[:2]) + "\n", encoding="utf-8")

    ver_cp = ledger.verify_ledger(checkpoint=cp)
    ver_hash = ledger.verify_ledger(checkpoint_head_hash=cp.head_hash)
    ver_min = ledger.verify_ledger(expected_min_count=4)

    assert ver_cp.valid is False and ver_cp.failure_code == "TAIL_TRUNCATION_DETECTED"
    assert ver_hash.valid is False and ver_hash.failure_code == "TAIL_TRUNCATION_DETECTED"
    assert ver_min.valid is False and ver_min.failure_code == "TAIL_TRUNCATION_DETECTED"


def test_attribution_chain_enforced_on_every_record(
    sdc_t05_s19_mod: Any, tmp_path: Path
) -> None:
    ledger = sdc_t05_s19_mod.SignedAuditLedger(tmp_path / "attr.jsonl", KEY_RING_FIXTURE, "k-2026-q1")
    rec = ledger.append(
        timestamp="2026-12-20T12:00:00Z",
        acting_human_id="hitl-mgr-07",
        delegating_agent_id="agent-billing-v2",
        tool_name="issue_refund",
        action="refund",
        raw_summary="Approved refund",
    )
    assert rec.acting_human_id == "hitl-mgr-07"
    assert rec.delegating_agent_id == "agent-billing-v2"
    assert rec.tool_name == "issue_refund"

    with pytest.raises(ValueError, match="acting_human_id"):
        ledger.append(
            timestamp="2026-12-20T12:01:00Z",
            acting_human_id="  ",
            delegating_agent_id="agent-billing-v2",
            tool_name="issue_refund",
            action="refund",
            raw_summary="Missing human",
        )


def test_saudi_pdpl_hex_safe_pii_and_hyphenated_secret_redaction(
    sdc_t05_s19_mod: Any, tmp_path: Path
) -> None:
    ledger_path = tmp_path / "pdpl.jsonl"
    ledger = sdc_t05_s19_mod.SignedAuditLedger(ledger_path, KEY_RING_FIXTURE, "k-2026-q1")

    trace_32 = "c1d2e3f41098765432a1b2c3d4e5f607"
    sha_64 = "abcdef20987654321098765432abcdef1234567890abcdef1234567890abcdef"
    raw = (
        f"trace={trace_32} digest={sha_64} "
        "email=fahad@bank.sa m1=0551234567 m2=+966509876543 m3=00966541112233 "
        "nid=1044332211 iqama=2199887766 iban=SA0380000000608010167519 "
        "s1=sk-proj-AbCdEf1234567890 s2=sk-ant-XyZ987654321000 "
        "s3=sk-1234567890abcdef12 s4=ghp_1234567890abcdefghij s5=hf_AbCdEfGhIjKlMnOpQr"
    )
    rec = ledger.append(
        timestamp="2026-12-20T12:30:00Z",
        acting_human_id="emp-1042",
        delegating_agent_id="agent-kyc-v1",
        tool_name="verify_kyc",
        action="kyc_log",
        raw_summary=raw,
    )

    persisted_text = ledger_path.read_text(encoding="utf-8")
    # Hex trace IDs and SHA-256 hashes MUST NOT be corrupted
    assert trace_32 in rec.summary and trace_32 in persisted_text
    assert sha_64 in rec.summary and sha_64 in persisted_text

    # Sensitive fields MUST NOT appear anywhere on disk
    for leak in (
        "fahad@bank.sa",
        "0551234567",
        "+966509876543",
        "00966541112233",
        "1044332211",
        "2199887766",
        "SA0380000000608010167519",
        "sk-proj-",
        "sk-ant-",
        "sk-123456",
        "ghp_",
        "hf_",
    ):
        assert leak not in rec.summary
        assert leak not in persisted_text

    assert "[REDACTED_EMAIL]" in rec.summary
    assert "[REDACTED_SA_PHONE]" in rec.summary
    assert "[REDACTED_SA_ID]" in rec.summary
    assert "[REDACTED_SA_IBAN]" in rec.summary
    assert "[REDACTED_SECRET]" in rec.summary
    assert ledger.total_redactions >= 12


def test_compliance_control_mapping_covers_pdpl_eu_ai_act_and_nist(sdc_t05_s19_mod: Any) -> None:
    mappings = sdc_t05_s19_mod.build_default_compliance_mappings()
    frameworks = {m.framework for m in mappings}
    assert frameworks == {"SDAIA_PDPL", "EU_AI_ACT", "NIST_AI_RMF"}
    eu_clauses = " ".join(m.clause_reference for m in mappings if m.framework == "EU_AI_ACT")
    assert "Article 12" in eu_clauses
    assert "Article 14" in eu_clauses


def test_forged_checkpoint_hmac_is_rejected(sdc_t05_s19_mod: Any, tmp_path: Path) -> None:
    ledger = sdc_t05_s19_mod.SignedAuditLedger(tmp_path / "cp_bad.jsonl", KEY_RING_FIXTURE, "k-2026-q1")
    ledger.append(
        timestamp="2026-12-20T13:00:00Z",
        acting_human_id="emp-1",
        delegating_agent_id="agent-1",
        tool_name="read_doc",
        action="read",
        raw_summary="ok",
    )
    cp = ledger.create_checkpoint()
    bad_cp = cp.model_copy(update={"checkpoint_hmac": "f" * 64})
    ver = ledger.verify_ledger(checkpoint=bad_cp)
    assert ver.valid is False
    assert ver.failure_code == "CHECKPOINT_HMAC_INVALID"


def test_append_after_checkpoint_remains_valid(sdc_t05_s19_mod: Any, tmp_path: Path) -> None:
    ledger = sdc_t05_s19_mod.SignedAuditLedger(tmp_path / "grow.jsonl", KEY_RING_FIXTURE, "k-2026-q1")
    ledger.append(
        timestamp="2026-12-20T13:00:00Z",
        acting_human_id="emp-1",
        delegating_agent_id="agent-1",
        tool_name="read_doc",
        action="read",
        raw_summary="record 1",
    )
    cp = ledger.create_checkpoint()
    ledger.append(
        timestamp="2026-12-20T13:05:00Z",
        acting_human_id="emp-2",
        delegating_agent_id="agent-1",
        tool_name="read_doc",
        action="read",
        raw_summary="record 2 after checkpoint",
    )
    ver = ledger.verify_ledger(checkpoint=cp)
    assert ver.valid is True
    assert ver.verified_count == 2


def test_worksheet_is_unprefilled_clean_arabic_and_no_notebook_exists(
    sdc_t05_s19_station_dir: Path,
) -> None:
    # Station 19 is strictly a case_study_worksheet — notebook.ipynb MUST NOT exist
    assert not (sdc_t05_s19_station_dir / "notebook.ipynb").exists()

    worksheet_path = sdc_t05_s19_station_dir / "worksheet.md"
    assert worksheet_path.is_file()
    text = worksheet_path.read_text(encoding="utf-8")

    # Must contain genuine un-prefilled learner placeholders
    assert "[ ... ]" in text
    assert "<!-- اكتب قرارك هنا -->" in text
    # Zero tatweels (\u0640)
    assert "\u0640" not in text
    # Zero ASCII commas directly adjacent to Arabic prose
    assert not re.search(r"[\u0600-\u06FF]\s*,", text)
    # Zero pre-filled legacy role answers in decision table
    for legacy_prefill in ("Security Engineering", "Operations Lead", "Data Protection Officer"):
        assert legacy_prefill not in text


def test_main_entrypoint_passes_cleanly(sdc_t05_s19_mod: Any) -> None:
    assert sdc_t05_s19_mod.main() == 0
