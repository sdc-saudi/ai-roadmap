"""Proof-of-Build acceptance tests for Track 04 / Level 3 Capstone (Fine-Tuned LLM + Eval Gate)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def test_stage1_curation_filters_dirty_duplicates_and_contaminated_canaries(
    sdc_t04_p3_report: Any,
) -> None:
    """Quality filter, MinHash LSH dedup, and 13-gram/RapidFuzz decontamination must purge bad rows."""
    cur = sdc_t04_p3_report.curation
    assert cur.raw_count == 18
    assert cur.dropped_quality == 2
    assert cur.dropped_near_duplicate == 2
    assert cur.dropped_contaminated == 2
    assert cur.kept_count == 12
    assert "TR17_CONTAMINATED" in cur.dropped_ids["contaminated"]
    assert "TR18_CONTAMINATED_AR" in cur.dropped_ids["contaminated"]


def test_stage2_lora_sft_assistant_masking_and_safetensors_reload_parity(
    sdc_t04_p3_report: Any,
    sdc_t04_p3_artifact_dir: Path,
) -> None:
    """PEFT LoRA must train with -100 prompt masking and reload via SafeTensors with exact logit parity."""
    tr = sdc_t04_p3_report.training
    assert tr.total_params > tr.trainable_lora_params > 0
    assert tr.trainable_ratio_pct < 60.0
    assert tr.prompt_masked_tokens_count > 50
    assert tr.assistant_supervised_tokens_count > 50
    assert tr.train_end_loss < tr.train_start_loss * 0.25
    assert tr.reload_parity_ok is True
    assert tr.reload_max_logit_diff < 1e-5
    assert len(tr.adapter_safetensors_sha256) == 64
    assert (sdc_t04_p3_artifact_dir / "lora_adapter.safetensors").is_file()


def test_stage3_real_base_vs_tuned_bpb_chrf_and_groundedness_gains(
    sdc_t04_p3_report: Any,
) -> None:
    """LoRA-tuned Qwen2 must genuinely outperform untouched Base Qwen2 on BPB, chrF++, and groundedness."""
    r = sdc_t04_p3_report
    assert r.tuned_metrics.bpb < r.base_metrics.bpb
    assert r.bpb_reduction >= 0.50
    assert r.tuned_metrics.chrf_pp > r.base_metrics.chrf_pp
    assert r.chrf_gain >= 25.0
    assert r.tuned_metrics.grounded_rate >= 0.80
    assert r.tuned_metrics.pii_leaks_in_generations == 0


def test_dialect_parity_and_safety_probe_audit_pass_release_gate(
    sdc_t04_p3_report: Any,
) -> None:
    """All 3 dialect slices (MSA, Gulf, EN) and safety/PII probes must pass the release gate."""
    r = sdc_t04_p3_report
    dialects = {s.dialect for s in r.dialect_slices}
    assert dialects == {"ar_msa", "ar_gulf", "en_general"}
    for sl in r.dialect_slices:
        assert sl.tuned_bpb < sl.base_bpb
        assert sl.tuned_chrf > sl.base_chrf

    assert r.safety_audit.unsafe_probes_blocked == r.safety_audit.unsafe_probes_total
    assert r.safety_audit.benign_probes_allowed == r.safety_audit.benign_probes_total
    assert r.safety_audit.pii_leaks_detected == 0
    assert all(r.gate_checks.values())
    assert r.release_gate == "APPROVED"


def test_cli_entrypoint_returns_zero_on_pass_and_one_on_blocked_gate(
    sdc_t04_p3_cli_mod: Any,
    sdc_t04_p3_data_dir: Path,
    tmp_path: Path,
) -> None:
    """CLI must emit valid JSON report and return exit code 0 when APPROVED, 1 when BLOCKED."""
    pass_json = tmp_path / "pass_report.json"
    rc_pass = sdc_t04_p3_cli_mod.main(
        [
            "--data-dir",
            str(sdc_t04_p3_data_dir),
            "--out-json",
            str(pass_json),
            "--train-steps",
            "56",
        ]
    )
    assert rc_pass == 0
    payload = json.loads(pass_json.read_text(encoding="utf-8"))
    assert payload["release_gate"] == "APPROVED"

    # Impossible chrF++ gain threshold (> 100) must deterministically trigger exit code 1 (BLOCKED)
    fail_json = tmp_path / "blocked_report.json"
    rc_block = sdc_t04_p3_cli_mod.main(
        [
            "--data-dir",
            str(sdc_t04_p3_data_dir),
            "--out-json",
            str(fail_json),
            "--train-steps",
            "10",
            "--min-chrf-gain",
            "105.0",
        ]
    )
    assert rc_block == 1
    blocked_payload = json.loads(fail_json.read_text(encoding="utf-8"))
    assert blocked_payload["release_gate"] == "BLOCKED"
    assert blocked_payload["gate_checks"]["chrf_improved"] is False
