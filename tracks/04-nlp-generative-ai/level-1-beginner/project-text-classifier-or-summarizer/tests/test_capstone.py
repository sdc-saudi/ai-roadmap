"""Offline Proof-of-Build acceptance tests for Track 04 / Level 1 Capstone (Bilingual NLP Triage)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

torch.set_num_threads(1)


def test_bilingual_corpus_normalization_and_zero_rapidfuzz_leakage(
    sdc_t04_p1_pkg: Any, sdc_t04_p1_report: Any
) -> None:
    """360-item bilingual corpus passes task-aware Arabic normalization & zero rapidfuzz near-dup leakage."""
    assert sdc_t04_p1_report.corpus_size == 360
    assert sdc_t04_p1_report.val_leakage.passed is True
    assert sdc_t04_p1_report.val_leakage.leaked_count == 0
    assert sdc_t04_p1_report.test_leakage.passed is True
    assert sdc_t04_p1_report.test_leakage.leaked_count == 0

    # Verify task-aware Arabic normalization (diacritics, tatweel, Alef/Yeh, Arabic-Indic digits)
    raw = "ال\u0640تَّحْوِيلُ أَخَذَ ٥٠٢ رِيَالٍ"
    norm = sdc_t04_p1_pkg.normalize_arabic_for_triage(raw)
    assert "\u0640" not in norm
    assert "502" in norm
    assert "أ" not in norm

    # Verify leakage guard actively catches a near-duplicate injection
    with pytest.raises(AssertionError):
        sdc_t04_p1_pkg.assert_no_near_duplicate_leakage(
            ["تم خصم مبلغ الاشتراك مرتين من بطاقة مدى"],
            ["تم خصم مبلغ الاشتراك مرتين من بطاقة مدى !!"],
            split_name="injected_leak",
            threshold=85.0,
        )


def test_sparse_baseline_and_offline_bert_locked_test_performance(sdc_t04_p1_report: Any) -> None:
    """Both Char(3-5)+Word TF-IDF+LogReg and offline BertForSequenceClassification beat chance strongly."""
    sp = sdc_t04_p1_report.sparse_baseline
    bt = sdc_t04_p1_report.offline_bert

    assert sp.locked_test_macro_f1 >= 0.85
    assert bt.locked_test_macro_f1 >= 0.70
    assert set(sp.per_class_f1) == set(bt.per_class_f1)
    assert len(sp.per_class_f1) == 4


def test_safetensors_checkpoint_sha256_and_exact_logit_reload(
    sdc_t04_p1_pkg: Any, sdc_t04_p1_ckpt_dir: Path, sdc_t04_p1_report: Any
) -> None:
    """Offline BertForSequenceClassification SafeTensors checkpoint reloads with bit-exact logits & SHA-256."""
    ckpt = sdc_t04_p1_report.offline_bert.checkpoint
    ckpt_file = sdc_t04_p1_ckpt_dir / ckpt.filename
    assert ckpt_file.is_file()
    assert ckpt.logit_reload_exact is True
    assert ckpt.reload_max_logit_diff < 1e-6
    assert sdc_t04_p1_pkg.compute_file_sha256(ckpt_file) == ckpt.sha256


def test_checklist_behavioral_probes_and_msa_vs_dialect_slices(sdc_t04_p1_report: Any) -> None:
    """CheckList negation & code-switching probes and MSA/dialect subgroup slices are reported cleanly."""
    subgroups_seen = {s.subgroup for s in sdc_t04_p1_report.subgroup_slices}
    assert {"msa", "saudi_gulf", "egyptian", "code_switch", "english"}.issubset(subgroups_seen)

    by_probe = {p.probe_name: p for p in sdc_t04_p1_report.checklist_probes}
    assert by_probe["Negation_and_Distractor_DIR"].sparse_pass_rate >= 0.80
    assert by_probe["Arabic_English_CodeSwitch_INV"].sparse_pass_rate >= 0.75


def test_pydantic_report_serialization_and_modular_starter_layout(
    sdc_t04_p1_pkg: Any, sdc_t04_p1_starter_dir: Path, sdc_t04_p1_report: Any
) -> None:
    """NLPTriageReport round-trips via Pydantic v2 JSON and legacy single-file starter is removed."""
    payload = sdc_t04_p1_report.model_dump_json()
    parsed = sdc_t04_p1_pkg.NLPTriageReport.model_validate_json(payload)
    assert parsed.corpus_size == sdc_t04_p1_report.corpus_size
    assert parsed.recommended_production_model == sdc_t04_p1_report.recommended_production_model

    pyproject_text = (sdc_t04_p1_starter_dir / "pyproject.toml").read_text(encoding="utf-8")
    assert "[dependency-groups]" in pyproject_text
    assert "safetensors" in pyproject_text
    assert "rapidfuzz" in pyproject_text
    assert not (sdc_t04_p1_starter_dir / "classifier_summarizer.py").exists()
