"""Offline Proof-of-Build acceptance tests for Track 04 / Station 01 (Normalization & Tokenization)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt


def test_task_aware_normalization_recall_vs_morphology_collision(sdc_t04_s01_report: Any) -> None:
    """Aggressive search profile rescues noisy recall but causes collisions; morphology profile preserves minimal pairs."""
    audit = sdc_t04_s01_report.normalization_audit
    assert audit.search_profile_recall > audit.raw_search_recall + 0.50
    assert audit.search_profile_recall == 1.0
    assert audit.search_profile_collision_rate >= 0.80
    assert audit.morphology_profile_collision_rate == 0.0
    assert audit.bidi_hazards_cleaned >= 4
    assert len(audit.minimal_pairs) == 6


def test_unicode_bidi_tatweel_and_digit_normalization(sdc_t04_s01_mod: Any) -> None:
    """Normalization cleans invisible bidi/zero-width marks, tatweel escape, and Arabic-Indic digits."""
    tat = "\u0640"
    noisy = f"الذَّك{tat}{tat}اءُ الإِصْطِناعِيّ\u200b في ٢٠٢٦\u200f"
    cleaned_search = sdc_t04_s01_mod.normalize_arabic_text(noisy, sdc_t04_s01_mod.SEARCH_RECALL_PROFILE)
    assert tat not in cleaned_search
    assert "\u200b" not in cleaned_search and "\u200f" not in cleaned_search
    assert "2026" in cleaned_search
    assert "إ" not in cleaned_search and "أ" not in cleaned_search

    cleaned_morph = sdc_t04_s01_mod.normalize_arabic_text(noisy, sdc_t04_s01_mod.MORPHOLOGY_NER_PROFILE)
    assert tat not in cleaned_morph
    assert "\u200b" not in cleaned_morph and "\u200f" not in cleaned_morph
    assert "2026" in cleaned_morph
    assert "إ" in cleaned_morph
    assert sdc_t04_s01_mod.normalize_arabic_text("", sdc_t04_s01_mod.SEARCH_RECALL_PROFILE) == ""


def test_rust_tokenizers_trained_and_bytelevel_bpe_is_lossless(sdc_t04_s01_mod: Any, sdc_t04_s01_report: Any) -> None:
    """All 3 Rust HF tokenizers + tiktoken o200k_base run offline; ByteLevel BPE has lossless round-trip & 0 UNK."""
    by_name = {r.name: r for r in sdc_t04_s01_report.tokenizer_results}
    assert set(by_name.keys()) == {
        "Rust ByteLevel BPE",
        "Rust WordPiece",
        "Rust Unigram LM",
        "tiktoken_o200k_base",
    }

    bpe_res = by_name["Rust ByteLevel BPE"]
    assert bpe_res.roundtrip_exact is True
    assert bpe_res.ar_unk_count == 0
    assert bpe_res.en_unk_count == 0
    assert bpe_res.ar_fertility > 0.5
    assert bpe_res.ar_bytes_per_token > 1.0

    # Direct lossless round-trip check on unseen Arabic + symbols via trained Rust ByteLevel BPE
    trained = sdc_t04_s01_mod.train_rust_tokenizers(vocab_size=640, min_frequency=2)
    bpe = trained["rust_bytelevel_bpe"]
    probe = "الرياض 2026 — وبمعالجتها! @sdc_ai #NLP"
    enc = bpe.encode(probe)
    assert bpe.decode(enc.ids) == probe
    assert sdc_t04_s01_report.unigram_corpus_log_likelihood < 0.0


def test_o200k_base_metrics_and_diagnostic_plot(sdc_t04_s01_mod: Any, sdc_t04_s01_report: Any, tmp_path: Path) -> None:
    """tiktoken o200k_base preserves exact round-trip and diagnostic matplotlib PNG saves cleanly."""
    matplotlib.use("Agg")
    by_name = {r.name: r for r in sdc_t04_s01_report.tokenizer_results}
    o200k = by_name["tiktoken_o200k_base"]
    assert o200k.roundtrip_exact is True
    assert o200k.ar_unk_count == 0
    assert o200k.parity_ratio_ar_to_en > 1.0

    out_png = tmp_path / "t04_s01_diagnostics.png"
    fig = sdc_t04_s01_mod.plot_tokenization_diagnostics(sdc_t04_s01_report, out_path=out_png)
    plt.close(fig)
    assert out_png.is_file() and out_png.stat().st_size > 10_000
