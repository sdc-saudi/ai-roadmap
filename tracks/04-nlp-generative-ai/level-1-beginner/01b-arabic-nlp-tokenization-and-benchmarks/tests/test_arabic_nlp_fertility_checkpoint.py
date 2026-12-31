"""Offline Proof-of-Build acceptance tests for Track 04 / Station 01b (Arabic NLP Fertility & Benchmarks)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt


def test_parallel_corpus_covers_all_six_varieties(sdc_t04_s01b_mod: Any, sdc_t04_s01b_report: Any) -> None:
    """All 6 varieties (EN, MSA, Saudi/Gulf, Egyptian, Levantine, Code-Switched) are benchmarked across 3 tokenizers."""
    assert len(sdc_t04_s01b_mod.PARALLEL_CORPUS) >= 10
    assert len(sdc_t04_s01b_report.metrics) == 6 * 3
    by_key = {(m.tokenizer_name, m.variety): m for m in sdc_t04_s01b_report.metrics}
    for tok in ("cl100k_base", "o200k_base", "arabic_adapted_bpe"):
        assert by_key[(tok, "english")].parity_ratio_vs_en == 1.0
        for var in sdc_t04_s01b_mod.VARIETY_ORDER:
            m = by_key[(tok, var)]
            assert m.fertility > 0.0
            assert m.effective_words_in_8k >= 500


def test_o200k_and_arabic_adapted_bpe_cut_arabic_fertility_tax(sdc_t04_s01b_report: Any) -> None:
    """o200k_base beats cl100k_base sharply on Arabic; domain-adapted BPE cuts Arabic tokens even further."""
    by_key = {(m.tokenizer_name, m.variety): m for m in sdc_t04_s01b_report.metrics}

    # cl100k_base imposes severe >2.5x parity tax on pure Arabic varieties
    for ar_var in ("msa", "saudi_gulf", "egyptian", "levantine"):
        cl = by_key[("cl100k_base", ar_var)]
        o2 = by_key[("o200k_base", ar_var)]
        ad = by_key[("arabic_adapted_bpe", ar_var)]
        assert cl.parity_ratio_vs_en > 2.5
        assert o2.total_tokens < cl.total_tokens
        assert o2.effective_words_in_8k > cl.effective_words_in_8k
        assert ad.total_tokens < cl.total_tokens

    assert sdc_t04_s01b_report.o200k_vs_cl100k_arabic_reduction_pct >= 35.0
    assert sdc_t04_s01b_report.adapted_vs_cl100k_arabic_reduction_pct >= 50.0


def test_clitic_variations_benchmarks_and_colab_snippet(sdc_t04_s01b_mod: Any, sdc_t04_s01b_report: Any) -> None:
    """Clitic/dialectal orthography variants, Arabic benchmarks, and offline-safe Colab snippet are populated."""
    assert len(sdc_t04_s01b_report.clitic_cases) >= 5
    for case in sdc_t04_s01b_report.clitic_cases:
        assert case.o200k_tokens[0] < case.cl100k_tokens[0]
        assert case.adapted_bpe_tokens[0] < case.cl100k_tokens[0]

    bench_names = {b.name for b in sdc_t04_s01b_report.benchmarks}
    assert "ArabicMMLU" in bench_names
    assert "AlGhafa" in bench_names
    assert any("Open Arabic LLM Leaderboard" in n for n in bench_names)

    snippet = sdc_t04_s01b_mod.inspect_hf_tokenizer_online_snippet()
    assert "AutoTokenizer.from_pretrained" in snippet
    assert "ALLaM" in snippet


def test_arabic_fertility_plot_renders_cleanly(
    sdc_t04_s01b_mod: Any, sdc_t04_s01b_report: Any, tmp_path: Path
) -> None:
    """Diagnostic 2-panel matplotlib plot renders and saves to PNG cleanly."""
    matplotlib.use("Agg")
    out_png = tmp_path / "t04_s01b_diagnostics.png"
    fig = sdc_t04_s01b_mod.plot_arabic_fertility_diagnostics(sdc_t04_s01b_report, out_path=out_png)
    plt.close(fig)
    assert out_png.is_file() and out_png.stat().st_size > 10_000
