"""Offline Proof-of-Build acceptance tests for Track 04 / Station 03 (NLP Tasks & Metrics)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt


def test_arabic_clitic_bleu_collapse_vs_chrf_pp_and_distinct_n(sdc_t04_s03_report: Any) -> None:
    """Whitespace SacreBLEU collapses on Arabic clitics while chrF++ (word_order=2) stays strong."""
    m = sdc_t04_s03_report.morphology_audit
    assert m.num_pairs >= 6
    assert m.clitic_bleu_score < 30.0
    assert m.clitic_chrf_pp_score > 60.0
    assert m.chrf_minus_bleu_gap > 35.0
    assert m.degenerate_distinct_2 < 0.30
    assert m.natural_distinct_2 > 0.85


def test_class_skew_exposes_macro_f1_vs_accuracy_illusion(sdc_t04_s03_report: Any) -> None:
    """When minority security_fraud class is completely missed, Accuracy stays high while Macro-F1 drops."""
    sk = sdc_t04_s03_report.skew_audit
    assert sk.accuracy >= 0.90
    assert sk.micro_f1 == sk.accuracy
    assert sk.minority_f1 == 0.0
    assert sk.macro_f1 < sk.accuracy - 0.15


def test_rapidfuzz_near_duplicate_leakage_inflates_macro_f1(sdc_t04_s03_report: Any) -> None:
    """Leaky random split passes near-duplicates across train/test and inflates Macro-F1 vs group split."""
    lk = sdc_t04_s03_report.leakage_audit
    assert lk.leaky_near_dup_count > 0
    assert lk.leaky_near_dup_rate >= 0.50
    assert lk.dedup_near_dup_count == 0
    assert lk.leaky_macro_f1 > lk.honest_macro_f1 + 0.15
    assert lk.macro_f1_inflation > 0.15


def test_checklist_behavioral_negation_and_dialect_slicing(sdc_t04_s03_report: Any) -> None:
    """Naive MSA unigram fails Arabic/English negation & Saudi/Gulf dialect; robust model recovers."""
    ck = sdc_t04_s03_report.checklist_audit
    assert ck.naive_negation_pass_rate <= 0.50
    assert ck.robust_negation_pass_rate >= 0.83
    assert ck.robust_negation_pass_rate > ck.naive_negation_pass_rate + 0.30
    assert ck.naive_msa_vs_dialect_gap >= 0.25
    assert ck.robust_msa_vs_dialect_gap <= 0.20


def test_bpb_tokenizer_fairness_and_diagnostic_plot(
    sdc_t04_s03_mod: Any, sdc_t04_s03_report: Any, tmp_path: Path
) -> None:
    """Same total NLL yields wildly different token PPLs across tokenizers, yet identical BPB."""
    bp = sdc_t04_s03_report.bpb_and_judge_preview
    assert bp.coarse_token_ppl > bp.fine_token_ppl * 5.0
    assert abs(bp.coarse_bpb - bp.fine_bpb) < 1e-6
    assert bp.judge_position_swap_inconsistency_rate > 0.0

    # Pydantic round-trip serialization check
    payload = sdc_t04_s03_report.model_dump_json()
    reloaded = sdc_t04_s03_mod.NLPMetricsLabReport.model_validate_json(payload)
    assert reloaded.morphology_audit.chrf_minus_bleu_gap == sdc_t04_s03_report.morphology_audit.chrf_minus_bleu_gap

    matplotlib.use("Agg")
    out_png = tmp_path / "t04_s03_diagnostics.png"
    fig = sdc_t04_s03_mod.plot_nlp_metrics_diagnostics(sdc_t04_s03_report, out_path=out_png)
    plt.close(fig)
    assert out_png.is_file() and out_png.stat().st_size > 10_000
