"""Offline Proof-of-Build acceptance tests for Track 04 / Station 02 (Text Representations & Embeddings)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import torch

torch.set_num_threads(1)


def test_char_plus_word_tfidf_beats_word_only_on_arabic_morphology(sdc_t04_s02_report: Any) -> None:
    """Char(3-5)+Word TF-IDF significantly rescues Arabic morphological & dialectal test Macro-F1."""
    sc = sdc_t04_s02_report.sparse_comparison
    assert sc.char_word_macro_f1 > sc.word_only_macro_f1 + 0.25
    assert sc.char_word_macro_f1 >= 0.80
    assert sc.macro_f1_gain > 0.25


def test_monroe_log_odds_surfaces_interpretable_class_terms(sdc_t04_s02_report: Any) -> None:
    """Monroe Log-Odds with informative Dirichlet prior ranks positive discriminative terms per class."""
    terms = sdc_t04_s02_report.monroe_top_terms
    assert len(terms) == 12
    classes_seen = {t.class_name for t in terms}
    assert classes_seen == {"fintech_payments", "cloud_infra", "healthcare_clinic"}
    assert all(t.z_score > 0.5 for t in terms)
    assert all(t.count_in_class > t.count_in_other for t in terms)


def test_offline_bert_separates_arabic_homographs_unlike_static_embeddings(sdc_t04_s02_report: Any) -> None:
    """Static word_embeddings collapse Arabic homographs (cos==1.0); contextual BertModel separates senses."""
    cases = sdc_t04_s02_report.homograph_cases
    assert len(cases) == 2
    for case in cases:
        assert abs(case.static_cosine - 1.0) < 1e-5
        assert case.contextual_cosine < 0.90
        assert case.contextual_separation > 0.10


def test_attention_masked_mean_pooling_is_pad_invariant(sdc_t04_s02_report: Any) -> None:
    """Unmasked mean pooling drifts when <PAD> tokens are appended; attention-masked pooling is bit-invariant."""
    pa = sdc_t04_s02_report.pooling_pad_audit
    assert pa.pad_tokens_added == 12
    assert pa.unmasked_max_abs_diff > 0.05
    assert pa.masked_max_abs_diff < 1e-6
    assert pa.masked_cosine_to_unpadded > 0.999999
    assert pa.unmasked_cosine_to_unpadded < pa.masked_cosine_to_unpadded


def test_anisotropy_mean_centering_matryoshka_and_plot(
    sdc_t04_s02_mod: Any, sdc_t04_s02_report: Any, tmp_path: Path
) -> None:
    """Mean-centering collapses embedding anisotropy toward 0; Matryoshka dims [48, 24, 12] retain high correlation."""
    am = sdc_t04_s02_report.anisotropy_matryoshka
    assert am.raw_mean_pair_cosine > 0.50
    assert abs(am.centered_mean_pair_cosine) < 0.10
    assert am.anisotropy_reduction > 0.50
    assert am.matryoshka_dims == [48, 24, 12]
    assert am.matryoshka_pair_corr[0] == 1.0
    assert am.matryoshka_pair_corr[1] > 0.90

    matplotlib.use("Agg")
    out_png = tmp_path / "t04_s02_diagnostics.png"
    fig = sdc_t04_s02_mod.plot_representations_diagnostics(sdc_t04_s02_report, out_path=out_png)
    plt.close(fig)
    assert out_png.is_file() and out_png.stat().st_size > 10_000
