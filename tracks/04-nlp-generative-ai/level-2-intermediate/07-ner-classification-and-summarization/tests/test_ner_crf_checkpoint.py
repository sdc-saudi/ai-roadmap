"""Proof-of-Build checkpoint tests for Track 04 / Station 07 (Subword -100 Alignment & Linear-Chain CRF)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import torch


def test_subword_minus_100_alignment_on_arabic_entities(
    sdc_t04_s07_lab_bundle: tuple[Any, dict[str, Any]],
) -> None:
    report, _ = sdc_t04_s07_lab_bundle
    demo = report.subword_demo
    assert demo.has_split_word is True
    # Special tokens [CLS] and [SEP] must be -100
    assert demo.aligned_label_ids[0] == -100
    assert demo.aligned_label_ids[-1] == -100
    # Exactly one active (non -100) label per word
    active_labels = [lbl for lbl in demo.aligned_label_ids if lbl != -100]
    assert len(active_labels) == len(demo.words)
    # Continuation subwords must all map to -100
    assert demo.num_ignored_positions >= 3


def test_linear_chain_crf_forward_and_viterbi_match_bruteforce(
    sdc_t04_s07_lab_bundle: tuple[Any, dict[str, Any]],
) -> None:
    report, _ = sdc_t04_s07_lab_bundle
    assert report.crf_log_partition_bruteforce_diff < 1e-4
    assert report.crf_viterbi_bruteforce_score_diff < 1e-4


def test_crf_blocks_100_percent_of_illegal_bio_transitions(
    sdc_t04_s07_mod: Any,
    sdc_t04_s07_lab_bundle: tuple[Any, dict[str, Any]],
) -> None:
    report, _ = sdc_t04_s07_lab_bundle
    assert report.unconstrained_illegal_transitions >= 5
    assert report.crf_illegal_transitions == 0
    assert report.illegal_transition_block_rate == 100.0

    # Adversarial direct test: force emissions strongly toward illegal sequence [I-ORG, I-LOC, I-PER]
    crf = sdc_t04_s07_mod.LinearChainCRF(num_tags=len(sdc_t04_s07_mod.BIO_LABELS), enforce_bio_constraints=True)
    emits = torch.full((1, 4, len(sdc_t04_s07_mod.BIO_LABELS)), -1.0)
    emits[0, 0, sdc_t04_s07_mod.LABEL2ID["I-ORG"]] = 8.0
    emits[0, 1, sdc_t04_s07_mod.LABEL2ID["O"]] = 5.0
    emits[0, 2, sdc_t04_s07_mod.LABEL2ID["I-LOC"]] = 8.0
    emits[0, 3, sdc_t04_s07_mod.LABEL2ID["I-PER"]] = 8.0
    mask = torch.ones((1, 4), dtype=torch.bool)

    paths, _ = crf.viterbi_decode(emits, mask)
    decoded_tags = [sdc_t04_s07_mod.ID2LABEL[i] for i in paths[0]]
    assert sdc_t04_s07_mod.count_illegal_bio_transitions([decoded_tags]) == 0


def test_metric_trap_and_bert_crf_training_convergence(
    sdc_t04_s07_lab_bundle: tuple[Any, dict[str, Any]],
) -> None:
    report, _ = sdc_t04_s07_lab_bundle
    # Metric trap: >80% Token Accuracy yet 0.0% Strict Entity Span F1
    assert report.metric_trap.token_accuracy > 0.80
    assert report.metric_trap.strict_span_f1 == 0.0
    assert report.metric_trap.exact_matches == 0

    # Joint BERT+CRF training must reduce CRF NLL loss substantially and achieve high strict Span F1
    assert report.final_crf_loss < report.initial_crf_loss * 0.35
    assert report.trained_crf_strict_span_f1 >= 0.85


def test_ner_crf_diagnostic_plot_saved(
    sdc_t04_s07_mod: Any,
    sdc_t04_s07_lab_bundle: tuple[Any, dict[str, Any]],
    tmp_path: Path,
) -> None:
    report, artifacts = sdc_t04_s07_lab_bundle
    png_path = tmp_path / "s07_diag.png"
    fig = sdc_t04_s07_mod.plot_ner_crf_diagnostics(report, artifacts, out_path=png_path)
    plt.close(fig)
    assert png_path.is_file() and png_path.stat().st_size > 5_000
