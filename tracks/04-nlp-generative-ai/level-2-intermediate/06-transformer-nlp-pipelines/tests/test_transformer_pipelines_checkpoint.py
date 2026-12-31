"""Proof-of-Build checkpoint tests for Track 04 / Station 06 (Transformer NLP Pipelines)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch


def test_mlm_bidirectional_context_and_padding_mask_invariance(
    sdc_t04_s06_lab_bundle: tuple[Any, dict[str, Any]],
) -> None:
    report, _ = sdc_t04_s06_lab_bundle
    assert report.vocab_actual_size >= 100
    assert report.mlm_loss > 0.0
    # Bidirectional encoder MUST change [MASK] hidden state when right-side context changes
    assert report.bidirectional_right_context_delta > 1e-4
    # Proper Padding Mask makes trailing [PAD] tokens strictly invariant; omitting it leaks drift
    assert report.padding_mask_invariance_diff < 1e-5
    assert report.unmasked_padding_drift > 1e-3


def test_extractive_qa_impossible_span_masking_bilingual(
    sdc_t04_s06_lab_bundle: tuple[Any, dict[str, Any]],
) -> None:
    report, artifacts = sdc_t04_s06_lab_bundle

    for qa in (report.qa_arabic, report.qa_english):
        assert qa.unmasked_is_valid is False
        assert "leaked_outside_context" in qa.unmasked_failure_reason or (
            "inverted_span_end_lt_start" in qa.unmasked_failure_reason
        )
        assert qa.masked_start_idx <= qa.masked_end_idx
        assert qa.exact_match is True
        assert qa.masked_answer_text == qa.expected_answer
        assert qa.masked_joint_logprob <= 0.0

    # Lower triangle (e < s) in joint span matrix must be strictly -inf
    mat = artifacts["qa_en_joint_matrix"]
    tril_rows, tril_cols = np.tril_indices(mat.shape[0], k=-1)
    assert np.all(np.isneginf(mat[tril_rows, tril_cols]))


def test_decode_qa_span_enforces_max_answer_len_and_order(sdc_t04_s06_mod: Any) -> None:
    # Context tokens at indices 3..7, query/special at 0..2 and 8
    context_mask = [0, 0, 0, 1, 1, 1, 1, 1, 0]
    offsets = [(0, 0), (0, 0), (0, 0), (0, 4), (5, 9), (10, 15), (16, 20), (21, 26), (0, 0)]
    context_text = "word1 word2 word3 word4 word5"
    start_logits = torch.tensor([0.0, 9.0, 0.0, 4.0, 1.0, 0.0, 0.0, 8.0, 0.0])
    end_logits = torch.tensor([9.5, 0.0, 0.0, 0.0, 3.8, 0.0, 0.0, 5.0, 0.0])

    decoded, _ = sdc_t04_s06_mod.decode_qa_span(
        start_logits=start_logits,
        end_logits=end_logits,
        context_mask=context_mask,
        offsets=offsets,
        context_text=context_text,
        max_answer_len=2,
    )
    assert decoded["unmasked_is_valid"] is False
    assert decoded["masked_start_idx"] <= decoded["masked_end_idx"]
    assert decoded["masked_end_idx"] - decoded["masked_start_idx"] + 1 <= 2
    assert context_mask[decoded["masked_start_idx"]] == 1
    assert context_mask[decoded["masked_end_idx"]] == 1


def test_dynamic_bucketing_slashes_pad_waste_with_exact_outputs(
    sdc_t04_s06_lab_bundle: tuple[Any, dict[str, Any]],
) -> None:
    report, _ = sdc_t04_s06_lab_bundle
    b = report.bucketing
    assert b.naive_fixed_pad_ratio > 0.35
    assert b.bucketed_pad_ratio < b.naive_fixed_pad_ratio * 0.45
    assert b.unpadded_pad_ratio == 0.0
    assert b.bucketed_attn_flops_proxy < b.naive_attn_flops_proxy
    assert b.flops_reduction_pct >= 30.0
    assert b.naive_latency_ms > 0.0 and b.bucketed_latency_ms > 0.0
    # Unsorting length-sorted buckets must reproduce naive batched logits exactly
    assert b.output_max_abs_diff < 1e-4


def test_modernbert_framing_and_diagnostic_plot(
    sdc_t04_s06_mod: Any,
    sdc_t04_s06_lab_bundle: tuple[Any, dict[str, Any]],
    tmp_path: Path,
) -> None:
    report, artifacts = sdc_t04_s06_lab_bundle
    assert report.modernbert_long_ctx_flop_ratio > 2.0
    assert len(report.architecture_comparison) == 4
    assert report.bi_encoder_relevant_cos > report.bi_encoder_irrelevant_cos

    png_path = tmp_path / "s06_diag.png"
    fig = sdc_t04_s06_mod.plot_transformer_pipeline_diagnostics(report, artifacts, out_path=png_path)
    plt.close(fig)
    assert png_path.is_file() and png_path.stat().st_size > 5_000
