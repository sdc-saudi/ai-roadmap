"""Offline Proof-of-Build acceptance tests for Track 04 / Station 04 (Causal LM & Decoding)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import pytest
import torch

torch.set_num_threads(1)


def test_causal_shift_loss_parity_and_kv_cache_exactness(sdc_t04_s04_report: Any) -> None:
    """Manual causal shift loss matches HF Qwen2 loss; KV-cache incremental decoding matches full forward."""
    sc = sdc_t04_s04_report.shift_and_cache
    assert sc.final_loss < sc.initial_loss - 1.0
    assert sc.shift_loss_abs_diff < 1e-5
    assert sc.kv_cache_max_abs_diff < 1e-5
    assert sc.padded_waste_ratio > 0.10
    assert sc.packed_waste_ratio == 0.0


def test_bpb_tokenizer_fairness_vs_misleading_subword_ppl(sdc_t04_s04_report: Any) -> None:
    """Smaller BPE vocabulary produces more tokens and artificially lower PPL for equal NLL, while BPB stays fair."""
    bp = sdc_t04_s04_report.bpb_audit
    assert bp.small_vocab.eval_token_count > bp.large_vocab.eval_token_count
    assert bp.small_vocab.eval_utf8_bytes == bp.large_vocab.eval_utf8_bytes
    assert bp.same_nll_large_tok_ppl > bp.same_nll_small_tok_ppl * 1.5
    assert bp.same_nll_bpb_abs_diff < 1e-9
    assert bp.small_vocab.bits_per_byte > 0.0
    assert bp.large_vocab.bits_per_byte > 0.0


def test_decoding_temperature_min_p_beam_and_repetition_penalty(
    sdc_t04_s04_mod: Any, sdc_t04_s04_report: Any
) -> None:
    """Verify monotonic temperature entropy, Min-p tail trimming vs Top-p, Beam search & repetition penalty."""
    dec = sdc_t04_s04_report.decoding_audit
    # Entropy increases strictly with temperature
    for e_lo, e_hi in zip(dec.temperature_entropies[:-1], dec.temperature_entropies[1:], strict=True):
        assert e_hi > e_lo

    # Under confident (peaked) logits at T=1.4, Min-p trims noisy tail tokens strictly more tightly than Top-p
    assert dec.peaked_min_p_kept < dec.peaked_top_p_kept
    # Under uncertain (flat) logits, Min-p dynamically expands its candidate pool compared to peaked context
    assert dec.flat_min_p_kept > dec.peaked_min_p_kept
    assert dec.top_k_kept == 12

    # Beam search finds sequence with log-probability >= greedy
    assert dec.beam_seq_logprob >= dec.greedy_seq_logprob - 1e-4

    # Repetition penalty strictly reduces probability of repeated top token
    assert dec.rep_penalty_prob_after < dec.rep_penalty_prob_before

    # Guardrail: temperature <= 0 raises ValueError
    with pytest.raises(ValueError):
        sdc_t04_s04_mod.apply_temperature_logits(torch.tensor([1.0, 2.0]), temperature=0.0)


def test_pydantic_roundtrip_and_diagnostic_plot(
    sdc_t04_s04_mod: Any, sdc_t04_s04_report: Any, tmp_path: Path
) -> None:
    """Report serializes cleanly via Pydantic v2 and writes a valid multi-panel PNG chart."""
    payload = sdc_t04_s04_report.model_dump_json()
    reloaded = sdc_t04_s04_mod.CausalLMLabReport.model_validate_json(payload)
    assert reloaded.shift_and_cache.kv_cache_max_abs_diff == sdc_t04_s04_report.shift_and_cache.kv_cache_max_abs_diff

    matplotlib.use("Agg")
    out_png = tmp_path / "t04_s04_diagnostics.png"
    fig = sdc_t04_s04_mod.plot_causal_lm_diagnostics(sdc_t04_s04_report, out_path=out_png)
    plt.close(fig)
    assert out_png.is_file() and out_png.stat().st_size > 10_000
