"""Proof-of-Build checkpoint tests for Track 04 / Station 08 (FSM LogitsProcessor & Pydantic v2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pytest
import torch
from pydantic import ValidationError


def test_fsm_guarantees_100_percent_pydantic_v2_compliance_vs_unconstrained(
    sdc_t04_s08_lab_bundle: tuple[Any, dict[str, Any]],
) -> None:
    report, _ = sdc_t04_s08_lab_bundle
    assert report.unconstrained_greedy_valid_rate == 0.0
    assert report.unconstrained_min_p_valid_rate == 0.0
    assert report.fsm_greedy_valid_rate == 1.0
    assert report.fsm_min_p_valid_rate == 1.0
    assert 0.0 <= report.sample_fsm_parsed.confidence <= 1.0


def test_pydantic_v2_extra_forbid_rejects_unexpected_keys(sdc_t04_s08_mod: Any) -> None:
    bad_payload = {
        "intent": "rag_query",
        "language": "ar",
        "priority": "high",
        "confidence": 0.92,
        "department": "منصة_الذكاء",
        "hallucinated_extra_field": "should_fail",
    }
    with pytest.raises(ValidationError):
        sdc_t04_s08_mod.EnterpriseTicketExtraction.model_validate(bad_payload)


def test_kv_cache_parity_and_exact_probability_redistribution(
    sdc_t04_s08_lab_bundle: tuple[Any, dict[str, Any]],
) -> None:
    report, _ = sdc_t04_s08_lab_bundle
    # Incremental KV-Cache with FSM masking matches full forward pass numerically
    assert report.kv_cache_parity_max_diff < 1e-4
    # Before FSM masking, significant probability leaks to non-schema tokens; after FSM, strictly 0.0
    assert report.disallowed_prob_mass_before_fsm > 0.50
    assert report.disallowed_prob_mass_after_fsm == 0.0
    assert abs(report.allowed_prob_sum_after_fsm - 1.0) < 1e-5


def test_precompiled_bitmask_beats_naive_per_step_regex_scan(
    sdc_t04_s08_lab_bundle: tuple[Any, dict[str, Any]],
) -> None:
    report, _ = sdc_t04_s08_lab_bundle
    assert len(report.latency_curve) == 4
    for pt in report.latency_curve:
        assert pt.precompiled_us_per_step < pt.naive_regex_us_per_step
        assert pt.speedup_x > 2.0
    assert report.max_vocab_speedup_x > 5.0


def test_min_p_logits_processor_truncates_tail_safely(sdc_t04_s08_mod: Any) -> None:
    proc = sdc_t04_s08_mod.MinPLogitsProcessor(min_p=0.15, temperature=1.0)
    scores = torch.tensor([[4.0, 2.5, 0.0, -3.0, -6.0]])
    dummy_ids = torch.tensor([[1, 2]])
    out = proc(dummy_ids, scores)
    finite_count = int(torch.isfinite(out).sum().item())
    assert 1 <= finite_count <= 2
    assert torch.isfinite(out[0, 0])


def test_constrained_decoding_diagnostic_plot_saved(
    sdc_t04_s08_mod: Any,
    sdc_t04_s08_lab_bundle: tuple[Any, dict[str, Any]],
    tmp_path: Path,
) -> None:
    report, artifacts = sdc_t04_s08_lab_bundle
    png_path = tmp_path / "s08_diag.png"
    fig = sdc_t04_s08_mod.plot_constrained_decoding_diagnostics(report, artifacts, out_path=png_path)
    plt.close(fig)
    assert png_path.is_file() and png_path.stat().st_size > 5_000
