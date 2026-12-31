"""Proof-of-Build checkpoint tests for Track 04 / Station 12b (RoPE/YaRN, NIAH, ColBERT MaxSim & TCO)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import torch


def test_rope_yarn_frequency_ramp_and_local_resolution(
    sdc_t04_s12b_mod: Any,
    sdc_t04_s12b_lab_bundle: tuple[Any, dict[str, Any]],
) -> None:
    """YaRN preserves local RoPE resolution far better than PI and stabilizes extended-context entropy."""
    report, artifacts = sdc_t04_s12b_lab_bundle
    by_name = {r.strategy: r for r in report.rope_strategies}

    std_r = by_name["Standard RoPE (No Scaling)"]
    pi_r = by_name["Position Interpolation (PI)"]
    ntk_r = by_name["NTK-Aware Scaling"]
    yarn_r = by_name["YaRN (Band Ramp + Temp)"]

    # PI collapses local delta-1 separation toward cosine ~1.0; YaRN & NTK preserve sharp local separation
    assert abs(yarn_r.local_delta1_cosine - std_r.local_delta1_cosine) < abs(
        pi_r.local_delta1_cosine - std_r.local_delta1_cosine
    )
    assert abs(ntk_r.local_delta1_cosine - std_r.local_delta1_cosine) < abs(
        pi_r.local_delta1_cosine - std_r.local_delta1_cosine
    )

    # YaRN temperature scale matches (0.1 * ln(8) + 1)^2
    expected_mscale = 0.1 * math.log(8.0) + 1.0
    assert math.isclose(yarn_r.attn_temperature_scale, round(expected_mscale**2, 4), abs_tol=1e-3)

    # Standard RoPE suffers worst entropy drift beyond training context
    assert std_r.entropy_drift_vs_in_domain > yarn_r.entropy_drift_vs_in_domain
    assert report.hf_qwen2_yarn_forward_ok is True
    assert report.hf_qwen2_yarn_seq_len == 160

    # Verify high-frequency dimensions are preserved while low-frequency dimensions are scaled in YaRN
    theta_std = artifacts["theta_std"]
    theta_yarn = artifacts["theta_yarn"]
    assert math.isclose(float(theta_yarn[0]), float(theta_std[0]), rel_tol=1e-5)
    assert float(theta_yarn[-1]) < float(theta_std[-1]) * 0.2


def test_bilingual_niah_lost_in_the_middle_and_recovery(
    sdc_t04_s12b_lab_bundle: tuple[Any, dict[str, Any]],
) -> None:
    """Bilingual NIAH exhibits a clear U-shaped middle dip that YaRN + Edges-First recovers."""
    report, _ = sdc_t04_s12b_lab_bundle
    curve = report.niah_curve

    assert len(curve) == 5
    # Edges (0.05 and 0.95) outperform middle (0.50) by > 0.25 under baseline
    assert curve[0].baseline_recall > curve[2].baseline_recall + 0.25
    assert curve[-1].baseline_recall > curve[2].baseline_recall + 0.25
    assert report.niah_middle_dip >= 0.25
    assert report.niah_recovery_gain_at_middle >= 0.25
    assert curve[2].yarn_edges_recall >= 0.84


def test_colbert_maxsim_outperforms_single_vector_dense_on_multihop(
    sdc_t04_s12b_mod: Any,
    sdc_t04_s12b_lab_bundle: tuple[Any, dict[str, Any]],
) -> None:
    """Exact PyTorch ColBERT MaxSim beats mean-pooled single-vector dense retrieval on Arabic multi-hop."""
    report, _ = sdc_t04_s12b_lab_bundle
    cb = report.colbert_vs_dense

    assert cb.num_queries == 6
    assert cb.num_passages == 6
    assert cb.colbert_maxsim_mrr > cb.dense_mrr
    assert cb.colbert_maxsim_mrr >= 0.95
    assert cb.colbert_maxsim_recall_at_1 >= cb.dense_recall_at_1
    assert cb.maxsim_mrr_gain > 0.0

    # Unit check exact MaxSim formula on orthogonal basis vectors
    q = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    d_exact = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    d_partial = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    assert math.isclose(sdc_t04_s12b_mod.colbert_maxsim_score(q, d_exact), 2.0, abs_tol=1e-6)
    assert math.isclose(sdc_t04_s12b_mod.colbert_maxsim_score(q, d_partial), 1.0, abs_tol=1e-6)


def test_kv_prefix_cache_vs_hybrid_rag_tco_and_ttft_breakeven(
    sdc_t04_s12b_lab_bundle: tuple[Any, dict[str, Any]],
) -> None:
    """KV Prefix-Cache wins at small corpus volumes, Hybrid RAG wins at large volumes, with clear break-even."""
    report, _ = sdc_t04_s12b_lab_bundle
    sweep = report.tco_sweep

    assert len(sweep) == 6
    # Small corpus (10K): KV Prefix-Cache cheaper than Hybrid RAG
    assert sweep[0].recommended_architecture == "KV_PREFIX_CACHE"
    assert sweep[0].kv_cache_cost_per_1k_usd < sweep[0].hybrid_rag_cost_per_1k_usd
    # Large corpus (400K): Hybrid RAG dramatically cheaper than KV Prefix-Cache
    assert sweep[-1].recommended_architecture == "HYBRID_RAG_COLBERT"
    assert sweep[-1].hybrid_rag_cost_per_1k_usd < sweep[-1].kv_cache_cost_per_1k_usd
    # Break-even sits cleanly between 15K and 150K tokens
    assert 15_000 <= report.breakeven_corpus_tokens <= 150_000
    # Cached TTFT is strictly lower than uncached TTFT on high hit rate
    for row in sweep:
        assert row.effective_cache_hit_rate > 0.90
        assert row.cached_kv_ttft_ms < row.uncached_ttft_ms


def test_diagnostic_plot_renders_nonempty_png(
    sdc_t04_s12b_mod: Any,
    sdc_t04_s12b_lab_bundle: tuple[Any, dict[str, Any]],
    tmp_path: Path,
) -> None:
    """3-panel diagnostic figure exports a valid non-empty PNG offline."""
    matplotlib.use("Agg")
    report, artifacts = sdc_t04_s12b_lab_bundle
    out_png = tmp_path / "station12b_diag.png"
    fig = sdc_t04_s12b_mod.plot_long_context_diagnostics(report, artifacts, out_path=out_png)
    plt.close(fig)
    assert out_png.is_file() and out_png.stat().st_size > 15_000
