"""Proof-of-Build pytest checkpoint for Track 04 / Station 17 (Speculative Decoding, AWQ & KV-Cache)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt


def test_lossless_speculative_decoding_exact_greedy_and_stochastic_tvd(
    sdc_t04_s17_mod: Any,
    sdc_t04_s17_bundle: tuple[Any, dict[str, Any]],
) -> None:
    report, _ = sdc_t04_s17_bundle
    sp = report.speculative
    assert sp.greedy_exact_match_all_prompts is True
    assert sp.speculative_target_passes < sp.baseline_target_passes
    assert sp.target_pass_speedup >= 1.5
    assert 0.35 <= sp.empirical_acceptance_rate <= 1.0
    # Verify theoretical formula (1 - alpha^(gamma+1)) / (1 - alpha)
    expected_formula = sdc_t04_s17_mod.expected_tokens_per_target_pass(sp.empirical_acceptance_rate, sp.gamma)
    assert math.isclose(sp.theoretical_tokens_per_pass, expected_formula, rel_tol=1e-2)
    # Stochastic rejection sampling must match exact target distribution closely
    assert sp.stochastic_tvd_vs_target < 0.12
    assert len(report.gamma_sweep) == 5


def test_qwen2_groupwise_quantization_and_awq_salient_protection(
    sdc_t04_s17_bundle: tuple[Any, dict[str, Any]],
) -> None:
    report, _ = sdc_t04_s17_bundle
    by_scheme = {q.scheme: q for q in report.quantization}
    fp32 = by_scheme["FP32 (Ref)"]
    int8 = by_scheme["INT8 (Group)"]
    naive4 = by_scheme["Naive INT4 (Group)"]
    awq4 = by_scheme["AWQ INT4 (Salient)"]

    # Memory compression ordering
    assert int8.compression_vs_fp32 > fp32.compression_vs_fp32
    assert naive4.compression_vs_fp32 > int8.compression_vs_fp32 > 2.5
    assert awq4.compression_vs_fp32 > int8.compression_vs_fp32

    # Precision & AWQ salient-channel advantage over naive INT4 on real Qwen2 weights
    assert int8.mean_sqnr_db > naive4.mean_sqnr_db > 10.0
    assert int8.logit_cosine_sim > naive4.logit_cosine_sim
    assert awq4.activation_output_mse < naive4.activation_output_mse
    assert awq4.logit_cosine_sim >= naive4.logit_cosine_sim
    assert awq4.eval_bpb <= naive4.eval_bpb + 1e-4


def test_kv_cache_mha_gqa_mla_and_roofline_physics(
    sdc_t04_s17_mod: Any,
    sdc_t04_s17_bundle: tuple[Any, dict[str, Any]],
) -> None:
    report, _ = sdc_t04_s17_bundle
    kv = {r.label: r for r in report.kv_cache_rows}
    assert math.isclose(kv["GQA-8 FP16"].kv_gib, kv["MHA FP16"].kv_gib / 4.0, abs_tol=1e-3)
    assert math.isclose(kv["GQA-8 INT8"].kv_gib, kv["GQA-8 FP16"].kv_gib / 2.0, abs_tol=1e-3)
    assert kv["MLA FP16"].kv_gib < kv["GQA-8 FP16"].kv_gib

    # Roofline regimes: single-request decode is memory-bandwidth-bound; long prefill is compute-bound
    regimes = {r.phase: r for r in report.roofline}
    assert regimes["Decode (B=1)"].regime == "memory_bandwidth_bound"
    assert regimes["Prefill (S=1024, B=1)"].regime == "compute_bound"
    assert (
        regimes["Speculative Verify (gamma=4, B=8)"].arithmetic_intensity_flops_per_byte
        > regimes["Decode (B=8)"].arithmetic_intensity_flops_per_byte
    )


def test_paged_attention_fragmentation_and_diagnostic_plot(
    sdc_t04_s17_mod: Any,
    sdc_t04_s17_bundle: tuple[Any, dict[str, Any]],
    tmp_path: Path,
) -> None:
    report, _ = sdc_t04_s17_bundle
    pa = report.paged_attention
    assert pa.contiguous_waste_pct > 50.0
    assert pa.paged_waste_pct < 5.0
    assert pa.effective_batch_multiplier > 3.0

    out_png = tmp_path / "station_17_diag.png"
    fig = sdc_t04_s17_mod.plot_inference_diagnostics(report, out_path=out_png)
    plt.close(fig)
    assert out_png.is_file() and out_png.stat().st_size > 15_000
