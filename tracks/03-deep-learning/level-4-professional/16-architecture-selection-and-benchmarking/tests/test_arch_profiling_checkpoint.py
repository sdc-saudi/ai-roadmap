"""Proof-of-Build acceptance tests for Track 03 / Station 16 (MoE, Roofline, torch.profiler & Dynamo)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt


def test_moe_aux_loss_cures_expert_collapse_with_sparse_active_params(sdc_t03_s16_report: Any) -> None:
    """Switch auxiliary load-balancing loss eliminates expert collapse while activating < 50% of MoE params."""
    m = sdc_t03_s16_report.moe_audit
    # Unregularized MoE suffers severe skew (top experts monopolize tokens -> low entropy)
    assert m.collapsed_norm_entropy < 0.72
    assert m.collapsed_max_share > 0.35
    # Auxiliary load-balancing loss restores near-uniform routing across all experts
    assert m.balanced_norm_entropy >= 0.90
    assert m.balanced_max_share <= 0.28
    assert m.balanced_norm_entropy > m.collapsed_norm_entropy + 0.20
    # Sparse activation and strong validation accuracy
    assert m.active_param_ratio < 0.50
    assert m.balanced_val_acc >= 0.85


def test_exact_transformer_activation_ram_scales_with_heads_and_seq_squared(sdc_t03_s16_report: Any) -> None:
    """Transformer activation RAM includes B*H*S^2 attention scores and SwiGLU intermediates."""
    s512 = sdc_t03_s16_report.act_ram_s512
    s2048 = sdc_t03_s16_report.act_ram_s2048
    # 4x sequence length -> 16x attention score memory (O(S^2))
    attn_ratio = s2048.attn_scores_mib_per_layer / s512.attn_scores_mib_per_layer
    assert abs(attn_ratio - 16.0) < 1e-3
    # 4x num_heads (H=32 vs H=8) -> 4x attention score memory (fixes legacy L41 omission of H)
    assert abs(sdc_t03_s16_report.act_ram_h8_vs_h32_ratio - 4.0) < 1e-3
    # SwiGLU MLP intermediates are explicitly positive and significant
    assert s2048.mlp_intermediates_mib_per_layer > 500.0
    assert s2048.total_act_gib > s512.total_act_gib * 6.0


def test_roofline_separates_memory_bound_and_compute_bound_ops(sdc_t03_s16_report: Any) -> None:
    """Roofline OI = FLOPs / Bytes classifies RMSNorm/SiLU/Decode as memory-bound and Prefill GEMM as compute-bound."""
    by_name = {op.name: op for op in sdc_t03_s16_report.roofline_ops}
    ridge = sdc_t03_s16_report.h100_ridge_point_flops_per_byte
    assert 250.0 < ridge < 350.0
    assert by_name["RMSNorm (Elementwise)"].regime == "memory-bound"
    assert by_name["SiLU*Up Gate (Elementwise)"].regime == "memory-bound"
    assert by_name["Decode MLP GEMV (B=1)"].regime == "memory-bound"
    assert by_name["Prefill MLP GEMM (B=16,S=2K)"].regime == "compute-bound"
    assert by_name["FlashAttn Prefill (S=4096)"].regime == "compute-bound"
    assert any(c.pareto_optimal for c in sdc_t03_s16_report.pareto_candidates)


def test_torch_profiler_and_dynamo_graph_break_audit(sdc_t03_s16_report: Any) -> None:
    """Real torch.profiler captures CPU ops and torch._dynamo.explain separates broken vs torch.where clean graph."""
    assert len(sdc_t03_s16_report.profiler_top_ops) >= 3
    assert sdc_t03_s16_report.profiler_top_ops[0].self_cpu_time_us > 0.0

    gb = sdc_t03_s16_report.graph_break_audit
    assert gb.broken_graph_break_count >= 1
    assert gb.broken_graph_count >= 2
    assert gb.clean_graph_break_count == 0
    assert gb.clean_graph_count == 1
    assert gb.output_max_abs_diff < 1e-6
    assert gb.eager_compiled_max_abs_diff < 1e-6


def test_arch_benchmark_png_export(sdc_t03_s16_mod: Any, sdc_t03_s16_report: Any, tmp_path: Path) -> None:
    """Diagnostic 3-panel figure writes a valid PNG artifact."""
    out_png = tmp_path / "arch_pareto_roofline.png"
    fig = sdc_t03_s16_mod.plot_arch_pareto_benchmark(sdc_t03_s16_report, out_path=out_png)
    plt.close(fig)
    assert out_png.is_file()
    assert out_png.read_bytes()[:4] == b"\x89PNG"
