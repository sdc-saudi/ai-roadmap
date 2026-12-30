"""Proof-of-Build acceptance tests for Track 03 / Station 18 (Checkpointing, FSDP2/3D Parallel & Scaling Laws)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt


def test_activation_checkpointing_gradient_parity_and_memory_savings(sdc_t03_s18_report: Any) -> None:
    """Non-reentrant activation checkpointing matches standard gradients (< 1e-5) and slashes O(L) VRAM."""
    ck = sdc_t03_s18_report.checkpointing
    assert ck.num_blocks == 8
    assert ck.parity_passed is True
    assert ck.loss_abs_diff < 1e-6
    assert ck.max_grad_abs_diff < 1e-5
    assert abs(ck.recompute_flop_multiplier - 4.0 / 3.0) < 1e-3
    # At L=80 layers, full checkpointing reduces activation VRAM by > 20x vs standard backprop
    assert ck.standard_act_gib_by_depth[-1] > ck.full_ckpt_act_gib_by_depth[-1] * 20.0
    assert ck.full_ckpt_act_gib_by_depth[-1] < ck.sqrt_ckpt_act_gib_by_depth[-1] < ck.standard_act_gib_by_depth[-1]


def test_binary_gib_3d_parallel_memory_and_pp_bubble(sdc_t03_s18_report: Any) -> None:
    """Exact binary GiB (2^30) memory strictly decreases across DDP -> ZeRO -> FSDP2 -> 3D Parallel."""
    p7 = sdc_t03_s18_report.plans_7b
    assert p7[3].total_gib < p7[2].total_gib < p7[1].total_gib < p7[0].total_gib
    # 7B * 16 bytes / 2^30 = 104.31 GiB model state alone -> DDP exceeds H100 80 GiB, FSDP2 fits easily
    assert p7[0].fits_h100_80gib is False
    assert p7[3].fits_h100_80gib is True

    p70 = {row.label: row for row in sdc_t03_s18_report.plans_70b}
    assert p70["DDP (ZeRO-0)"].fits_b200_192gib is False
    assert p70["FSDP2 (8x)"].fits_h100_80gib is False
    assert p70["FSDP2 (8x)"].fits_b200_192gib is True
    assert p70["FSDP2 (32x)"].fits_h100_80gib is True
    p3d = p70["3D: FSDP2+TP8+PP4 (64x)"]
    assert p3d.fits_h100_80gib is True
    # 1F1B bubble fraction = (4-1)/(4-1+16) = 3/19 = 0.1579
    assert abs(p3d.pp_bubble_fraction - (3.0 / 19.0)) < 1e-3


def test_modern_nvlink_interconnect_allreduce_scaling_efficiency(sdc_t03_s18_report: Any) -> None:
    """B200 (1800 GB/s) and H100 (900 GB/s) NVLink sustain high scaling efficiency vs 100GbE bottleneck."""
    by_ic = {row.interconnect: row for row in sdc_t03_s18_report.interconnects_7b}
    b200 = by_ic["B200 NVLink 5 (1800 GB/s bi)"]
    h100 = by_ic["H100 NVLink 4 (900 GB/s bi)"]
    eth = by_ic["100GbE Ethernet (100 Gbps)"]
    assert b200.allreduce_ms < h100.allreduce_ms < eth.allreduce_ms
    assert h100.scaling_efficiency >= 0.75
    assert b200.scaling_efficiency >= 0.85
    assert eth.scaling_efficiency < 0.15


def test_chinchilla_vs_inference_optimal_overtraining_tco(sdc_t03_s18_report: Any) -> None:
    """At high serving volume, over-training D >> 20N achieves iso-loss at much lower total TCO than Chinchilla."""
    sl = sdc_t03_s18_report.scaling_laws
    # Chinchilla D/N == 20
    assert abs((sl.chinchilla_tokens_b / sl.chinchilla_params_b) - 20.0) < 0.2
    # Inference-optimal over-training uses a smaller model trained on D/N > 20 and saves > 35% total FLOP TCO
    assert sl.best_overtrained_ratio > 20.0
    assert sl.best_overtrained_params_b < sl.chinchilla_params_b
    assert sl.best_overtrained_tco_e23 < sl.chinchilla_tco_e23
    assert sl.tco_savings_pct >= 35.0


def test_training_at_scale_png_export(sdc_t03_s18_mod: Any, sdc_t03_s18_report: Any, tmp_path: Path) -> None:
    """Diagnostic 3-panel training-at-scale plot writes a valid PNG artifact."""
    out_png = tmp_path / "training_at_scale.png"
    fig = sdc_t03_s18_mod.plot_training_at_scale(sdc_t03_s18_report, out_path=out_png)
    plt.close(fig)
    assert out_png.is_file()
    assert out_png.read_bytes()[:4] == b"\x89PNG"
