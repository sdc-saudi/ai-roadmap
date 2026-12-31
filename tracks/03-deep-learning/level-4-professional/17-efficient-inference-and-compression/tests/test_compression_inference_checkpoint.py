"""Proof-of-Build acceptance tests for Track 03 / Station 17 (PTQ/QAT, Pruning & ONNX Runtime)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt


def test_per_channel_and_blockwise_isolate_outlier_channels(sdc_t03_s17_report: Any) -> None:
    """Per-channel INT8, blockwise NF4, and FP8 crush outlier-channel quantization error vs per-tensor INT8."""
    by_scheme = {m.scheme: m for m in sdc_t03_s17_report.outlier_quant_metrics}
    pt_sym = by_scheme["Per-Tensor INT8 (Sym)"]
    pc_int8 = by_scheme["Per-Channel INT8"]
    nf4 = by_scheme["Blockwise NF4 (4-bit)"]
    fp8 = by_scheme["Simulated FP8 E4M3"]

    assert sdc_t03_s17_report.per_channel_vs_per_tensor_mse_ratio >= 50.0
    assert pc_int8.normal_channels_sqnr_db > pt_sym.normal_channels_sqnr_db + 20.0
    assert nf4.normal_channels_mse < pt_sym.normal_channels_mse
    assert fp8.normal_channels_sqnr_db > pt_sym.normal_channels_sqnr_db + 10.0


def test_qat_ste_recovers_accuracy_over_naive_int4_ptq(sdc_t03_s17_report: Any) -> None:
    """Quantization-Aware Training via STE recovers accuracy lost under naive per-tensor INT4 PTQ."""
    q = sdc_t03_s17_report.qat_audit
    assert q.fp32_val_acc >= 0.90
    assert q.ptq_int8_per_channel_val_acc >= 0.90
    assert q.ptq_int4_per_tensor_val_acc < q.fp32_val_acc - 0.15
    assert q.qat_int4_ste_val_acc >= 0.90
    assert q.qat_recovery_gain >= 0.20


def test_structured_pruning_shrinks_real_params_and_flops_unlike_unstructured_mask(sdc_t03_s17_report: Any) -> None:
    """Unstructured mask keeps dense shape unchanged, while structured pruning physically reduces params & FLOPs."""
    p = sdc_t03_s17_report.pruning_audit
    assert p.unstructured_zero_fraction >= 0.49
    assert p.unstructured_physical_params == p.original_params
    assert p.unstructured_dense_flops == p.original_dense_flops

    assert p.structured_physical_params < p.original_params
    assert p.structured_param_reduction_pct >= 45.0
    assert p.structured_flop_reduction_pct >= 45.0
    assert p.structured_val_acc >= 0.85


def test_onnx_export_runtime_parity_and_kv_cache_gqa_sizing(sdc_t03_s17_report: Any) -> None:
    """ONNX Runtime CPU inference matches PyTorch (< 1e-4) and GQA/FP8 slash binary GiB KV-Cache."""
    o = sdc_t03_s17_report.onnx_audit
    assert o.parity_passed is True
    assert o.max_abs_diff < 1e-4
    assert o.onnx_size_kb > 0.5

    kv = sdc_t03_s17_report.kv_cache_audit
    assert abs(kv.mha_to_gqa_ratio - 4.0) < 0.01
    assert abs(kv.mha_to_gqa_fp8_ratio - 8.0) < 0.01


def test_compression_lab_png_export(sdc_t03_s17_mod: Any, sdc_t03_s17_report: Any, tmp_path: Path) -> None:
    """Diagnostic 3-panel compression plot writes a valid PNG artifact."""
    out_png = tmp_path / "compression_inference.png"
    fig = sdc_t03_s17_mod.plot_quantization_and_pruning(sdc_t03_s17_report, out_path=out_png)
    plt.close(fig)
    assert out_png.is_file()
    assert out_png.read_bytes()[:4] == b"\x89PNG"
