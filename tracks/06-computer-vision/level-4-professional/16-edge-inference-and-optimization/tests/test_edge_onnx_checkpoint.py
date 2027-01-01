"""Proof-of-build checkpoint tests for Track 06 / Station 16 (Edge ONNX, INT8 & Skew Parity)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import torch

cv2.setNumThreads(1)
torch.set_num_threads(1)


def test_depthwise_separable_cost_and_real_onnx_fp32_vs_int8_quantization(
    sdc_t06_s16_report: dict[str, Any],
) -> None:
    """Verify MACs efficiency math and real ONNX Runtime FP32 vs INT8 dynamic quantization."""
    arch = sdc_t06_s16_report["architecture_cost"]
    assert arch["compute_reduction_x"] >= 7.5
    assert arch["dw_sep_macs"] < arch["std_macs"] / 7.5

    q = sdc_t06_s16_report["onnx_quantization"]
    assert q["fp32_bytes"] > 100_000
    assert q["int8_bytes"] < q["fp32_bytes"] * 0.55
    assert q["size_reduction_x"] >= 2.0
    assert q["export_max_abs_diff"] < 1e-4
    assert q["int8_cosine_similarity"] >= 0.995
    assert q["fp32_acc"] >= 0.90
    assert q["int8_acc"] >= 0.90
    assert q["acc_delta"] <= 0.05
    # Generous upper bound to prevent cross-CPU parallel-load flake
    assert 0.0 < q["fp32_latency_ms"] < 5000.0
    assert 0.0 < q["int8_latency_ms"] < 5000.0


def test_training_serving_preprocessing_skew_and_baked_onnx_parity(
    sdc_t06_s16_report: dict[str, Any],
) -> None:
    """Verify BGR channel swap & unscaled uint8 degrade serving while baked ONNX achieves <1e-4 parity."""
    skew = sdc_t06_s16_report["preprocessing_skew"]
    assert skew["clean_rgb_acc"] >= 0.90
    assert skew["bgr_accuracy_drop"] >= 0.25
    assert skew["unscaled_logit_mae"] > 0.5
    assert skew["resize_pixel_mae"] > 2.0

    # Baked end-to-end ONNX graph accepts raw uint8 RGB directly with exact PyTorch parity
    assert skew["baked_onnx_acc"] >= 0.90
    assert skew["baked_max_abs_diff"] < 1e-4


def test_diagnostic_figure_export_produces_valid_png(
    sdc_t06_s16_mod: Any,
    sdc_t06_s16_report: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Verify 3-panel diagnostic figure exports a valid PNG without re-running full training."""
    out_png = tmp_path / "s16_edge_onnx.png"
    fig = sdc_t06_s16_mod.render_diagnostic_figure(sdc_t06_s16_report, out_path=out_png)
    plt.close(fig)
    raw = out_png.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(raw) > 10_000
