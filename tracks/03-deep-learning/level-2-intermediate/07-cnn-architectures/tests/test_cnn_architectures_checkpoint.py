"""Proof-of-Build acceptance tests for Track 03 / Station 07 (CNN Architectures)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

torch.set_num_threads(1)


def test_analytical_receptive_field_matches_autograd_support(sdc_t03_s07_report: dict[str, Any]) -> None:
    rf = sdc_t03_s07_report["receptive_field"]
    strided = rf["strided_stack"]
    dilated = rf["dilated_stack"]

    assert strided["theoretical_rf"] == 9
    assert strided["effective_stride"] == 2
    assert strided["empirical_rf_h"] == 9 and strided["empirical_rf_w"] == 9
    assert strided["exact_match"] is True

    assert dilated["theoretical_rf"] == 15
    assert dilated["effective_stride"] == 1
    assert dilated["empirical_rf_h"] == 15 and dilated["empirical_rf_w"] == 15
    assert dilated["exact_match"] is True


def test_depthwise_separable_param_and_mac_reduction_formula(sdc_t03_s07_report: dict[str, Any]) -> None:
    rows = sdc_t03_s07_report["depthwise_separable"]
    assert len(rows) == 3
    for row in rows:
        assert row["exact_formula_match"] is True
        assert row["dw_sep_params"] < row["std_params"]
        assert row["dw_sep_macs"] < row["std_macs"]
        assert abs(row["param_ratio"] - row["theoretical_ratio"]) < 1e-6
        assert abs(row["mac_ratio"] - row["theoretical_ratio"]) < 1e-6
    # 7x7 depthwise-separable should cut cost by >20x vs standard 7x7 Conv2d
    assert rows[-1]["mac_ratio"] < 0.05


def test_multichannel_cnn_architectures_beat_flat_mlp_and_preserve_translation_equivariance(
    sdc_t03_s07_report: dict[str, Any],
) -> None:
    mods = sdc_t03_s07_report["models"]
    mlp = mods["flat_mlp"]

    for cnn_name in ("plain_cnn", "resnet_preact", "convnext"):
        cnn = mods[cnn_name]
        assert cnn["best_val_acc"] >= 0.90, f"{cnn_name} val_acc too low: {cnn['best_val_acc']}"
        assert cnn["final_val_acc"] >= 0.90
        assert cnn["best_val_acc"] > mlp["best_val_acc"] + 0.30
        assert cnn["translation_invariance_err"] < 0.05
        assert cnn["translation_invariance_err"] * 20.0 < mlp["translation_invariance_err"]


def test_conv2d_output_shape_helper(sdc_t03_s07_mod: Any) -> None:
    assert sdc_t03_s07_mod.compute_conv2d_output_size(16, kernel_size=3, stride=2, padding=1, dilation=1) == 8
    assert sdc_t03_s07_mod.compute_conv2d_output_size(16, kernel_size=3, stride=1, padding=2, dilation=2) == 16


def test_diagnostic_png_export(sdc_t03_s07_mod: Any, sdc_t03_s07_report: dict[str, Any], tmp_path: Path) -> None:
    out_png = tmp_path / "station07_diag.png"
    sdc_t03_s07_mod.plot_cnn_diagnostics(sdc_t03_s07_report, out_path=out_png)
    assert out_png.is_file()
    assert out_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
