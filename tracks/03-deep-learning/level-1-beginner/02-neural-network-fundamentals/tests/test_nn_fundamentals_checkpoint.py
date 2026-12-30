"""Proof-of-Build acceptance tests for Track 03 / Station 02 (Neural Network Fundamentals)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch

torch.set_num_threads(1)


def test_glorot_xavier_vs_lecun_and_kaiming_formulas(sdc_t03_s02_mod: Any, sdc_t03_s02_report: dict[str, Any]) -> None:
    # Verify true Glorot/Xavier sqrt(2 / (fan_in + fan_out)) != LeCun sqrt(1 / fan_in) on rectangular layer
    std_xavier = sdc_t03_s02_mod.xavier_normal_std(128, 32)
    std_kaiming = sdc_t03_s02_mod.kaiming_normal_std(128)
    expected_xavier = math.sqrt(2.0 / (128 + 32))
    expected_lecun = math.sqrt(1.0 / 128)
    expected_kaiming = math.sqrt(2.0 / 128)

    assert abs(std_xavier - expected_xavier) < 1e-12
    assert abs(std_kaiming - expected_kaiming) < 1e-12
    assert abs(std_xavier - expected_lecun) > 0.02

    rect = sdc_t03_s02_report["init_variance"]["rect_128_32_stds"]
    assert rect["xavier_glorot"] > rect["lecun"]
    assert rect["kaiming_he"] > rect["xavier_glorot"]


def test_12_layer_variance_and_gradient_stability(sdc_t03_s02_report: dict[str, Any]) -> None:
    trajs = sdc_t03_s02_report["init_variance"]["trajectories"]

    # Bad small vanishes; bad large explodes
    assert trajs["bad_small_relu"]["activation_stds"][-1] < 1e-4
    assert trajs["bad_large_relu"]["activation_stds"][-1] > 100.0

    # Xavier (Tanh) and Kaiming (ReLU) remain O(1) across 12 layers
    xavier_last = trajs["xavier_tanh"]["activation_stds"][-1]
    kaiming_last = trajs["kaiming_relu"]["activation_stds"][-1]
    assert 0.1 < xavier_last < 2.0
    assert 0.2 < kaiming_last < 3.0

    # Backward gradients remain finite and well-scaled for Xavier/Kaiming vs collapsed for bad_small
    assert trajs["bad_small_relu"]["gradient_stds"][0] < 1e-8
    assert trajs["xavier_tanh"]["gradient_stds"][0] > 1e-4
    assert trajs["kaiming_relu"]["gradient_stds"][0] > 1e-4


def test_dying_relu_pathology_vs_smooth_and_swiglu(sdc_t03_s02_report: dict[str, Any]) -> None:
    shock = sdc_t03_s02_report["dying_relu_shock"]
    assert shock["relu"] >= 0.85
    assert shock["gelu"] == 0.0
    assert shock["silu"] == 0.0
    assert shock["swiglu"] == 0.0


def test_swiglu_block_and_nonlinear_benchmark(sdc_t03_s02_mod: Any, sdc_t03_s02_report: dict[str, Any]) -> None:
    # Verify SwiGLU module parameter accounting & shape preservation
    swiglu = sdc_t03_s02_mod.SwiGLUFFN(in_dim=16, hidden_dim=24, out_dim=16)
    expected_params = (16 * 24 + 24) * 2 + (24 * 16 + 16)
    assert sum(p.numel() for p in swiglu.parameters()) == expected_params
    out, gated = swiglu(torch.randn(5, 16))
    assert out.shape == (5, 16)
    assert gated.shape == (5, 24)

    bench = sdc_t03_s02_report["activation_benchmark"]
    for act in ("relu", "gelu", "silu", "swiglu"):
        assert bench[act]["val_accuracy"] >= 0.88, f"{act} val_accuracy too low: {bench[act]['val_accuracy']}"
        assert bench[act]["val_loss"] < 0.45


def test_cli_out_png_export(sdc_t03_s02_mod: Any, sdc_t03_s02_report: dict[str, Any], tmp_path: Path) -> None:
    out_png = tmp_path / "station02_diag.png"
    sdc_t03_s02_mod.plot_nn_fundamentals_diagnostics(sdc_t03_s02_report, out_path=out_png)
    assert out_png.is_file()
    assert out_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
