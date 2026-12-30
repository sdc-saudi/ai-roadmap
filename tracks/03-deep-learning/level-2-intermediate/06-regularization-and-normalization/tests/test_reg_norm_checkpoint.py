"""Proof-of-Build acceptance tests for Track 03 / Station 06 (Regularization & Normalization)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

torch.set_num_threads(1)


def test_manual_rmsnorm_matches_torch_nn_rmsnorm(sdc_t03_s06_report: dict[str, Any]) -> None:
    rv = sdc_t03_s06_report["rmsnorm_verification"]
    assert rv["matches_torch_rmsnorm"] is True
    assert rv["forward_max_abs_err"] < 1e-6
    assert rv["dx_max_abs_err"] < 1e-6
    assert rv["dgamma_max_abs_err"] < 1e-6


def test_deep_12_layer_signal_propagation_plain_vs_postnorm_vs_prenorm(sdc_t03_s06_report: dict[str, Any]) -> None:
    sig = sdc_t03_s06_report["deep_signal_propagation"]
    plain = sig["plain"]
    post_norm = sig["post_norm"]
    pre_norm = sig["pre_norm_rmsnorm"]

    assert len(plain["layer_grad_norms"]) == 12
    assert len(post_norm["layer_grad_norms"]) == 12
    assert len(pre_norm["layer_grad_norms"]) == 12

    # Unnormalized 12-layer plain MLP suffers severe gradient collapse compared to residual norms
    assert plain["first_layer_grad_norm"] < 1e-3
    assert pre_norm["first_layer_grad_norm"] > plain["first_layer_grad_norm"] * 100.0
    assert post_norm["first_layer_grad_norm"] > plain["first_layer_grad_norm"] * 100.0

    # Pre-Norm RMSNorm residual exhibits tighter layerwise balance than Post-Norm residual
    assert pre_norm["max_to_min_ratio"] < post_norm["max_to_min_ratio"]


def test_batchnorm_failure_modes_vs_rmsnorm_and_layernorm(sdc_t03_s06_report: dict[str, Any]) -> None:
    bench = sdc_t03_s06_report["norm_benchmark"]

    # (a) batch_size=1 in .train() crashes BatchNorm1d while LayerNorm & RMSNorm succeed
    bs1 = bench["batch_size_1"]
    assert bs1["batchnorm_raised_value_error"] is True
    assert bs1["layernorm_finite"] is True
    assert bs1["rmsnorm_finite"] is True

    # (b) Non-IID train/eval shift & cross-sample batch dependence hurt BatchNorm1d only
    shift = bench["non_iid_shift_max_abs_diff"]
    assert shift["batchnorm"] > 1.0
    assert shift["layernorm"] < 1e-6
    assert shift["rmsnorm"] < 1e-6

    dep = bench["batch_dependence_max_abs_diff"]
    assert dep["batchnorm"] > 0.5
    assert dep["layernorm"] < 1e-6
    assert dep["rmsnorm"] < 1e-6

    # (c) Variable-length masked sequences leak <PAD> stats in BatchNorm1d only
    pad = bench["pad_token_leakage_max_abs_diff"]
    assert pad["batchnorm"] > 0.2
    assert pad["layernorm"] < 1e-6
    assert pad["rmsnorm"] < 1e-6


def test_dropout_and_adamw_weight_decay_generalization_ablation(sdc_t03_s06_report: dict[str, Any]) -> None:
    ab = sdc_t03_s06_report["regularization_ablation"]
    unreg = ab["unregularized"]
    reg = ab["regularized"]

    assert reg["final_val_loss"] < unreg["final_val_loss"]
    assert reg["best_val_loss"] < unreg["best_val_loss"]
    assert reg["final_gen_gap"] < unreg["final_gen_gap"]
    assert reg["weight_l2_norm"] < unreg["weight_l2_norm"]
    assert reg["best_val_acc"] >= 0.72


def test_diagnostic_png_export(sdc_t03_s06_mod: Any, sdc_t03_s06_report: dict[str, Any], tmp_path: Path) -> None:
    out_png = tmp_path / "station06_diag.png"
    sdc_t03_s06_mod.plot_reg_norm_diagnostics(sdc_t03_s06_report, out_path=out_png)
    assert out_png.is_file()
    assert out_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
