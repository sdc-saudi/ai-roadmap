"""Proof-of-Build acceptance tests for Track 03 / Station 05 (Training Loops)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

torch.set_num_threads(1)


def test_overfit_single_batch_sanity_gate(sdc_t03_s05_report: dict[str, Any]) -> None:
    ov = sdc_t03_s05_report["overfit_single_batch"]
    assert ov["passed"] is True
    assert ov["final_loss"] < 0.05
    assert ov["final_acc"] >= 0.99
    assert ov["final_loss"] < ov["initial_loss"] * 0.1


def test_early_stopping_safetensors_save_and_exact_restore(sdc_t03_s05_report: dict[str, Any]) -> None:
    assert sdc_t03_s05_report["checkpoint_files_verified"] is True
    reg = sdc_t03_s05_report["regularized"]
    unreg = sdc_t03_s05_report["unregularized"]

    # Both runs must restore exact best validation checkpoint from SafeTensors
    assert reg["checkpoint_restored_exact"] is True
    assert unreg["checkpoint_restored_exact"] is True
    assert abs(reg["restored_val_loss"] - reg["best_val_loss"]) < 1e-6
    assert reg["restored_val_loss"] <= reg["pre_restore_val_loss"] + 1e-6


def test_train_eval_mode_contract_and_dropout_behavior(sdc_t03_s05_report: dict[str, Any]) -> None:
    reg = sdc_t03_s05_report["regularized"]
    # model.eval() + inference_mode() must be strictly deterministic while model.train() activates Dropout
    assert reg["eval_deterministic"] is True
    assert reg["train_dropout_stochastic"] is True


def test_nonlinear_spiral_accuracy_and_regularization_ablation(sdc_t03_s05_report: dict[str, Any]) -> None:
    reg = sdc_t03_s05_report["regularized"]
    unreg = sdc_t03_s05_report["unregularized"]

    # Genuine nonlinear 3-class spiral solved well above linear chance (~33%)
    assert reg["restored_val_acc"] >= 0.85, f"Regularized val_acc too low: {reg['restored_val_acc']}"
    assert reg["restored_val_loss"] < 0.45
    assert unreg["restored_val_acc"] >= 0.80

    # Regularization (Dropout + AdamW WD) keeps generalization gap and val loss tighter than unregularized MLP
    assert reg["final_generalization_gap"] < unreg["final_generalization_gap"]
    assert reg["restored_val_loss"] < unreg["restored_val_loss"]


def test_cli_out_png_export(sdc_t03_s05_mod: Any, sdc_t03_s05_report: dict[str, Any], tmp_path: Path) -> None:
    out_png = tmp_path / "station05_diag.png"
    sdc_t03_s05_mod.plot_training_loop_diagnostics(sdc_t03_s05_report, out_path=out_png)
    assert out_png.is_file()
    assert out_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
