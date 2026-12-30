"""Proof-of-Build acceptance tests for Track 03 / Level 2 Capstone (Transfer Learning Benchmark)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def test_dynamic_padding_dataloader_collate_fn(sdc_t03_p2_pkg: Any) -> None:
    loaders = sdc_t03_p2_pkg.make_domain_loaders(source_train=32, target_train=12, target_val=24, batch_size=8, seed=7)
    x, lengths, pad_mask, labels = next(iter(loaders["source_train"]))
    assert x.ndim == 3 and x.shape[0] == 8 and x.shape[1] == 4
    assert lengths.shape == (8,)
    assert pad_mask.shape == (8, x.shape[2]) and pad_mask.dtype == torch.bool
    assert labels.shape == (8,)
    for i in range(8):
        valid_len = int(lengths[i].item())
        assert bool(pad_mask[i, :valid_len].all().item())
        if valid_len < x.shape[2]:
            assert not bool(pad_mask[i, valid_len:].any().item())
            assert float(x[i, :, valid_len:].abs().max().item()) == 0.0


def test_three_backbones_have_matched_parameter_budgets(sdc_t03_p2_report: Any) -> None:
    assert set(sdc_t03_p2_report.backbones.keys()) == {"conv1d_residual", "gru_packed", "rope_attention"}
    assert sdc_t03_p2_report.param_budget_spread_ratio < 0.12
    for bb in sdc_t03_p2_report.backbones.values():
        assert 7_000 <= bb.backbone_params <= 10_000


def test_genuine_gradients_frozen_stage1_and_differential_lr_stage2(sdc_t03_p2_report: Any) -> None:
    for arch, bb in sdc_t03_p2_report.backbones.items():
        # Pretraining learned genuine representations on source domain
        assert bb.source_pretrain_acc >= 0.70, f"{arch} failed source pretrain: {bb.source_pretrain_acc}"
        assert len(bb.pretrained_sha256) == 64

        # Scratch updates BOTH backbone and head via real PyTorch autograd (zero rigged backprop)
        assert bb.scratch.backbone_weight_drift > 1e-3
        assert bb.scratch.head_weight_drift > 1e-3
        assert bb.scratch.mean_grad_norm > 0.0

        # Stage 1 Frozen Linear Probe preserves EXACT pretrained backbone weights
        assert bb.frozen_linear_probe.backbone_weight_drift == 0.0
        assert bb.frozen_linear_probe.head_weight_drift > 1e-3

        # Stage 2 Differential-LR Fine-Tuning updates BOTH upper backbone and head cleanly
        assert bb.differential_lr_finetune.backbone_weight_drift > 1e-4
        assert bb.differential_lr_finetune.head_weight_drift > 1e-3
        assert bb.differential_lr_finetune.trainable_params > bb.frozen_linear_probe.trainable_params


def test_transfer_winner_bf16_safetensors_and_onnx_runtime_parity(sdc_t03_p2_report: Any) -> None:
    assert sdc_t03_p2_report.winner_val_acc >= 0.80
    conv_bb = sdc_t03_p2_report.backbones["conv1d_residual"]
    assert conv_bb.differential_lr_finetune.val_acc >= conv_bb.scratch.val_acc
    assert sdc_t03_p2_report.amp_bf16_max_diff < 0.15
    assert len(sdc_t03_p2_report.winner_safetensors_sha256) == 64
    assert sdc_t03_p2_report.onnx_runtime_max_abs_diff < 1e-4
    assert sdc_t03_p2_report.onnx_bytes > 2_000


def test_starter_packaging_contract_and_no_legacy_fake_pipeline(sdc_t03_p2_starter_dir: Path) -> None:
    pyproject = (sdc_t03_p2_starter_dir / "pyproject.toml").read_text(encoding="utf-8")
    assert "[dependency-groups]" in pyproject
    assert "safetensors" in pyproject and "onnxruntime" in pyproject and "onnxscript" in pyproject
    assert not (sdc_t03_p2_starter_dir / "transfer_pipeline.py").exists()
    assert (sdc_t03_p2_starter_dir / "dl_transfer_pkg" / "run_benchmark.py").is_file()
