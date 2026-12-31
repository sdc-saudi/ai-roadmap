"""Proof-of-build checkpoint tests for Track 06 / Station 10 (Transfer Learning, BN Trap & ViT Scaling)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import torch

cv2.setNumThreads(1)
torch.set_num_threads(1)


def test_frozen_batchnorm_trap_vs_two_stage_differential_lr_transfer(
    sdc_t06_s10_report: dict[str, Any],
) -> None:
    """Verify frozen BN `.eval()` prevents running-stat corruption and 2-stage Diff-LR beats Scratch & Trap."""
    assert sdc_t06_s10_report["source_pretrain_acc"] >= 0.90
    tc = sdc_t06_s10_report["transfer_comparison"]

    # Unfrozen BatchNorm in `.train()` corrupts running stats, whereas locked `.eval()` preserves exact 0.0 drift
    assert tc["buggy_bn_running_stat_drift"] > 0.50
    assert tc["proper_stage1_bn_running_stat_drift"] == 0.0

    # Differential LR schedule (`lr_backbone = 0.1 * lr_head`)
    assert abs(tc["lr_backbone_stage2"] - 0.10 * tc["lr_head"]) < 1e-7

    # Proper two-stage transfer significantly outperforms both random scratch and buggy unfrozen-BN probe
    assert tc["proper_two_stage_final_acc"] >= 0.85
    assert tc["proper_two_stage_final_acc"] >= tc["proper_stage1_acc"]
    assert tc["proper_two_stage_final_acc"] >= tc["buggy_unfrozen_bn_final_acc"] + 0.12
    assert tc["proper_two_stage_final_acc"] >= tc["scratch_final_acc"] + 0.12


def test_transforms_v2_mixup_cutmix_soft_targets_and_tta_calibration(
    sdc_t06_s10_report: dict[str, Any],
) -> None:
    """Verify real torchvision.transforms.v2 MixUp/CutMix soft targets and multi-view TTA ECE reduction."""
    mc = sdc_t06_s10_report["mixup_cutmix_tta"]
    assert mc["mixup_targets_shape"] == [8, 4]
    assert mc["cutmix_targets_shape"] == [8, 4]
    assert abs(mc["soft_targets_row_sum"] - 1.0) < 1e-4

    assert mc["tta_noisy_acc"] >= mc["single_view_noisy_acc"]
    assert mc["tta_ece"] < mc["single_view_ece"], f"Expected TTA to improve calibration: {mc}"


def test_offline_vit_2d_bicubic_pos_embed_interpolation_and_token_scaling(
    sdc_t06_s10_mod: Any,
    sdc_t06_s10_report: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Verify offline resnet18/convnext_tiny/ViT, 32->64 2D bicubic pos_embed scaling, and CLI PNG export."""
    vb = sdc_t06_s10_report["vit_and_backbones"]
    assert vb["resnet18_locked_bn_count"] == 20
    assert vb["convnext_shapes"]["32x32"] == [1, 4]
    assert vb["convnext_shapes"]["64x64"] == [1, 4]

    assert vb["vit_patch_conv_kernel"] == [8, 8]
    assert vb["vit_patch_conv_stride"] == [8, 8]
    assert vb["orig_pos_shape"] == [1, 17, 64]
    assert vb["interp_pos_64_shape"] == [1, 65, 64]
    assert vb["interp_adjacent_cosine"] >= 0.80
    assert vb["vit_logits_32_shape"] == [2, 4]
    assert vb["vit_logits_64_shape"] == [2, 4]

    # At 224x224 with patch P=8 (N=784 tokens) vs window M=4 (16 tokens), global ViT is 49x costlier
    assert vb["scaling_table"][-1]["quadratic_to_linear_ratio"] == 49.0

    out_png = tmp_path / "s10_transfer_diag.png"
    rc = sdc_t06_s10_mod.main(["--seed", "42", "--fast", "--out", str(out_png)])
    assert rc == 0
    raw = out_png.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(raw) > 8_000
