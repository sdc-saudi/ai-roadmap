"""Proof-of-build checkpoint tests for Track 06 / Station 11 (ViT, MAE & PatchCore)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import torch

cv2.setNumThreads(1)
torch.set_num_threads(1)


def test_offline_vit_multihead_attention_and_positional_equivariance(
    sdc_t06_s11_report: dict[str, Any],
) -> None:
    """Verify offline HF ViTModel multi-head attention shapes and permutation equivariance proof."""
    vit = sdc_t06_s11_report["vit"]
    assert vit["num_patches"] == 36
    assert vit["num_heads"] == 4
    assert vit["attention_shape"] == [1, 4, 37, 37]
    assert vit["cls_attention_map_48x48"].shape == (48, 48)
    assert vit["mean_head_entropy"] > 1.0

    # Without positional embeddings, patch attention is strictly permutation equivariant
    assert vit["permutation_diff_without_pos"] < 1e-4
    # With positional embeddings, patch permutation breaks equivariance strongly
    assert vit["permutation_diff_with_pos"] > 1e-2


def test_asymmetric_mae_high_ratio_masking_and_reconstruction_convergence(
    sdc_t06_s11_report: dict[str, Any],
) -> None:
    """Verify 75% masking ratio, visible/masked counts, and sharp masked-patch MSE drop."""
    mae = sdc_t06_s11_report["mae"]
    assert mae["mask_ratio"] == 0.75
    assert mae["visible_patch_count"] == 9
    assert mae["masked_patch_count"] == 27
    assert mae["final_masked_mse"] < mae["initial_masked_mse"] * 0.45
    assert mae["mse_reduction_ratio"] >= 0.55
    assert mae["sample_reconstructed"].shape == (48, 48, 3)


def test_patchcore_coreset_anomaly_detection_and_cli_png_export(
    sdc_t06_s11_mod: Any,
    sdc_t06_s11_report: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Verify normal-only PatchCore coreset AUROC, pixel IoU/PRO localization, and PNG CLI output."""
    pc = sdc_t06_s11_report["patchcore"]
    assert pc["coreset_bank_size"] < pc["full_bank_size"]
    assert 0.08 <= pc["coreset_compression_ratio"] <= 0.20
    assert pc["defect_score_mean"] > pc["normal_score_mean"] * 1.4
    assert pc["image_auroc"] >= 0.95
    assert pc["pixel_auroc"] >= 0.92
    assert pc["pixel_iou"] >= 0.45
    assert pc["pixel_pro"] >= 0.70

    out_png = tmp_path / "s11_vit_mae_patchcore.png"
    rc = sdc_t06_s11_mod.main(["--seed", "42", "--fast", "--out", str(out_png)])
    assert rc == 0
    raw = out_png.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(raw) > 8_000
