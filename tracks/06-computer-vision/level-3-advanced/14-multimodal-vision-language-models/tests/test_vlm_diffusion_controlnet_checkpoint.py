"""Proof-of-build checkpoint tests for Track 06 / Station 14 (VLMs & Latent Diffusion ControlNet)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import torch

cv2.setNumThreads(1)
torch.set_num_threads(1)


def test_dynamic_tiling_pixelshuffle_qwen2_and_grounding_iou(
    sdc_t06_s14_report: dict[str, Any],
) -> None:
    """Verify dynamic tiling beats naive squash, PixelShuffle 4x compression, Qwen2 forward & [0..1000] IoU."""
    tiling = sdc_t06_s14_report["tiling"]
    assert tiling["grid_shape"] == [1, 2]
    assert tiling["num_total_crops"] == 3
    assert tiling["tiled_psnr_db"] > tiling["squash_psnr_db"] + 4.0
    assert tiling["tiled_hf_retention"] > tiling["squash_hf_retention"] * 2.0

    vlm = sdc_t06_s14_report["vlm"]
    assert vlm["raw_visual_tokens"] == 192
    assert vlm["compressed_visual_tokens"] == 48
    assert vlm["pixelshuffle_compression_ratio"] == 4.0
    assert vlm["qwen2_logits_shape"] == [1, 56, 256]
    assert vlm["mean_grounding_iou"] >= 0.85
    assert vlm["mean_grounding_iou"] > vlm["wrong_aspect_iou"] + 0.30


def test_pope_hallucination_audit_reduces_yes_bias(
    sdc_t06_s14_report: dict[str, Any],
) -> None:
    """Verify POPE exposes Yes-bias hallucination and calibrated grounding slashes FPR."""
    biased = sdc_t06_s14_report["vlm"]["pope_yes_biased"]
    grounded = sdc_t06_s14_report["vlm"]["pope_grounded"]

    assert biased["yes_ratio"] >= 0.70
    assert biased["hallucination_rate"] >= 0.40
    assert 0.38 <= grounded["yes_ratio"] <= 0.62
    assert grounded["hallucination_rate"] <= 0.18
    assert grounded["accuracy"] >= 0.85
    assert grounded["f1"] >= 0.85
    assert grounded["hallucination_rate"] < biased["hallucination_rate"] - 0.30


def test_latent_diffusion_cfg_sweep_zero_init_controlnet_and_png_cli(
    sdc_t06_s14_mod: Any,
    sdc_t06_s14_report: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Verify CFG oversaturation drift, exact zero step-0 ControlNet perturbation, edge alignment & PNG."""
    diff = sdc_t06_s14_report["diffusion"]
    assert diff["vae_latent_shape"] == [4, 16, 16]
    assert diff["vae_recon_psnr_db"] >= 15.0
    assert diff["denoiser_final_loss"] < diff["denoiser_initial_loss"] * 0.75

    sweep = diff["cfg_sweep"]
    assert set(sweep.keys()) == {"1.0", "3.0", "7.5", "15.0"}
    assert sweep["15.0"]["latent_norm"] > sweep["3.0"]["latent_norm"] * 2.0
    assert sweep["15.0"]["pixel_saturation_ratio"] > sweep["1.0"]["pixel_saturation_ratio"] + 0.10

    # Zero-initialized ControlNet proves exact 0 perturbation at step 0, then learns edge alignment
    assert diff["controlnet_step0_max_diff"] < 1e-6
    assert diff["controlnet_zero_conv_trained_norm"] > 1e-3
    assert diff["controlnet_loss_reduction"] >= 0.40
    assert diff["controlnet_edge_alignment_f1"] > diff["base_edge_alignment_f1"] + 0.05
    assert diff["controlnet_edge_alignment_f1"] >= 0.06

    out_png = tmp_path / "s14_vlm_diffusion_controlnet.png"
    rc = sdc_t06_s14_mod.main(["--seed", "42", "--fast", "--out", str(out_png)])
    assert rc == 0
    raw = out_png.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(raw) > 5_000
