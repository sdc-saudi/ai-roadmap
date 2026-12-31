"""Proof-of-Build acceptance tests for Track 06 / Station 01 (Image Formats & Pixel Operations)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

cv2.setNumThreads(1)
torch.set_num_threads(1)


def test_bgr_rgb_pytorch_layout_and_contiguity(sdc_t06_s01_report: dict[str, Any]) -> None:
    layout = sdc_t06_s01_report["layout"]
    assert layout["hwc_shape"] == (96, 160, 3)
    assert layout["bchw_shape"] == (1, 3, 96, 160)
    assert layout["tensor_dtype"] == "torch.float32"
    assert layout["raw_permuted_contiguous"] is False
    assert layout["final_tensor_contiguous"] is True
    assert layout["roundtrip_max_abs_err"] == 0
    # Swapping BGR vs RGB on crimson/cobalt patches creates substantial silent pixel & tensor drift
    assert layout["bgr_swap_pixel_mae"] > 10.0
    assert layout["bgr_swap_tensor_l1"] > 0.15


def test_exif_orientation_tag6_silent_killer_and_fix(sdc_t06_s01_report: dict[str, Any]) -> None:
    exif = sdc_t06_s01_report["exif"]
    assert exif["embedded_exif_tag"] == 6
    assert exif["true_shape_hw"] == (96, 160)
    # Naive load without exif_transpose flips portrait/landscape and destroys bbox alignment
    assert exif["naive_shape_hw"] == (160, 96)
    assert exif["naive_aspect_ratio"] < 1.0 < exif["true_aspect_ratio"]
    assert exif["naive_bbox_iou"] < 0.10
    # PIL.ImageOps.exif_transpose restores geometry and bounding box IoU
    assert exif["fixed_shape_hw"] == (96, 160)
    assert exif["fixed_aspect_ratio"] == exif["true_aspect_ratio"]
    assert exif["fixed_bbox_iou"] >= 0.85


def test_srgb_gamma_vs_linear_light_blending(sdc_t06_s01_mod: Any, sdc_t06_s01_report: dict[str, Any]) -> None:
    gamma = sdc_t06_s01_report["gamma"]
    assert gamma["roundtrip_max_err"] < 1e-12
    assert gamma["naive_srgb_50_50"] == 0.5
    # Naive sRGB 0.50 corresponds to ~21.4% physical light (>50% luminance drop!)
    assert 0.20 < gamma["naive_physical_luminance"] < 0.23
    assert gamma["naive_luminance_drop_pct"] > 50.0
    # Linear-light 50% maps back to ~0.7354 encoded sRGB
    assert abs(gamma["linear_physical_luminance"] - 0.5) < 1e-6
    assert 0.72 < gamma["linear_correct_srgb_50_50"] < 0.75

    # Boundary monotonicity check
    vals = np.array([0.0, 0.02, 0.04045, 0.5, 1.0], dtype=np.float64)
    lin = sdc_t06_s01_mod.srgb_to_linear(vals)
    assert np.all(np.diff(lin) > 0)


def test_cielab_hsv_illumination_invariance_and_clahe(sdc_t06_s01_report: dict[str, Any]) -> None:
    cc = sdc_t06_s01_report["color_clahe"]
    # HSV Hue and CIELAB hue-angle/chroma drift stay dramatically smaller than raw RGB drift under shadow
    assert cc["rgb_shadow_drift_norm"] > 0.10
    assert cc["hsv_hue_drift_norm"] < 0.03
    assert cc["lab_hue_angle_drift_norm"] < 0.05
    assert cc["lab_ab_chroma_drift_norm"] < cc["rgb_shadow_drift_norm"]
    assert cc["lab_l_channel_drop"] > 30.0
    # CLAHE significantly restores local contrast & entropy on low-contrast imagery
    assert cc["clahe_contrast_gain"] >= 2.0
    assert cc["clahe_michelson_contrast"] > 1.8 * cc["raw_michelson_contrast"]
    assert cc["clahe_entropy_bits"] > cc["raw_entropy_bits"] + 0.5


def test_lossless_png_ppm_vs_lossy_jpeg(sdc_t06_s01_report: dict[str, Any]) -> None:
    codecs = sdc_t06_s01_report["codecs"]
    assert codecs["png_magic_valid"] is True
    assert codecs["png_max_abs_err"] == 0
    assert codecs["ppm_p6_magic_valid"] is True
    assert codecs["jpeg_bytes_len"] < codecs["ppm_p6_bytes_len"]
    assert 25.0 < codecs["jpeg_psnr_db"] < 60.0


def test_cli_out_png_export(sdc_t06_s01_script_path: Path, tmp_path: Path) -> None:
    out_png = tmp_path / "t06_s01_diag.png"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENCV_FOR_THREADS_NUM"] = "1"
    env["TORCH_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, str(sdc_t06_s01_script_path), "--out", str(out_png)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_png.is_file()
    raw = out_png.read_bytes()
    assert raw.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(raw) > 5_000
