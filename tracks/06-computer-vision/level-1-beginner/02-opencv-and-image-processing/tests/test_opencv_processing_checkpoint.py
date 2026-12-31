"""Proof-of-Build acceptance tests for Track 06 / Station 02 (OpenCV & Image Processing)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2

cv2.setNumThreads(1)


def test_separable_svd_kernel_parity_and_speedup(sdc_t06_s02_report: dict[str, Any]) -> None:
    sep = sdc_t06_s02_report["separable"]
    assert sep["svd_sigma2_over_sigma1"] < 1e-6
    assert sep["max_abs_diff"] < 1e-4
    assert sep["scipy_interior_max_diff"] < 1e-4
    assert sep["theoretical_flop_speedup"] == 7.5
    # OpenCV sepFilter2D beats dense 15x15 filter2D on CPU
    assert sep["measured_speedup"] > 1.2


def test_bilateral_edge_preservation_and_canny(sdc_t06_s02_report: dict[str, Any]) -> None:
    dn = sdc_t06_s02_report["denoise"]
    # Both filters strongly reduce flat-region noise, while Bilateral avoids Gaussian's edge blur penalty
    assert dn["gaussian_flat_std"] < 0.5 * dn["noisy_flat_std"]
    assert dn["bilateral_flat_std"] < 0.5 * dn["noisy_flat_std"]
    assert dn["bilateral_psnr_db"] > dn["noisy_psnr_db"] + 5.0
    assert dn["bilateral_psnr_db"] > dn["gaussian_psnr_db"] + 3.0
    assert dn["bilateral_edge_retention"] > dn["gaussian_edge_retention"] + 0.15
    assert dn["canny_precision"] >= 0.85
    assert dn["canny_recall"] >= 0.85


def test_morphological_tophat_defect_inspection(sdc_t06_s02_report: dict[str, Any]) -> None:
    mo = sdc_t06_s02_report["morphology"]
    # Naive global Otsu segments ~half the image due to uneven lighting; Top-Hat + Opening isolates exact 4 defects
    assert mo["naive_otsu_fg_ratio"] > 0.35
    assert mo["cleaned_fg_ratio"] < 0.05
    assert mo["detected_defect_count"] == mo["true_defect_count"] == 4
    assert mo["max_centroid_err_px"] < 2.0
    assert mo["runtime_ms"] < 50.0


def test_orb_ransac_homography_and_antialiasing(sdc_t06_s02_report: dict[str, Any]) -> None:
    hm = sdc_t06_s02_report["homography"]
    assert hm["orb_good_matches"] >= 50
    assert hm["ransac_inlier_ratio"] >= 0.45
    # 25% injected outliers destroy plain least-squares homography while RANSAC nails corner accuracy
    assert hm["ls_corner_reproj_err_px"] > 15.0
    assert hm["ransac_corner_reproj_err_px"] < 2.5
    assert hm["rectified_psnr_db"] > 20.0
    # INTER_AREA eliminates aliasing best when downsampling high-frequency patterns
    aliasing = hm["downsample_aliasing_mae"]
    assert aliasing["INTER_AREA"] < aliasing["INTER_NEAREST"]
    assert aliasing["INTER_AREA"] < aliasing["INTER_LINEAR"]
    assert aliasing["INTER_AREA"] < aliasing["INTER_CUBIC"]
    assert aliasing["INTER_AREA"] < 15.0


def test_cli_out_png_export(sdc_t06_s02_script_path: Path, tmp_path: Path) -> None:
    out_png = tmp_path / "t06_s02_diag.png"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENCV_FOR_THREADS_NUM"] = "1"
    proc = subprocess.run(
        [sys.executable, str(sdc_t06_s02_script_path), "--out", str(out_png)],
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
