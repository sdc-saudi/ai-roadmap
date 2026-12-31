"""Proof-of-build checkpoint tests for Track 06 / Station 13 (3D Vision, StereoSGBM & SILog)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import torch

cv2.setNumThreads(1)
torch.set_num_threads(1)


def test_epipolar_ransac_pose_recovery_and_subpixel_3d_triangulation(
    sdc_t06_s13_report: dict[str, Any],
) -> None:
    """Verify distortion-aware projection, RANSAC F/E outlier rejection, pose & 3D triangulation."""
    epi = sdc_t06_s13_report["epipolar"]
    assert epi["inlier_epipolar_mean"] < 0.50
    assert epi["outlier_epipolar_mean"] > epi["inlier_epipolar_mean"] * 10.0
    assert epi["ransac_inlier_recall"] >= 0.90
    assert epi["ransac_outlier_rejection"] >= 0.85
    assert epi["rotation_error_deg"] < 1.5
    assert epi["translation_dir_cosine"] > 0.99
    assert epi["mean_reproj_err_px"] < 0.5
    assert epi["median_3d_err_m"] < 0.08


def test_dense_stereo_sgbm_disparity_to_metric_depth(
    sdc_t06_s13_report: dict[str, Any],
) -> None:
    """Verify real cv2.StereoSGBM_create recovers accurate dense metric depth Z = f*B/d."""
    st = sdc_t06_s13_report["stereo_sgbm"]
    assert st["valid_coverage"] >= 0.70
    assert st["stereo_abs_rel"] < 0.12
    assert st["stereo_delta1"] >= 0.85


def test_monocular_silog_scale_invariance_cnn_and_cli_png_export(
    sdc_t06_s13_mod: Any,
    sdc_t06_s13_report: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Verify exact SILog scale-invariance, GroupNorm monocular CNN convergence, and PNG export."""
    mo = sdc_t06_s13_report["monocular_silog"]
    assert mo["scale_invariance_max_diff"] < 1e-5
    assert mo["l1_explosion_ratio_10x"] > 20.0
    assert mo["final_silog_loss"] < mo["initial_silog_loss"] * 0.45
    assert mo["mono_abs_rel"] < 0.15
    assert mo["mono_delta1"] >= 0.85

    out_png = tmp_path / "s13_3d_vision_depth.png"
    rc = sdc_t06_s13_mod.main(["--seed", "42", "--fast", "--out", str(out_png)])
    assert rc == 0
    raw = out_png.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(raw) > 8_000
