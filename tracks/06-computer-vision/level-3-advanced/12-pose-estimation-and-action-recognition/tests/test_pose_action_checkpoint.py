"""Proof-of-build checkpoint tests for Track 06 / Station 12 (Optical Flow, Pose & (2+1)D Action)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import torch

cv2.setNumThreads(1)
torch.set_num_threads(1)


def test_optical_flow_farneback_and_pyrlk_against_gt_motion(
    sdc_t06_s12_report: dict[str, Any],
) -> None:
    """Verify dense Farneback flow and sparse PyrLK tracks align accurately with GT limb displacement."""
    fl = sdc_t06_s12_report["optical_flow"]
    assert fl["farneback_dir_cosine"] >= 0.75
    assert fl["pyrlk_dir_cosine"] >= 0.75
    assert fl["pyrlk_mean_epe_px"] <= 2.5
    assert fl["active_vs_idle_energy_ratio"] >= 2.5


def test_groupnorm_heatmap_pose_estimator_pck_and_oks(
    sdc_t06_s12_report: dict[str, Any],
) -> None:
    """Verify 2D Gaussian-heatmap CNN converges cleanly and achieves strong PCK@0.15 & COCO OKS."""
    po = sdc_t06_s12_report["pose"]
    assert po["final_hm_mse"] < po["initial_hm_mse"] * 0.40
    assert po["pck_at_015"] >= 0.85
    assert po["mean_oks"] >= 0.80
    assert po["mean_keypoint_error_px"] <= 4.0


def test_factorized_2plus1d_motion_sampling_leakage_and_ring_buffer(
    sdc_t06_s12_mod: Any,
    sdc_t06_s12_report: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Verify motion-guided sampling, (2+1)D accuracy, same-video leakage audit, ring buffer & PNG."""
    ac = sdc_t06_s12_report["action"]
    st = sdc_t06_s12_report["streaming"]

    assert ac["motion_guided_energy_fraction"] > ac["uniform_energy_fraction"] + 0.15
    assert ac["motion_guided_2plus1d_acc"] >= 0.85
    assert ac["leaky_same_video_val_acc"] > ac["grouped_video_val_acc"] + 0.15
    assert ac["leakage_inflation_gap"] > 0.15

    assert st["max_ring_len"] == st["window_size"]
    assert st["final_ring_bytes"] < st["final_unbounded_bytes"]
    assert st["memory_savings_ratio"] >= 15.0

    out_png = tmp_path / "s12_pose_action.png"
    rc = sdc_t06_s12_mod.main(["--seed", "42", "--fast", "--out", str(out_png)])
    assert rc == 0
    raw = out_png.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(raw) > 8_000
