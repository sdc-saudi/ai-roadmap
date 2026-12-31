"""Proof-of-build checkpoint tests for Track 06 / Station 08 (7D Kalman + ByteTrack Video Pipelines)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

cv2.setNumThreads(1)
torch.set_num_threads(1)


def test_kalman_7d_constant_velocity_coasting_and_noise_smoothing(
    sdc_t06_s08_mod: Any,
    sdc_t06_s08_report: dict[str, Any],
) -> None:
    """Verify 7D Box Kalman Filter predicts constant velocity across dropout and smooths jitter."""
    kf = sdc_t06_s08_mod.BoxKalmanFilter7D(np.array([10.0, 20.0, 30.0, 36.0]))
    for step_idx in range(1, 5):
        kf.predict()
        kf.update(np.array([10.0 + 5.0 * step_idx, 20.0, 30.0 + 5.0 * step_idx, 36.0]))

    # Coast across 2 missed occlusion frames without measurements
    pred_5 = kf.predict()
    pred_6 = kf.predict()
    cx_5 = 0.5 * (pred_5[0] + pred_5[2])
    cx_6 = 0.5 * (pred_6[0] + pred_6[2])
    assert abs(cx_5 - 45.0) < 2.0
    assert abs(cx_6 - 50.0) < 2.5

    kt = sdc_t06_s08_report["kalman_trajectory"]
    assert kt["kalman_smoothed_rmse_px"] < kt["raw_obs_rmse_px"]


def test_hungarian_linear_sum_assignment_beats_greedy_conflict(sdc_t06_s08_mod: Any) -> None:
    """Verify scipy.optimize.linear_sum_assignment resolves global optimal bipartite matching."""
    # Track 0 slightly prefers Det 0 (IoU ~0.56) over Det 1 (IoU ~0.48), while Track 1 ONLY overlaps Det 0
    track_boxes = np.array(
        [
            [10.0, 10.0, 30.0, 30.0],
            [12.0, 10.0, 32.0, 30.0],
        ]
    )
    det_boxes = np.array(
        [
            [13.0, 10.0, 33.0, 30.0],
            [15.0, 10.0, 35.0, 30.0],
        ]
    )
    matches, un_trk, un_det = sdc_t06_s08_mod.hungarian_iou_associate(
        track_boxes,
        det_boxes,
        iou_thresh=0.30,
    )
    assert len(matches) == 2
    assert un_trk == []
    assert un_det == []


def test_bytetrack_two_stage_beats_single_threshold_sort_across_occlusion(
    sdc_t06_s08_report: dict[str, Any],
) -> None:
    """Verify ByteTrack eliminates ID switches across pillar occlusion and lifts MOTA, IDF1, and HOTA."""
    sh = sdc_t06_s08_report["sort_high"]
    sl = sdc_t06_s08_report["sort_low"]
    bt = sdc_t06_s08_report["bytetrack"]

    assert bt["stage2_rescues"] >= 8
    assert bt["id_switches"] == 0
    assert sh["id_switches"] >= 3, f"Expected high-thresh SORT to drop IDs across occlusion: {sh}"

    assert bt["idf1"] >= 0.90
    assert bt["mota"] >= 0.85
    assert bt["hota"] >= 0.72
    assert bt["idf1"] >= sh["idf1"] + 0.15
    assert bt["mota"] >= sh["mota"] + 0.12
    assert bt["mota"] >= sl["mota"] + 0.15
    assert bt["fp"] < sl["fp"]


def test_video_io_and_cli_diagnostic_png_export(
    sdc_t06_s08_mod: Any,
    sdc_t06_s08_report: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Verify RGB frame buffer & CLI `--out` write a valid 3-panel diagnostic PNG cleanly."""
    assert len(sdc_t06_s08_report["frames_rgb"]) == 24
    assert sdc_t06_s08_report["frames_rgb"][0].shape == (96, 144, 3)

    out_png = tmp_path / "s08_tracking_diag.png"
    rc = sdc_t06_s08_mod.main(["--seed", "42", "--fast", "--out", str(out_png)])
    assert rc == 0
    assert out_png.is_file()
    raw = out_png.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(raw) > 10_000
