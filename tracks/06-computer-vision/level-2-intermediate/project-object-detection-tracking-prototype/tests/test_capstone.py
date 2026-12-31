"""End-to-end acceptance tests for Track 06 Level 2 Capstone (`sdc_t06_p2_det_seg_track`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import pytest
import torch

cv2.setNumThreads(1)
torch.set_num_threads(1)


def test_transforms_v2_sync_and_multiscale_fpn_coco_map(sdc_t06_p2_report: Any) -> None:
    """Verify synchronized transforms.v2 Image+Boxes+Mask and FPN COCO mAP across S/M/L scales."""
    aug = sdc_t06_p2_report.augmentation_audit
    assert aug.box_flip_exact is True
    assert aug.mask_image_pixel_diff == 0.0
    assert aug.synchronized_passed is True

    det = sdc_t06_p2_report.detection
    assert det.map_50 >= 0.80, f"FPN mAP@0.50 too low: {det}"
    assert det.map_50_95 >= 0.45, f"FPN COCO mAP@[0.50:0.95] too low: {det}"
    assert det.map_small >= 0.35
    assert det.map_medium >= 0.40
    assert det.map_large >= 0.45


def test_unet_nan_safe_miou_boundary_f1_and_corruption_slices(sdc_t06_p2_report: Any) -> None:
    """Verify U-Net NaN-safe mIoU, Boundary F1, and cv2 corruption slice evaluation."""
    seg = sdc_t06_p2_report.segmentation
    assert seg.nan_safe_empty_class_verified is True
    assert seg.miou >= 0.72, f"U-Net mIoU too low: {seg}"
    assert seg.boundary_f1 >= 0.65, f"U-Net Boundary F1 too low: {seg}"

    slices = sdc_t06_p2_report.corruption_slices
    assert set(slices.keys()) == {"clean", "blur", "low_light"}
    for sl_metrics in slices.values():
        assert 0.0 <= sl_metrics.map_50 <= 1.0
        assert 0.0 <= sl_metrics.miou <= 1.0


def test_bytetrack_kalman_hungarian_tracking_and_safetensors_onnx_parity(sdc_t06_p2_report: Any) -> None:
    """Verify ByteTrack rescues occluded trajectories, SafeTensors <1e-6, and ONNX Runtime <1e-4 parity."""
    trk = sdc_t06_p2_report.tracking
    assert trk.bytetrack_stage2_rescues >= 3
    assert trk.bytetrack_id_switches <= 1
    assert trk.bytetrack_idf1 >= 0.82
    assert trk.bytetrack_idf1 > trk.sort_high_idf1
    assert trk.bytetrack_id_switches < trk.sort_high_id_switches

    st = sdc_t06_p2_report.safetensors
    assert len(st.detector_sha256) == 64 and len(st.segmenter_sha256) == 64
    assert st.detector_reload_max_diff < 1e-6
    assert st.segmenter_reload_max_diff < 1e-6
    assert st.reload_parity_passed is True

    ox = sdc_t06_p2_report.onnx_runtime
    assert ox.detector_onnx_max_diff < 1e-4
    assert ox.segmenter_onnx_max_diff < 1e-4
    assert ox.onnx_parity_passed is True

    assert sdc_t06_p2_report.release_gate.passed is True
    assert sdc_t06_p2_report.release_gate.failed_checks == []


def test_cli_exit_codes_pass_and_strict_gate_fail(
    sdc_t06_p2_pkg: Any,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify CLI writes valid Pydantic JSON and returns exit 0 on PASS and exit 1 on gate FAIL."""
    pass_json = tmp_path / "p2_pass.json"
    rc_pass = sdc_t06_p2_pkg.main(
        [
            "--seed",
            "42",
            "--train-clips",
            "1",
            "--frames-per-clip",
            "6",
            "--det-epochs",
            "1",
            "--seg-epochs",
            "1",
            "--skip-onnx",
            "--min-map",
            "0.0",
            "--min-miou",
            "0.0",
            "--min-idf1",
            "0.0",
            "--max-idsw",
            "20",
            "--output-dir",
            str(tmp_path / "artifacts_pass"),
            "--report-json",
            str(pass_json),
        ]
    )
    out_pass = capsys.readouterr().out
    assert rc_pass == 0, f"Expected exit 0, got {rc_pass}:\n{out_pass}"
    assert "Release Gate: PASS" in out_pass
    parsed_pass = json.loads(pass_json.read_text(encoding="utf-8"))
    assert parsed_pass["release_gate"]["passed"] is True
    assert parsed_pass["onnx_runtime"]["onnx_parity_passed"] is True

    fail_json = tmp_path / "p2_fail.json"
    rc_fail = sdc_t06_p2_pkg.main(
        [
            "--seed",
            "42",
            "--train-clips",
            "1",
            "--frames-per-clip",
            "6",
            "--det-epochs",
            "1",
            "--seg-epochs",
            "1",
            "--skip-onnx",
            "--min-map",
            "0.999",
            "--output-dir",
            str(tmp_path / "artifacts_fail"),
            "--report-json",
            str(fail_json),
        ]
    )
    out_fail = capsys.readouterr().out
    assert rc_fail == 1, f"Expected exit 1 on strict gate failure, got {rc_fail}:\n{out_fail}"
    assert "Release Gate: FAIL" in out_fail
    parsed_fail = json.loads(fail_json.read_text(encoding="utf-8"))
    assert parsed_fail["release_gate"]["passed"] is False
    assert "coco_map_50_95_ok" in parsed_fail["release_gate"]["failed_checks"]
