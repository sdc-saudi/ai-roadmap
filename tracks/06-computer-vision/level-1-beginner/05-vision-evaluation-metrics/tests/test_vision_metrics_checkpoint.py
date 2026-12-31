"""Proof-of-Build tests for Track 06 / Station 05 (COCO mAP, mIoU/BF1, ECE & Corruptions)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import torch

cv2.setNumThreads(1)
torch.set_num_threads(1)


def test_coco_map_thresholds_duplicates_and_scale_breakdown(sdc_t06_s05_report: dict[str, Any]) -> None:
    """Verify 10-threshold COCO mAP@[.50:.95], strict duplicate-as-FP penalty, and scale hierarchy."""
    det = sdc_t06_s05_report["detection"]
    assert len(det["per_threshold_mAP"]) == 10
    assert 0.50 <= det["AP50"] <= 1.0
    assert det["AP50"] >= det["AP75"] > 0.0
    assert 0.25 <= det["mAP_50_95"] <= det["AP50"]

    # Strict 1-to-1 matching must penalize duplicate detections as FP vs buggy duplicate matching
    assert det["duplicate_fp_penalty_delta"] > 0.02, (
        f"Expected duplicate-FP penalty > 0.02, got {det['duplicate_fp_penalty_delta']}"
    )

    # Larger objects have tighter relative localization than small objects
    sb = det["scale_breakdown"]
    assert set(sb.keys()) == {"AP_small", "AP_medium", "AP_large"}
    assert sb["AP_large"] > sb["AP_small"], f"Expected AP_large > AP_small, got {sb}"


def test_segmentation_miou_dice_boundary_f1_absent_class_safe(
    sdc_t06_s05_mod: Any,
    sdc_t06_s05_report: dict[str, Any],
) -> None:
    """Verify mIoU/Dice/Boundary F1 produce zero NaN corruption when rare_void is absent."""
    seg = sdc_t06_s05_report["segmentation"]
    assert "rare_void" in seg["absent_classes"]
    assert seg["per_class"]["rare_void"]["present"] is False
    assert not math.isnan(seg["mIoU"]) and 0.45 <= seg["mIoU"] <= 1.0
    assert not math.isnan(seg["mean_Dice"]) and seg["mean_Dice"] >= seg["mIoU"]
    assert not math.isnan(seg["mean_Boundary_F1"]) and 0.40 <= seg["mean_Boundary_F1"] <= 1.0

    # Direct edge-case check: all-background masks with 3 absent foreground classes -> no NaN
    empty_gt = np.zeros((2, 32, 32), dtype=np.int64)
    empty_pr = np.zeros((2, 32, 32), dtype=np.int64)
    edge = sdc_t06_s05_mod.evaluate_segmentation_metrics(empty_gt, empty_pr, num_classes=4)
    assert edge["mIoU"] == 1.0 and edge["mean_Dice"] == 1.0
    assert len(edge["absent_classes"]) == 3


def test_calibration_temperature_scaling_and_corruption_slices(sdc_t06_s05_report: dict[str, Any]) -> None:
    """Verify NLL temperature scaling reduces NLL & ECE while preserving exact accuracy, and corruptions degrade slices."""
    cal = sdc_t06_s05_report["calibration"]
    assert cal["acc_after"] == cal["acc_before"], "Temperature scaling must preserve exact Top-1 accuracy"
    assert cal["nll_after"] < cal["nll_before"], f"NLL did not improve: {cal}"
    assert cal["ece_after"] < cal["ece_before"], f"ECE did not improve: {cal}"
    assert cal["temperature"] > 1.0, f"Expected T* > 1.0 for overconfident logits, got {cal['temperature']}"

    slices = sdc_t06_s05_report["corruption_slices"]
    expected_slices = {"clean", "gaussian_blur", "low_light_gamma", "sensor_noise", "occlusion"}
    assert set(slices.keys()) == expected_slices
    assert slices["clean"]["accuracy"] >= 0.85
    assert slices["clean"]["macro_f1"] >= 0.85
    # At least one severe corruption slice must noticeably degrade accuracy below clean
    worst_corrupted = min(slices[k]["accuracy"] for k in expected_slices if k != "clean")
    assert worst_corrupted < slices["clean"]["accuracy"] - 0.05


def test_cli_out_generates_valid_png(
    sdc_t06_s05_mod: Any,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify CLI main() runs cleanly in-process and saves a valid 3-panel PNG."""
    out_png = tmp_path / "t06_s05_diag.png"
    rc = sdc_t06_s05_mod.main(["--out", str(out_png)])
    captured = capsys.readouterr()
    assert rc == 0
    assert "COCO Detection:" in captured.out
    assert out_png.is_file()
    raw = out_png.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n" and len(raw) > 5_000
