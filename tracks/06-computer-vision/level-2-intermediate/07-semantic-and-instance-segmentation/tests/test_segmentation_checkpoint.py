"""Proof-of-Build tests for Track 06 / Station 07 (U-Net, Dice+Focal, NaN-Safe mIoU/BF1 & Watershed)."""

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


def test_imbalance_unet_and_dice_focal_beats_plain_ce(sdc_t06_s07_report: dict[str, Any]) -> None:
    """Verify <4% minority defect imbalance, real U-Net output shape, and Dice+Focal superiority over plain CE."""
    ds = sdc_t06_s07_report["dataset_stats"]
    assert 0.005 < ds["rare_defect_pixel_ratio"] < 0.04, f"Expected <4% rare class, got {ds}"
    assert sdc_t06_s07_report["unet_output_shape"] == [2, 3, 64, 64]

    ce_m = sdc_t06_s07_report["ce_run"]["metrics"]
    df_m = sdc_t06_s07_report["dice_focal_run"]["metrics"]

    ce_rare_iou = ce_m["per_class"]["rare_defect"]["iou"]
    df_rare_iou = df_m["per_class"]["rare_defect"]["iou"]
    ce_rare_bf1 = ce_m["per_class"]["rare_defect"]["boundary_f1"]
    df_rare_bf1 = df_m["per_class"]["rare_defect"]["boundary_f1"]

    assert df_rare_iou >= 0.65, f"Dice+Focal rare IoU too low: {df_rare_iou}"
    assert df_rare_iou > ce_rare_iou + 0.15, (
        f"Expected Dice+Focal rare IoU ({df_rare_iou}) > plain CE ({ce_rare_iou}) + 0.15"
    )
    assert df_rare_bf1 > ce_rare_bf1 + 0.10, (
        f"Expected Dice+Focal rare Boundary F1 ({df_rare_bf1}) > plain CE ({ce_rare_bf1}) + 0.10"
    )
    assert df_m["mIoU"] > ce_m["mIoU"]


def test_nan_safe_miou_and_boundary_f1_absent_class_handling(
    sdc_t06_s07_mod: Any,
    sdc_t06_s07_report: dict[str, Any],
) -> None:
    """Verify confusion-matrix mIoU and Boundary F1 exclude absent classes cleanly with zero NaN corruption."""
    df_m = sdc_t06_s07_report["dice_focal_run"]["metrics"]
    assert df_m["absent_classes"] == ["absent_artifact"]
    assert df_m["per_class"]["absent_artifact"]["present"] is False
    assert not math.isnan(df_m["mIoU"]) and not math.isnan(df_m["mean_Boundary_F1"])

    empty_gt = np.zeros((2, 32, 32), dtype=np.int64)
    empty_pr = np.zeros((2, 32, 32), dtype=np.int64)
    edge = sdc_t06_s07_mod.evaluate_segmentation_nan_safe(empty_gt, empty_pr, num_classes=4)
    assert edge["mIoU"] == 1.0
    assert edge["mean_Boundary_F1"] == 1.0
    assert len(edge["absent_classes"]) == 3


def test_watershed_separates_touching_instances_where_naive_cc_fails(
    sdc_t06_s07_report: dict[str, Any],
) -> None:
    """Verify Distance-Transform + cv2.watershed recovers all 4 touching instances while naive CC merges them."""
    ws = sdc_t06_s07_report["watershed_demo"]
    assert ws["true_instance_count"] == 4
    assert ws["naive_cc_count"] < ws["true_instance_count"]
    assert ws["watershed_count"] == ws["true_instance_count"]
    assert len(ws["watershed_boxes"]) == 4
    assert ws["mean_instance_dice"] >= 0.85


def test_cli_out_generates_valid_png(
    sdc_t06_s07_mod: Any,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify CLI main() runs cleanly in-process and saves a valid 3-panel PNG."""
    out_png = tmp_path / "t06_s07_diag.png"
    rc = sdc_t06_s07_mod.main(["--epochs", "2", "--out", str(out_png)])
    captured = capsys.readouterr()
    assert rc == 0
    assert "Dice+Focal U-Net" in captured.out
    assert "Notebook" not in captured.out
    assert out_png.is_file()
    raw = out_png.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n" and len(raw) > 5_000
