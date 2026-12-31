"""Proof-of-Build tests for Track 06 / Station 06 (GIoU/CIoU, batched_nms, FPN/FCOS & DETR Hungarian)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import pytest
import torch

cv2.setNumThreads(1)
torch.set_num_threads(1)


def test_disjoint_box_autograd_iou_zero_grad_vs_giou_ciou_convergence(
    sdc_t06_s06_report: dict[str, Any],
) -> None:
    """Verify exact 0.0 gradient for 1-IoU on non-overlapping boxes vs strong GIoU/CIoU convergence."""
    proof = sdc_t06_s06_report["box_loss_proof"]
    assert proof["initial_iou"] == 0.0
    losses = proof["losses"]

    assert losses["iou"]["initial_grad_norm"] == 0.0
    assert losses["iou"]["final_iou"] == 0.0
    assert losses["iou"]["steps_to_iou_50"] is None

    assert losses["giou"]["initial_grad_norm"] > 0.0
    assert losses["ciou"]["initial_grad_norm"] > 0.0
    assert losses["giou"]["final_iou"] >= 0.85, f"GIoU failed to converge: {losses['giou']}"
    assert losses["ciou"]["final_iou"] >= 0.90, f"CIoU failed to converge: {losses['ciou']}"
    assert losses["ciou"]["aspect_ratio_error"] < 0.15


def test_class_aware_batched_nms_beats_agnostic_nms_on_overlapping_classes(
    sdc_t06_s06_report: dict[str, Any],
) -> None:
    """Verify class-agnostic NMS drops overlapping distinct-class boxes while batched_nms preserves all classes."""
    nms_d = sdc_t06_s06_report["nms_demo"]
    assert nms_d["cross_class_iou"] > 0.55
    assert nms_d["raw_proposal_count"] == 9
    assert nms_d["batched_count"] == 3
    assert nms_d["agnostic_count"] == 2
    assert nms_d["batched_class_recall"] == 1.0
    assert nms_d["agnostic_class_recall"] < nms_d["batched_class_recall"]


def test_fpn_multiscale_fcos_and_detr_hungarian_with_coco_map(
    sdc_t06_s06_report: dict[str, Any],
) -> None:
    """Verify real FeaturePyramidNetwork shapes, FCOS scale assignment, DETR 1-to-1 matching, and COCO mAP."""
    fpn_d = sdc_t06_s06_report["fpn_detr"]
    assert fpn_d["fpn_shapes"] == {
        "P3": [1, 64, 16, 16],
        "P4": [1, 64, 8, 8],
        "P5": [1, 64, 4, 4],
    }

    fcos = fpn_d["fcos_assignment"]
    assert fcos["total_assigned_gts"] == 3
    for lvl in ("P3", "P4", "P5"):
        assert fcos["levels"][lvl]["assigned_gt_count"] == 1
        assert fcos["levels"][lvl]["positive_cell_count"] >= 1

    hung = fpn_d["detr_hungarian"]
    assert len(hung["query_indices"]) == 3
    assert len(set(hung["query_indices"])) == 3
    assert set(hung["gt_indices"]) == {0, 1, 2}
    assert all(v >= 0.80 for v in hung["matched_ious"])

    coco = fpn_d["coco_eval"]
    assert len(coco["batched_nms"]["per_threshold_mAP"]) == 10
    assert coco["batched_nms"]["AP50"] >= 0.90
    assert coco["detr_hungarian_no_nms"]["AP50"] >= 0.95
    assert coco["batched_nms"]["mAP_50_95"] > coco["agnostic_nms"]["mAP_50_95"] + 0.10
    assert coco["batched_nms"]["mAP_50_95"] > coco["raw_dense"]["mAP_50_95"] + 0.25
    assert coco["detr_hungarian_no_nms"]["mAP_50_95"] > coco["agnostic_nms"]["mAP_50_95"] + 0.15


def test_cli_out_generates_valid_png(
    sdc_t06_s06_mod: Any,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify CLI main() runs cleanly in-process and saves a valid 3-panel PNG."""
    out_png = tmp_path / "t06_s06_diag.png"
    rc = sdc_t06_s06_mod.main(["--out", str(out_png)])
    captured = capsys.readouterr()
    assert rc == 0
    assert "COCO mAP@[.50:.95]:" in captured.out
    assert "Notebook" not in captured.out
    assert out_png.is_file()
    raw = out_png.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n" and len(raw) > 5_000
