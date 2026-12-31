"""Proof-of-Build acceptance tests for Track 06 / Station 03 (Feature Extraction & Augmentation)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import pytest
import torch

cv2.setNumThreads(1)
torch.set_num_threads(1)


def test_transforms_v2_target_synchronization(sdc_t06_s03_report: dict[str, Any]) -> None:
    aug = sdc_t06_s03_report["augmentation"]
    # Legacy image-only horizontal flip silently destroys box & mask alignment
    assert aug["stale_flip_box_iou"] < 0.15
    assert aug["stale_flip_mask_iou"] < 0.15
    # torchvision.transforms.v2 keeps Image + BoundingBoxes + Mask perfectly synchronized
    assert aug["sync_flip_box_iou"] >= 0.99
    assert aug["sync_flip_mask_iou"] >= 0.99
    assert aug["joint_affine_mask_iou"] >= 0.90
    assert aug["joint_affine_box_iou"] >= 0.85
    assert aug["rrc_boxes_in_bounds"] is True
    assert aug["rrc_surviving_boxes"] >= 1


def test_true_2x2_l2hys_hog_and_orb_descriptors(sdc_t06_s03_report: dict[str, Any]) -> None:
    hog = sdc_t06_s03_report["hog_orb"]
    # 7x7 overlapping 2x2 cell blocks * 4 cells * 9 bins = 1764 dimensions
    assert hog["custom_hog_dim"] == 1764
    assert hog["cv2_hog_dim"] == 1764
    # L2-Hys block normalization grants strong photometric invariance while separating orientations
    assert hog["custom_cos_same_dimmed"] >= 0.98
    assert hog["cv2_cos_same_dimmed"] >= 0.98
    assert hog["custom_cos_vert_vs_horiz"] < 0.35
    assert hog["cv2_cos_vert_vs_horiz"] < 0.35
    assert hog["custom_cos_vert_vs_diag"] < 0.70
    # ORB extracts 32-byte (256-bit) binary descriptors with low Hamming distance across brightness shift
    assert hog["orb_keypoints_count"] >= 30
    assert hog["orb_descriptor_bytes"] == 32
    assert hog["orb_matched_count"] >= 20
    assert hog["orb_top_mean_hamming"] < 35.0


def test_phash_dhash_visual_leakage_detector(sdc_t06_s03_report: dict[str, Any]) -> None:
    lk = sdc_t06_s03_report["leakage"]
    assert lk["total_images"] == 16
    assert lk["discovered_phash_clusters"] == lk["true_burst_groups"] == 4
    # Clean Hamming-distance margin separates intra-burst near-duplicates from distinct scenes
    assert lk["max_intra_group_phash"] <= lk["phash_threshold"]
    assert lk["min_inter_group_phash"] > lk["phash_threshold"] + 4
    assert lk["phash_precision"] == 1.0
    assert lk["phash_recall"] == 1.0
    # Naive random split leaks near-duplicate frames; cluster-grouped split has zero cross-split leakage
    assert lk["naive_split_leak_pairs"] > 0
    assert lk["grouped_split_leak_pairs"] == 0


def test_cli_out_png_export(
    sdc_t06_s03_mod: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_png = tmp_path / "t06_s03_diag.png"
    rc = sdc_t06_s03_mod.main(["--out", str(out_png)])
    captured = capsys.readouterr()
    assert rc == 0
    assert "transforms.v2 Sync:" in captured.out
    assert out_png.is_file()
    raw = out_png.read_bytes()
    assert raw.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(raw) > 5_000
