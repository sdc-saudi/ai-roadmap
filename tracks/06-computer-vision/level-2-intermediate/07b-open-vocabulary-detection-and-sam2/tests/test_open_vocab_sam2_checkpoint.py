"""Proof-of-Build tests for Track 06 / Station 07b (CLIP vs SigLIP Open-Vocab & SAM 2 Memory Attention)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import pytest
import torch

cv2.setNumThreads(1)
torch.set_num_threads(1)


def test_offline_clip_vs_siglip_and_unseen_novel_grounding(
    sdc_t06_s07b_report: dict[str, Any],
) -> None:
    """Verify offline CLIPModel trains cleanly under InfoNCE & SigLIP and grounds unseen novel prompts."""
    ov = sdc_t06_s07b_report["open_vocab"]
    clip_m = ov["clip_infonce"]
    siglip_m = ov["siglip_sigmoid"]

    assert clip_m["seen_top1_acc"] >= 0.85, f"CLIP seen accuracy too low: {clip_m}"
    assert siglip_m["seen_top1_acc"] >= 0.85, f"SigLIP seen accuracy too low: {siglip_m}"
    assert siglip_m["unseen_novel_top1_acc"] >= 0.50, (
        f"SigLIP unseen novel compositional generalization too low: {siglip_m}"
    )
    assert math.isfinite(siglip_m["small_batch_b4_loss"]) and siglip_m["small_batch_b4_loss"] > 0.0

    # Open-vocabulary region grounding with batched_nms must accurately localize unseen novel objects
    novel_ious = ov["novel_prompt_grounding_ious"]
    assert set(novel_ious.keys()) == {"yellow triangle", "green square"}
    assert all(v >= 0.65 for v in novel_ious.values()), f"Weak novel grounding IoUs: {novel_ious}"


def test_promptable_mask_decoder_switches_targets_cleanly(
    sdc_t06_s07b_report: dict[str, Any],
) -> None:
    """Verify promptable multi-mask decoder outputs 3 masks + IoUs and disambiguates Target A vs Target B."""
    ps = sdc_t06_s07b_report["promptable_sam"]
    for key in ("target_A", "target_B"):
        res = ps[key]
        assert len(res["pred_ious"]) == 3
        assert 0 <= res["selected_mask_index"] < 3
        assert res["target_iou"] >= 0.75, f"{key} IoU too low: {res['target_iou']}"
        assert res["leakage_on_other"] <= 0.10, f"{key} leaked onto non-prompted object: {res['leakage_on_other']}"


def test_sam2_streaming_memory_propagation_beats_static_and_recovers_post_occlusion(
    sdc_t06_s07b_report: dict[str, Any],
) -> None:
    """Verify SAM 2 memory-bank cross-attention tracks across 8 frames and recovers after Frame-4 occlusion."""
    vid = sdc_t06_s07b_report["sam2_video"]
    assert len(vid["sam2_frame_ious"]) == 8
    assert vid["sam2_frame_ious"][0] == 1.0
    assert vid["sam2_mean_iou"] >= 0.70, f"SAM 2 mean IoU too low: {vid['sam2_frame_ious']}"
    assert vid["sam2_mean_iou"] > vid["static_mean_iou"] + 0.30, (
        f"Expected SAM 2 ({vid['sam2_mean_iou']}) > static ({vid['static_mean_iou']}) + 0.30"
    )
    assert vid["post_occlusion_iou"] >= 0.65, (
        f"Failed to recover after Frame-4 occlusion: {vid['sam2_frame_ious']}"
    )


def test_cli_out_generates_valid_png(
    sdc_t06_s07b_mod: Any,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify CLI main() runs cleanly in-process and saves a valid 3-panel PNG."""
    out_png = tmp_path / "t06_s07b_diag.png"
    rc = sdc_t06_s07b_mod.main(["--fast", "--out", str(out_png)])
    captured = capsys.readouterr()
    assert rc == 0
    assert "SAM 2 Streaming Memory Propagation" in captured.out
    assert out_png.is_file()
    raw = out_png.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n" and len(raw) > 5_000
