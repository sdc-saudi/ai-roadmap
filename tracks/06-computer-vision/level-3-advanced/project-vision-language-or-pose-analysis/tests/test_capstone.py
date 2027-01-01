"""End-to-end acceptance tests for Track 06 Level 3 Capstone (`sdc_t06_p3_vlm_pose`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import pytest
import torch

cv2.setNumThreads(1)
torch.set_num_threads(1)


def test_pose_optical_flow_and_2plus1d_action_leakage_audit(sdc_t06_p3_report: Any) -> None:
    """Verify Farneback optical flow, GroupNorm heatmap pose (PCK/OKS), and (2+1)D leakage audit."""
    pv = sdc_t06_p3_report.pose_video
    assert pv.farneback_mean_flow_mag > 0.05
    assert pv.pose_pck_015 >= 0.80
    assert pv.pose_coco_oks >= 0.65
    assert pv.action_grouped_acc >= 0.85
    assert pv.action_leaked_acc >= 0.90
    assert pv.leakage_inflation_gap >= 0.25
    assert pv.leakage_audit_detected is True


def test_vlm_dynamic_tiling_pixelshuffle_qwen2_grounding_and_pope(sdc_t06_p3_report: Any) -> None:
    """Verify dynamic tiling PSNR gain, PixelShuffle 4x compression, offline Qwen2 & POPE audit."""
    vlm = sdc_t06_p3_report.vlm_grounding
    assert vlm.psnr_gain_db > 3.5
    assert vlm.raw_visual_tokens == 192
    assert vlm.compressed_visual_tokens == 48
    assert vlm.pixelshuffle_compression_ratio == 4.0
    assert vlm.qwen2_logits_shape == [1, 54, 256]
    assert vlm.mean_grounding_iou >= 0.85
    assert vlm.mean_grounding_iou > vlm.wrong_aspect_iou + 0.30
    assert vlm.pope_grounded_hallucination <= 0.20
    assert vlm.pope_grounded_hallucination < vlm.pope_yes_biased_hallucination - 0.30
    assert vlm.pope_grounded_f1 >= 0.85


def test_patchcore_drift_adversarial_patch_bias_and_safetensors_parity(sdc_t06_p3_report: Any) -> None:
    """Verify PatchCore AUROC, visual drift alerts, PGD patch recovery, bias gate & SafeTensors parity."""
    rob = sdc_t06_p3_report.robustness
    assert rob.patchcore_image_auroc >= 0.90
    assert rob.drift_clean_alert is False
    assert rob.drift_defocus_alert is True
    assert rob.drift_low_light_psi > 0.30
    assert rob.drift_hsv_wasserstein > 0.12
    assert rob.adv_std_clean_acc >= 0.85
    assert rob.adv_defended_patched_acc >= 0.84
    assert rob.adv_defended_patched_acc >= rob.adv_std_patched_acc
    assert rob.subgroup_hardened_worst_acc >= 0.82
    assert rob.subgroup_hardened_acc_gap <= 0.14
    assert rob.subgroup_hardened_fpr_gap <= 0.08
    assert rob.subgroup_hardened_worst_acc > rob.subgroup_std_worst_acc + 0.15

    st = sdc_t06_p3_report.safetensors
    assert len(st.pose_sha256) == 64 and len(st.action_sha256) == 64
    assert st.pose_reload_max_diff < 1e-6
    assert st.action_reload_max_diff < 1e-6
    assert st.reload_parity_passed is True

    assert sdc_t06_p3_report.release_gate.passed is True
    assert sdc_t06_p3_report.release_gate.failed_checks == []


def test_cli_exit_codes_pass_and_strict_gate_fail(
    sdc_t06_p3_pkg: Any,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify CLI emits Pydantic JSON and exits 0 on PASS and 1 on strict threshold FAIL."""
    pass_json = tmp_path / "p3_pass.json"
    rc_pass = sdc_t06_p3_pkg.main(
        [
            "--seed",
            "42",
            "--pose-epochs",
            "1",
            "--action-epochs",
            "1",
            "--robust-epochs",
            "1",
            "--pgd-steps",
            "2",
            "--min-pck",
            "0.0",
            "--min-oks",
            "0.0",
            "--min-action-acc",
            "0.0",
            "--min-grounding-iou",
            "0.0",
            "--min-patchcore-auroc",
            "0.0",
            "--min-worst-group-acc",
            "0.0",
            "--max-disparity-gap",
            "1.0",
            "--output-dir",
            str(tmp_path / "art_pass"),
            "--report-json",
            str(pass_json),
        ]
    )
    out_pass = capsys.readouterr().out
    assert rc_pass == 0, f"Expected exit 0, got {rc_pass}:\n{out_pass}"
    assert "Release Gate: PASS" in out_pass
    parsed_pass = json.loads(pass_json.read_text(encoding="utf-8"))
    assert parsed_pass["release_gate"]["passed"] is True
    assert parsed_pass["safetensors"]["reload_parity_passed"] is True

    fail_json = tmp_path / "p3_fail.json"
    rc_fail = sdc_t06_p3_pkg.main(
        [
            "--seed",
            "42",
            "--pose-epochs",
            "1",
            "--action-epochs",
            "1",
            "--robust-epochs",
            "1",
            "--pgd-steps",
            "2",
            "--min-grounding-iou",
            "0.999",
            "--output-dir",
            str(tmp_path / "art_fail"),
            "--report-json",
            str(fail_json),
        ]
    )
    out_fail = capsys.readouterr().out
    assert rc_fail == 1, f"Expected exit 1 on strict gate failure, got {rc_fail}:\n{out_fail}"
    assert "Release Gate: FAIL" in out_fail
    parsed_fail = json.loads(fail_json.read_text(encoding="utf-8"))
    assert parsed_fail["release_gate"]["passed"] is False
    assert "vlm_grounding_iou_ok" in parsed_fail["release_gate"]["failed_checks"]
