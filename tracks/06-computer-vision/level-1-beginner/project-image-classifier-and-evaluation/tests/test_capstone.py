"""End-to-end acceptance tests for Track 06 Level 1 Capstone (sdc_t06_p1_vision_qc)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import pytest
import torch

cv2.setNumThreads(1)
torch.set_num_threads(1)


def test_exif_tag6_and_zero_color_shortcut_and_phash_gate(sdc_t06_p1_report: Any) -> None:
    """Verify EXIF Tag-6 fix, zero color-luminance shortcut, and 0 train-test pHash leaks."""
    assert sdc_t06_p1_report.exif_audit.exif_tag6_fixed is True
    assert sdc_t06_p1_report.exif_audit.raw_shape == (32, 48)
    assert sdc_t06_p1_report.exif_audit.transposed_shape == (48, 32)

    lk = sdc_t06_p1_report.leakage_audit
    # Legacy color-luminance shortcut is completely eliminated
    assert lk.color_shortcut_free is True, f"Color shortcut detected: {lk}"
    assert lk.color_luminance_probe_acc <= 0.42
    assert lk.luminance_spread < 15.0

    # DCT pHash leakage gate catches 100% of injected JPEG bursts and confirms 0 real train-test leaks
    assert lk.train_test_phash_leaks == 0
    assert lk.burst_detector_caught_injected == 4
    assert lk.burst_detector_recall == 1.0
    assert lk.phash_leakage_free is True


def test_classical_baseline_vs_pytorch_cnn_and_safetensors_parity(sdc_t06_p1_report: Any) -> None:
    """Verify HOG+LogReg baseline vs PyTorch transforms.v2 CNN, SafeTensors SHA-256, and <1e-6 parity."""
    models = {m.model_name: m for m in sdc_t06_p1_report.models}
    assert set(models.keys()) == {"cv2_hog_morph_logreg", "pytorch_transforms_v2_cnn"}

    hog_m = models["cv2_hog_morph_logreg"]
    cnn_m = models["pytorch_transforms_v2_cnn"]
    assert hog_m.clean_macro_f1 >= 0.60
    assert cnn_m.clean_macro_f1 >= 0.85, f"PyTorch CNN clean Macro-F1 too low: {cnn_m}"

    ckpt = sdc_t06_p1_report.checkpoint
    assert len(ckpt.sha256) == 64
    assert ckpt.num_tensors >= 8
    assert ckpt.reload_max_abs_diff < 1e-6
    assert ckpt.reload_parity_passed is True

    # Offline torchvision.models backbone contract verified with weights=None
    bb = sdc_t06_p1_report.torchvision_backbone_verified
    assert bb["weights"] is None
    assert bb["output_shape"] == [1, 4]


def test_gradcam_fg_attribution_and_corruption_slices_and_release_gate(sdc_t06_p1_report: Any) -> None:
    """Verify Grad-CAM focuses on foreground defects, corruption slices run, and release gate passes."""
    assert sdc_t06_p1_report.gradcam_fg_attribution_ratio >= 0.45

    slices = sdc_t06_p1_report.corruption_slices
    assert set(slices.keys()) == {"clean", "blur", "low_light", "occlusion"}
    assert slices["clean"].macro_f1 >= 0.85
    assert slices["clean"].ece <= 0.25
    for s_metrics in slices.values():
        assert 0.0 <= s_metrics.accuracy <= 1.0
        assert 0.0 <= s_metrics.ece <= 1.0

    gate = sdc_t06_p1_report.release_gate
    assert gate.passed is True, f"Release gate failed unexpectedly: {gate.failed_checks}"
    assert gate.failed_checks == []


def test_cli_exit_codes_pass_and_strict_gate_fail(
    sdc_t06_p1_pkg: Any,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify CLI returns exit 0 on valid run (writing Pydantic JSON) and exit 1 when gate fails."""
    pass_json = tmp_path / "pass_report.json"
    rc_pass = sdc_t06_p1_pkg.main(
        [
            "--seed",
            "42",
            "--epochs",
            "15",
            "--min-f1",
            "0.82",
            "--output-dir",
            str(tmp_path / "run_pass"),
            "--report-json",
            str(pass_json),
        ]
    )
    out_pass = capsys.readouterr().out
    assert rc_pass == 0, f"Expected exit 0, got {rc_pass}:\n{out_pass}"
    assert "Release Gate: PASS" in out_pass
    parsed = json.loads(pass_json.read_text(encoding="utf-8"))
    assert parsed["release_gate"]["passed"] is True
    assert parsed["checkpoint"]["reload_parity_passed"] is True

    # Trigger intentional release-gate failure (unattainable min-f1=0.9999 with 2 epochs)
    fail_json = tmp_path / "fail_report.json"
    rc_fail = sdc_t06_p1_pkg.main(
        [
            "--seed",
            "42",
            "--epochs",
            "2",
            "--min-f1",
            "0.9999",
            "--output-dir",
            str(tmp_path / "run_fail"),
            "--report-json",
            str(fail_json),
        ]
    )
    out_fail = capsys.readouterr().out
    assert rc_fail == 1, f"Expected exit 1 on strict gate failure, got {rc_fail}:\n{out_fail}"
    assert "Release Gate: FAIL" in out_fail
    parsed_fail = json.loads(fail_json.read_text(encoding="utf-8"))
    assert parsed_fail["release_gate"]["passed"] is False
    assert "clean_f1_ok" in parsed_fail["release_gate"]["failed_checks"]
