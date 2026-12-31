"""Proof-of-Build tests for Track 06 / Station 04 (Image Classification, Clever Hans & Grad-CAM)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import pytest
import torch

cv2.setNumThreads(1)
torch.set_num_threads(1)


def test_torchvision_backbones_pyramid_strides_and_flops(sdc_t06_s04_report: dict[str, Any]) -> None:
    """Verify ResNet-18, MobileNetV3-Small, and ConvNeXt-Tiny expose strides [4, 8, 16, 32]."""
    bb = sdc_t06_s04_report["backbones"]
    assert set(bb.keys()) == {"resnet18", "mobilenet_v3_small", "convnext_tiny"}

    for name, stats in bb.items():
        assert stats["pyramid_strides"] == [4, 8, 16, 32], f"{name}: unexpected strides {stats['pyramid_strides']}"
        assert stats["output_shape"] == (1, 1000)
        assert stats["macs"] > 0 and stats["gflops"] > 0
        assert stats["cpu_latency_ms"] > 0

    # Structural parameter hierarchy: MobileNetV3-Small < ResNet-18 < ConvNeXt-Tiny
    assert bb["mobilenet_v3_small"]["params"] < bb["resnet18"]["params"] < bb["convnext_tiny"]["params"]
    assert bb["mobilenet_v3_small"]["macs"] < bb["resnet18"]["macs"] < bb["convnext_tiny"]["macs"]


def test_clever_hans_shortcut_collapses_while_robust_generalizes(sdc_t06_s04_report: dict[str, Any]) -> None:
    """Verify shortcut CNN collapses under watermark swap while background-randomized CNN generalizes."""
    ch = sdc_t06_s04_report["clever_hans"]
    assert ch["shortcut_val_id_acc"] >= 0.90, f"Shortcut ID acc too low: {ch['shortcut_val_id_acc']}"
    assert ch["shortcut_test_shift_acc"] <= 0.48, f"Shortcut failed to collapse: {ch['shortcut_test_shift_acc']}"
    assert ch["shortcut_shift_drop"] >= 0.45, f"Shortcut drop too small: {ch['shortcut_shift_drop']}"

    assert ch["robust_val_id_acc"] >= 0.88, f"Robust ID acc too low: {ch['robust_val_id_acc']}"
    assert ch["robust_test_shift_acc"] >= 0.88, f"Robust shifted acc too low: {ch['robust_test_shift_acc']}"
    assert abs(ch["robust_shift_drop"]) <= 0.10, f"Robust shift drop too large: {ch['robust_shift_drop']}"


def test_gradcam_exposes_shortcut_vs_robust_attribution(sdc_t06_s04_report: dict[str, Any]) -> None:
    """Verify genuine Grad-CAM assigns higher corner mass to shortcut CNN and higher FG mass to robust CNN."""
    gc = sdc_t06_s04_report["gradcam"]
    sc = gc["shortcut"]
    rb = gc["robust"]

    assert sc["mean_corner_mass_ratio"] > rb["mean_corner_mass_ratio"] + 0.08, (
        f"Expected shortcut CNN to attend more to corner watermark: {sc} vs {rb}"
    )
    assert rb["mean_fg_mass_ratio"] > sc["mean_fg_mass_ratio"] + 0.15, (
        f"Expected robust CNN to attend more to foreground geometry: {rb} vs {sc}"
    )
    assert rb["mean_fg_mass_ratio"] >= 0.45


def test_cli_out_generates_valid_png(
    sdc_t06_s04_mod: Any,
    sdc_t06_s04_report: dict[str, Any],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify diagnostic PNG export and CLI main() run cleanly."""
    out_png = tmp_path / "t06_s04_diag.png"
    rc = sdc_t06_s04_mod.main(["--epochs", "2", "--backbone-size", "64", "--out", str(out_png)])
    captured = capsys.readouterr()
    assert rc == 0
    assert "Torchvision Feature Pyramid" in captured.out
    assert out_png.is_file()
    raw = out_png.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n" and len(raw) > 5_000
    assert sdc_t06_s04_report["visual_payload"]["sample_rgb"].shape == (48, 48, 3)
