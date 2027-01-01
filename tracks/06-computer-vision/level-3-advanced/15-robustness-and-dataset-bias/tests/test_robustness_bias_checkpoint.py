"""Proof-of-build checkpoint tests for Track 06 / Station 15 (Robustness, Adversarial Patch & Bias)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import torch

cv2.setNumThreads(1)
torch.set_num_threads(1)


def test_visual_drift_laplacian_blur_psi_wasserstein_and_embedding_shift(
    sdc_t06_s15_report: dict[str, Any],
) -> None:
    """Verify visual drift monitor passes clean stream and flags defocus, low-light, and lens fog."""
    streams = sdc_t06_s15_report["drift"]["streams"]
    assert streams["clean_val"]["drift_alert"] is False
    assert streams["clean_val"]["illumination_psi"] < 0.08
    assert streams["clean_val"]["focus_ratio_vs_ref"] > 0.80

    assert streams["defocus_blur"]["blur_alert"] is True
    assert streams["defocus_blur"]["focus_ratio_vs_ref"] < 0.35

    assert streams["low_light_shift"]["illumination_alert"] is True
    assert streams["low_light_shift"]["illumination_psi"] > 0.30
    assert streams["low_light_shift"]["hsv_wasserstein"] > 0.12

    assert streams["lens_fog_occlusion"]["drift_alert"] is True
    assert streams["lens_fog_occlusion"]["cnn_embedding_shift"] > streams["clean_val"]["cnn_embedding_shift"] * 2.0


def test_physical_pgd_adversarial_patch_attack_and_defense_recovery(
    sdc_t06_s15_report: dict[str, Any],
) -> None:
    """Verify 12x12 PGD physical patch collapses standard CNN and hardened + squeeze defense recovers."""
    adv = sdc_t06_s15_report["adversarial_patch"]
    assert adv["patch_size"] == 12
    assert adv["std_clean_acc"] >= 0.90
    assert adv["std_attack_drop"] >= 0.25
    assert adv["std_patched_acc"] <= 0.70

    assert adv["hardened_clean_acc"] >= 0.88
    assert adv["defended_patched_acc"] >= 0.84
    assert adv["defense_recovery_gain"] >= 0.20


def test_subgroup_accuracy_fpr_disparity_gate_and_png_cli(
    sdc_t06_s15_mod: Any,
    sdc_t06_s15_report: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Verify standard CNN triggers DISPARITY_ALERT while hardened CNN passes strict cohort gate."""
    std_b = sdc_t06_s15_report["subgroup_std"]
    hard_b = sdc_t06_s15_report["subgroup_hardened"]

    assert std_b["gate_status"] == "DISPARITY_ALERT"
    assert std_b["acc_disparity_gap"] >= 0.20
    assert std_b["worst_group_acc"] < 0.80

    assert hard_b["gate_status"] == "PASS"
    assert hard_b["worst_group_acc"] >= 0.82
    assert hard_b["acc_disparity_gap"] <= 0.14
    assert hard_b["fpr_disparity_gap"] <= 0.08
    assert hard_b["worst_group_acc"] > std_b["worst_group_acc"] + 0.15

    out_png = tmp_path / "s15_robustness_bias.png"
    rc = sdc_t06_s15_mod.main(["--seed", "42", "--fast", "--out", str(out_png)])
    assert rc == 0
    raw = out_png.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(raw) > 5_000
