"""Proof-of-Build acceptance tests for Track 03 / Station 12 (Representation & Contrastive Learning)."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def test_symmetric_infonce_exact_symmetry_and_oneway_asymmetry(
    sdc_t03_s12_report: dict[str, Any],
) -> None:
    s = sdc_t03_s12_report["summary"]
    assert s["infonce_symmetry_max_diff"] < 1e-6
    assert s["infonce_oneway_asymmetry_diff"] > 0.10


def test_infonce_and_siglip_losses_converge_cleanly(
    sdc_t03_s12_report: dict[str, Any],
) -> None:
    s = sdc_t03_s12_report["summary"]
    assert s["infonce_final_loss"] < s["infonce_initial_loss"] * 0.70
    assert s["siglip_final_loss"] < s["siglip_initial_loss"] * 0.25


def test_svd_effective_rank_and_std_detect_representation_collapse(
    sdc_t03_s12_report: dict[str, Any],
) -> None:
    s = sdc_t03_s12_report["summary"]
    # Naive-MSE positive-only encoder collapses to near rank-1 constant vector
    assert s["collapsed_effective_rank"] < 1.5
    assert s["collapsed_mean_dim_std"] < 0.01

    # InfoNCE and SigLIP preserve high effective rank and healthy per-dim spread
    assert s["infonce_effective_rank"] >= 4.5
    assert s["infonce_mean_dim_std"] > 0.15
    assert s["siglip_effective_rank"] >= 6.0
    assert s["siglip_mean_dim_std"] > 0.15


def test_frozen_ssl_linear_probe_beats_random_and_collapsed_encoders(
    sdc_t03_s12_report: dict[str, Any],
) -> None:
    s = sdc_t03_s12_report["summary"]
    assert s["infonce_frozen_probe_acc"] >= 0.90
    assert s["siglip_frozen_probe_acc"] >= 0.85
    assert s["infonce_frozen_probe_acc"] > s["random_frozen_probe_acc"] + 0.50
    assert s["siglip_frozen_probe_acc"] > s["random_frozen_probe_acc"] + 0.45
    assert s["infonce_frozen_probe_acc"] > s["collapsed_frozen_probe_acc"] + 0.45


def test_diagnostic_png_export(
    sdc_t03_s12_mod: Any,
    sdc_t03_s12_report: dict[str, Any],
    tmp_path: Path,
) -> None:
    out_png = tmp_path / "station12_contrastive.png"
    sdc_t03_s12_mod.plot_contrastive_diagnostics(sdc_t03_s12_report, out_path=out_png)
    assert out_png.is_file()
    raw = out_png.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(raw) > 10_000
