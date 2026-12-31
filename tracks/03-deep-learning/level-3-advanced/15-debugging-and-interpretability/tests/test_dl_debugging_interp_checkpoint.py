"""Proof-of-Build acceptance tests for Track 03 / Station 15 (Hooks, Overfit Gate, IG & SAE)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt


def test_overfit_one_batch_sanity_gate(sdc_t03_s15_report: Any) -> None:
    """Overfit-One-Batch drops loss > 95% on a healthy network and catches a broken update path."""
    og = sdc_t03_s15_report.overfit_gate
    assert og.healthy_passed is True
    assert og.healthy_loss_drop_pct >= 95.0
    assert og.healthy_final_loss < 0.05
    assert og.broken_passed is False


def test_pytorch_hooks_catch_dead_relu_exploding_and_nan(sdc_t03_s15_report: Any) -> None:
    """Forward and full-backward hooks confirm healthy run and catch Dead-ReLU, Exploding, and NaN."""
    assert sdc_t03_s15_report.hook_healthy.status == "HEALTHY"
    assert sdc_t03_s15_report.hook_healthy.alerts == []

    dead = sdc_t03_s15_report.hook_dead_relu
    assert dead.status == "PATHOLOGY_DETECTED"
    assert any(a.startswith("DEAD_RELU_SATURATION:") for a in dead.alerts)
    assert dead.dead_relu_ratios["relu1"] >= 0.85

    exp = sdc_t03_s15_report.hook_exploding
    assert exp.status == "PATHOLOGY_DETECTED"
    assert any(a.startswith("EXPLODING_GRAD:") for a in exp.alerts)

    nan_snap = sdc_t03_s15_report.hook_nan
    assert nan_snap.status == "PATHOLOGY_DETECTED"
    assert nan_snap.non_finite_detected is True
    assert "CRITICAL_NON_FINITE_TENSOR" in nan_snap.alerts


def test_integrated_gradients_completeness_and_feature_isolation(sdc_t03_s15_report: Any) -> None:
    """Integrated Gradients satisfies the Completeness Axiom (< 1e-2) and isolates signal features 0 & 1."""
    ig = sdc_t03_s15_report.ig_audit
    assert ig.completeness_abs_error < 1e-2
    assert set(ig.top2_feature_indices) == {0, 1}
    assert abs(ig.attributions[0]) > ig.noise_max_abs_attr * 3.0
    assert abs(ig.attributions[1]) > ig.noise_max_abs_attr * 3.0


def test_sae_recovers_sparse_features_with_high_r2(sdc_t03_s15_report: Any) -> None:
    """Overcomplete SAE achieves low active L0 sparsity, high reconstruction R^2, and feature recovery."""
    sae = sdc_t03_s15_report.sae_audit
    assert sae.d_dict > sae.d_in
    assert sae.reconstruction_r2 >= 0.85
    assert sae.mean_l0_active <= 5.0
    assert sae.active_fraction <= 0.25
    assert sae.mean_max_feature_cosine >= 0.85


def test_diagnostics_interp_png_export(sdc_t03_s15_mod: Any, sdc_t03_s15_report: Any, tmp_path: Path) -> None:
    """Diagnostic 3-panel plot writes a valid PNG artifact."""
    out_png = tmp_path / "dl_diag_interp.png"
    fig = sdc_t03_s15_mod.plot_diagnostics_interp(sdc_t03_s15_report, out_path=out_png)
    plt.close(fig)
    assert out_png.is_file()
    assert out_png.read_bytes()[:4] == b"\x89PNG"
