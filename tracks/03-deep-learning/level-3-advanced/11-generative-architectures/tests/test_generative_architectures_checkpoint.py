"""Proof-of-Build acceptance tests for Track 03 / Station 11 (Generative Architectures)."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def test_vae_reparameterization_gradients_and_exact_zero_prior_kl(
    sdc_t03_s11_report: dict[str, Any],
) -> None:
    s = sdc_t03_s11_report["summary"]
    assert abs(s["kl_standard_normal_exact"]) < 1e-10
    assert s["reparam_mu_grad_max"] > 0.1
    assert s["reparam_logvar_grad_max"] > 0.05


def test_vae_posterior_collapse_vs_kl_warmup_and_free_bits(
    sdc_t03_s11_report: dict[str, Any],
) -> None:
    s = sdc_t03_s11_report["summary"]
    # High-beta regime suffers posterior collapse (KL near 0, 0 active units, high recon MSE)
    assert s["vae_collapse_kl"] < 0.10
    assert s["vae_collapse_active_units"] == 0
    assert s["vae_collapse_recon_mse"] > 2.0

    # KL-warmup + free-bits preserves active latent units and slashes reconstruction MSE
    assert s["vae_warmup_active_units"] >= 2
    assert s["vae_warmup_kl"] > 0.5
    assert s["vae_warmup_recon_mse"] < 0.25
    assert s["vae_warmup_recon_mse"] < s["vae_collapse_recon_mse"] * 0.15


def test_ddpm_linear_and_cosine_noise_schedules_preserve_variance(
    sdc_t03_s11_report: dict[str, Any],
) -> None:
    s = sdc_t03_s11_report["summary"]
    ab_lin = sdc_t03_s11_report["ddpm_schedules"]["linear"]
    ab_cos = sdc_t03_s11_report["ddpm_schedules"]["cosine"]
    assert ab_lin[0] > 0.99 and ab_lin[-1] < ab_lin[0]
    assert ab_cos[0] > 0.99 and ab_cos[-1] < 0.05
    assert s["ddpm_variance_preservation_err"] < 1e-12
    assert 0.0 < s["ddpm_cosine_mid_alpha_bar"] < 1.0


def test_rectified_flow_euler_ode_matches_multimodal_distribution(
    sdc_t03_s11_report: dict[str, Any],
) -> None:
    s = sdc_t03_s11_report["summary"]
    assert s["flow_final_loss"] < s["flow_initial_loss"] * 0.75
    assert s["flow_fewstep_mean_err"] < 0.45
    assert s["flow_fewstep_std_err"] < 0.45
    assert s["flow_fewstep_mode_hit_rate"] >= 0.75
    assert s["flow_fewstep_modes_covered"] == 4
    assert s["flow_fewstep_mode_hit_rate"] > s["flow_1step_mode_hit_rate"] + 0.40


def test_diagnostic_png_export(
    sdc_t03_s11_mod: Any,
    sdc_t03_s11_report: dict[str, Any],
    tmp_path: Path,
) -> None:
    out_png = tmp_path / "station11_generative.png"
    sdc_t03_s11_mod.plot_generative_diagnostics(sdc_t03_s11_report, out_path=out_png)
    assert out_png.is_file()
    raw = out_png.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(raw) > 10_000
