"""Proof-of-Build Checkpoint tests for Station Zero / Module 13 (Probability, Statistics & Info Theory)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_bayes_posterior_reveals_base_rate_effect_and_validates_inputs(prob_mod: Any) -> None:
    # 1% true prevalence, 95% sensitivity, 5% false positive rate -> posterior ~ 16.1%
    post = prob_mod.bayes_posterior_update(prior=0.01, sensitivity=0.95, false_positive_rate=0.05)
    expected = (0.95 * 0.01) / (0.95 * 0.01 + 0.05 * 0.99)
    assert np.isclose(post, expected, atol=1e-12)
    assert post < 0.20

    with pytest.raises(ValueError, match="prior"):
        prob_mod.bayes_posterior_update(prior=1.2, sensitivity=0.9, false_positive_rate=0.05)


def test_beta_binomial_map_shrinks_small_sample_and_converges_to_mle(prob_mod: Any) -> None:
    small = prob_mod.beta_binomial_mle_map(successes=2, trials=2, alpha_prior=3.0, beta_prior=3.0)
    assert np.isclose(small["mle"], 1.0)
    assert 0.5 < small["map"] < 1.0  # avoids extreme 100% overfitting

    large = prob_mod.beta_binomial_mle_map(successes=720, trials=1000, alpha_prior=3.0, beta_prior=3.0)
    assert abs(large["mle"] - large["map"]) < 0.005


def test_gamma_latency_fit_captures_right_tail_better_than_normal(prob_mod: Any) -> None:
    rng = np.random.default_rng(42)
    latencies = rng.gamma(shape=2.5, scale=40.0, size=1000)
    profile = prob_mod.fit_gamma_latency_profile(latencies)

    assert profile["empirical_p50"] < profile["empirical_p95"] < profile["empirical_p99"]
    gamma_p99_err = abs(profile["gamma_p99"] - profile["empirical_p99"])
    normal_p99_err = abs(profile["normal_p99"] - profile["empirical_p99"])
    assert gamma_p99_err < normal_p99_err
    assert profile["normal_neg_mass"] > 0.01  # Normal falsely assigns mass to negative latency

    with pytest.raises(ValueError, match="strictly positive"):
        prob_mod.fit_gamma_latency_profile(np.array([-5.0] * 12))


def test_student_t_wider_than_normal_ci_and_bootstrap_is_deterministic(prob_mod: Any) -> None:
    rng = np.random.default_rng(99)
    sample = rng.gamma(shape=2.2, scale=50.0, size=10)
    res1 = prob_mod.compare_confidence_intervals(sample, confidence=0.95, n_resamples=1500, seed=7)
    res2 = prob_mod.compare_confidence_intervals(sample, confidence=0.95, n_resamples=1500, seed=7)

    normal_width = res1["normal_ci"][1] - res1["normal_ci"][0]
    t_width = res1["student_t_ci"][1] - res1["student_t_ci"][0]
    assert t_width > normal_width
    assert res1["student_t_ci"][0] < res1["mean"] < res1["student_t_ci"][1]
    assert res1["bootstrap_ci"] == res2["bootstrap_ci"]


def test_information_theory_identities_gibbs_asymmetry_and_llm_perplexity(prob_mod: Any) -> None:
    p = np.array([0.55, 0.25, 0.12, 0.05, 0.03], dtype=np.float64)
    q = np.array([0.30, 0.30, 0.20, 0.12, 0.08], dtype=np.float64)

    h_p = prob_mod.shannon_entropy(p, base=2.0)
    h_pq = prob_mod.cross_entropy(p, q, base=2.0)
    kl_pq = prob_mod.kl_divergence(p, q, base=2.0)
    kl_qp = prob_mod.kl_divergence(q, p, base=2.0)

    assert np.isclose(prob_mod.kl_divergence(p, p, base=2.0), 0.0, atol=1e-12)
    assert kl_pq > 0.0  # Gibbs' inequality
    assert not np.isclose(kl_pq, kl_qp)  # KL asymmetry
    assert np.isclose(h_pq, h_p + kl_pq, atol=1e-12)

    # Shift-invariance of log-softmax under huge logits (numerical stability)
    base_logits = np.array([3.0, 1.0, 0.0, -2.0], dtype=np.float64)
    shifted = base_logits + 1000.0
    out_base = prob_mod.llm_next_token_loss_and_perplexity(base_logits, target_idx=0)
    out_shift = prob_mod.llm_next_token_loss_and_perplexity(shifted, target_idx=0)
    assert np.isclose(out_base["cross_entropy_nats"], out_shift["cross_entropy_nats"], atol=1e-12)
    assert np.isclose(out_base["perplexity"], np.exp(out_base["cross_entropy_nats"]), atol=1e-12)
    assert out_base["perplexity"] > 1.0

    with pytest.raises(ValueError, match="sum to 1.0"):
        prob_mod.shannon_entropy([0.5, 0.2])


def test_figures_and_cli_out_export_with_zero_stray_pngs(
    prob_mod: Any, prob_script_path: Path, tmp_path: Path
) -> None:
    fig1, (ax_lat, ax_ci), summary1 = prob_mod.build_distributions_and_ci_figure(seed=42, dpi=100)
    try:
        assert ax_lat.get_title().strip() != ""
        assert ax_ci.get_title().strip() != ""
        assert summary1["student_t_width"] > summary1["normal_ci_width"]
        assert not ax_lat.spines["top"].get_visible()
        assert not ax_ci.spines["right"].get_visible()
    finally:
        plt.close(fig1)

    fig2, (ax_map, ax_kl), summary2 = prob_mod.build_info_theory_and_bayes_figure(dpi=100)
    try:
        assert ax_map.get_xscale() == "log"
        assert ax_kl.get_ylim()[0] == 0.0
        assert summary2["kl_pq_bits"] > 0.0
    finally:
        plt.close(fig2)

    out_png = tmp_path / "prob_ci.png"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, str(prob_script_path), "--out", str(out_png), "--dpi", "100"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_png.is_file()
    raw = out_png.read_bytes()
    assert raw.startswith(PNG_MAGIC)
    assert len(raw) > 5_000

    module_dir = prob_script_path.parent.parent
    before_pngs = set(module_dir.rglob("*.png"))
    assert prob_mod.main([]) == 0
    assert set(module_dir.rglob("*.png")) == before_pngs
