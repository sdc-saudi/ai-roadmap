"""Proof-of-Build Checkpoint tests for Track 02 / Station 08 (Unsupervised Learning)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib
import pytest
from pydantic import ValidationError

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_scaling_impact_and_svd_pca_verification(
    sdc_t02_s08_mod: Any, sdc_t02_s08_suite: dict[str, Any]
) -> None:
    sp = sdc_t02_s08_suite["scaling_pca"]

    # Unscaled PCA is completely dominated by SAR income magnitude (>99% variance, |loading| > 0.99)
    assert sp["unscaled_pc1_variance_ratio"] > 0.99
    assert sp["unscaled_pc1_income_loading"] > 0.99
    # Scaled PCA spreads variance across features rather than letting income dominate
    assert sp["scaled_pc1_variance_ratio"] < 0.85
    assert sp["scaled_pc1_income_loading"] < 0.50

    # StandardScaler rescues KMeans cluster recovery on mixed-scale features
    assert sp["scaled_kmeans_ari"] > 0.85
    assert sp["scaled_kmeans_ari"] - sp["unscaled_kmeans_ari"] > 0.50

    # PCA reconstruction MSE matches manual SVD U_k Sigma_k V_k^T to machine precision
    assert sp["max_svd_reconstruction_diff"] < 1e-10
    curve = sp["pca_rank_curve"]
    mses = [row["reconstruction_mse"] for row in curve]
    assert all(mses[i + 1] <= mses[i] + 1e-12 for i in range(len(mses) - 1))
    assert mses[-1] < 1e-12

    with pytest.raises(ValidationError):
        sdc_t02_s08_mod.UnsupervisedConfig(k_min=1)
    with pytest.raises(ValidationError):
        sdc_t02_s08_mod.UnsupervisedConfig(hdbscan_min_cluster_size=2)


def test_kmeans_vs_gmm_anisotropic_and_bic_selection(
    sdc_t02_s08_suite: dict[str, Any],
) -> None:
    aniso = sdc_t02_s08_suite["anisotropic"]

    # Full-covariance GMM dramatically beats spherical KMeans++ on elongated ellipses
    assert aniso["gmm_ari"] > 0.90
    assert aniso["gmm_ari"] - aniso["kmeans_ari"] > 0.15
    # BIC model selection picks the exact true component count K=3
    assert aniso["gmm_best_k_bic"] == 3
    assert len(aniso["bic_aic_curve"]) == 5


def test_hdbscan_dbscan_nonconvex_and_noise_detection(
    sdc_t02_s08_suite: dict[str, Any],
) -> None:
    dens = sdc_t02_s08_suite["density"]

    # Spherical KMeans fails on non-convex crescents and flags zero noise points
    assert dens["kmeans"]["core_ari"] < 0.55
    assert dens["kmeans"]["n_noise_detected"] == 0

    # Both HDBSCAN and DBSCAN recover the 2 non-convex crescents without specifying K and flag outliers (-1)
    for key in ("hdbscan", "dbscan"):
        assert dens[key]["n_clusters_found"] == 2
        assert dens[key]["core_ari"] > 0.90
        assert dens[key]["n_noise_detected"] >= 18
        assert dens[key]["outlier_noise_recall"] >= 0.85


def test_internal_validation_and_seed_stability(
    sdc_t02_s08_suite: dict[str, Any],
) -> None:
    ks = sdc_t02_s08_suite["k_sweep"]
    assert ks["best_k_silhouette"] == 3
    assert ks["best_k_davies_bouldin"] == 3
    assert ks["seed_stability_mean_ari"] > 0.95
    assert ks["seed_stability_min_ari"] > 0.90


def test_unsupervised_figure_and_cli_out_export(
    sdc_t02_s08_mod: Any,
    sdc_t02_s08_suite: dict[str, Any],
    sdc_t02_s08_script_path: Path,
    tmp_path: Path,
) -> None:
    fig, axes = sdc_t02_s08_mod.build_unsupervised_figure(sdc_t02_s08_suite, dpi=100)
    try:
        ax_pca, ax_gmm, ax_hdb, ax_sweep = axes.ravel()
        assert "PCA Scree" in ax_pca.get_title()
        assert "GMM" in ax_gmm.get_title()
        assert "HDBSCAN" in ax_hdb.get_title()
        assert "Validation Sweep" in ax_sweep.get_title()
        assert not ax_pca.spines["top"].get_visible()
        assert not ax_sweep.spines["right"].get_visible()
    finally:
        plt.close(fig)

    out_png = tmp_path / "unsupervised_diag.png"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, str(sdc_t02_s08_script_path), "--out", str(out_png), "--dpi", "100"],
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

    station_dir = sdc_t02_s08_script_path.parent.parent
    before_pngs = set(station_dir.rglob("*.png"))
    assert sdc_t02_s08_mod.main([]) == 0
    assert set(station_dir.rglob("*.png")) == before_pngs
