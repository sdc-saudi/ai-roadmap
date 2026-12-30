#!/usr/bin/env python3
"""Station 08: Unsupervised Learning — Scaling vs Unscaled, SVD PCA, K-Means++ vs GMM (BIC/AIC) & HDBSCAN/DBSCAN."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.cluster import DBSCAN, HDBSCAN, KMeans
from sklearn.datasets import make_moons
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


class UnsupervisedConfig(BaseModel):
    """Validated configuration contract for deterministic unsupervised learning experiments."""

    n_customers_per_cluster: int = Field(default=140, ge=40, le=500)
    k_min: int = Field(default=2, ge=2, le=4)
    k_max: int = Field(default=6, ge=4, le=10)
    hdbscan_min_cluster_size: int = Field(default=15, ge=5, le=60)
    seed: int = Field(default=42, ge=0)


def make_mixed_scale_customers(
    n_per_cluster: int = 140, seed: int = 42
) -> tuple[pd.DataFrame, np.ndarray]:
    """Generate 3 realistic mixed-scale customer segments where SAR income dwarfs other units.

    True segments are cleanly separated across age, monthly transactions, tenure, and savings ratio,
    while annual_income_sar has huge numeric scale (~20,000..220,000 SAR) and wide within-segment spread.
    """
    rng = np.random.default_rng(seed)
    frames: list[pd.DataFrame] = []
    labels: list[np.ndarray] = []

    specs = [
        # (segment_id, income_mu, income_sd, age_mu, tx_mu, tenure_mu, savings_mu)
        # Geometrically well-separated triangular centers in (age, tx, tenure, savings) so K=3 wins BOTH Silhouette & DB
        (0, 95_000.0, 38_000.0, 24.0, 46.0, 10.0, 0.08),   # Young high-frequency digital spenders
        (1, 105_000.0, 38_000.0, 52.0, 12.0, 62.0, 0.38),  # Mature conservative high-savers
        (2, 112_000.0, 38_000.0, 48.0, 48.0, 16.0, 0.36),  # High-activity affluent professionals (orthogonal 3rd vertex)
    ]
    for seg_id, inc_mu, inc_sd, age_mu, tx_mu, ten_mu, sav_mu in specs:
        income = np.clip(rng.normal(inc_mu, inc_sd, n_per_cluster), 24_000.0, 240_000.0)
        age = np.clip(rng.normal(age_mu, 2.8, n_per_cluster), 19.0, 72.0)
        tx = np.clip(rng.normal(tx_mu, 3.2, n_per_cluster), 1.0, 75.0)
        tenure = np.clip(rng.normal(ten_mu, 4.0, n_per_cluster), 1.0, 96.0)
        savings = np.clip(rng.normal(sav_mu, 0.025, n_per_cluster), 0.01, 0.65)
        # Correlated digital spend ratio (drives PCA dimensionality reduction)
        digital_ratio = np.clip(0.85 - 1.4 * savings + rng.normal(0.0, 0.04, n_per_cluster), 0.05, 0.99)
        frames.append(
            pd.DataFrame(
                {
                    "annual_income_sar": income,
                    "age_years": age,
                    "monthly_tx_count": tx,
                    "tenure_months": tenure,
                    "savings_ratio": savings,
                    "digital_spend_ratio": digital_ratio,
                }
            )
        )
        labels.append(np.full(n_per_cluster, seg_id, dtype=np.int64))

    X_df = pd.concat(frames, ignore_index=True)
    y_true = np.concatenate(labels)
    perm = rng.permutation(len(X_df))
    return X_df.iloc[perm].reset_index(drop=True), y_true[perm]


def analyze_scaling_and_svd_pca(
    X_df: pd.DataFrame, y_true: np.ndarray, seed: int = 42
) -> dict[str, Any]:
    """Contrast unscaled vs StandardScaler KMeans & PCA, and verify PCA against manual SVD."""
    X_raw = X_df.to_numpy(dtype=np.float64)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    # 1. Unscaled vs Scaled KMeans (K=3)
    km_raw = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=seed).fit(X_raw)
    km_scaled = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=seed).fit(X_scaled)

    ari_raw = float(adjusted_rand_score(y_true, km_raw.labels_))
    ari_scaled = float(adjusted_rand_score(y_true, km_scaled.labels_))
    sil_raw = float(silhouette_score(X_raw, km_raw.labels_))
    sil_scaled = float(silhouette_score(X_scaled, km_scaled.labels_))

    # 2. Unscaled vs Scaled PCA (prove unscaled PC1 is ~100% dominated by SAR income)
    pca_raw = PCA(random_state=seed).fit(X_raw)
    pca_scaled = PCA(random_state=seed).fit(X_scaled)

    # 3. Direct SVD verification on scaled centered data: X_s = U S V^T
    X_centered = X_scaled - X_scaled.mean(axis=0, keepdims=True)
    u_mat, s_vals, vt_mat = np.linalg.svd(X_centered, full_matrices=False)

    rank_curve: list[dict[str, float]] = []
    max_svd_reconstruction_diff = 0.0
    for k in range(1, X_scaled.shape[1] + 1):
        pca_k = PCA(n_components=k, random_state=seed)
        z_k = pca_k.fit_transform(X_scaled)
        x_hat_pca = pca_k.inverse_transform(z_k)
        mse_pca = float(np.mean((X_scaled - x_hat_pca) ** 2))

        x_hat_svd = (u_mat[:, :k] * s_vals[:k]) @ vt_mat[:k, :] + X_scaled.mean(axis=0, keepdims=True)
        mse_svd = float(np.mean((X_scaled - x_hat_svd) ** 2))
        max_svd_reconstruction_diff = max(max_svd_reconstruction_diff, abs(mse_pca - mse_svd))

        rank_curve.append(
            {
                "rank_k": float(k),
                "explained_ratio": float(pca_scaled.explained_variance_ratio_[k - 1]),
                "cumulative_ratio": float(np.sum(pca_scaled.explained_variance_ratio_[:k])),
                "reconstruction_mse": mse_pca,
            }
        )

    return {
        "feature_names": list(X_df.columns),
        "unscaled_kmeans_ari": ari_raw,
        "scaled_kmeans_ari": ari_scaled,
        "unscaled_kmeans_silhouette": sil_raw,
        "scaled_kmeans_silhouette": sil_scaled,
        "unscaled_pc1_variance_ratio": float(pca_raw.explained_variance_ratio_[0]),
        "unscaled_pc1_income_loading": float(abs(pca_raw.components_[0, 0])),
        "scaled_pc1_variance_ratio": float(pca_scaled.explained_variance_ratio_[0]),
        "scaled_pc1_income_loading": float(abs(pca_scaled.components_[0, 0])),
        "pca_rank_curve": rank_curve,
        "max_svd_reconstruction_diff": float(max_svd_reconstruction_diff),
        "X_scaled": X_scaled,
        "X_pca_2d": pca_scaled.transform(X_scaled)[:, :2],
        "scaled_labels_k3": km_scaled.labels_,
    }


def evaluate_k_sweep_and_seed_stability(
    X_scaled: np.ndarray, y_true: np.ndarray, k_min: int = 2, k_max: int = 6, seed: int = 42
) -> dict[str, Any]:
    """Sweep K=k_min..k_max reporting Inertia, Silhouette, Davies-Bouldin, ARI, and seed stability."""
    sweep: list[dict[str, float]] = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=seed).fit(X_scaled)
        sweep.append(
            {
                "k": float(k),
                "inertia": float(km.inertia_),
                "silhouette": float(silhouette_score(X_scaled, km.labels_)),
                "davies_bouldin": float(davies_bouldin_score(X_scaled, km.labels_)),
                "ari_vs_true": float(adjusted_rand_score(y_true, km.labels_)),
            }
        )

    best_by_sil = max(sweep, key=lambda row: row["silhouette"])
    best_by_db = min(sweep, key=lambda row: row["davies_bouldin"])

    # Seed stability across 5 distinct random seeds at optimal K
    k_opt = int(best_by_sil["k"])
    seeds = [seed, seed + 11, seed + 22, seed + 33, seed + 44]
    label_runs = [
        KMeans(n_clusters=k_opt, init="k-means++", n_init=10, random_state=s).fit_predict(X_scaled)
        for s in seeds
    ]
    pairwise_aris = [
        float(adjusted_rand_score(label_runs[i], label_runs[j]))
        for i in range(len(seeds))
        for j in range(i + 1, len(seeds))
    ]
    return {
        "sweep": sweep,
        "best_k_silhouette": int(best_by_sil["k"]),
        "best_k_davies_bouldin": int(best_by_db["k"]),
        "seed_stability_mean_ari": float(np.mean(pairwise_aris)),
        "seed_stability_min_ari": float(np.min(pairwise_aris)),
    }


def compare_kmeans_vs_gmm_anisotropic(seed: int = 42) -> dict[str, Any]:
    """Compare spherical KMeans++ against full-covariance GaussianMixture (BIC/AIC) on elliptical clusters."""
    rng = np.random.default_rng(seed)
    n_each = 160
    # Elongated diagonal ellipses that violate KMeans's spherical Voronoi assumption
    cov_a = np.array([[4.2, 3.6], [3.6, 3.3]])
    cov_b = np.array([[4.2, 3.6], [3.6, 3.3]])
    cov_c = np.array([[3.8, -3.2], [-3.2, 3.0]])

    c0 = rng.multivariate_normal(mean=[-2.2, 1.8], cov=cov_a, size=n_each)
    c1 = rng.multivariate_normal(mean=[1.6, -1.3], cov=cov_b, size=n_each)
    c2 = rng.multivariate_normal(mean=[4.8, 3.6], cov=cov_c, size=n_each)

    X_ell = np.vstack([c0, c1, c2])
    y_ell = np.concatenate([np.zeros(n_each, dtype=int), np.ones(n_each, dtype=int), np.full(n_each, 2, dtype=int)])

    km = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=seed).fit(X_ell)
    km_ari = float(adjusted_rand_score(y_ell, km.labels_))

    bic_aic_curve: list[dict[str, float]] = []
    best_gmm: GaussianMixture | None = None
    best_bic = float("inf")
    for k in range(2, 7):
        gmm_k = GaussianMixture(n_components=k, covariance_type="full", n_init=5, random_state=seed).fit(X_ell)
        bic_val = float(gmm_k.bic(X_ell))
        aic_val = float(gmm_k.aic(X_ell))
        bic_aic_curve.append({"k": float(k), "bic": bic_val, "aic": aic_val})
        if bic_val < best_bic:
            best_bic = bic_val
            best_gmm = gmm_k

    assert best_gmm is not None
    gmm_labels = best_gmm.predict(X_ell)
    gmm_probs = best_gmm.predict_proba(X_ell)
    gmm_ari = float(adjusted_rand_score(y_ell, gmm_labels))
    max_probs = gmm_probs.max(axis=1)

    return {
        "X_anisotropic": X_ell,
        "y_true": y_ell,
        "kmeans_labels": km.labels_,
        "kmeans_ari": km_ari,
        "gmm_best_k_bic": int(best_gmm.n_components),
        "gmm_labels": gmm_labels,
        "gmm_ari": gmm_ari,
        "gmm_soft_prob_min_max": [float(max_probs.min()), float(max_probs.max())],
        "gmm_uncertain_fraction": float(np.mean(max_probs < 0.85)),
        "bic_aic_curve": bic_aic_curve,
    }


def compare_density_hdbscan_dbscan_nonconvex(
    min_cluster_size: int = 15, seed: int = 42
) -> dict[str, Any]:
    """Compare KMeans vs DBSCAN vs sklearn.cluster.HDBSCAN on non-convex moons with injected noise outliers."""
    rng = np.random.default_rng(seed)
    X_moons, y_moons = make_moons(n_samples=320, noise=0.06, random_state=seed)
    # Inject 24 out-of-distribution uniform outliers far enough from the crescent manifolds
    outliers = np.vstack(
        [
            rng.uniform(low=[-1.8, 1.35], high=[2.5, 2.0], size=(12, 2)),
            rng.uniform(low=[-1.8, -1.45], high=[2.5, -0.85], size=(12, 2)),
        ]
    )
    X_all = np.vstack([X_moons, outliers])
    y_all = np.concatenate([y_moons, np.full(len(outliers), -1, dtype=int)])
    core_mask = y_all != -1
    outlier_mask = y_all == -1

    km = KMeans(n_clusters=2, init="k-means++", n_init=10, random_state=seed).fit(X_all)
    db = DBSCAN(eps=0.20, min_samples=8).fit(X_all)
    hdb = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=6).fit(X_all)

    def _summarize(labels: np.ndarray) -> dict[str, Any]:
        n_clusters_found = len(set(labels) - {-1})
        n_noise = int(np.sum(labels == -1))
        outlier_recall = float(np.mean(labels[outlier_mask] == -1))
        core_ari = float(adjusted_rand_score(y_all[core_mask], labels[core_mask]))
        return {
            "n_clusters_found": n_clusters_found,
            "n_noise_detected": n_noise,
            "outlier_noise_recall": outlier_recall,
            "core_ari": core_ari,
            "labels": labels,
        }

    return {
        "X_moons_outliers": X_all,
        "y_true": y_all,
        "n_true_outliers": int(np.sum(outlier_mask)),
        "kmeans": _summarize(km.labels_),
        "dbscan": _summarize(db.labels_),
        "hdbscan": _summarize(hdb.labels_),
    }


def run_unsupervised_suite(config: UnsupervisedConfig | None = None) -> dict[str, Any]:
    """Execute the full Station 08 unsupervised learning diagnostic suite."""
    cfg = config or UnsupervisedConfig()
    X_df, y_true = make_mixed_scale_customers(n_per_cluster=cfg.n_customers_per_cluster, seed=cfg.seed)
    scaling_pca = analyze_scaling_and_svd_pca(X_df, y_true, seed=cfg.seed)
    k_sweep = evaluate_k_sweep_and_seed_stability(
        scaling_pca["X_scaled"], y_true, k_min=cfg.k_min, k_max=cfg.k_max, seed=cfg.seed
    )
    aniso = compare_kmeans_vs_gmm_anisotropic(seed=cfg.seed)
    density = compare_density_hdbscan_dbscan_nonconvex(
        min_cluster_size=cfg.hdbscan_min_cluster_size, seed=cfg.seed
    )
    return {
        "config": cfg.model_dump(),
        "scaling_pca": scaling_pca,
        "k_sweep": k_sweep,
        "anisotropic": aniso,
        "density": density,
    }


def build_unsupervised_figure(results: dict[str, Any], dpi: int = 120) -> tuple[plt.Figure, np.ndarray]:
    """Build a 2x2 diagnostic figure: PCA Scree/MSE, KMeans vs GMM, HDBSCAN Non-Convex+Noise, and K-Sweep."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6), dpi=dpi)
    ax_pca, ax_gmm, ax_hdb, ax_sweep = axes.ravel()
    palette = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]

    # Panel 1: PCA Scree & Reconstruction MSE
    curve = results["scaling_pca"]["pca_rank_curve"]
    ranks = [int(r["rank_k"]) for r in curve]
    cum_var = [r["cumulative_ratio"] * 100.0 for r in curve]
    indiv_var = [r["explained_ratio"] * 100.0 for r in curve]
    mse_vals = [r["reconstruction_mse"] for r in curve]

    ax_pca.bar(ranks, indiv_var, color="#0072B2", alpha=0.72, label="Individual Var (%)")
    ax_pca.plot(ranks, cum_var, color="#D55E00", marker="o", linewidth=2.2, label="Cumulative Var (%)")
    ax_pca.axhline(90.0, color="#666666", linestyle="--", linewidth=1.0, alpha=0.8)
    ax_pca.set_title("PCA Scree & SVD Reconstruction (Scaled vs Unscaled)")
    ax_pca.set_xlabel("Principal Component Rank k")
    ax_pca.set_ylabel("Explained Variance (%)")
    ax_pca.set_ylim(0, 108)
    ax_pca.legend(loc="center right", frameon=False, fontsize=8.5)
    ax_pca_r = ax_pca.twinx()
    ax_pca_r.plot(ranks, mse_vals, color="#009E73", marker="s", linestyle=":", linewidth=1.8, label="Recon MSE")
    ax_pca_r.set_ylabel("Reconstruction MSE", color="#009E73")
    ax_pca_r.spines["top"].set_visible(False)
    sp = results["scaling_pca"]
    ax_pca.text(
        0.03,
        0.92,
        f"Unscaled PC1={sp['unscaled_pc1_variance_ratio']:.1%} (SAR dominance)\n"
        f"Scaled ARI={sp['scaled_kmeans_ari']:.2f} vs Raw ARI={sp['unscaled_kmeans_ari']:.2f}",
        transform=ax_pca.transAxes,
        fontsize=8.0,
        va="top",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#FFF7E6", "edgecolor": "#E69F00"},
    )

    # Panel 2: Anisotropic Elliptical Clusters (GMM vs KMeans failure)
    aniso = results["anisotropic"]
    X_ell = aniso["X_anisotropic"]
    gmm_lbl = aniso["gmm_labels"]
    for c in sorted(set(gmm_lbl)):
        m = gmm_lbl == c
        ax_gmm.scatter(X_ell[m, 0], X_ell[m, 1], s=18, alpha=0.75, color=palette[c % len(palette)], label=f"GMM C{c}")
    ax_gmm.set_title(
        f"Anisotropic Clusters: GMM ARI={aniso['gmm_ari']:.2f} (BIC K={aniso['gmm_best_k_bic']}) "
        f"vs KMeans ARI={aniso['kmeans_ari']:.2f}"
    )
    ax_gmm.set_xlabel("Feature 1")
    ax_gmm.set_ylabel("Feature 2")
    ax_gmm.legend(loc="upper left", frameon=False, fontsize=8.5)

    # Panel 3: Non-Convex Moons + Noise Outliers (HDBSCAN)
    dens = results["density"]
    X_m = dens["X_moons_outliers"]
    hdb_lbl = dens["hdbscan"]["labels"]
    for c in sorted(set(hdb_lbl)):
        m = hdb_lbl == c
        if c == -1:
            ax_hdb.scatter(X_m[m, 0], X_m[m, 1], s=42, marker="x", color="#111111", linewidths=1.5, label="Noise (-1)")
        else:
            ax_hdb.scatter(X_m[m, 0], X_m[m, 1], s=20, alpha=0.8, color=palette[c % len(palette)], label=f"Cluster {c}")
    ax_hdb.set_title(
        f"HDBSCAN Non-Convex + Outliers (Core ARI={dens['hdbscan']['core_ari']:.2f} "
        f"vs KMeans={dens['kmeans']['core_ari']:.2f})"
    )
    ax_hdb.set_xlabel("Moon X1")
    ax_hdb.set_ylabel("Moon X2")
    ax_hdb.legend(loc="upper right", frameon=False, fontsize=8.5)

    # Panel 4: K-Sweep Internal Validation (Silhouette & Davies-Bouldin)
    sweep = results["k_sweep"]["sweep"]
    ks = [int(r["k"]) for r in sweep]
    sils = [r["silhouette"] for r in sweep]
    dbs = [r["davies_bouldin"] for r in sweep]
    ax_sweep.plot(ks, sils, marker="o", linewidth=2.2, color="#0072B2", label="Silhouette (higher=better)")
    ax_sweep.plot(ks, dbs, marker="s", linewidth=2.2, color="#CC79A7", label="Davies-Bouldin (lower=better)")
    ax_sweep.axvline(results["k_sweep"]["best_k_silhouette"], color="#009E73", linestyle="--", linewidth=1.3)
    ax_sweep.set_title(
        f"Internal Validation Sweep (Best K={results['k_sweep']['best_k_silhouette']}, "
        f"Seed ARI={results['k_sweep']['seed_stability_mean_ari']:.3f})"
    )
    ax_sweep.set_xlabel("Number of Clusters K")
    ax_sweep.set_ylabel("Metric Value")
    ax_sweep.set_xticks(ks)
    ax_sweep.legend(loc="best", frameon=False, fontsize=8.5)

    for ax in (ax_pca, ax_gmm, ax_hdb, ax_sweep):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.22, linestyle="--")

    fig.tight_layout()
    return fig, axes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Station 08 Unsupervised Learning Diagnostic Suite")
    parser.add_argument("--out", type=Path, default=None, help="Optional PNG output path for diagnostic figure.")
    parser.add_argument("--dpi", type=int, default=120, help="PNG DPI when --out is specified.")
    args = parser.parse_args(argv)

    results = run_unsupervised_suite()
    sp = results["scaling_pca"]
    ks = results["k_sweep"]
    an = results["anisotropic"]
    dn = results["density"]

    print("=== Station 08: Unsupervised Learning Diagnostic Summary ===")
    print(
        f"Mixed-Scale KMeans (K=3): Unscaled ARI={sp['unscaled_kmeans_ari']:.4f} "
        f"vs Scaled ARI={sp['scaled_kmeans_ari']:.4f}"
    )
    print(
        f"Mixed-Scale PCA PC1 Var : Unscaled={sp['unscaled_pc1_variance_ratio']:.4f} "
        f"(|SAR loading|={sp['unscaled_pc1_income_loading']:.4f}) "
        f"vs Scaled={sp['scaled_pc1_variance_ratio']:.4f} | Max SVD Diff={sp['max_svd_reconstruction_diff']:.2e}"
    )
    print(
        f"K-Sweep Optimal K       : Silhouette K={ks['best_k_silhouette']}, "
        f"Davies-Bouldin K={ks['best_k_davies_bouldin']}, Seed Stability ARI={ks['seed_stability_mean_ari']:.4f}"
    )
    print(
        f"Anisotropic Ellipses    : KMeans ARI={an['kmeans_ari']:.4f} "
        f"vs GMM ARI={an['gmm_ari']:.4f} (BIC selected K={an['gmm_best_k_bic']})"
    )
    print(
        f"Non-Convex Moons+Noise  : KMeans Core ARI={dn['kmeans']['core_ari']:.4f} | "
        f"DBSCAN Core ARI={dn['dbscan']['core_ari']:.4f} (noise={dn['dbscan']['n_noise_detected']}) | "
        f"HDBSCAN Core ARI={dn['hdbscan']['core_ari']:.4f} (noise={dn['hdbscan']['n_noise_detected']}, "
        f"outlier recall={dn['hdbscan']['outlier_noise_recall']:.2%})"
    )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fig, _ = build_unsupervised_figure(results, dpi=args.dpi)
        try:
            fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
        finally:
            plt.close(fig)
        print(f"Saved diagnostic plot to {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
