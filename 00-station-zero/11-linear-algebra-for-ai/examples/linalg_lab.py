#!/usr/bin/env python3
"""Module 11 Example: Linear Algebra for AI — norms, cosine search, projections, SVD & PCA with headless CLI --out."""

from __future__ import annotations

import argparse
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

# Colorblind-safe Okabe-Ito palette
OKABE_BLUE = "#0072B2"
OKABE_ORANGE = "#D55E00"
OKABE_GREEN = "#009E73"
OKABE_SKY = "#56B4E9"
OKABE_GOLD = "#E69F00"
DARK_SLATE = "#1B2A2F"


def _ensure_headless_backend() -> None:
    """Switch Matplotlib to headless Agg backend when running outside an inline notebook backend."""
    import matplotlib

    backend = matplotlib.get_backend().lower()
    if "inline" not in backend and backend != "agg":
        matplotlib.use("Agg", force=True)


def vector_norms(vector: Sequence[float] | np.ndarray) -> dict[str, float]:
    """Compute L1, L2, and L-infinity norms for a finite 1D vector."""
    arr = np.asarray(vector, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("vector must be a non-empty 1D array of finite numbers.")
    return {
        "l1": float(np.linalg.norm(arr, ord=1)),
        "l2": float(np.linalg.norm(arr, ord=2)),
        "linf": float(np.linalg.norm(arr, ord=np.inf)),
    }


def cosine_similarity_matrix(
    queries: np.ndarray,
    documents: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute vectorized pairwise cosine similarities (Q, D) with zero-norm safety."""
    q = np.asarray(queries, dtype=np.float64)
    d = np.asarray(documents, dtype=np.float64)
    if q.ndim != 2 or d.ndim != 2:
        raise ValueError("queries and documents must both be 2D matrices of shape (n, dim).")
    if q.shape[0] == 0 or d.shape[0] == 0 or q.shape[1] == 0:
        raise ValueError("queries and documents must be non-empty.")
    if q.shape[1] != d.shape[1]:
        raise ValueError(f"Embedding dimension mismatch: queries dim={q.shape[1]} vs documents dim={d.shape[1]}.")
    if not (np.all(np.isfinite(q)) and np.all(np.isfinite(d))):
        raise ValueError("queries and documents must contain only finite values.")

    q_norms = np.linalg.norm(q, axis=1, keepdims=True)
    d_norms = np.linalg.norm(d, axis=1, keepdims=True)
    q_unit = np.divide(q, np.maximum(q_norms, eps), where=q_norms > eps, out=np.zeros_like(q))
    d_unit = np.divide(d, np.maximum(d_norms, eps), where=d_norms > eps, out=np.zeros_like(d))

    sim = q_unit @ d_unit.T
    return np.clip(sim, -1.0, 1.0)


def semantic_top_k(
    query: np.ndarray,
    doc_embeddings: np.ndarray,
    doc_ids: Sequence[str],
    k: int = 3,
) -> list[tuple[str, float]]:
    """Rank top-k documents by cosine similarity against a single query embedding."""
    q = np.asarray(query, dtype=np.float64)
    docs = np.asarray(doc_embeddings, dtype=np.float64)
    if q.ndim != 1:
        raise ValueError("query must be a 1D embedding vector.")
    if docs.ndim != 2 or docs.shape[0] != len(doc_ids):
        raise ValueError("doc_embeddings must be 2D with rows matching len(doc_ids).")
    if k <= 0 or k > len(doc_ids):
        raise ValueError(f"k must satisfy 1 <= k <= {len(doc_ids)} (got {k}).")

    scores = cosine_similarity_matrix(q[np.newaxis, :], docs)[0]
    order = np.argsort(-scores, kind="mergesort")[:k]
    return [(str(doc_ids[idx]), float(scores[idx])) for idx in order]


def orthogonal_projection(
    vector: np.ndarray,
    onto: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project `vector` onto non-zero vector `onto` and return `(projection, orthogonal_residual)`."""
    v = np.asarray(vector, dtype=np.float64)
    u = np.asarray(onto, dtype=np.float64)
    if v.ndim != 1 or u.ndim != 1 or v.shape != u.shape or v.size == 0:
        raise ValueError("vector and onto must be non-empty 1D arrays with identical shape.")
    denom = float(np.dot(u, u))
    if denom <= 1e-15:
        raise ValueError("Cannot project onto a near-zero vector.")
    coeff = float(np.dot(v, u)) / denom
    proj = coeff * u
    residual = v - proj
    return proj, residual


def svd_low_rank_reconstruct(matrix: np.ndarray, rank: int) -> tuple[np.ndarray, float, float]:
    """Compute economy SVD rank-k reconstruction, Frobenius relative error, and explained energy ratio."""
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("matrix must be a non-empty 2D array.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("matrix must contain only finite numbers.")
    max_rank = min(arr.shape)
    if rank < 1 or rank > max_rank:
        raise ValueError(f"rank must satisfy 1 <= rank <= {max_rank} (got {rank}).")

    u, s, vt = np.linalg.svd(arr, full_matrices=False)
    recon = (u[:, :rank] * s[:rank]) @ vt[:rank, :]
    total_energy = float(np.sum(s**2))
    if total_energy <= 1e-15:
        return recon, 0.0, 1.0
    rel_error = float(np.linalg.norm(arr - recon, ord="fro") / np.linalg.norm(arr, ord="fro"))
    explained_energy = float(np.sum(s[:rank] ** 2) / total_energy)
    return recon, rel_error, explained_energy


def pca_via_svd(data: np.ndarray, n_components: int = 2) -> dict[str, np.ndarray]:
    """Run mean-centered Principal Component Analysis via economy SVD."""
    x = np.asarray(data, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 1:
        raise ValueError("data must be a 2D array with at least 2 samples and 1 feature.")
    if not np.all(np.isfinite(x)):
        raise ValueError("data must contain only finite numbers.")
    max_comp = min(x.shape[0] - 1, x.shape[1])
    if n_components < 1 or n_components > max_comp:
        raise ValueError(f"n_components must satisfy 1 <= n_components <= {max_comp} (got {n_components}).")

    mean = np.mean(x, axis=0)
    centered = x - mean
    _u, s, vt = np.linalg.svd(centered, full_matrices=False)

    # Enforce deterministic sign convention on principal axes (largest-abs entry positive)
    max_abs_cols = np.argmax(np.abs(vt), axis=1)
    signs = np.sign(vt[np.arange(vt.shape[0]), max_abs_cols])
    signs[signs == 0.0] = 1.0
    vt = vt * signs[:, np.newaxis]

    eigvals = (s**2) / float(x.shape[0] - 1)
    total_var = float(np.sum(eigvals))
    var_ratio = eigvals / total_var if total_var > 0.0 else np.zeros_like(eigvals)
    components = vt[:n_components]
    projected = centered @ components.T

    return {
        "mean": mean,
        "components": components,
        "projected": projected,
        "explained_variance": eigvals[:n_components],
        "explained_variance_ratio": var_ratio[:n_components],
        "cumulative_variance_ratio": np.cumsum(var_ratio[:n_components]),
    }


def demo_concept_embeddings() -> tuple[list[str], np.ndarray]:
    """Return deterministic 6D semantic embeddings spanning retrieval, optimization, and hardware clusters."""
    labels = [
        "RAG Search",
        "Vector Index",
        "Gradient Descent",
        "AdamW Optimizer",
        "GPU Tensor Core",
    ]
    embeddings = np.array(
        [
            [0.92, 0.85, 0.08, 0.05, 0.12, 0.04],  # Retrieval cluster
            [0.88, 0.90, 0.10, 0.04, 0.18, 0.06],  # Retrieval cluster
            [0.06, 0.09, 0.94, 0.88, 0.05, 0.07],  # Optimization cluster
            [0.05, 0.08, 0.90, 0.95, 0.09, 0.10],  # Optimization cluster
            [0.10, 0.14, 0.07, 0.11, 0.93, 0.89],  # Hardware cluster
        ],
        dtype=np.float64,
    )
    return labels, embeddings


def build_geometry_and_embeddings_figure(dpi: int = 120) -> tuple[Figure, tuple[Axes, Axes]]:
    """Build a 1x2 figure: 2D orthogonal projection geometry + semantic cosine similarity heatmap."""
    import matplotlib.pyplot as plt

    v = np.array([2.4, 3.1], dtype=np.float64)
    u = np.array([3.6, 1.2], dtype=np.float64)
    proj, residual = orthogonal_projection(v, u)
    cos_val = float(np.dot(v, u) / (np.linalg.norm(v) * np.linalg.norm(u)))
    angle_deg = float(np.degrees(np.arccos(np.clip(cos_val, -1.0, 1.0))))

    labels, emb = demo_concept_embeddings()
    sim_matrix = cosine_similarity_matrix(emb, emb)

    fig, (ax_geo, ax_hm) = plt.subplots(1, 2, figsize=(12.2, 4.9), dpi=dpi)

    # Panel 1: Orthogonal Projection & Cosine Angle
    ax_geo.quiver(0, 0, u[0], u[1], angles="xy", scale_units="xy", scale=1, color=OKABE_BLUE, width=0.012, label="Basis vector u")
    ax_geo.quiver(0, 0, v[0], v[1], angles="xy", scale_units="xy", scale=1, color=OKABE_ORANGE, width=0.012, label="Query vector v")
    ax_geo.quiver(0, 0, proj[0], proj[1], angles="xy", scale_units="xy", scale=1, color=OKABE_GREEN, width=0.014, label="proj_u(v)")
    ax_geo.plot([proj[0], v[0]], [proj[1], v[1]], linestyle="--", color=DARK_SLATE, linewidth=1.8, label="Orthogonal residual (v - proj)")
    ax_geo.scatter([proj[0], v[0]], [proj[1], v[1]], color=[OKABE_GREEN, OKABE_ORANGE], s=36, zorder=5)
    ax_geo.annotate(
        f"cos(theta) = {cos_val:.3f}\ntheta = {angle_deg:.1f} deg\n||res||_2 = {np.linalg.norm(residual):.2f}",
        xy=(proj[0] * 0.55, v[1] * 0.62),
        xytext=(0.2, 3.25),
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F4F8F6", "edgecolor": OKABE_BLUE, "alpha": 0.95},
    )
    ax_geo.set_xlim(-0.3, 4.2)
    ax_geo.set_ylim(-0.3, 4.0)
    ax_geo.set_aspect("equal", adjustable="box")
    ax_geo.set_title("1. Orthogonal Projection & Cosine Angle")
    ax_geo.set_xlabel("Dimension 1 (x_1)")
    ax_geo.set_ylabel("Dimension 2 (x_2)")
    ax_geo.spines["top"].set_visible(False)
    ax_geo.spines["right"].set_visible(False)
    ax_geo.grid(alpha=0.25, linestyle="--")
    ax_geo.legend(frameon=False, loc="lower right", fontsize=8.5)

    # Panel 2: Pairwise Cosine Similarity Heatmap (Embedding Clusters)
    im = ax_hm.imshow(sim_matrix, cmap="viridis", vmin=0.0, vmax=1.0)
    ax_hm.set_xticks(np.arange(len(labels)))
    ax_hm.set_yticks(np.arange(len(labels)))
    ax_hm.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    ax_hm.set_yticklabels(labels, fontsize=8.5)
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = sim_matrix[i, j]
            txt_color = "#0B2E26" if val > 0.62 else "#FFFFFF"
            ax_hm.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=8.5, fontweight="bold")
    fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04, label="Cosine Similarity")
    ax_hm.set_title("2. Semantic Embedding Cosine Similarity Matrix")
    ax_hm.set_xlabel("Document Embeddings")
    ax_hm.set_ylabel("Query Embeddings")

    fig.tight_layout()
    return fig, (ax_geo, ax_hm)


def build_svd_pca_figure(seed: int = 42, dpi: int = 120) -> tuple[Figure, tuple[Axes, Axes], dict[str, float]]:
    """Build a 1x2 figure: 2D PCA principal axes + SVD low-rank energy scree curve."""
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)

    # Correlated 2D point cloud (non-zero mean to prove centering matters)
    cov = np.array([[2.6, 1.9], [1.9, 1.7]], dtype=np.float64)
    cloud = rng.multivariate_normal(mean=[3.0, 2.0], cov=cov, size=180)
    pca_res = pca_via_svd(cloud, n_components=2)
    mu = pca_res["mean"]
    comps = pca_res["components"]
    eigvals = pca_res["explained_variance"]
    var_ratio = pca_res["explained_variance_ratio"]

    # Structured rank-3 signal + small noise matrix (24 x 16) for SVD energy decay
    u_true = rng.normal(size=(24, 3))
    v_true = rng.normal(size=(3, 16))
    singular_weights = np.array([12.0, 6.5, 3.2])
    noisy_mat = (u_true * singular_weights) @ v_true + rng.normal(scale=0.35, size=(24, 16))
    ranks = np.arange(1, 13)
    energies = []
    rel_errors = []
    for k in ranks:
        _rec, err, en = svd_low_rank_reconstruct(noisy_mat, int(k))
        rel_errors.append(err)
        energies.append(en)
    rank_90 = int(ranks[int(np.argmax(np.array(energies) >= 0.90))])

    fig, (ax_pca, ax_svd) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=dpi)

    # Panel 1: Mean-centered 2D PCA
    ax_pca.scatter(cloud[:, 0], cloud[:, 1], s=26, color=OKABE_SKY, alpha=0.72, edgecolor="white", linewidth=0.4, label="Samples (n=180)")
    ax_pca.scatter([mu[0]], [mu[1]], color=DARK_SLATE, s=70, marker="X", zorder=6, label="Empirical Mean")
    colors = [OKABE_ORANGE, OKABE_GREEN]
    for idx in range(2):
        vec = comps[idx] * (2.0 * np.sqrt(eigvals[idx]))
        ax_pca.quiver(
            mu[0],
            mu[1],
            vec[0],
            vec[1],
            angles="xy",
            scale_units="xy",
            scale=1,
            color=colors[idx],
            width=0.013,
            zorder=5,
            label=f"PC{idx + 1} ({var_ratio[idx] * 100:.1f}% var)",
        )
    ax_pca.set_aspect("equal", adjustable="datalim")
    ax_pca.set_title("1. Mean-Centered PCA Principal Axes via SVD")
    ax_pca.set_xlabel("Feature x_1")
    ax_pca.set_ylabel("Feature x_2")
    ax_pca.legend(frameon=False, fontsize=8.5, loc="upper left")

    # Panel 2: SVD Cumulative Explained Energy & Reconstruction Error
    ax_svd.plot(ranks, energies, marker="o", color=OKABE_BLUE, linewidth=2.2, label="Cumulative Energy (sum sigma_i^2)")
    ax_svd.plot(ranks, rel_errors, marker="s", color=OKABE_ORANGE, linestyle="--", linewidth=2.0, label="Relative Frobenius Error")
    ax_svd.axhline(0.90, color=OKABE_GREEN, linestyle=":", linewidth=1.6, label="90% Energy Threshold")
    ax_svd.axvline(rank_90, color=OKABE_GOLD, linestyle="-.", linewidth=1.6, label=f"Elbow Rank k = {rank_90}")
    ax_svd.set_ylim(0.0, 1.05)
    ax_svd.set_xticks(ranks)
    ax_svd.set_title("2. SVD Low-Rank Compression (24x16 Signal + Noise)")
    ax_svd.set_xlabel("Approximation Rank k")
    ax_svd.set_ylabel("Ratio (0.0 to 1.0)")
    ax_svd.legend(frameon=False, fontsize=8.2, loc="center right")

    for ax in (ax_pca, ax_svd):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.25, linestyle="--")

    fig.tight_layout()
    summary = {
        "pc1_var_ratio": round(float(var_ratio[0]), 4),
        "pc2_var_ratio": round(float(var_ratio[1]), 4),
        "rank_90_energy": rank_90,
        "rank3_energy": round(float(energies[2]), 4),
        "rank3_rel_error": round(float(rel_errors[2]), 4),
    }
    return fig, (ax_pca, ax_svd), summary


def save_linalg_figure(output_path: Path, dpi: int = 120) -> Path:
    """Render and save the geometry + cosine embeddings chart using headless Agg backend."""
    _ensure_headless_backend()
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, _axes = build_geometry_and_embeddings_figure(dpi=dpi)
    try:
        fig.savefig(output_path, format="png", dpi=dpi)
    finally:
        plt.close(fig)

    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError(f"Failed to write PNG chart to {output_path}")
    return output_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Linear Algebra for AI diagnostics and optionally export a PNG figure via --out."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional PNG output path (writes to an ephemeral temp directory if omitted).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=120,
        help="PNG resolution in dots per inch (default: 120).",
    )
    return parser.parse_args(argv)


def run_linalg_cli(output_path: Path | None = None, dpi: int = 120) -> int:
    """CLI runner leaving zero stray PNG files in the repository when --out is omitted."""
    labels, emb = demo_concept_embeddings()
    top = semantic_top_k(emb[0], emb, labels, k=3)
    top_str = ", ".join(f"{name}={score:.3f}" for name, score in top)
    if output_path is None:
        with tempfile.TemporaryDirectory(prefix="sdc-linalg-") as tmp_dir:
            temp_target = Path(tmp_dir) / "linalg_geometry.png"
            save_linalg_figure(temp_target, dpi=dpi)
            size_bytes = temp_target.stat().st_size
            print(f"Top-3 cosine matches for '{labels[0]}': {top_str}")
            print(f"Rendered headless Linear Algebra chart ({size_bytes} bytes, cleaned up temp dir).")
    else:
        saved = save_linalg_figure(output_path, dpi=dpi)
        print(f"Top-3 cosine matches for '{labels[0]}': {top_str}")
        print(f"Saved Linear Algebra PNG ({saved.stat().st_size} bytes) to: {saved.name}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    return run_linalg_cli(output_path=args.out, dpi=args.dpi)


if __name__ == "__main__":
    sys.exit(main())
