"""Proof-of-Build Checkpoint tests for Station Zero / Module 11 (Linear Algebra for AI)."""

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


def test_vector_norms_exact_values_and_validation(linalg_mod: Any) -> None:
    norms = linalg_mod.vector_norms([3.0, -4.0, 0.0])
    assert np.isclose(norms["l1"], 7.0)
    assert np.isclose(norms["l2"], 5.0)
    assert np.isclose(norms["linf"], 4.0)

    with pytest.raises(ValueError, match="non-empty 1D"):
        linalg_mod.vector_norms([])
    with pytest.raises(ValueError, match="non-empty 1D"):
        linalg_mod.vector_norms([1.0, float("nan")])


def test_cosine_similarity_scale_invariance_and_zero_norm_safety(linalg_mod: Any) -> None:
    queries = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    docs = np.array(
        [
            [5.0, 10.0, 15.0],  # positive scalar multiple -> cosine == 1.0
            [-2.0, -4.0, -6.0],  # opposite direction -> cosine == -1.0
            [0.0, 0.0, 0.0],  # zero vector -> safe 0.0 (never NaN)
        ],
        dtype=np.float64,
    )
    sim = linalg_mod.cosine_similarity_matrix(queries, docs)
    assert sim.shape == (2, 3)
    assert np.all(np.isfinite(sim))
    assert np.isclose(sim[0, 0], 1.0)
    assert np.isclose(sim[0, 1], -1.0)
    assert np.isclose(sim[0, 2], 0.0)
    assert np.allclose(sim[1], 0.0)

    with pytest.raises(ValueError, match="mismatch"):
        linalg_mod.cosine_similarity_matrix(np.ones((2, 3)), np.ones((2, 4)))


def test_semantic_top_k_retrieves_same_cluster_first(linalg_mod: Any) -> None:
    labels, emb = linalg_mod.demo_concept_embeddings()
    top2 = linalg_mod.semantic_top_k(emb[0], emb, labels, k=2)
    assert [doc_id for doc_id, _ in top2] == ["RAG Search", "Vector Index"]
    assert np.isclose(top2[0][1], 1.0)
    assert top2[1][1] > 0.95


def test_orthogonal_projection_and_residual_orthogonality(linalg_mod: Any) -> None:
    v = np.array([2.5, 4.0, -1.5], dtype=np.float64)
    u = np.array([1.0, 2.0, 0.5], dtype=np.float64)
    proj, residual = linalg_mod.orthogonal_projection(v, u)

    assert np.allclose(proj + residual, v)
    assert abs(float(np.dot(residual, u))) < 1e-12
    assert np.isclose(np.linalg.norm(v) ** 2, np.linalg.norm(proj) ** 2 + np.linalg.norm(residual) ** 2)

    with pytest.raises(ValueError, match="near-zero"):
        linalg_mod.orthogonal_projection(v, np.zeros_like(v))


def test_svd_low_rank_and_mean_centered_pca_properties(linalg_mod: Any) -> None:
    rng = np.random.default_rng(123)
    u = rng.normal(size=(20, 2))
    v = rng.normal(size=(2, 10))
    exact_rank2 = (u * np.array([10.0, 4.0])) @ v

    rec2, err2, energy2 = linalg_mod.svd_low_rank_reconstruct(exact_rank2, rank=2)
    assert err2 < 1e-12
    assert np.isclose(energy2, 1.0)
    assert np.allclose(rec2, exact_rank2)

    _rec1, err1, energy1 = linalg_mod.svd_low_rank_reconstruct(exact_rank2, rank=1)
    assert 0.0 < energy1 < 1.0
    assert err1 > 0.0

    cov = np.array([[4.0, 2.8], [2.8, 2.2]])
    cloud = rng.multivariate_normal([10.0, -5.0], cov, size=250)
    pca = linalg_mod.pca_via_svd(cloud, n_components=2)
    assert np.allclose(pca["components"] @ pca["components"].T, np.eye(2), atol=1e-12)
    assert np.isclose(np.sum(pca["explained_variance_ratio"]), 1.0)
    assert pca["explained_variance_ratio"][0] > 0.90
    assert np.allclose(np.mean(pca["projected"], axis=0), 0.0, atol=1e-10)


def test_figures_and_cli_out_export_with_zero_stray_pngs(
    linalg_mod: Any, linalg_script_path: Path, tmp_path: Path
) -> None:
    fig1, (ax_geo, ax_hm) = linalg_mod.build_geometry_and_embeddings_figure(dpi=100)
    try:
        assert ax_geo.get_title().strip() != ""
        assert ax_hm.get_title().strip() != ""
        assert not ax_geo.spines["top"].get_visible()
        assert not ax_geo.spines["right"].get_visible()
    finally:
        plt.close(fig1)

    fig2, (ax_pca, ax_svd), summary = linalg_mod.build_svd_pca_figure(seed=42, dpi=100)
    try:
        assert ax_pca.get_title().strip() != ""
        assert ax_svd.get_title().strip() != ""
        assert summary["rank3_energy"] > 0.95
        assert summary["rank_90_energy"] <= 3
    finally:
        plt.close(fig2)

    out_png = tmp_path / "linalg_out.png"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, str(linalg_script_path), "--out", str(out_png), "--dpi", "100"],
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

    module_dir = linalg_script_path.parent.parent
    before_pngs = set(module_dir.rglob("*.png"))
    assert linalg_mod.main([]) == 0
    assert set(module_dir.rglob("*.png")) == before_pngs
