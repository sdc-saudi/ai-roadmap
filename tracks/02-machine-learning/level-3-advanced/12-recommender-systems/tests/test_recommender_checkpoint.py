"""Proof-of-Build Checkpoint tests for Track 02 / Station 12 (Recommender Systems)."""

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


def test_sparse_implicit_log_and_strict_temporal_holdout(
    sdc_t02_s12_mod: Any, sdc_t02_s12_benchmark: dict[str, Any]
) -> None:
    ds = sdc_t02_s12_benchmark["dataset_summary"]

    # Realistic sparse implicit log (NOT trivial 45x24 clique toy) with zero temporal or seen-item leaks
    assert ds["n_users_total"] == 250
    assert ds["n_items_total"] == 120
    assert ds["n_interactions"] >= 4500
    assert ds["matrix_sparsity"] >= 0.70
    assert ds["temporal_leakage_violations"] == 0
    assert ds["seen_mask_violations"] == 0

    with pytest.raises(ValidationError):
        sdc_t02_s12_mod.RecommenderConfig(n_users=10)
    with pytest.raises(ValidationError):
        sdc_t02_s12_mod.RecommenderConfig(als_reg=0.0)


def test_stage1_retrieval_and_stage2_lambdarank_lift(
    sdc_t02_s12_benchmark: dict[str, Any],
) -> None:
    m = sdc_t02_s12_benchmark["metrics"]

    pop = m["Popularity"]
    cf = m["ItemCF_Sparse"]
    als = m["Implicit_ALS"]
    s2 = m["Stage2_LGBMRanker"]

    # Stage-1 personalized retrievers (Item-CF & Implicit ALS) substantially beat Popularity
    assert cf["ndcg_at_k"] > pop["ndcg_at_k"] + 0.10
    assert als["ndcg_at_k"] > pop["ndcg_at_k"] + 0.10

    # Stage-2 LGBMRanker decisively lifts NDCG@10 and Recall@10 over every Stage-1 retriever
    assert s2["ndcg_at_k"] > cf["ndcg_at_k"] + 0.05
    assert s2["ndcg_at_k"] > als["ndcg_at_k"] + 0.05
    assert s2["recall_at_k"] > cf["recall_at_k"] + 0.05
    # Non-trivial realistic ranking metrics (no saturated 1.0 clique ceiling)
    assert s2["recall_at_k"] < 0.90
    assert s2["ndcg_at_k"] < 0.90

    # Personalized models expand Catalog Coverage and lower Popularity Bias (ARP & Gini) vs Popularity
    assert cf["catalog_coverage"] > pop["catalog_coverage"] + 0.30
    assert als["catalog_coverage"] > pop["catalog_coverage"] + 0.50
    assert s2["catalog_coverage"] > pop["catalog_coverage"] + 0.40
    assert als["exposure_gini"] < pop["exposure_gini"] - 0.25
    assert s2["avg_rec_popularity"] < pop["avg_rec_popularity"] - 10.0


def test_cold_start_users_and_items_fallback(
    sdc_t02_s12_benchmark: dict[str, Any],
) -> None:
    cs = sdc_t02_s12_benchmark["cold_start"]
    assert cs["n_cold_users"] == 12
    assert cs["n_cold_items"] == 8
    assert cs["all_valid_length"] is True
    assert cs["mean_category_match_rate"] >= 0.60
    assert cs["cold_item_exposures"] >= 4


def test_recommender_figure_and_cli_out_export(
    sdc_t02_s12_mod: Any,
    sdc_t02_s12_benchmark: dict[str, Any],
    sdc_t02_s12_script_path: Path,
    tmp_path: Path,
) -> None:
    fig, axes = sdc_t02_s12_mod.build_recommender_figure(sdc_t02_s12_benchmark, dpi=100)
    try:
        ax_rank, ax_bias, ax_imp = axes
        assert "Stage-1" in ax_rank.get_title()
        assert "Popularity Bias" in ax_bias.get_title()
        assert "LGBMRanker" in ax_imp.get_title()
        assert not ax_rank.spines["top"].get_visible()
        assert not ax_imp.spines["right"].get_visible()
    finally:
        plt.close(fig)

    out_png = tmp_path / "recommender_diag.png"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, str(sdc_t02_s12_script_path), "--out", str(out_png), "--dpi", "100"],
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

    station_dir = sdc_t02_s12_script_path.parent.parent
    before_pngs = set(station_dir.rglob("*.png"))
    assert sdc_t02_s12_mod.main([]) == 0
    assert set(station_dir.rglob("*.png")) == before_pngs
