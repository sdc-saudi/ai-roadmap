"""Proof-of-Build Checkpoint tests for Track 02 / Station 07 (Hyperparameter Tuning & Nested CV)."""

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


def test_four_way_hpo_comparison_and_budget_contract(
    sdc_t02_s07_hpo_mod: Any, sdc_t02_s07_benchmark: dict[str, Any]
) -> None:
    res = sdc_t02_s07_benchmark
    comp = res["search_comparison"]

    # All four search engines run cleanly on leak-free Pipeline + LightGBM and achieve strong PR-AUC
    for key in ("grid_search", "random_search", "halving_random_search", "optuna_tpe"):
        assert comp[key]["cv_pr_auc"] > 0.65
        assert comp[key]["test_pr_auc"] > 0.50

    assert comp["optuna_tpe"]["n_trials"] == 16
    assert comp["halving_random_search"]["n_iterations"] >= 2

    with pytest.raises(ValidationError):
        sdc_t02_s07_hpo_mod.HPOBudgetConfig(outer_folds=2)
    with pytest.raises(ValidationError):
        sdc_t02_s07_hpo_mod.HPOBudgetConfig(n_optuna_trials=2)


def test_nested_cv_and_winners_curse_optimism_quantification(
    sdc_t02_s07_benchmark: dict[str, Any],
) -> None:
    res = sdc_t02_s07_benchmark
    ncv = res["nested_cv"]

    assert len(ncv["outer_folds"]) == 4
    assert ncv["outer_mean_pr_auc"] > 0.60
    # Optimism delta formula check: inner_mean - outer_mean
    expected_delta = ncv["inner_mean_pr_auc"] - ncv["outer_mean_pr_auc"]
    assert abs(ncv["optimism_delta"] - expected_delta) < 1e-12

    # Controlled high-variance winner's-curse audit must exhibit strictly positive optimism bias
    wc = ncv["winners_curse_audit"]
    assert wc["optimism_delta"] > 0.005
    assert wc["inner_mean_pr_auc"] > wc["outer_mean_pr_auc"]


def test_multi_objective_pareto_front_non_dominance(
    sdc_t02_s07_hpo_mod: Any, sdc_t02_s07_benchmark: dict[str, Any]
) -> None:
    res = sdc_t02_s07_benchmark
    pareto = res["pareto"]
    all_pts = [(t["cv_pr_auc"], t["leaf_complexity"]) for t in pareto["all_trials"]]
    front = pareto["pareto_front"]

    assert len(front) >= 2
    # Every Pareto-front solution must be strictly non-dominated by EVERY trial in the study
    for p_trial in front:
        cand = (p_trial["cv_pr_auc"], p_trial["leaf_complexity"])
        assert not sdc_t02_s07_hpo_mod.is_pareto_dominated(cand, all_pts)
        assert p_trial["p95_latency_ms"] > 0.0

    # Along the complexity-sorted Pareto front, PR-AUC must be monotonically non-decreasing
    aps = [t["cv_pr_auc"] for t in front]
    assert all(aps[i + 1] >= aps[i] - 1e-12 for i in range(len(aps) - 1))


def test_hpo_diagnostic_figure_and_cli_out_export(
    sdc_t02_s07_hpo_mod: Any,
    sdc_t02_s07_benchmark: dict[str, Any],
    sdc_t02_s07_script_path: Path,
    tmp_path: Path,
) -> None:
    res = sdc_t02_s07_benchmark
    fig, (ax_hist, ax_nest, ax_pareto) = sdc_t02_s07_hpo_mod.build_hpo_nested_cv_figure(res, dpi=100)
    try:
        assert "Optuna TPE" in ax_hist.get_title()
        assert "Nested CV" in ax_nest.get_title()
        assert "Pareto" in ax_pareto.get_title()
        assert not ax_hist.spines["top"].get_visible()
        assert not ax_pareto.spines["right"].get_visible()
    finally:
        plt.close(fig)

    out_png = tmp_path / "hpo_nested_cv_diag.png"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, str(sdc_t02_s07_script_path), "--out", str(out_png), "--dpi", "100"],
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

    station_dir = sdc_t02_s07_script_path.parent.parent
    before_pngs = set(station_dir.rglob("*.png"))
    assert sdc_t02_s07_hpo_mod.main([]) == 0
    assert set(station_dir.rglob("*.png")) == before_pngs
