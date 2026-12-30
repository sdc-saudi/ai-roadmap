"""Proof-of-Build Checkpoint tests for Track 02 / Station 14 (Causal ML & Uplift)."""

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


def test_aipw_and_dml_recover_true_ate_over_confounded_naive(
    sdc_t02_s14_mod: Any, sdc_t02_s14_benchmark: dict[str, Any]
) -> None:
    true_ate = sdc_t02_s14_benchmark["true_ate"]
    est = sdc_t02_s14_benchmark["estimators"]
    ov = sdc_t02_s14_benchmark["overlap"]

    assert sdc_t02_s14_benchmark["n_samples"] == 2400
    assert sdc_t02_s14_benchmark["n_covariates"] == 6
    # Naive estimator suffers severe confounding bias
    assert sdc_t02_s14_benchmark["naive_bias"] > 8.0

    # Both Doubly Robust AIPW (with bootstrap 95% CI) and Cross-Fitted DML recover true ATE inside 95% CI
    assert est["aipw_covers_true"] is True
    assert est["dml_covers_true"] is True
    assert abs(est["aipw_ate"] - true_ate) < 0.60
    assert abs(est["dml_ate"] - true_ate) < 0.50

    # Overlap & IPW balance diagnostics show substantial confounding reduction and healthy ESS
    assert ov["treated_ess"] > 250.0
    assert ov["control_ess"] > 250.0
    assert ov["max_ipw_smd"] < ov["max_raw_smd"] * 0.45

    with pytest.raises(ValidationError):
        sdc_t02_s14_mod.CausalMLLabConfig(propensity_clip=0.45)
    with pytest.raises(ValidationError):
        sdc_t02_s14_mod.CausalMLLabConfig(n_samples=100)


def test_cate_uplift_learners_positive_qini_and_rank_correlation(
    sdc_t02_s14_benchmark: dict[str, Any],
) -> None:
    cate = sdc_t02_s14_benchmark["cate"]
    assert cate["zero_leakage"] is True
    learners = cate["learners"]

    for name in ("T-Learner", "X-Learner", "R-Learner (DML-CATE)"):
        lm = learners[name]
        assert lm["corr_with_true_cate"] > 0.70, f"{name} weak CATE correlation: {lm['corr_with_true_cate']}"
        assert lm["qini_auuc"] > 500.0, f"{name} non-positive or weak Qini AUUC: {lm['qini_auuc']}"

    # Orthogonalized / propensity-aware learners improve PEHE substantially over plain T-Learner
    assert learners["X-Learner"]["pehe"] < learners["T-Learner"]["pehe"]
    assert learners["R-Learner (DML-CATE)"]["pehe"] < learners["T-Learner"]["pehe"]


def test_dowhy_style_refutations_placebo_and_random_common_cause(
    sdc_t02_s14_benchmark: dict[str, Any],
) -> None:
    ref = sdc_t02_s14_benchmark["refutation"]
    assert ref["placebo_covers_zero"] is True
    assert abs(ref["placebo_dml_ate"]) < 0.50
    assert ref["rcc_abs_shift"] < 0.25


def test_causal_figure_and_cli_out_export(
    sdc_t02_s14_mod: Any,
    sdc_t02_s14_benchmark: dict[str, Any],
    sdc_t02_s14_script_path: Path,
    tmp_path: Path,
) -> None:
    fig, axes = sdc_t02_s14_mod.build_causal_ml_figure(sdc_t02_s14_benchmark, dpi=100)
    try:
        ax_prop, ax_ate, ax_qini = axes
        assert "Propensity Overlap" in ax_prop.get_title()
        assert "ATE Recovery" in ax_ate.get_title()
        assert "Qini Uplift" in ax_qini.get_title()
        assert not ax_prop.spines["top"].get_visible()
        assert not ax_qini.spines["right"].get_visible()
    finally:
        plt.close(fig)

    out_png = tmp_path / "causal_ml_diag.png"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, str(sdc_t02_s14_script_path), "--out", str(out_png), "--dpi", "100"],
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

    station_dir = sdc_t02_s14_script_path.parent.parent
    before_pngs = set(station_dir.rglob("*.png"))
    assert sdc_t02_s14_mod.main([]) == 0
    assert set(station_dir.rglob("*.png")) == before_pngs
