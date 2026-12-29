"""Proof-of-Build Checkpoint tests for Track 02 / Station 02 (Dataset Splits & Leakage)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_strict_temporal_and_embargo_invariant_rejects_same_timestamp_overlap(sdc_t02_s02_splitter_mod: Any) -> None:
    df = pd.DataFrame(
        {
            "entity_id": ["u1", "u2", "u3", "u4"],
            "event_day": [10, 20, 20, 25],  # Same-day overlap at day=20!
            "is_default": [0, 1, 0, 1],
        }
    )
    # Legacy bug allowed max_tr == min_va (20 <= 20); strict '<' MUST reject it!
    with pytest.raises(AssertionError, match="Strict '<' required"):
        sdc_t02_s02_splitter_mod.assert_strict_split_invariants(
            df,
            train_idx=[0, 1],
            val_idx=[2, 3],
            embargo_days=0,
            label_horizon_days=0,
            check_groups=False,
            check_time=True,
        )

    # Boundary equality max_train (10) + embargo (5) == min_val (15) MUST also fail strict '<'
    df_eq = pd.DataFrame(
        {
            "entity_id": ["u1", "u2"],
            "event_day": [10, 15],
            "is_default": [0, 1],
        }
    )
    with pytest.raises(AssertionError, match="Strict '<' required"):
        sdc_t02_s02_splitter_mod.assert_strict_split_invariants(
            df_eq,
            train_idx=[0],
            val_idx=[1],
            embargo_days=5,
            check_time=True,
        )

    # Strict gap: 10 + 5 < 16 passes cleanly
    df_ok = pd.DataFrame(
        {
            "entity_id": ["u1", "u2"],
            "event_day": [10, 16],
            "is_default": [0, 1],
        }
    )
    report = sdc_t02_s02_splitter_mod.assert_strict_split_invariants(
        df_ok,
        train_idx=[0],
        val_idx=[1],
        embargo_days=5,
        check_groups=True,
        check_time=True,
    )
    assert report.strict_temporal_passed
    assert report.group_disjoint_passed
    assert report.temporal_gap_days == 6


def test_purged_embargoed_time_series_split_enforces_invariants_across_all_folds(sdc_t02_s02_splitter_mod: Any) -> None:
    df = sdc_t02_s02_splitter_mod.generate_temporal_entity_dataset(n_entities=120, events_per_entity=10, seed=42)
    assert len(df) == 1200

    splitter = sdc_t02_s02_splitter_mod.PurgedEmbargoedTimeSeriesSplit(
        n_splits=5,
        label_horizon_days=5,
        embargo_days=3,
    )
    folds = splitter.split_with_metadata(df)
    assert len(folds) == 5

    for f in folds:
        report = sdc_t02_s02_splitter_mod.assert_strict_split_invariants(
            df,
            f["train_idx"],
            f["val_idx"],
            embargo_days=3,
            label_horizon_days=5,
            check_groups=False,
            check_time=True,
        )
        assert report.max_train_time + 5 + 3 < report.min_val_time
        assert f["purged_count"] > 0


def test_splitter_benchmark_exposes_entity_memorization_and_preprocessing_leakage(sdc_t02_s02_splitter_mod: Any) -> None:
    results = sdc_t02_s02_splitter_mod.run_splitter_benchmark(seed=42)
    strat = results["strategies"]

    # StratifiedKFold leaks entities heavily and inflates ROC-AUC over Group / StratifiedGroupKFold
    assert strat["StratifiedKFold (Leaky)"]["max_entity_overlap"] > 50
    assert strat["GroupKFold"]["max_entity_overlap"] == 0
    assert strat["StratifiedGroupKFold"]["max_entity_overlap"] == 0
    assert strat["StratifiedKFold (Leaky)"]["roc_auc_mean"] > strat["StratifiedGroupKFold"]["roc_auc_mean"] + 0.10

    # Raw TimeSeriesSplit can have 0-day same-timestamp boundary overlap, whereas PurgedEmbargoedTS enforces > 8d
    assert strat["TimeSeriesSplit (Raw)"]["min_temporal_gap"] <= 1
    assert strat["PurgedEmbargoedTS"]["min_temporal_gap"] > 8

    # Preprocessing fit-before-split on null data inflates CV AUC significantly over safe Pipeline
    prep = results["preprocessing_leakage"]
    assert prep["leaky_pre_split_cv_auc"] > prep["safe_pipeline_cv_auc"] + 0.12
    assert prep["scaler_mean_distortion"] > 1.0


def test_splits_diagnostic_figure_and_cli_out_export(
    sdc_t02_s02_splitter_mod: Any, sdc_t02_s02_script_path: Path, tmp_path: Path
) -> None:
    results = sdc_t02_s02_splitter_mod.run_splitter_benchmark(seed=42)
    fig, (ax_tl, ax_gap) = sdc_t02_s02_splitter_mod.build_splits_diagnostic_figure(results, dpi=100)
    try:
        assert "PurgedEmbargoed" in ax_tl.get_title()
        assert "Leakage" in ax_gap.get_title()
        assert not ax_tl.spines["top"].get_visible()
        assert not ax_gap.spines["right"].get_visible()
    finally:
        plt.close(fig)

    out_png = tmp_path / "splits_leakage.png"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, str(sdc_t02_s02_script_path), "--out", str(out_png), "--dpi", "100"],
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

    station_dir = sdc_t02_s02_script_path.parent.parent
    before_pngs = set(station_dir.rglob("*.png"))
    assert sdc_t02_s02_splitter_mod.main([]) == 0
    assert set(station_dir.rglob("*.png")) == before_pngs
