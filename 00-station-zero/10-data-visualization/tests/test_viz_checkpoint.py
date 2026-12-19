"""Proof-of-Build Checkpoint tests for Station Zero / Module 10 (Data Visualization)."""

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


def test_cli_out_option_saves_valid_png_via_main_and_subprocess(
    viz_mod: Any, viz_script_path: Path, tmp_path: Path
) -> None:
    out_direct = tmp_path / "direct" / "makeover.png"
    assert viz_mod.main(["--out", str(out_direct), "--dpi", "100"]) == 0
    assert out_direct.is_file()
    raw_direct = out_direct.read_bytes()
    assert raw_direct.startswith(PNG_MAGIC)
    assert len(raw_direct) > 5_000

    # Also prove real CLI subprocess invocation with headless Agg backend
    out_cli = tmp_path / "cli_makeover.png"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, str(viz_script_path), "--out", str(out_cli)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_cli.is_file()
    assert out_cli.read_bytes().startswith(PNG_MAGIC)


def test_default_cli_leaves_no_stray_png_files(viz_mod: Any, viz_script_path: Path) -> None:
    module_dir = viz_script_path.parent.parent
    before_pngs = set(module_dir.rglob("*.png"))
    assert viz_mod.main([]) == 0
    after_pngs = set(module_dir.rglob("*.png"))
    assert before_pngs == after_pngs


def test_makeover_figure_axes_baseline_labels_and_spines(viz_mod: Any) -> None:
    fig, (ax_before, ax_after) = viz_mod.build_makeover_figure()
    try:
        assert ax_before.get_title().strip() != ""
        assert ax_after.get_title().strip() != ""
        assert ax_before.get_ylabel().strip() != ""
        assert ax_after.get_xlabel().strip() != ""
        assert ax_before.get_ylim()[0] > 0.0  # demonstrates misleading truncated axis
        assert ax_after.get_xlim()[0] == 0.0  # honest zero baseline
        assert not ax_after.spines["top"].get_visible()
        assert not ax_after.spines["right"].get_visible()
        assert len(ax_after.patches) == len(viz_mod.DEFAULT_MODELS)
    finally:
        plt.close(fig)


def test_latency_summary_separates_long_tail_percentiles_from_isolated_outliers(viz_mod: Any) -> None:
    rng = np.random.default_rng(7)
    base = rng.gamma(shape=3.5, scale=25.0, size=300)
    injected_outliers = np.array([600.0, 750.0, 900.0])
    combined = np.concatenate([base, injected_outliers])

    stats = viz_mod.compute_latency_summary(combined)
    assert stats["count"] == 303
    assert stats["median_ms"] < stats["p95_ms"] <= stats["p99_ms"]
    assert stats["iqr_upper_fence_ms"] > stats["median_ms"]
    assert stats["outlier_count"] >= 3

    with pytest.raises(ValueError, match="non-empty 1D"):
        viz_mod.compute_latency_summary(np.array([]))


def test_diagnostic_figure_has_four_labeled_panels(viz_mod: Any) -> None:
    fig, axes, summary = viz_mod.build_diagnostic_figure(seed=42)
    try:
        assert axes.shape == (2, 2)
        assert summary["count"] == 400
        assert summary["outlier_count"] >= 3
        for ax in axes.flat:
            assert ax.get_title().strip() != ""
            assert ax.get_xlabel().strip() != ""
            assert ax.get_ylabel().strip() != ""
            assert not ax.spines["top"].get_visible()
            assert not ax.spines["right"].get_visible()
        assert axes[1, 0].get_xscale() == "log"
    finally:
        plt.close(fig)
