#!/usr/bin/env python3
"""Module 10 Example: Create a Before-vs-After SDC-styled model benchmark visual (headless-safe)."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path


def run_chart_demo(output_path: Path | None = None) -> int:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is required locally. Run: pip install matplotlib numpy")
        print("Or open notebook.ipynb directly on Google Colab where it is preinstalled.")
        return 1

    models = ["Rule Baseline", "Logistic Reg", "Random Forest", "XGBoost"]
    scores = [0.68, 0.81, 0.87, 0.91]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=120)

    # Left panel: Before (cluttered & misleading truncated axis)
    ax_bad = axes[0]
    ax_bad.bar(models, scores, color=["red", "blue", "green", "orange"])
    ax_bad.set_ylim(0.65, 0.95)
    ax_bad.set_title("Before: Truncated Axis Exaggerates Gaps")
    ax_bad.tick_params(axis="x", rotation=25)

    # Right panel: After (clean sorted horizontal bars starting at 0 with direct labels)
    ax_good = axes[1]
    colors = ["#95B8AD", "#539E85", "#1E6F57", "#0B2E26"]
    bars = ax_good.barh(models, scores, color=colors)
    ax_good.set_xlim(0, 1.05)
    ax_good.set_xlabel("F1 Score (0.0 to 1.0)")
    ax_good.set_title("After: Clear Zero-Baseline Benchmark (SDC Style)")
    ax_good.spines["top"].set_visible(False)
    ax_good.spines["right"].set_visible(False)
    ax_good.grid(axis="x", linestyle="--", alpha=0.35)

    for bar, val in zip(bars, scores):
        ax_good.text(val + 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", fontweight="bold")

    fig.tight_layout()

    if output_path is None:
        with tempfile.TemporaryDirectory(prefix="sdc-viz-") as tmp:
            target = Path(tmp) / "sdc_benchmark_makeover.png"
            fig.savefig(target)
            assert target.is_file() and target.stat().st_size > 0
            print(f"Saved clean makeover chart to temporary preview: {target.name}")
    else:
        fig.savefig(output_path)
        print(f"Saved clean makeover chart to: {output_path}")

    plt.close(fig)
    return 0


if __name__ == "__main__":
    sys.exit(run_chart_demo())
