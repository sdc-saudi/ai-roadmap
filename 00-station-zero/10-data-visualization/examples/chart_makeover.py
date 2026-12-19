#!/usr/bin/env python3
"""Module 10 Example: Diagnostic ML charts and Before-vs-After benchmark makeover with headless CLI --out support."""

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

DEFAULT_MODELS: tuple[str, ...] = ("Rule Baseline", "Logistic Reg", "Random Forest", "XGBoost")
DEFAULT_F1_SCORES: tuple[float, ...] = (0.68, 0.81, 0.87, 0.91)
# Colorblind-safe sequential contrast palette (high luminance separation)
COLORBLIND_SAFE_BARS: tuple[str, ...] = ("#A6C9BE", "#5FA18E", "#1F6F58", "#0B2E26")


def _ensure_headless_backend() -> None:
    """Switch Matplotlib to headless Agg backend when running outside an inline notebook backend."""
    import matplotlib

    backend = matplotlib.get_backend().lower()
    if "inline" not in backend and backend != "agg":
        matplotlib.use("Agg", force=True)


def compute_latency_summary(latencies_ms: np.ndarray) -> dict[str, float | int]:
    """Summarize right-skewed latency distribution and separate Tukey IQR outliers from the tail."""
    arr = np.asarray(latencies_ms, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("latencies_ms must be a non-empty 1D array of finite numbers.")

    q1, median_ms, q3, p95_ms, p99_ms = np.percentile(arr, [25.0, 50.0, 75.0, 95.0, 99.0])
    iqr_ms = float(q3 - q1)
    upper_fence = float(q3 + 1.5 * iqr_ms)
    outlier_count = int(np.sum(arr > upper_fence))

    return {
        "count": int(arr.size),
        "mean_ms": round(float(np.mean(arr)), 2),
        "median_ms": round(float(median_ms), 2),
        "p95_ms": round(float(p95_ms), 2),
        "p99_ms": round(float(p99_ms), 2),
        "iqr_ms": round(iqr_ms, 2),
        "iqr_upper_fence_ms": round(upper_fence, 2),
        "outlier_count": outlier_count,
    }


def build_makeover_figure(
    models: Sequence[str] = DEFAULT_MODELS,
    scores: Sequence[float] = DEFAULT_F1_SCORES,
    dpi: int = 120,
) -> tuple[Figure, tuple[Axes, Axes]]:
    """Build a Before-vs-After benchmark makeover figure using Matplotlib OO API."""
    if len(models) == 0 or len(models) != len(scores):
        raise ValueError("models and scores must be non-empty sequences of equal length.")

    import matplotlib.pyplot as plt

    pairs = sorted(zip(models, scores, strict=True), key=lambda item: item[1])
    sorted_models = [m for m, _ in pairs]
    sorted_scores = [float(s) for _, s in pairs]

    fig, (ax_before, ax_after) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=dpi)

    # Left panel: Before (misleading truncated Y-axis + harsh rainbow colors)
    ax_before.bar(sorted_models, sorted_scores, color=["#D62728", "#1F77B4", "#2CA02C", "#FF7F0E"][: len(sorted_models)])
    ax_before.set_ylim(max(0.0, min(sorted_scores) - 0.03), min(1.0, max(sorted_scores) + 0.04))
    ax_before.set_ylabel("F1 Score (Truncated Scale)")
    ax_before.set_title("Before: Truncated Axis Exaggerates Small Gaps")
    ax_before.tick_params(axis="x", rotation=20)

    # Right panel: After (honest zero baseline, sorted horizontal bars, colorblind-safe palette, direct labels)
    palette = [COLORBLIND_SAFE_BARS[i % len(COLORBLIND_SAFE_BARS)] for i in range(len(sorted_models))]
    bars = ax_after.barh(sorted_models, sorted_scores, color=palette)
    ax_after.set_xlim(0.0, 1.08)
    ax_after.set_xlabel("F1 Score (0.0 to 1.0, Zero Baseline)")
    ax_after.set_title("After: Honest Zero-Baseline Benchmark (Colorblind-Safe)")
    ax_after.spines["top"].set_visible(False)
    ax_after.spines["right"].set_visible(False)
    ax_after.grid(axis="x", linestyle="--", alpha=0.35)

    for bar, val in zip(bars, sorted_scores, strict=True):
        ax_after.text(
            val + 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.2f}",
            va="center",
            fontweight="bold",
            color="#0B2E26",
        )

    fig.tight_layout()
    return fig, (ax_before, ax_after)


def build_diagnostic_figure(seed: int = 42, dpi: int = 120) -> tuple[Figure, np.ndarray, dict[str, float | int]]:
    """Build a 2x2 ML diagnostic dashboard: learning curve, long-tailed latency vs outliers, log scale, and residuals."""
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)
    epochs = np.arange(1, 9)
    train_loss = np.array([0.92, 0.70, 0.54, 0.41, 0.30, 0.22, 0.16, 0.12])
    val_loss = np.array([0.95, 0.74, 0.59, 0.48, 0.44, 0.47, 0.52, 0.59])

    # Long-tailed Gamma API latency + 3 isolated outage outliers
    base_latency = rng.gamma(shape=3.5, scale=28.0, size=397)
    isolated_outliers = np.array([510.0, 620.0, 740.0])
    latencies_ms = np.concatenate([base_latency, isolated_outliers])
    summary = compute_latency_summary(latencies_ms)

    # Synthetic regression predictions & heteroscedastic-free residuals
    y_pred = np.linspace(100.0, 900.0, 60)
    residuals = rng.normal(loc=0.0, scale=28.0, size=60)

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.2), dpi=dpi)

    # Panel 1: Learning curve (Train vs Validation Loss)
    ax_lc = axes[0, 0]
    ax_lc.plot(epochs, train_loss, marker="o", color="#0072B2", linewidth=2.2, label="Train Loss")
    ax_lc.plot(epochs, val_loss, marker="s", color="#D55E00", linewidth=2.2, linestyle="--", label="Val Loss")
    ax_lc.annotate(
        "Overfitting begins (Epoch 5)",
        xy=(5, 0.44),
        xytext=(2.3, 0.74),
        arrowprops={"arrowstyle": "->", "color": "#333333"},
        fontsize=9,
    )
    ax_lc.set_title("1. Learning Curve: Train vs Validation Loss")
    ax_lc.set_xlabel("Epoch")
    ax_lc.set_ylabel("Cross-Entropy Loss")
    ax_lc.legend(frameon=False)

    # Panel 2: Long-tailed distribution + IQR outlier fence (Linear Scale)
    ax_hist = axes[0, 1]
    ax_hist.hist(latencies_ms, bins=32, color="#009E73", edgecolor="white", alpha=0.9)
    ax_hist.axvline(summary["median_ms"], color="#0072B2", linestyle="-", linewidth=1.8, label=f"p50 = {summary['median_ms']} ms")
    ax_hist.axvline(summary["p95_ms"], color="#E69F00", linestyle="--", linewidth=2.0, label=f"p95 = {summary['p95_ms']} ms")
    ax_hist.axvline(
        summary["iqr_upper_fence_ms"],
        color="#D55E00",
        linestyle=":",
        linewidth=2.0,
        label=f"IQR Fence = {summary['iqr_upper_fence_ms']} ms",
    )
    ax_hist.set_title("2. Long-Tailed Latency vs Isolated Outliers (Linear)")
    ax_hist.set_xlabel("Latency (ms)")
    ax_hist.set_ylabel("Request Count")
    ax_hist.legend(frameon=False, fontsize=8.5)

    # Panel 3: Log-scale view to inspect tail & extreme outliers clearly
    ax_log = axes[1, 0]
    log_bins = np.geomspace(max(1.0, float(latencies_ms.min())), float(latencies_ms.max()), 28)
    ax_log.hist(latencies_ms, bins=log_bins, color="#56B4E9", edgecolor="white", alpha=0.9)
    ax_log.set_xscale("log")
    ax_log.axvline(summary["p95_ms"], color="#E69F00", linestyle="--", linewidth=2.0, label=f"p95 = {summary['p95_ms']} ms")
    ax_log.axvline(summary["iqr_upper_fence_ms"], color="#D55E00", linestyle=":", linewidth=2.0, label="IQR Outlier Fence")
    ax_log.set_title("3. Log-Scale Latency Reveals Tail & Outage Outliers")
    ax_log.set_xlabel("Latency (ms, Log Scale)")
    ax_log.set_ylabel("Request Count")
    ax_log.legend(frameon=False, fontsize=8.5)

    # Panel 4: Residual diagnostic plot (Predicted vs Error)
    ax_res = axes[1, 1]
    ax_res.scatter(y_pred, residuals, s=42, color="#0072B2", alpha=0.8)
    ax_res.axhline(0.0, color="#D55E00", linestyle="--", linewidth=1.8, label="Zero Residual Baseline")
    ax_res.set_title("4. Residual Diagnostics (Error vs Predicted)")
    ax_res.set_xlabel("Predicted Order Value (SAR)")
    ax_res.set_ylabel("Residual Error (SAR)")
    ax_res.legend(frameon=False, fontsize=8.5)

    for ax in axes.flat:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.25, linestyle="--")

    fig.tight_layout()
    return fig, axes, summary


def save_makeover_chart(output_path: Path, dpi: int = 120) -> Path:
    """Render and save the Before-vs-After makeover chart to disk using headless Agg backend."""
    _ensure_headless_backend()
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, _axes = build_makeover_figure(dpi=dpi)
    try:
        fig.savefig(output_path, format="png", dpi=dpi)
    finally:
        plt.close(fig)

    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError(f"Failed to write PNG chart to {output_path}")
    return output_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render a headless Before-vs-After SDC benchmark makeover chart to PNG."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output PNG path (writes to an ephemeral temp directory if omitted).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=120,
        help="PNG resolution in dots per inch (default: 120).",
    )
    return parser.parse_args(argv)


def run_chart_demo(output_path: Path | None = None, dpi: int = 120) -> int:
    """CLI runner supporting --out while leaving zero stray files when --out is omitted."""
    if output_path is None:
        with tempfile.TemporaryDirectory(prefix="sdc-viz-") as tmp_dir:
            temp_target = Path(tmp_dir) / "sdc_benchmark_makeover.png"
            save_makeover_chart(temp_target, dpi=dpi)
            size_bytes = temp_target.stat().st_size
            print(f"Rendered headless makeover chart preview ({size_bytes} bytes, cleaned up temp dir).")
    else:
        saved = save_makeover_chart(output_path, dpi=dpi)
        print(f"Saved makeover chart PNG ({saved.stat().st_size} bytes) to: {saved.name}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    return run_chart_demo(output_path=args.out, dpi=args.dpi)


if __name__ == "__main__":
    sys.exit(main())
