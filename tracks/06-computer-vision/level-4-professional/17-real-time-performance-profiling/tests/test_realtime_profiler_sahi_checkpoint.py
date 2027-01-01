"""Proof-of-build checkpoint tests for Track 06 / Station 17 (torch.profiler, Roofline & SAHI)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import torch

cv2.setNumThreads(1)
torch.set_num_threads(1)


def test_torch_profiler_stages_and_vision_roofline_scaling(
    sdc_t06_s17_report: dict[str, Any],
) -> None:
    """Verify real torch.profiler stage breakdown and linear CNN vs quadratic ViT Roofline scaling."""
    prof = sdc_t06_s17_report["profiling"]
    rows = prof["resolutions"]
    assert [r["resolution"] for r in rows] == [64, 128, 192, 256]

    stages = prof["profiler_stage_us"]
    for key in ("stage_preprocess", "stage_backbone_forward", "stage_nms_postprocess"):
        assert key in stages
        assert 0.0 < stages[key] < 5_000_000.0
    assert len(prof["top_cpu_ops"]) >= 4

    # CNN FLOPs scale linearly with H*W (16x from 64^2 -> 256^2); ViT attention scales super-linearly
    assert 15.5 <= prof["cnn_256_vs_64_flop_ratio"] <= 16.5
    assert prof["vit_256_vs_64_flop_ratio"] > prof["cnn_256_vs_64_flop_ratio"] * 1.35

    for row in rows:
        for key in ("cnn_roofline", "vit_roofline"):
            rf = row[key]
            assert rf["mflops"] > 0.0
            assert rf["arithmetic_intensity"] > 0.0
            assert rf["attainable_tflops"] <= 65.0


def test_sahi_tiled_inference_recovers_tiny_objects_and_pareto_tradeoff(
    sdc_t06_s17_report: dict[str, Any],
) -> None:
    """Verify full-frame resize loses 10x10 targets while SAHI 25% overlap + batched_nms recovers >=90%."""
    ff = sdc_t06_s17_report["sahi_full_frame"]
    assert ff["recall"] <= 0.30

    sweep = {row["overlap_ratio"]: row for row in sdc_t06_s17_report["sahi_pareto"]}
    s0 = sweep[0.0]
    s25 = sweep[0.25]
    s40 = sweep[0.40]

    assert s25["recall"] >= 0.90
    assert s25["precision"] >= 0.85
    assert s25["recall"] >= ff["recall"] + 0.60
    assert s25["f1"] >= s0["f1"]
    assert s0["num_tiles"] < s25["num_tiles"] < s40["num_tiles"]
    assert 0.0 < s25["latency_ms"] < 5000.0


def test_diagnostic_figure_export_produces_valid_png(
    sdc_t06_s17_mod: Any,
    sdc_t06_s17_report: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Verify 3-panel diagnostic PNG renders cleanly from cached report."""
    out_png = tmp_path / "s17_profiler_sahi.png"
    fig = sdc_t06_s17_mod.render_diagnostic_figure(sdc_t06_s17_report, out_path=out_png)
    plt.close(fig)
    raw = out_png.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(raw) > 10_000
