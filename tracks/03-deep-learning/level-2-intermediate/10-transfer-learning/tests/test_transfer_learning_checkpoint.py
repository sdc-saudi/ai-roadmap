"""Proof-of-Build acceptance tests for Track 03 / Station 10 (Transfer Learning & Export)."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def test_offline_pretrain_and_two_stage_transfer_beats_scratch(
    sdc_t03_s10_report: dict[str, Any],
) -> None:
    s = sdc_t03_s10_report["summary"]
    assert s["source_pretrain_acc"] >= 0.90
    assert s["frozen_probe_val_acc"] >= s["scratch_val_acc"] + 0.08
    assert s["differential_finetune_val_acc"] >= s["scratch_val_acc"] + 0.08
    assert s["differential_finetune_val_acc"] >= 0.85


def test_frozen_probe_weight_invariance_and_batchnorm_eval_vs_train_proof(
    sdc_t03_s10_report: dict[str, Any],
) -> None:
    s = sdc_t03_s10_report["summary"]
    assert s["frozen_backbone_weight_drift"] == 0.0
    assert s["differential_backbone_weight_drift"] > 1e-4
    assert s["bn_eval_running_mean_drift"] == 0.0
    assert s["bn_train_running_mean_drift"] > 0.10


def test_amp_bfloat16_dynamic_range_and_pathology_hooks_detect_anomaly(
    sdc_t03_s10_report: dict[str, Any],
) -> None:
    s = sdc_t03_s10_report["summary"]
    assert s["amp_bf16_max_diff"] < 0.15
    assert s["fp16_underflow_zero"] is True
    assert s["fp16_overflow_inf"] is True
    assert s["bf16_preserves_range"] is True
    assert s["anomaly_detected"] is True
    assert s["hook_caught_explosion"] is True


def test_zero_pickle_safetensors_and_onnx_runtime_parity(
    sdc_t03_s10_report: dict[str, Any],
) -> None:
    s = sdc_t03_s10_report["summary"]
    assert len(s["safetensors_sha256"]) == 64
    assert s["onnx_runtime_max_abs_diff"] < 1e-4
    assert sdc_t03_s10_report["onnx"]["onnx_bytes"] > 2_000


def test_diagnostic_png_export(
    sdc_t03_s10_mod: Any,
    sdc_t03_s10_report: dict[str, Any],
    tmp_path: Path,
) -> None:
    out_png = tmp_path / "station10_transfer.png"
    sdc_t03_s10_mod.plot_transfer_diagnostics(sdc_t03_s10_report, out_path=out_png)
    assert out_png.is_file()
    raw = out_png.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(raw) > 10_000
