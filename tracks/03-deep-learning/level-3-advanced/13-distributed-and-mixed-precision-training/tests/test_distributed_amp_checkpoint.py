"""Proof-of-Build acceptance tests for Track 03 / Station 13 (Distributed & Mixed-Precision Training)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any


def test_ieee754_fp16_subnormal_vs_normal_and_bf16_dynamic_range(
    sdc_t03_s13_report: dict[str, Any],
) -> None:
    s = sdc_t03_s13_report["summary"]
    # Exact IEEE-754 binary16 normal (2^-14) vs subnormal (2^-24) limits
    assert math.isclose(s["fp16_smallest_normal"], 2.0**-14, rel_tol=1e-6)
    assert math.isclose(s["fp16_smallest_subnormal"], 2.0**-24, rel_tol=1e-6)
    assert s["fp16_max_finite"] == 65504.0
    assert s["fp16_subnormal_is_nonzero"] is True
    assert s["fp16_below_subnormal_is_zero"] is True

    # BF16 preserves FP32's 8-bit exponent range (~1.18e-38 to ~3.39e38)
    assert s["bf16_smallest_normal"] < 1.2e-38
    assert s["bf16_max_finite"] > 3.3e38
    assert s["bf16_tiny_is_nonzero"] is True


def test_bf16_autocast_and_fp16_gradscaler_rescue_and_backoff(
    sdc_t03_s13_report: dict[str, Any],
) -> None:
    s = sdc_t03_s13_report["summary"]
    assert s["amp_bf16_output_dtype"] == "bfloat16"
    assert s["amp_master_param_dtype"] == "float32"
    assert s["amp_bf16_loss_abs_diff"] < 0.05

    assert s["scaler_raw_fp16_underflowed"] is True
    assert s["scaler_rescued_rel_err"] < 1e-3
    assert s["scaler_overflow_step_skipped"] is True
    assert s["scaler_backed_off_scale"] == 32768.0
    assert s["scaler_grown_scale"] == 65536.0


def test_gradient_accumulation_exact_parity_vs_unscaled_bug_and_batchnorm(
    sdc_t03_s13_report: dict[str, Any],
) -> None:
    s = sdc_t03_s13_report["summary"]
    assert s["grad_accum_exact_max_diff"] < 1e-5
    assert abs(s["grad_accum_unscaled_ratio"] - 4.0) < 1e-4
    assert s["grad_accum_batchnorm_max_diff"] > 1e-3


def test_ddp_zero_fsdp2_memory_formulas_and_ring_allreduce(
    sdc_t03_s13_report: dict[str, Any],
) -> None:
    s = sdc_t03_s13_report["summary"]
    assert s["ddp_allreduce_max_diff"] < 1e-6

    # 7B model with 16P bytes replicated vs sharded across N=8 GPUs
    psi = 7e9
    gib = float(1024**3)
    assert math.isclose(s["ddp_7b_gb_per_gpu_8n"], (16.0 * psi) / gib, rel_tol=1e-6)
    assert math.isclose(s["zero1_7b_gb_per_gpu_8n"], ((4.0 + 12.0 / 8.0) * psi) / gib, rel_tol=1e-6)
    assert math.isclose(s["zero2_7b_gb_per_gpu_8n"], ((2.0 + 14.0 / 8.0) * psi) / gib, rel_tol=1e-6)
    assert math.isclose(s["fsdp2_7b_gb_per_gpu_8n"], ((16.0 / 8.0) * psi) / gib, rel_tol=1e-6)
    assert math.isclose(s["ring_allreduce_comm_factor_8n"], 1.75, rel_tol=1e-9)


def test_diagnostic_png_export(
    sdc_t03_s13_mod: Any,
    sdc_t03_s13_report: dict[str, Any],
    tmp_path: Path,
) -> None:
    out_png = tmp_path / "station13_distributed_amp.png"
    sdc_t03_s13_mod.plot_distributed_amp_diagnostics(sdc_t03_s13_report, out_path=out_png)
    assert out_png.is_file()
    raw = out_png.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(raw) > 10_000
