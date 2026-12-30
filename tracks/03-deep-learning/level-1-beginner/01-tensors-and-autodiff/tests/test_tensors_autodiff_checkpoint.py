"""Proof-of-Build acceptance tests for Track 03 / Station 01 (Tensors & Autodiff)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
import torch

torch.set_num_threads(1)


def test_tensor_memory_layout_strides_and_einsum(sdc_t03_s01_report: dict[str, Any]) -> None:
    layout = sdc_t03_s01_report["layout"]
    assert layout["base_shape"] == (4, 6)
    assert layout["base_stride"] == (6, 1)
    assert layout["view_shares_storage"] is True
    assert layout["view_stride"] == (12, 1)
    assert layout["slice_storage_offset"] == 8  # row 1 * 6 + col 2
    assert layout["transpose_is_contiguous"] is False
    assert layout["transpose_shares_storage"] is True
    assert layout["transpose_stride"] == (1, 6)
    assert layout["non_contig_view_failed"] is True
    assert layout["contiguous_copy_is_new_buffer"] is True
    assert layout["contiguous_copy_stride"] == (4, 1)
    assert layout["einsum_shape"] == (4, 5, 3)
    assert layout["einsum_max_diff"] < 1e-5


def test_precision_fp32_bf16_fp16_behavior(sdc_t03_s01_report: dict[str, Any]) -> None:
    fmts = sdc_t03_s01_report["precision"]["formats"]
    # float16 overflows at 70000 and underflows at 1e-8 (< 2^-24 subnormal floor); bfloat16 preserves range
    assert fmts["float16"]["overflow_at_70k"] is True
    assert fmts["float16"]["underflow_at_1e_8"] is True
    assert fmts["bfloat16"]["overflow_at_70k"] is False
    assert fmts["bfloat16"]["underflow_at_1e_8"] is False
    assert fmts["float32"]["mid_range_mean_rel_err"] < fmts["float16"]["mid_range_mean_rel_err"]
    assert fmts["float16"]["mid_range_mean_rel_err"] < fmts["bfloat16"]["mid_range_mean_rel_err"]


def test_silent_broadcasting_corruption_and_guard(sdc_t03_s01_mod: Any, sdc_t03_s01_report: dict[str, Any]) -> None:
    bcast = sdc_t03_s01_report["broadcasting"]
    assert bcast["preds_shape"] == (32, 1)
    assert bcast["targets_shape"] == (32,)
    assert bcast["buggy_diff_shape"] == (32, 32)
    assert bcast["corrupted_mse"] > 50.0 * bcast["correct_mse"]
    assert bcast["guard_raised_value_error"] is True

    with pytest.raises(ValueError, match="Shape mismatch"):
        sdc_t03_s01_mod.safe_mse_loss(torch.zeros(8, 1), torch.zeros(8))


def test_value_pow_zero_fix_and_torch_gradcheck(sdc_t03_s01_mod: Any, sdc_t03_s01_report: dict[str, Any]) -> None:
    ag = sdc_t03_s01_report["autograd"]
    assert ag["scalar_vs_torch_max_err"] < 1e-12
    assert ag["zero_pow_half_base_grad_finite"] is True
    assert ag["zero_neg_pow_raised"] is True
    assert ag["gradcheck_passed"] is True
    assert ag["vjp_fd_max_abs_err"] < 1e-7

    # Direct check: Value(0.0)**0.25 must never raise ZeroDivisionError or emit NaN/inf
    base = sdc_t03_s01_mod.Value(0.0)
    out = base**0.25
    out.backward()
    assert math.isfinite(base.grad) and base.grad == 0.0


def test_three_classic_autograd_traps(sdc_t03_s01_report: dict[str, Any]) -> None:
    traps = sdc_t03_s01_report["traps"]
    assert traps["trap1_inplace_runtime_error"] is True
    assert traps["trap1_error_mentions_inplace"] is True
    assert traps["trap2_detached_requires_grad"] is False
    assert traps["trap2_detached_grad_norm"] == 0.0
    assert traps["trap3_leaked_graph_has_grad_fn"] is True
    assert traps["trap3_leaked_graph_depth"] >= 8
    assert traps["trap3_safe_total_is_float"] is True
    assert traps["trap3_numeric_parity"] is True


def test_cli_out_png_export(sdc_t03_s01_mod: Any, tmp_path: Path) -> None:
    out_png = tmp_path / "station01_diag.png"
    rc = sdc_t03_s01_mod.main(["--out", str(out_png)])
    assert rc == 0
    assert out_png.is_file()
    assert out_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
