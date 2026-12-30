"""Proof-of-Build acceptance tests for Track 03 / Station 04 (Backpropagation Implementation)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

torch.set_num_threads(1)


def test_batched_manual_backprop_matches_autograd_all_tensors(sdc_t03_s04_report: dict[str, Any]) -> None:
    assert sdc_t03_s04_report["config"]["batch_size"] == 16
    assert sdc_t03_s04_report["loss_abs_err"] < 1e-6

    # Exact parity across ALL 4 parameter tensors AND input tensor X to < 1e-6
    for tensor_name in ("X", "W1", "b1", "W2", "b2"):
        abs_err = sdc_t03_s04_report["manual_vs_autograd_max_abs"][tensor_name]
        rel_err = sdc_t03_s04_report["manual_vs_autograd_rel"][tensor_name]
        assert abs_err < 1e-6, f"Manual vs autograd abs_err too large for {tensor_name}: {abs_err}"
        assert rel_err < 1e-6, f"Manual vs autograd rel_err too large for {tensor_name}: {rel_err}"

    # Alternate activation (GELU) also matches autograd across all 5 tensors
    assert sdc_t03_s04_report["alt_activation_max_abs_err"] < 1e-6


def test_centered_finite_differences_all_tensors_float64(sdc_t03_s04_report: dict[str, Any]) -> None:
    for tensor_name in ("X", "W1", "b1", "W2", "b2"):
        fd_rel = sdc_t03_s04_report["manual_vs_finite_diff_rel"][tensor_name]
        auto64_rel = sdc_t03_s04_report["manual_vs_autograd_f64_rel"][tensor_name]
        assert fd_rel < 1e-7, f"Finite-diff rel_err too large for {tensor_name}: {fd_rel}"
        assert auto64_rel < 1e-12, f"Float64 autograd rel_err too large for {tensor_name}: {auto64_rel}"


def test_custom_autograd_function_passes_float64_gradcheck(sdc_t03_s04_mod: Any, sdc_t03_s04_report: dict[str, Any]) -> None:
    cf = sdc_t03_s04_report["custom_autograd_function"]
    assert cf["gradcheck_passed"] is True
    assert cf["forward_max_abs_err"] < 1e-12
    for key in ("x", "weight", "bias"):
        assert cf["backward_max_abs_errs"][key] < 1e-12

    # Direct fresh gradcheck invocation on rectangular non-square shape
    gen = torch.Generator().manual_seed(7)
    x = torch.randn(3, 5, generator=gen, dtype=torch.float64, requires_grad=True)
    w = torch.randn(5, 7, generator=gen, dtype=torch.float64, requires_grad=True)
    b = torch.randn(7, generator=gen, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        sdc_t03_s04_mod.BatchedLinearSiLUFunction.apply,
        (x, w, b),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


def test_batched_gradient_descent_reduces_loss(sdc_t03_s04_report: dict[str, Any]) -> None:
    losses = sdc_t03_s04_report["gd_sanity_losses"]
    assert len(losses) == 30
    assert losses[-1] < losses[0] * 0.4


def test_cli_out_png_export(sdc_t03_s04_mod: Any, sdc_t03_s04_report: dict[str, Any], tmp_path: Path) -> None:
    out_png = tmp_path / "station04_diag.png"
    sdc_t03_s04_mod.plot_backprop_diagnostics(sdc_t03_s04_report, out_path=out_png)
    assert out_png.is_file()
    assert out_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
