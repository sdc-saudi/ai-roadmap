"""Proof-of-Build acceptance tests for Track 03 / Station 03 (Losses and Optimizers)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch

torch.set_num_threads(1)


def test_ieee754_and_logsumexp_numerical_stability(sdc_t03_s03_report: dict[str, Any]) -> None:
    stab = sdc_t03_s03_report["numerical_stability"]
    # Exact IEEE-754 proof: log(0) = -inf, and 0 * (-inf) = NaN
    assert stab["ieee754_log_zero_is_neginf"] is True
    assert stab["ieee754_zero_times_log_zero_is_nan"] is True

    # Naive softmax+log and sigmoid+log fail on +/- 100 logits while LogSumExp stays exact
    assert stab["naive_ce_is_finite"] is False
    assert stab["naive_bce_is_finite"] is False
    assert math.isfinite(stab["stable_ce"])
    assert math.isfinite(stab["stable_bce"])
    assert stab["ce_abs_err_vs_f64"] < 1e-5
    assert stab["manual_vs_pytorch_ce_err"] < 1e-5
    assert stab["manual_vs_pytorch_bce_err"] < 1e-5


def test_adamw_decoupled_weight_decay_distinct_from_adam_l2(sdc_t03_s03_report: dict[str, Any]) -> None:
    aw = sdc_t03_s03_report["adamw_vs_adam_l2"]
    # Closed-form analytic formulas match PyTorch step 1 to float64 precision
    assert aw["step1_adamw_formula_err"] < 1e-12
    assert aw["step1_adam_l2_formula_err"] < 1e-12
    # Decoupled AdamW diverges materially from L2-coupled Adam and decays more under large gradients
    assert aw["final_l2_divergence"] > 0.05
    assert aw["adamw_decays_more_under_large_grad"] is True


def test_warmup_cosine_schedule_and_gradient_clipping(sdc_t03_s03_report: dict[str, Any]) -> None:
    cfg = sdc_t03_s03_report["config"]
    adamw = sdc_t03_s03_report["optimizers"]["adamw"]
    lrs = adamw["lr_history"]
    warmup_ep = cfg["warmup_epochs"]

    # Linear warmup strictly increases from start_factor * base_lr up to peak at warmup_ep
    assert lrs[0] < lrs[warmup_ep - 1] < lrs[warmup_ep]
    # Cosine annealing decays monotonically after warmup peak
    assert lrs[warmup_ep] > lrs[-1]
    assert lrs[-1] < adamw["base_lr"] * 0.2

    # Post-clip global grad norm strictly respects max_grad_norm across all optimizers
    for name, metrics in sdc_t03_s03_report["optimizers"].items():
        assert metrics["max_post_clip_grad_norm"] <= cfg["max_grad_norm"] + 1e-4, f"{name} exceeded clip norm"
        # Per-layer gradient norms are tracked and finite
        for layer in ("fc1", "fc2", "head"):
            norms = metrics["layer_grad_norms"][layer]
            assert len(norms) == cfg["epochs"]
            assert all(math.isfinite(v) and v >= 0.0 for v in norms)


def test_compact_mlp_optimizer_convergence(sdc_t03_s03_report: dict[str, Any]) -> None:
    opts = sdc_t03_s03_report["optimizers"]
    for name in ("sgd_momentum", "adam", "adamw"):
        m = opts[name]
        assert m["train_losses"][-1] < m["train_losses"][0] * 0.5
        assert m["best_val_accuracy"] >= 0.80, f"{name} accuracy too low: {m['best_val_accuracy']}"

    assert opts["adamw"]["best_val_accuracy"] >= 0.85
    assert opts["adamw"]["final_val_loss"] < 0.45


def test_cli_out_png_export(sdc_t03_s03_mod: Any, sdc_t03_s03_report: dict[str, Any], tmp_path: Path) -> None:
    out_png = tmp_path / "station03_diag.png"
    sdc_t03_s03_mod.plot_losses_optimizers_diagnostics(sdc_t03_s03_report, out_path=out_png)
    assert out_png.is_file()
    assert out_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
