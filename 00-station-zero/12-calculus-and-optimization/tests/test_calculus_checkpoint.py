"""Proof-of-Build Checkpoint tests for Station Zero / Module 12 (Calculus & Optimization)."""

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


def test_centered_gradcheck_passes_on_two_layer_mlp_backprop(opt_mod: Any) -> None:
    rng = np.random.default_rng(2026)
    x_batch = rng.normal(size=(10, 3))
    y_target = rng.normal(size=(10,))
    theta = rng.normal(scale=0.4, size=3 * 5 + 5 + 5 + 1)

    report = opt_mod.gradcheck(
        fn=lambda th: opt_mod.two_layer_mlp_loss_and_grad(th, x_batch, y_target, hidden_dim=5, l2_reg=0.01)[0],
        grad_fn=lambda th: opt_mod.two_layer_mlp_loss_and_grad(th, x_batch, y_target, hidden_dim=5, l2_reg=0.01)[1],
        x=theta,
        eps=1e-6,
        tol=1e-6,
    )
    assert report["passed"] is True
    assert report["relative_error"] < 1e-7
    assert report["analytical_norm"] > 0.0


def test_gradcheck_catches_buggy_gradient(opt_mod: Any) -> None:
    w = np.array([1.5, -2.0], dtype=np.float64)
    report = opt_mod.gradcheck(
        fn=lambda x: opt_mod.ill_conditioned_quadratic(x, kappa=20.0)[0],
        grad_fn=lambda x: np.array([x[0], 10.0 * x[1]]),  # wrong factor 10 instead of 20
        x=w,
        tol=1e-6,
    )
    assert report["passed"] is False
    assert report["relative_error"] > 0.1


def test_saddle_point_has_zero_gradient_yet_indefinite_descent_direction(opt_mod: Any) -> None:
    loss0, grad0 = opt_mod.saddle_surface(np.array([0.0, 0.0]))
    assert loss0 == 0.0
    assert np.allclose(grad0, 0.0)

    # Moving along w1 increases loss (+), moving along w2 decreases loss (-)
    loss_pos, _ = opt_mod.saddle_surface(np.array([0.5, 0.0]))
    loss_neg, _ = opt_mod.saddle_surface(np.array([0.0, 0.5]))
    assert loss_pos > 0.0
    assert loss_neg < 0.0


def test_momentum_and_adamw_outperform_vanilla_sgd_on_ill_conditioned_bowl(opt_mod: Any) -> None:
    def obj(w: np.ndarray) -> tuple[float, np.ndarray]:
        return opt_mod.ill_conditioned_quadratic(w, kappa=60.0)

    w0 = np.array([-3.6, 1.6], dtype=np.float64)
    res_sgd = opt_mod.run_optimizer(obj, w0, method="sgd", steps=80, lr=0.030)
    res_mom = opt_mod.run_optimizer(obj, w0, method="momentum", steps=80, lr=0.018, momentum=0.84)
    res_adamw = opt_mod.run_optimizer(obj, w0, method="adamw", steps=80, lr=0.16, weight_decay=0.01)

    assert res_sgd["trajectory"].shape == (81, 2)
    assert res_mom["losses"][-1] < res_sgd["losses"][-1]
    assert res_adamw["losses"][-1] < res_sgd["losses"][-1]
    assert res_adamw["losses"][-1] < 5e-3


def test_adamw_decoupled_weight_decay_shrinks_zero_gradient_weights(opt_mod: Any) -> None:
    def zero_grad_obj(w: np.ndarray) -> tuple[float, np.ndarray]:
        return 0.0, np.zeros_like(w)

    w0 = np.array([2.0, -4.0], dtype=np.float64)
    res = opt_mod.run_optimizer(zero_grad_obj, w0, method="adamw", steps=20, lr=0.1, weight_decay=0.5)
    expected = w0 * ((1.0 - 0.1 * 0.5) ** 20)
    assert np.allclose(res["final_w"], expected, atol=1e-12)

    with pytest.raises(ValueError, match="Unsupported optimizer"):
        opt_mod.run_optimizer(zero_grad_obj, w0, method="rmsprop")


def test_figures_and_cli_out_export_with_zero_stray_pngs(
    opt_mod: Any, opt_script_path: Path, tmp_path: Path
) -> None:
    fig1, (ax_cnt, ax_loss), summary = opt_mod.build_optimizer_contours_figure(kappa=60.0, steps=80, dpi=100)
    try:
        assert ax_cnt.get_title().strip() != ""
        assert ax_loss.get_yscale() == "log"
        assert summary["adamw_final_loss"] < summary["sgd_final_loss"]
        assert not ax_cnt.spines["top"].get_visible()
        assert not ax_loss.spines["right"].get_visible()
    finally:
        plt.close(fig1)

    fig2, (ax_sad, ax_err) = opt_mod.build_landscape_and_gradcheck_figure(dpi=100)
    try:
        assert ax_sad.get_title().strip() != ""
        assert ax_err.get_xscale() == "log"
        assert ax_err.get_yscale() == "log"
    finally:
        plt.close(fig2)

    out_png = tmp_path / "opt_contours.png"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, str(opt_script_path), "--out", str(out_png), "--dpi", "100"],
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

    module_dir = opt_script_path.parent.parent
    before_pngs = set(module_dir.rglob("*.png"))
    assert opt_mod.main([]) == 0
    assert set(module_dir.rglob("*.png")) == before_pngs
