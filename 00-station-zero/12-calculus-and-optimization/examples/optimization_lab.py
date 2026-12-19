#!/usr/bin/env python3
"""Module 12 Example: Multivariable Calculus, Backprop Gradcheck, Saddle Points & SGD/Momentum/AdamW."""

from __future__ import annotations

import argparse
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

# Colorblind-safe Okabe-Ito palette
OKABE_BLUE = "#0072B2"
OKABE_ORANGE = "#D55E00"
OKABE_GREEN = "#009E73"
OKABE_GOLD = "#E69F00"
DARK_SLATE = "#1B2A2F"


def _ensure_headless_backend() -> None:
    """Switch Matplotlib to headless Agg backend when running outside an inline notebook backend."""
    import matplotlib

    backend = matplotlib.get_backend().lower()
    if "inline" not in backend and backend != "agg":
        matplotlib.use("Agg", force=True)


def finite_difference_grad(
    fn: Callable[[np.ndarray], float],
    x: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Compute O(eps^2) centered finite-difference gradient for scalar function fn(x)."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("x must be a non-empty 1D array of finite numbers.")
    if eps <= 0.0:
        raise ValueError("eps must be strictly positive.")

    grad = np.zeros_like(arr, dtype=np.float64)
    for idx in range(arr.size):
        step = np.zeros_like(arr, dtype=np.float64)
        step[idx] = eps
        f_plus = float(fn(arr + step))
        f_minus = float(fn(arr - step))
        grad[idx] = (f_plus - f_minus) / (2.0 * eps)
    return grad


def gradcheck(
    fn: Callable[[np.ndarray], float],
    grad_fn: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    eps: float = 1e-6,
    tol: float = 1e-6,
) -> dict[str, float | bool]:
    """Compare analytical gradient against centered finite-difference gradient."""
    g_ana = np.asarray(grad_fn(x), dtype=np.float64)
    g_num = finite_difference_grad(fn, x, eps=eps)
    if g_ana.shape != g_num.shape:
        raise ValueError(f"Gradient shape mismatch: analytical={g_ana.shape} vs numerical={g_num.shape}.")
    denom = max(float(np.linalg.norm(g_ana) + np.linalg.norm(g_num)), 1e-12)
    rel_error = float(np.linalg.norm(g_ana - g_num) / denom)
    return {
        "analytical_norm": float(np.linalg.norm(g_ana)),
        "numerical_norm": float(np.linalg.norm(g_num)),
        "relative_error": rel_error,
        "passed": bool(rel_error < tol),
    }


def _unpack_mlp_params(
    theta: np.ndarray, in_dim: int, hidden_dim: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    n_w1 = in_dim * hidden_dim
    n_b1 = hidden_dim
    n_w2 = hidden_dim
    expected = n_w1 + n_b1 + n_w2 + 1
    if theta.ndim != 1 or theta.size != expected:
        raise ValueError(f"Expected parameter vector of length {expected}, got {theta.shape}.")
    i0 = n_w1
    i1 = i0 + n_b1
    i2 = i1 + n_w2
    w1 = theta[:i0].reshape(in_dim, hidden_dim)
    b1 = theta[i0:i1]
    w2 = theta[i1:i2]
    b2 = float(theta[i2])
    return w1, b1, w2, b2


def two_layer_mlp_loss_and_grad(
    theta: np.ndarray,
    x_batch: np.ndarray,
    y_target: np.ndarray,
    hidden_dim: int = 4,
    l2_reg: float = 1e-3,
) -> tuple[float, np.ndarray]:
    """Exact Chain-Rule backpropagation for a 2-layer tanh MLP with MSE loss + L2 weight decay."""
    x = np.asarray(x_batch, dtype=np.float64)
    y = np.asarray(y_target, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 1 or x.shape[0] != y.shape[0] or x.shape[0] == 0:
        raise ValueError("x_batch must be 2D (N, D) and y_target must be 1D (N,) with N >= 1.")

    n_samples, in_dim = x.shape
    w1, b1, w2, b2 = _unpack_mlp_params(np.asarray(theta, dtype=np.float64), in_dim, hidden_dim)

    # Forward pass
    z1 = x @ w1 + b1  # (N, H)
    h1 = np.tanh(z1)  # (N, H)
    y_hat = h1 @ w2 + b2  # (N,)
    diff = y_hat - y  # (N,)

    data_loss = 0.5 * float(np.mean(diff**2))
    reg_loss = 0.5 * l2_reg * (float(np.sum(w1**2)) + float(np.sum(w2**2)))
    loss = data_loss + reg_loss

    # Backward pass via Chain Rule (Vector-Jacobian Products)
    d_yhat = diff / float(n_samples)  # (N,)
    grad_w2 = h1.T @ d_yhat + l2_reg * w2  # (H,)
    grad_b2 = np.array([float(np.sum(d_yhat))], dtype=np.float64)  # (1,)

    d_h1 = np.outer(d_yhat, w2)  # (N, H)
    d_z1 = d_h1 * (1.0 - h1**2)  # tanh'(z) = 1 - tanh(z)^2
    grad_w1 = x.T @ d_z1 + l2_reg * w1  # (D, H)
    grad_b1 = np.sum(d_z1, axis=0)  # (H,)

    grad_theta = np.concatenate([grad_w1.ravel(), grad_b1.ravel(), grad_w2.ravel(), grad_b2])
    return loss, grad_theta


def ill_conditioned_quadratic(w: np.ndarray, kappa: float = 25.0) -> tuple[float, np.ndarray]:
    """Convex quadratic bowl f(w1, w2) = 0.5 * (w1^2 + kappa * w2^2) with condition number kappa >= 1."""
    arr = np.asarray(w, dtype=np.float64)
    if arr.shape != (2,):
        raise ValueError("w must be a 2D coordinate vector of shape (2,).")
    if kappa < 1.0:
        raise ValueError("Condition number kappa must be >= 1.0.")
    loss = 0.5 * (float(arr[0] ** 2) + kappa * float(arr[1] ** 2))
    grad = np.array([arr[0], kappa * arr[1]], dtype=np.float64)
    return loss, grad


def saddle_surface(w: np.ndarray) -> tuple[float, np.ndarray]:
    """Hyperbolic paraboloid f(w1, w2) = w1^2 - w2^2 with an indefinite Hessian at (0, 0)."""
    arr = np.asarray(w, dtype=np.float64)
    if arr.shape != (2,):
        raise ValueError("w must be a 2D coordinate vector of shape (2,).")
    loss = float(arr[0] ** 2 - arr[1] ** 2)
    grad = np.array([2.0 * arr[0], -2.0 * arr[1]], dtype=np.float64)
    return loss, grad


def run_optimizer(
    loss_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
    w0: Sequence[float] | np.ndarray,
    method: str = "adamw",
    steps: int = 60,
    lr: float = 0.08,
    momentum: float = 0.85,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.0,
) -> dict[str, np.ndarray]:
    """Run deterministic SGD, Momentum, or decoupled AdamW optimization trajectory."""
    method_key = method.strip().lower()
    if method_key not in {"sgd", "momentum", "adamw"}:
        raise ValueError(f"Unsupported optimizer method {method!r}; choose 'sgd', 'momentum', or 'adamw'.")
    if steps < 1:
        raise ValueError("steps must be >= 1.")
    if lr <= 0.0:
        raise ValueError("lr must be strictly positive.")

    w = np.asarray(w0, dtype=np.float64).copy()
    if w.ndim != 1 or w.size == 0 or not np.all(np.isfinite(w)):
        raise ValueError("w0 must be a non-empty 1D array of finite numbers.")

    trajectory = np.zeros((steps + 1, w.size), dtype=np.float64)
    losses = np.zeros(steps + 1, dtype=np.float64)
    grad_norms = np.zeros(steps + 1, dtype=np.float64)

    v = np.zeros_like(w)
    m = np.zeros_like(w)
    v_adam = np.zeros_like(w)

    loss0, grad0 = loss_and_grad(w)
    trajectory[0] = w
    losses[0] = float(loss0)
    grad_norms[0] = float(np.linalg.norm(grad0))

    grad = grad0
    for t in range(1, steps + 1):
        if method_key == "sgd":
            w = w - lr * (grad + weight_decay * w)
        elif method_key == "momentum":
            v = momentum * v + (grad + weight_decay * w)
            w = w - lr * v
        else:
            # Decoupled Weight Decay (AdamW — Loshchilov & Hutter)
            m = beta1 * m + (1.0 - beta1) * grad
            v_adam = beta2 * v_adam + (1.0 - beta2) * (grad**2)
            m_hat = m / (1.0 - beta1**t)
            v_hat = v_adam / (1.0 - beta2**t)
            w = w * (1.0 - lr * weight_decay) - lr * (m_hat / (np.sqrt(v_hat) + eps))

        loss_t, grad = loss_and_grad(w)
        trajectory[t] = w
        losses[t] = float(loss_t)
        grad_norms[t] = float(np.linalg.norm(grad))

    return {
        "trajectory": trajectory,
        "losses": losses,
        "grad_norms": grad_norms,
        "final_w": w.copy(),
    }


def build_optimizer_contours_figure(
    kappa: float = 60.0,
    steps: int = 80,
    dpi: int = 120,
) -> tuple[Figure, tuple[Axes, Axes], dict[str, float]]:
    """Build a 1x2 figure comparing SGD, Momentum, and AdamW on an ill-conditioned quadratic valley."""
    import matplotlib.pyplot as plt

    def obj(w: np.ndarray) -> tuple[float, np.ndarray]:
        return ill_conditioned_quadratic(w, kappa=kappa)

    w0 = np.array([-3.6, 1.6], dtype=np.float64)
    # Near stability boundary 2 / kappa = 0.0333 to reveal classic SGD zig-zagging vs Momentum/AdamW
    res_sgd = run_optimizer(obj, w0, method="sgd", steps=steps, lr=0.030)
    res_mom = run_optimizer(obj, w0, method="momentum", steps=steps, lr=0.018, momentum=0.84)
    res_adamw = run_optimizer(obj, w0, method="adamw", steps=steps, lr=0.16, weight_decay=0.01)

    grid_x = np.linspace(-4.2, 1.2, 220)
    grid_y = np.linspace(-2.2, 2.2, 220)
    xx, yy = np.meshgrid(grid_x, grid_y)
    zz = 0.5 * (xx**2 + kappa * (yy**2))

    fig, (ax_cnt, ax_loss) = plt.subplots(1, 2, figsize=(12.2, 4.9), dpi=dpi)

    # Panel 1: Contour trajectories
    levels = np.geomspace(0.05, float(zz.max()), 16)
    ax_cnt.contourf(xx, yy, zz, levels=levels, cmap="cividis", alpha=0.22)
    ax_cnt.contour(xx, yy, zz, levels=levels, colors="#5A7278", linewidths=0.75, alpha=0.65)
    ax_cnt.plot(
        res_sgd["trajectory"][:, 0],
        res_sgd["trajectory"][:, 1],
        color=OKABE_ORANGE,
        marker="o",
        markersize=2.8,
        linewidth=1.7,
        label=f"SGD (lr=0.030, final={res_sgd['losses'][-1]:.2e})",
    )
    ax_cnt.plot(
        res_mom["trajectory"][:, 0],
        res_mom["trajectory"][:, 1],
        color=OKABE_BLUE,
        marker="s",
        markersize=2.6,
        linewidth=1.9,
        label=f"Momentum (lr=0.018, final={res_mom['losses'][-1]:.2e})",
    )
    ax_cnt.plot(
        res_adamw["trajectory"][:, 0],
        res_adamw["trajectory"][:, 1],
        color=OKABE_GREEN,
        marker="^",
        markersize=3.0,
        linewidth=2.1,
        label=f"AdamW (lr=0.16, final={res_adamw['losses'][-1]:.2e})",
    )
    ax_cnt.scatter([w0[0]], [w0[1]], color=DARK_SLATE, s=60, zorder=6, label="Start w0")
    ax_cnt.scatter([0.0], [0.0], color=OKABE_GOLD, s=95, marker="*", edgecolor=DARK_SLATE, zorder=7, label="Global min (0, 0)")
    ax_cnt.set_title(f"1. Ill-Conditioned Valley Contours (kappa = {kappa:.0f})")
    ax_cnt.set_xlabel("Parameter w_1 (Flat Curvature)")
    ax_cnt.set_ylabel("Parameter w_2 (Steep Curvature)")
    ax_cnt.legend(frameon=False, fontsize=8.0, loc="lower right")

    # Panel 2: Log-scale loss convergence
    iters = np.arange(steps + 1)
    ax_loss.plot(iters, np.maximum(res_sgd["losses"], 1e-12), color=OKABE_ORANGE, linewidth=2.0, label="SGD")
    ax_loss.plot(iters, np.maximum(res_mom["losses"], 1e-12), color=OKABE_BLUE, linewidth=2.0, linestyle="--", label="SGD + Momentum")
    ax_loss.plot(iters, np.maximum(res_adamw["losses"], 1e-12), color=OKABE_GREEN, linewidth=2.2, label="AdamW (Decoupled WD)")
    ax_loss.set_yscale("log")
    ax_loss.set_title("2. Loss Convergence Comparison (Log Scale)")
    ax_loss.set_xlabel("Optimization Step t")
    ax_loss.set_ylabel("Objective Loss f(w_t)")
    ax_loss.legend(frameon=False, fontsize=8.8)

    for ax in (ax_cnt, ax_loss):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.25, linestyle="--")

    fig.tight_layout()
    summary = {
        "sgd_final_loss": float(res_sgd["losses"][-1]),
        "momentum_final_loss": float(res_mom["losses"][-1]),
        "adamw_final_loss": float(res_adamw["losses"][-1]),
    }
    return fig, (ax_cnt, ax_loss), summary


def build_landscape_and_gradcheck_figure(dpi: int = 120) -> tuple[Figure, tuple[Axes, Axes]]:
    """Build a 1x2 figure: Saddle point gradient field + finite-difference truncation vs roundoff error sweep."""
    import matplotlib.pyplot as plt

    # Saddle grid
    xs = np.linspace(-2.0, 2.0, 120)
    ys = np.linspace(-2.0, 2.0, 120)
    xx, yy = np.meshgrid(xs, ys)
    zz = xx**2 - yy**2

    qx = np.linspace(-1.8, 1.8, 11)
    qy = np.linspace(-1.8, 1.8, 11)
    qxx, qyy = np.meshgrid(qx, qy)
    # Negative gradient descent direction (-2x, +2y)
    u_dir = -2.0 * qxx
    v_dir = 2.0 * qyy
    mag = np.hypot(u_dir, v_dir) + 1e-9

    # Step-size sweep on f(x) = sin(x) + 0.3 * x^3 at x = 1.2
    x0 = 1.2
    true_deriv = float(np.cos(x0) + 0.9 * (x0**2))
    eps_grid = np.logspace(-1, -13, 25)
    fwd_errors = []
    cen_errors = []
    for eps in eps_grid:
        f_x = float(np.sin(x0) + 0.3 * (x0**3))
        f_p = float(np.sin(x0 + eps) + 0.3 * ((x0 + eps) ** 3))
        f_m = float(np.sin(x0 - eps) + 0.3 * ((x0 - eps) ** 3))
        fwd_errors.append(abs((f_p - f_x) / eps - true_deriv))
        cen_errors.append(abs((f_p - f_m) / (2.0 * eps) - true_deriv))

    fig, (ax_sad, ax_err) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=dpi)

    # Panel 1: Saddle point contours + descent vector field
    cs = ax_sad.contour(xx, yy, zz, levels=np.linspace(-3.5, 3.5, 15), cmap="coolwarm", linewidths=1.1)
    ax_sad.clabel(cs, inline=True, fontsize=7.5, fmt="%.1f")
    ax_sad.quiver(qxx, qyy, u_dir / mag, v_dir / mag, color=DARK_SLATE, alpha=0.6, scale=22)
    ax_sad.scatter([0.0], [0.0], color=OKABE_ORANGE, s=90, marker="X", zorder=6, label="Saddle (grad=0, indefinite H)")
    ax_sad.set_title("1. Saddle Point f(w1, w2) = w1^2 - w2^2 & -grad(f)")
    ax_sad.set_xlabel("Parameter w_1 (Positive Curvature)")
    ax_sad.set_ylabel("Parameter w_2 (Negative Curvature)")
    ax_sad.legend(frameon=False, fontsize=8.3, loc="upper right")

    # Panel 2: Forward vs Centered Finite-Difference Error Curve
    ax_err.loglog(eps_grid, np.maximum(fwd_errors, 1e-16), marker="o", color=OKABE_ORANGE, linewidth=1.9, label="Forward Diff O(eps)")
    ax_err.loglog(eps_grid, np.maximum(cen_errors, 1e-16), marker="s", color=OKABE_BLUE, linewidth=2.1, label="Centered Diff O(eps^2)")
    ax_err.axvline(1e-6, color=OKABE_GREEN, linestyle="--", linewidth=1.7, label="Optimal float64 eps ~ 1e-6")
    ax_err.invert_xaxis()
    ax_err.set_title("2. Gradcheck Error: Truncation vs Roundoff Cancellation")
    ax_err.set_xlabel("Perturbation Step Size eps (log scale)")
    ax_err.set_ylabel("Absolute Derivative Error (log scale)")
    ax_err.legend(frameon=False, fontsize=8.3, loc="lower left")

    for ax in (ax_sad, ax_err):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.25, linestyle="--")

    fig.tight_layout()
    return fig, (ax_sad, ax_err)


def save_optimization_figure(output_path: Path, dpi: int = 120) -> Path:
    """Render and save the optimizer contour comparison figure using headless Agg backend."""
    _ensure_headless_backend()
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, _axes, _summary = build_optimizer_contours_figure(dpi=dpi)
    try:
        fig.savefig(output_path, format="png", dpi=dpi)
    finally:
        plt.close(fig)

    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError(f"Failed to write PNG chart to {output_path}")
    return output_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Calculus & Optimization gradcheck/optimizer diagnostics and optionally export PNG via --out."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional PNG output path (writes to an ephemeral temp directory if omitted).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=120,
        help="PNG resolution in dots per inch (default: 120).",
    )
    return parser.parse_args(argv)


def run_optimization_cli(output_path: Path | None = None, dpi: int = 120) -> int:
    """CLI runner leaving zero stray PNG files when --out is omitted."""
    rng = np.random.default_rng(7)
    x_demo = rng.normal(size=(8, 3))
    y_demo = rng.normal(size=(8,))
    theta0 = rng.normal(scale=0.35, size=3 * 4 + 4 + 4 + 1)

    chk = gradcheck(
        fn=lambda th: two_layer_mlp_loss_and_grad(th, x_demo, y_demo, hidden_dim=4)[0],
        grad_fn=lambda th: two_layer_mlp_loss_and_grad(th, x_demo, y_demo, hidden_dim=4)[1],
        x=theta0,
    )
    if output_path is None:
        with tempfile.TemporaryDirectory(prefix="sdc-opt-") as tmp_dir:
            temp_target = Path(tmp_dir) / "optimizer_contours.png"
            save_optimization_figure(temp_target, dpi=dpi)
            size_bytes = temp_target.stat().st_size
            print(f"2-Layer MLP Backprop gradcheck relative_error={chk['relative_error']:.2e} (passed={chk['passed']})")
            print(f"Rendered headless optimization contours ({size_bytes} bytes, cleaned up temp dir).")
    else:
        saved = save_optimization_figure(output_path, dpi=dpi)
        print(f"2-Layer MLP Backprop gradcheck relative_error={chk['relative_error']:.2e} (passed={chk['passed']})")
        print(f"Saved optimization PNG ({saved.stat().st_size} bytes) to: {saved.name}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    return run_optimization_cli(output_path=args.out, dpi=args.dpi)


if __name__ == "__main__":
    sys.exit(main())
