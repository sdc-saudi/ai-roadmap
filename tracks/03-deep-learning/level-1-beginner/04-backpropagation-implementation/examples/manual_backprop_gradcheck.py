#!/usr/bin/env python3
"""Station 04 Lab: Batched (B, D) Matrix-Calculus Backpropagation (SiLU/GELU),
torch.autograd.grad Parity across (X, W1, b1, W2, b2), and Custom torch.autograd.Function with gradcheck."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

torch.set_num_threads(1)


class BackpropLabConfig(BaseModel):
    """Validated configuration for Station 04 batched backpropagation and gradcheck lab."""

    model_config = ConfigDict(frozen=True)

    batch_size: int = Field(default=16, ge=4, le=128)
    in_dim: int = Field(default=6, ge=2, le=64)
    hidden_dim: int = Field(default=12, ge=4, le=128)
    num_classes: int = Field(default=4, ge=2, le=32)
    activation: str = Field(default="silu", pattern="^(silu|gelu)$")
    seed: int = Field(default=42, ge=0)


def activation_forward_and_derivative(z: torch.Tensor, activation: str = "silu") -> tuple[torch.Tensor, torch.Tensor]:
    """Compute elementwise activation phi(z) and its exact analytic derivative phi'(z)."""
    if activation == "silu":
        sig = torch.sigmoid(z)
        act = z * sig
        dact = sig * (1.0 + z * (1.0 - sig))
        return act, dact
    if activation == "gelu":
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
        cdf = 0.5 * (1.0 + torch.erf(z * inv_sqrt2))
        pdf = inv_sqrt2pi * torch.exp(-0.5 * z * z)
        act = z * cdf
        dact = cdf + z * pdf
        return act, dact
    raise ValueError(f"Unsupported activation: {activation!r}")


def manual_batched_forward_backward(
    X: torch.Tensor,
    W1: torch.Tensor,
    b1: torch.Tensor,
    W2: torch.Tensor,
    b2: torch.Tensor,
    targets: torch.Tensor,
    activation: str = "silu",
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Explicit batched (B, D) forward and backward pass through:
        Z1 = X @ W1 + b1
        A1 = phi(Z1)          (SiLU or GELU)
        Z2 = A1 @ W2 + b2
        L  = CrossEntropy(Z2, targets)

    Returns scalar loss and analytic gradients for ALL tensors: X, W1, b1, W2, b2.
    """
    B = X.shape[0]
    Z1 = X @ W1 + b1
    A1, dphi_dZ1 = activation_forward_and_derivative(Z1, activation=activation)
    Z2 = A1 @ W2 + b2

    # Numerically stable batched LogSumExp Cross-Entropy
    max_z2 = Z2.max(dim=-1, keepdim=True).values
    shifted = Z2 - max_z2
    exp_shifted = torch.exp(shifted)
    sum_exp = exp_shifted.sum(dim=-1, keepdim=True)
    probs = exp_shifted / sum_exp
    log_probs = shifted - torch.log(sum_exp)
    loss = -log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1).mean()

    # Exact fused Softmax + Cross-Entropy gradient: dL/dZ2 = (1 / B) * (P - Y)
    one_hot = F.one_hot(targets, num_classes=Z2.shape[-1]).to(dtype=Z2.dtype)
    dZ2 = (probs - one_hot) / float(B)

    # Layer 2 backward: dW2 = A1^T @ dZ2, db2 = sum_b dZ2, dA1 = dZ2 @ W2^T
    dW2 = A1.T @ dZ2
    db2 = dZ2.sum(dim=0)
    dA1 = dZ2 @ W2.T

    # Activation Jacobian (elementwise): dZ1 = dA1 * phi'(Z1)
    dZ1 = dA1 * dphi_dZ1

    # Layer 1 backward: dW1 = X^T @ dZ1, db1 = sum_b dZ1, dX = dZ1 @ W1^T
    dW1 = X.T @ dZ1
    db1 = dZ1.sum(dim=0)
    dX = dZ1 @ W1.T

    return loss, {"X": dX, "W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


def autograd_batched_forward_backward(
    X: torch.Tensor,
    W1: torch.Tensor,
    b1: torch.Tensor,
    W2: torch.Tensor,
    b2: torch.Tensor,
    targets: torch.Tensor,
    activation: str = "silu",
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Reference PyTorch autograd computation for identical batched 2-layer network."""
    tensors = [t.detach().clone().requires_grad_(True) for t in (X, W1, b1, W2, b2)]
    Xg, W1g, b1g, W2g, b2g = tensors
    Z1 = Xg @ W1g + b1g
    A1 = F.silu(Z1) if activation == "silu" else F.gelu(Z1, approximate="none")
    Z2 = A1 @ W2g + b2g
    loss = F.cross_entropy(Z2, targets)
    grads = torch.autograd.grad(loss, tensors)
    names = ("X", "W1", "b1", "W2", "b2")
    return loss.detach(), {name: g.detach() for name, g in zip(names, grads, strict=True)}


def centered_finite_difference_grads(
    X: torch.Tensor,
    W1: torch.Tensor,
    b1: torch.Tensor,
    W2: torch.Tensor,
    b2: torch.Tensor,
    targets: torch.Tensor,
    activation: str = "silu",
    eps: float = 1e-6,
) -> dict[str, torch.Tensor]:
    """Compute centered finite-difference numerical gradients in float64 across ALL tensors."""
    params = {
        "X": X.detach().clone().double(),
        "W1": W1.detach().clone().double(),
        "b1": b1.detach().clone().double(),
        "W2": W2.detach().clone().double(),
        "b2": b2.detach().clone().double(),
    }

    def eval_loss() -> float:
        Z1 = params["X"] @ params["W1"] + params["b1"]
        A1, _ = activation_forward_and_derivative(Z1, activation=activation)
        Z2 = A1 @ params["W2"] + params["b2"]
        return float(F.cross_entropy(Z2, targets).item())

    num_grads: dict[str, torch.Tensor] = {}
    for name, tensor in params.items():
        grad = torch.zeros_like(tensor)
        flat_t = tensor.view(-1)
        flat_g = grad.view(-1)
        for idx in range(flat_t.numel()):
            orig = float(flat_t[idx].item())
            flat_t[idx] = orig + eps
            loss_plus = eval_loss()
            flat_t[idx] = orig - eps
            loss_minus = eval_loss()
            flat_t[idx] = orig
            flat_g[idx] = (loss_plus - loss_minus) / (2.0 * eps)
        num_grads[name] = grad
    return num_grads


class BatchedLinearSiLUFunction(torch.autograd.Function):
    """Custom torch.autograd.Function fusing affine transform + SiLU activation with exact backward."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        z = x @ weight + bias
        sig = torch.sigmoid(z)
        out = z * sig
        ctx.save_for_backward(x, weight, z, sig)
        return out

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x, weight, z, sig = ctx.saved_tensors
        dsilu_dz = sig * (1.0 + z * (1.0 - sig))
        dz = grad_output * dsilu_dz
        grad_x = dz @ weight.T
        grad_weight = x.T @ dz
        grad_bias = dz.sum(dim=0)
        return grad_x, grad_weight, grad_bias


def verify_custom_autograd_function_gradcheck(
    batch_size: int = 4,
    in_dim: int = 4,
    out_dim: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify BatchedLinearSiLUFunction across ALL inputs and weights using torch.autograd.gradcheck in float64."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(batch_size, in_dim, generator=gen, dtype=torch.float64, requires_grad=True)
    w = torch.randn(in_dim, out_dim, generator=gen, dtype=torch.float64, requires_grad=True)
    b = torch.randn(out_dim, generator=gen, dtype=torch.float64, requires_grad=True)

    passed = bool(
        torch.autograd.gradcheck(
            BatchedLinearSiLUFunction.apply,
            (x, w, b),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
            raise_exception=True,
        )
    )
    # Also verify exact forward/backward parity against native PyTorch ops
    y_custom = BatchedLinearSiLUFunction.apply(x, w, b)
    y_native = F.silu(x @ w + b)
    fwd_max_err = float((y_custom - y_native).abs().max().item())

    g_custom = torch.autograd.grad(y_custom.pow(2).mean(), (x, w, b))
    g_native = torch.autograd.grad(y_native.pow(2).mean(), (x, w, b))
    bwd_max_errs = {
        name: float((gc - gn).abs().max().item())
        for name, gc, gn in zip(("x", "weight", "bias"), g_custom, g_native, strict=True)
    }

    return {
        "gradcheck_passed": passed,
        "forward_max_abs_err": fwd_max_err,
        "backward_max_abs_errs": bwd_max_errs,
    }


def _relative_error(a: torch.Tensor, b: torch.Tensor) -> float:
    num = float((a - b).abs().max().item())
    denom = float(max(1e-8, a.abs().max().item() + b.abs().max().item()))
    return num / denom


def run_backprop_benchmark(config: BackpropLabConfig | None = None) -> dict[str, Any]:
    """Run batched (B, D) manual backprop parity checks (SiLU & GELU), finite-difference verification,
    and float64 torch.autograd.gradcheck on BatchedLinearSiLUFunction."""
    cfg = config or BackpropLabConfig()
    gen = torch.Generator().manual_seed(cfg.seed)

    # Create float32 tensors for primary batched B=16 parity test
    X = torch.randn(cfg.batch_size, cfg.in_dim, generator=gen, dtype=torch.float32)
    W1 = torch.randn(cfg.in_dim, cfg.hidden_dim, generator=gen, dtype=torch.float32) * math.sqrt(2.0 / cfg.in_dim)
    b1 = torch.randn(cfg.hidden_dim, generator=gen, dtype=torch.float32) * 0.1
    W2 = torch.randn(cfg.hidden_dim, cfg.num_classes, generator=gen, dtype=torch.float32) * math.sqrt(1.0 / cfg.hidden_dim)
    b2 = torch.randn(cfg.num_classes, generator=gen, dtype=torch.float32) * 0.1
    targets = torch.randint(0, cfg.num_classes, (cfg.batch_size,), generator=gen, dtype=torch.long)

    # Float32 parity across ALL tensors (X, W1, b1, W2, b2) for primary activation
    loss_manual, grads_manual = manual_batched_forward_backward(X, W1, b1, W2, b2, targets, activation=cfg.activation)
    loss_auto, grads_auto = autograd_batched_forward_backward(X, W1, b1, W2, b2, targets, activation=cfg.activation)

    tensor_names = ("X", "W1", "b1", "W2", "b2")
    manual_vs_autograd_max_abs: dict[str, float] = {}
    manual_vs_autograd_rel: dict[str, float] = {}
    grad_l2_norms: dict[str, float] = {}
    for name in tensor_names:
        manual_vs_autograd_max_abs[name] = float((grads_manual[name] - grads_auto[name]).abs().max().item())
        manual_vs_autograd_rel[name] = _relative_error(grads_manual[name], grads_auto[name])
        grad_l2_norms[name] = float(grads_manual[name].norm().item())

    # Secondary activation (GELU if primary is SiLU, or vice versa) quick parity check
    alt_act = "gelu" if cfg.activation == "silu" else "silu"
    _, grads_manual_alt = manual_batched_forward_backward(X, W1, b1, W2, b2, targets, activation=alt_act)
    _, grads_auto_alt = autograd_batched_forward_backward(X, W1, b1, W2, b2, targets, activation=alt_act)
    alt_max_abs_err = max(float((grads_manual_alt[n] - grads_auto_alt[n]).abs().max().item()) for n in tensor_names)

    # Compact float64 centered finite-difference check across ALL 5 tensors (B=4 keeps runtime < 0.2s)
    B_fd = min(4, cfg.batch_size)
    X64 = X[:B_fd].double()
    W1_64, b1_64, W2_64, b2_64 = W1.double(), b1.double(), W2.double(), b2.double()
    t_fd = targets[:B_fd]
    _, grads_manual_64 = manual_batched_forward_backward(X64, W1_64, b1_64, W2_64, b2_64, t_fd, activation=cfg.activation)
    _, grads_auto_64 = autograd_batched_forward_backward(X64, W1_64, b1_64, W2_64, b2_64, t_fd, activation=cfg.activation)
    grads_fd_64 = centered_finite_difference_grads(X64, W1_64, b1_64, W2_64, b2_64, t_fd, activation=cfg.activation)

    manual_vs_fd_rel = {n: _relative_error(grads_manual_64[n], grads_fd_64[n]) for n in tensor_names}
    manual_vs_auto_64_rel = {n: _relative_error(grads_manual_64[n], grads_auto_64[n]) for n in tensor_names}

    # Custom torch.autograd.Function gradcheck in float64
    custom_fn_report = verify_custom_autograd_function_gradcheck(seed=cfg.seed)

    # Quick batched gradient descent sanity check proving loss drops smoothly
    W1_tr, b1_tr, W2_tr, b2_tr = W1.clone(), b1.clone(), W2.clone(), b2.clone()
    lr = 0.25
    gd_losses: list[float] = []
    for _ in range(30):
        step_loss, g = manual_batched_forward_backward(X, W1_tr, b1_tr, W2_tr, b2_tr, targets, activation=cfg.activation)
        gd_losses.append(float(step_loss.item()))
        W1_tr = W1_tr - lr * g["W1"]
        b1_tr = b1_tr - lr * g["b1"]
        W2_tr = W2_tr - lr * g["W2"]
        b2_tr = b2_tr - lr * g["b2"]

    return {
        "config": cfg.model_dump(),
        "loss_manual": float(loss_manual.item()),
        "loss_autograd": float(loss_auto.item()),
        "loss_abs_err": float(abs(loss_manual.item() - loss_auto.item())),
        "manual_vs_autograd_max_abs": manual_vs_autograd_max_abs,
        "manual_vs_autograd_rel": manual_vs_autograd_rel,
        "manual_vs_autograd_f64_rel": manual_vs_auto_64_rel,
        "manual_vs_finite_diff_rel": manual_vs_fd_rel,
        "alt_activation": alt_act,
        "alt_activation_max_abs_err": alt_max_abs_err,
        "grad_l2_norms": grad_l2_norms,
        "custom_autograd_function": custom_fn_report,
        "gd_sanity_losses": gd_losses,
    }


def plot_backprop_diagnostics(
    report: dict[str, Any],
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Create a 2-panel diagnostic figure:
    1) Log-scale relative errors: Manual vs Autograd (float32 & float64) and Manual vs Finite-Diff across X, W1, b1, W2, b2
    2) Per-tensor gradient L2 magnitudes across input X and all parameter tensors."""
    names = ["X", "W1", "b1", "W2", "b2"]
    x_pos = np.arange(len(names))
    width = 0.25

    rel_auto_f32 = [max(report["manual_vs_autograd_rel"][n], 1e-16) for n in names]
    rel_auto_f64 = [max(report["manual_vs_autograd_f64_rel"][n], 1e-16) for n in names]
    rel_fd_f64 = [max(report["manual_vs_finite_diff_rel"][n], 1e-16) for n in names]
    norms = [report["grad_l2_norms"][n] for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.5), dpi=130)

    # Panel 1: Relative errors on log scale
    ax0 = axes[0]
    ax0.bar(x_pos - width, rel_auto_f32, width, label="Manual vs Autograd (float32)", color="#1f77b4")
    ax0.bar(x_pos, rel_auto_f64, width, label="Manual vs Autograd (float64)", color="#2ca02c")
    ax0.bar(x_pos + width, rel_fd_f64, width, label="Manual vs Finite-Diff (float64)", color="#ff7f0e")
    ax0.axhline(1e-6, color="#d62728", linestyle="--", linewidth=1.3, label="Acceptance threshold (1e-6)")
    ax0.set_yscale("log")
    ax0.set_ylim(1e-17, 1e-4)
    ax0.set_xticks(x_pos)
    ax0.set_xticklabels(names)
    ax0.set_title("1. Batched (B=16) Backprop Relative Error Across All Tensors")
    ax0.set_ylabel("Max Relative Error (log scale)")
    ax0.grid(True, axis="y", alpha=0.3)
    ax0.legend(fontsize=8)

    # Panel 2: Per-tensor gradient L2 magnitudes
    ax1 = axes[1]
    colors = ["#9467bd", "#1f77b4", "#17becf", "#2ca02c", "#bcbd22"]
    bars = ax1.bar(names, norms, color=colors, edgecolor="#222222", linewidth=0.7)
    for bar, val in zip(bars, norms, strict=True):
        ax1.text(bar.get_x() + bar.get_width() / 2.0, val + 0.01 * max(norms), f"{val:.3f}", ha="center", va="bottom", fontsize=9)
    ax1.set_title("2. Per-Tensor Analytic Gradient L2 Magnitudes")
    ax1.set_ylabel("||dL / dT||_2")
    ax1.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    if out_path is not None:
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_file, dpi=130, bbox_inches="tight")
    return fig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Station 04: Batched Matrix-Calculus Backprop & gradcheck Lab")
    parser.add_argument("--out", type=str, default=None, help="Optional PNG path for diagnostic plots.")
    args = parser.parse_args(argv)

    report = run_backprop_benchmark()
    print("=== 1. Batched (B=16) Manual Backprop vs PyTorch Autograd & Finite-Diff ===")
    for name in ("X", "W1", "b1", "W2", "b2"):
        print(
            f"  {name:3s} | abs_err(f32)={report['manual_vs_autograd_max_abs'][name]:.2e} | "
            f"rel_err(f64_fd)={report['manual_vs_finite_diff_rel'][name]:.2e} | "
            f"grad_L2={report['grad_l2_norms'][name]:.4f}"
        )
    print(f"  Alt activation ({report['alt_activation']}) max_abs_err={report['alt_activation_max_abs_err']:.2e}")

    cf = report["custom_autograd_function"]
    print("\n=== 2. Custom torch.autograd.Function (BatchedLinearSiLUFunction) ===")
    print(
        f"  float64 gradcheck_passed={cf['gradcheck_passed']} | "
        f"fwd_err={cf['forward_max_abs_err']:.2e} | bwd_errs={cf['backward_max_abs_errs']}"
    )
    print(
        f"  Batched GD loss drop (30 steps): {report['gd_sanity_losses'][0]:.4f} -> {report['gd_sanity_losses'][-1]:.4f}"
    )

    if args.out is not None:
        fig = plot_backprop_diagnostics(report, out_path=args.out)
        plt.close(fig)
        print(f"Saved diagnostic plot to {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
