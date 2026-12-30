#!/usr/bin/env python3
"""Station 01 Lab: PyTorch Tensor Memory Layout, Silent Broadcasting Guard, Autograd & Gradcheck."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pydantic import BaseModel, Field


class TensorAutodiffConfig(BaseModel):
    """Configuration for deterministic PyTorch tensor layout and autograd verification."""

    batch_size: int = Field(default=32, ge=4, le=256)
    seq_len: int = Field(default=8, ge=2, le=64)
    in_dim: int = Field(default=12, ge=2, le=64)
    out_dim: int = Field(default=6, ge=2, le=64)
    seed: int = Field(default=42, ge=0)


class Value:
    """Compact scalar autograd node with safe power derivative guards (fixes 0**p for p < 1)."""

    def __init__(self, data: float, _children: tuple[Value, ...] = (), _op: str = "") -> None:
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    def __add__(self, other: Value | float) -> Value:
        other_v = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other_v.data, (self, other_v), "+")

        def _backward() -> None:
            self.grad += 1.0 * out.grad
            other_v.grad += 1.0 * out.grad

        out._backward = _backward
        return out

    def __radd__(self, other: Value | float) -> Value:
        return self + other

    def __mul__(self, other: Value | float) -> Value:
        other_v = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other_v.data, (self, other_v), "*")

        def _backward() -> None:
            self.grad += other_v.data * out.grad
            other_v.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __rmul__(self, other: Value | float) -> Value:
        return self * other

    def __neg__(self) -> Value:
        return self * -1.0

    def __sub__(self, other: Value | float) -> Value:
        return self + (-other)

    def __pow__(self, power: float) -> Value:
        p = float(power)
        if self.data == 0.0 and p < 0.0:
            raise ZeroDivisionError("0.0 cannot be raised to a negative power.")
        if self.data < 0.0 and not p.is_integer():
            raise ValueError("Negative scalar base with non-integer exponent is undefined in R.")
        val = 1.0 if p == 0.0 else (0.0 if self.data == 0.0 else self.data**p)
        out = Value(val, (self,), f"**{p}")

        def _backward() -> None:
            if p == 0.0:
                local_grad = 0.0
            elif self.data == 0.0 and p < 1.0:
                # Derivative p * x^(p-1) is singular at x=0 for 0 < p < 1; use finite subgradient 0.0.
                local_grad = 0.0
            elif self.data == 0.0:
                local_grad = 1.0 if p == 1.0 else 0.0
            else:
                local_grad = p * (self.data ** (p - 1.0))
            self.grad += local_grad * out.grad

        out._backward = _backward
        return out

    def tanh(self) -> Value:
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward() -> None:
            self.grad += (1.0 - t * t) * out.grad

        out._backward = _backward
        return out

    def backward(self) -> list[Value]:
        """Traverse graph in reverse topological order to accumulate scalar gradients."""
        topo: list[Value] = []
        visited: set[Value] = set()

        def build_topo(node: Value) -> None:
            if node not in visited:
                visited.add(node)
                for child in node._prev:
                    build_topo(child)
                topo.append(node)

        build_topo(self)
        self.grad = 1.0
        for node in reversed(topo):
            node._backward()
        return topo


def configure_deterministic_torch(seed: int = 42) -> torch.device:
    """Enforce single-threaded CPU safety and deterministic RNG across torch and numpy."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def inspect_tensor_memory_layout(seed: int = 42) -> dict[str, Any]:
    """Demonstrate strides, storage_offset, zero-copy views, transpose, contiguous copy, and einsum."""
    configure_deterministic_torch(seed)
    base = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    viewed = base.view(2, 12)
    sliced = base[1:, 2:]
    transposed = base.transpose(0, 1)
    contiguous_copy = transposed.contiguous()

    # Verify view fails on non-contiguous tensor without contiguous() or reshape()
    non_contig_view_failed = False
    try:
        _ = transposed.view(-1)
    except RuntimeError:
        non_contig_view_failed = True

    # Batched matrix multiplication via torch.einsum vs torch.bmm
    gen = torch.Generator().manual_seed(seed)
    a = torch.randn(4, 5, 6, generator=gen, dtype=torch.float32)
    b = torch.randn(4, 6, 3, generator=gen, dtype=torch.float32)
    einsum_out = torch.einsum("bik,bkj->bij", a, b)
    bmm_out = torch.bmm(a, b)
    einsum_max_diff = float((einsum_out - bmm_out).abs().max().item())

    return {
        "base_shape": tuple(base.shape),
        "base_stride": tuple(base.stride()),
        "view_shares_storage": viewed.data_ptr() == base.data_ptr(),
        "view_stride": tuple(viewed.stride()),
        "slice_storage_offset": int(sliced.storage_offset()),
        "slice_stride": tuple(sliced.stride()),
        "transpose_is_contiguous": bool(transposed.is_contiguous()),
        "transpose_shares_storage": transposed.data_ptr() == base.data_ptr(),
        "transpose_stride": tuple(transposed.stride()),
        "non_contig_view_failed": non_contig_view_failed,
        "contiguous_copy_is_new_buffer": contiguous_copy.data_ptr() != base.data_ptr(),
        "contiguous_copy_stride": tuple(contiguous_copy.stride()),
        "einsum_shape": tuple(einsum_out.shape),
        "einsum_max_diff": einsum_max_diff,
    }


def analyze_precision_formats() -> dict[str, Any]:
    """Compare float32, bfloat16, and float16 mantissa rounding, underflow, and overflow."""
    probe_values = torch.tensor(
        [1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1.0, 100.0, 10000.0, 70000.0],
        dtype=torch.float64,
    )
    results: dict[str, dict[str, Any]] = {}
    for name, dtype in [("float32", torch.float32), ("bfloat16", torch.bfloat16), ("float16", torch.float16)]:
        casted = probe_values.to(dtype).to(torch.float64)
        abs_err = (casted - probe_values).abs()
        rel_err = abs_err / probe_values.abs().clamp_min(1e-30)
        underflow_1e8 = bool(casted[0].item() == 0.0)
        overflow_70k = bool(torch.isinf(casted[-1]).item())
        # Measure relative rounding error on safe mid-range values [1e-3 .. 100.0]
        mid_rel_err = float(rel_err[3:7].mean().item())
        results[name] = {
            "rel_errors": [float(v) if math.isfinite(float(v)) else float("inf") for v in rel_err.tolist()],
            "mid_range_mean_rel_err": mid_rel_err,
            "underflow_at_1e_8": underflow_1e8,
            "overflow_at_70k": overflow_70k,
        }

    return {
        "probe_values": [float(v) for v in probe_values.tolist()],
        "formats": results,
    }


def safe_mse_loss(preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Compute MSE with strict shape equality check to block silent (B, 1) - (B,) broadcasting."""
    if preds.shape != targets.shape:
        raise ValueError(
            f"Shape mismatch in MSE loss: preds={tuple(preds.shape)} vs targets={tuple(targets.shape)}. "
            "Align dimensions explicitly before subtracting."
        )
    return ((preds - targets) ** 2).mean()


def demonstrate_silent_broadcasting_bug(batch_size: int = 32, seed: int = 42) -> dict[str, Any]:
    """Show how (B, 1) - (B,) silently broadcasts into a (B, B) outer matrix and corrupts MSE."""
    gen = torch.Generator().manual_seed(seed)
    targets = torch.linspace(-2.0, 2.0, steps=batch_size, dtype=torch.float32)
    noise = 0.05 * torch.randn(batch_size, generator=gen, dtype=torch.float32)
    preds_col = (targets + noise).unsqueeze(1)  # shape (B, 1)

    # Buggy silent broadcast: (B, 1) - (B,) -> (B, B)
    buggy_diff = preds_col - targets
    corrupted_mse = float((buggy_diff**2).mean().item())

    # Correct aligned MSE
    correct_mse = float(safe_mse_loss(preds_col, targets.unsqueeze(1)).item())

    guard_raised = False
    try:
        _ = safe_mse_loss(preds_col, targets)
    except ValueError:
        guard_raised = True

    return {
        "preds_shape": tuple(preds_col.shape),
        "targets_shape": tuple(targets.shape),
        "buggy_diff_shape": tuple(buggy_diff.shape),
        "correct_mse": correct_mse,
        "corrupted_mse": corrupted_mse,
        "corruption_ratio": corrupted_mse / max(correct_mse, 1e-12),
        "guard_raised_value_error": guard_raised,
    }


def verify_autograd_and_gradcheck(seed: int = 42) -> dict[str, Any]:
    """Verify Value micro-autograd (including 0**p fix) and PyTorch torch.autograd.gradcheck in float64."""
    configure_deterministic_torch(seed)

    # 1. Scalar Value sanity check + 0**p (p < 1) bug fix verification
    x_v, w_v, b_v = Value(1.5), Value(-0.7), Value(0.25)
    y_v = (w_v * x_v + b_v).tanh() + (x_v**2.0) * 0.3
    y_v.backward()

    xt = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
    wt = torch.tensor(-0.7, dtype=torch.float64, requires_grad=True)
    bt = torch.tensor(0.25, dtype=torch.float64, requires_grad=True)
    yt = torch.tanh(wt * xt + bt) + (xt**2.0) * 0.3
    yt.backward()

    scalar_max_err = max(
        abs(x_v.grad - float(xt.grad.item())),
        abs(w_v.grad - float(wt.grad.item())),
        abs(b_v.grad - float(bt.grad.item())),
    )

    zero_pow_half = Value(0.0) ** 0.5
    zero_pow_half.backward()
    zero_pow_half_grad = float(zero_pow_half.grad)
    zero_base = Value(0.0)
    zero_out = zero_base**0.5
    zero_out.backward()
    zero_base_grad_finite = math.isfinite(zero_base.grad) and zero_base.grad == 0.0

    neg_pow_raised = False
    try:
        _ = Value(0.0) ** -1.0
    except ZeroDivisionError:
        neg_pow_raised = True

    # 2. Vector-Jacobian Product (VJP) + torch.autograd.gradcheck in float64
    gen = torch.Generator().manual_seed(seed)
    x64 = torch.randn(3, 4, dtype=torch.float64, generator=gen, requires_grad=True)
    w64 = torch.randn(4, 3, dtype=torch.float64, generator=gen, requires_grad=True)

    def smooth_nonlinear_block(inp: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        proj = inp @ weight
        return torch.tanh(proj) + 0.25 * (proj**2)

    gradcheck_passed = bool(
        torch.autograd.gradcheck(smooth_nonlinear_block, (x64, w64), eps=1e-6, atol=1e-5, rtol=1e-4)
    )

    # Explicit analytical vs centered finite-difference residual norm
    out_val = smooth_nonlinear_block(x64, w64).sum()
    (analytic_dx,) = torch.autograd.grad(out_val, x64, create_graph=False)
    eps = 1e-6
    fd_dx = torch.zeros_like(x64)
    with torch.no_grad():
        for i in range(x64.shape[0]):
            for j in range(x64.shape[1]):
                delta = torch.zeros_like(x64)
                delta[i, j] = eps
                f_plus = smooth_nonlinear_block(x64 + delta, w64).sum()
                f_minus = smooth_nonlinear_block(x64 - delta, w64).sum()
                fd_dx[i, j] = (f_plus - f_minus) / (2.0 * eps)
    vjp_fd_max_abs_err = float((analytic_dx - fd_dx).abs().max().item())

    return {
        "scalar_vs_torch_max_err": scalar_max_err,
        "zero_pow_half_out_grad": zero_pow_half_grad,
        "zero_pow_half_base_grad_finite": zero_base_grad_finite,
        "zero_neg_pow_raised": neg_pow_raised,
        "gradcheck_passed": gradcheck_passed,
        "vjp_fd_max_abs_err": vjp_fd_max_abs_err,
    }


def _count_grad_fn_depth(tensor: torch.Tensor, max_hops: int = 100) -> int:
    """Count linear chain depth along grad_fn.next_functions to detect retained-graph leaks."""
    fn = tensor.grad_fn
    depth = 0
    seen: set[int] = set()
    while fn is not None and depth < max_hops:
        if id(fn) in seen:
            break
        seen.add(id(fn))
        depth += 1
        next_fns = [nf for nf, _ in fn.next_functions if nf is not None]
        fn = next_fns[0] if next_fns else None
    return depth


def demonstrate_autograd_traps(seed: int = 42) -> dict[str, Any]:
    """Deterministically reproduce the 3 classic PyTorch autograd traps and their safe fixes."""
    configure_deterministic_torch(seed)

    # Trap 1: In-place mutation of a tensor saved for backward raises RuntimeError
    x1 = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y1 = torch.sigmoid(x1)
    y1.add_(0.5)  # mutates saved sigmoid output in-place
    inplace_runtime_error = False
    inplace_msg = ""
    try:
        y1.sum().backward()
    except RuntimeError as exc:
        inplace_runtime_error = True
        inplace_msg = str(exc)

    # Trap 2: Detached graph breaks gradient flow (grad becomes None / 0)
    w2 = torch.tensor([2.0, -1.5], requires_grad=True)
    x2 = torch.tensor([3.0, 4.0])
    detached_pred = (w2 * x2).detach()
    detached_requires_grad = bool(detached_pred.requires_grad)
    # Using detached tensor in downstream loss yields zero gradient on w2
    loss_with_detached = ((w2 * 0.0) + detached_pred).sum()
    loss_with_detached.backward()
    detached_w_grad_norm = float(w2.grad.abs().sum().item()) if w2.grad is not None else 0.0

    # Trap 3: Retained-graph leak across accumulation loop vs safe .detach().item()
    w3 = torch.tensor([1.0, -1.0], requires_grad=True)
    leaked_total = torch.tensor(0.0)
    safe_total = 0.0
    for step in range(1, 9):
        step_loss = ((w3 * float(step)) ** 2).mean()
        leaked_total = leaked_total + step_loss
        safe_total += float(step_loss.detach().item())
    leaked_graph_depth = _count_grad_fn_depth(leaked_total)

    return {
        "trap1_inplace_runtime_error": inplace_runtime_error,
        "trap1_error_mentions_inplace": "inplace" in inplace_msg.lower() or "in-place" in inplace_msg.lower(),
        "trap2_detached_requires_grad": detached_requires_grad,
        "trap2_detached_grad_norm": detached_w_grad_norm,
        "trap3_leaked_graph_has_grad_fn": leaked_total.grad_fn is not None,
        "trap3_leaked_graph_depth": leaked_graph_depth,
        "trap3_safe_total_is_float": isinstance(safe_total, float),
        "trap3_numeric_parity": abs(float(leaked_total.detach().item()) - safe_total) < 1e-5,
    }


def run_tensor_autodiff_benchmark(config: TensorAutodiffConfig | None = None) -> dict[str, Any]:
    """Execute the complete Station 01 PyTorch tensor layout, broadcasting, and autograd benchmark."""
    cfg = config or TensorAutodiffConfig()
    device = configure_deterministic_torch(cfg.seed)
    return {
        "device": str(device),
        "config": cfg.model_dump(),
        "layout": inspect_tensor_memory_layout(seed=cfg.seed),
        "precision": analyze_precision_formats(),
        "broadcasting": demonstrate_silent_broadcasting_bug(batch_size=cfg.batch_size, seed=cfg.seed),
        "autograd": verify_autograd_and_gradcheck(seed=cfg.seed),
        "traps": demonstrate_autograd_traps(seed=cfg.seed),
    }


def plot_tensor_autodiff_diagnostics(report: dict[str, Any], out_path: Path | None = None) -> Any:
    """Create 2-panel diagnostic plot: dtype relative error + broadcasting corruption & gradcheck residual."""
    import matplotlib

    if out_path is not None:
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4), dpi=130)

    # Panel 1: Precision relative error across dynamic range (excluding inf overflow points for log-scale)
    ax0 = axes[0]
    probes = report["precision"]["probe_values"]
    x_idx = np.arange(len(probes))
    for fmt_name, style in [("float32", "o-"), ("bfloat16", "s--"), ("float16", "^:")]:
        errs = [
            1.0 if not math.isfinite(e) else max(e, 1e-9)
            for e in report["precision"]["formats"][fmt_name]["rel_errors"]
        ]
        ax0.plot(x_idx, errs, style, linewidth=2.0, markersize=6, label=fmt_name)
    ax0.set_yscale("log")
    ax0.set_xticks(x_idx)
    ax0.set_xticklabels([f"{v:.0e}" if (v < 0.1 or v >= 1000) else f"{v:g}" for v in probes], rotation=35, fontsize=8)
    ax0.set_ylabel("Relative Error (log scale; 1.0 = overflow/underflow)")
    ax0.set_title("FP32 vs BF16 vs FP16 Precision & Range")
    ax0.grid(True, alpha=0.3)
    ax0.legend()

    # Panel 2: Silent broadcasting MSE corruption & gradcheck verification error
    ax1 = axes[1]
    bcast = report["broadcasting"]
    ag = report["autograd"]
    labels = ["Aligned MSE\n(B,1)-(B,1)", "Silent Broadcast\n(B,1)-(B,)", "Gradcheck\nMax |Analytic-FD|"]
    vals = [
        max(bcast["correct_mse"], 1e-12),
        max(bcast["corrupted_mse"], 1e-12),
        max(ag["vjp_fd_max_abs_err"], 1e-12),
    ]
    colors = ["#2E7D32", "#C62828", "#1565C0"]
    bars = ax1.bar(labels, vals, color=colors, width=0.55)
    ax1.set_yscale("log")
    ax1.set_ylabel("Magnitude (log scale)")
    ax1.set_title("Broadcast Corruption vs Gradcheck Precision")
    ax1.grid(True, axis="y", alpha=0.3)
    for bar, val in zip(bars, vals, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val * 1.4,
            f"{val:.2e}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
    return fig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Station 01 PyTorch Tensor Layout & Autograd Lab")
    parser.add_argument("--out", type=Path, default=None, help="Optional PNG output path for diagnostic figure.")
    args = parser.parse_args(argv)

    report = run_tensor_autodiff_benchmark()
    layout = report["layout"]
    bcast = report["broadcasting"]
    ag = report["autograd"]
    traps = report["traps"]

    print(f"Device: {report['device']} | torch={torch.__version__}")
    print(
        f"Layout: base_stride={layout['base_stride']}, transpose_stride={layout['transpose_stride']}, "
        f"view_zero_copy={layout['view_shares_storage']}, einsum_diff={layout['einsum_max_diff']:.2e}"
    )
    print(
        f"Broadcasting: correct_mse={bcast['correct_mse']:.6f}, corrupted_mse={bcast['corrupted_mse']:.6f} "
        f"({bcast['corruption_ratio']:.1f}x error), guard_ok={bcast['guard_raised_value_error']}"
    )
    print(
        f"Autograd: gradcheck={ag['gradcheck_passed']}, vjp_fd_err={ag['vjp_fd_max_abs_err']:.2e}, "
        f"zero_pow_half_safe={ag['zero_pow_half_base_grad_finite']}"
    )
    print(
        f"Traps: inplace_err={traps['trap1_inplace_runtime_error']}, "
        f"detached_zero={traps['trap2_detached_grad_norm'] == 0.0}, "
        f"leaked_depth={traps['trap3_leaked_graph_depth']}"
    )

    if args.out is not None:
        plot_tensor_autodiff_diagnostics(report, out_path=args.out)
        print(f"Saved diagnostic plot to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
