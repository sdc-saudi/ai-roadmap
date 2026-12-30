#!/usr/bin/env python3
"""Station 03 Lab: Numerically Stable PyTorch Losses (LogSumExp), Decoupled AdamW vs Adam+L2,
and Compact MLP Optimizer Benchmark with Linear Warmup + Cosine Annealing and Gradient Clipping."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

torch.set_num_threads(1)


class LossesOptimizersConfig(BaseModel):
    """Validated configuration for Station 03 losses and optimizers benchmark."""

    model_config = ConfigDict(frozen=True)

    extreme_logit_scale: float = Field(default=100.0, ge=50.0, le=500.0)
    n_train: int = Field(default=240, ge=64, le=1024)
    n_val: int = Field(default=120, ge=32, le=512)
    hidden_dim: int = Field(default=48, ge=16, le=256)
    epochs: int = Field(default=36, ge=12, le=120)
    warmup_epochs: int = Field(default=6, ge=2, le=30)
    batch_size: int = Field(default=32, ge=8, le=128)
    max_grad_norm: float = Field(default=1.0, gt=0.0, le=10.0)
    weight_decay: float = Field(default=2e-2, ge=0.0, le=0.5)
    seed: int = Field(default=42, ge=0)


def manual_logsumexp_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Exact numerically stable Cross-Entropy using the LogSumExp max-shift trick.

    For logits z and target index y:
        CE(z, y) = -z_y + m + log(sum_k exp(z_k - m)), where m = max_k z_k.
    """
    max_logits = logits.max(dim=-1, keepdim=True).values
    shifted = logits - max_logits
    log_sum_exp = max_logits.squeeze(-1) + torch.log(torch.exp(shifted).sum(dim=-1))
    target_logits = logits.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    return (log_sum_exp - target_logits).mean()


def manual_stable_bce_with_logits(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Exact numerically stable Binary Cross-Entropy from raw logits.

    BCE(z, y) = max(z, 0) - z * y + log(1 + exp(-|z|)).
    """
    return (torch.clamp(logits, min=0.0) - logits * targets + torch.log1p(torch.exp(-logits.abs()))).mean()


def run_numerical_stability_audit(scale: float = 100.0) -> dict[str, Any]:
    """Prove quantitatively why naive softmax+log and sigmoid+log fail at +/- scale logits
    while LogSumExp F.cross_entropy and F.binary_cross_entropy_with_logits stay exact and finite."""
    # Multi-class extreme logits (float32 exp(100) overflows to +inf -> softmax=NaN -> log=NaN)
    extreme_logits = torch.tensor(
        [
            [scale, scale + 2.0, scale - 1.0],
            [-scale, -scale + 1.5, -scale - 2.0],
            [scale + 0.5, -scale, scale - 0.5],
        ],
        dtype=torch.float32,
    )
    targets = torch.tensor([1, 1, 0], dtype=torch.long)

    # Naive exp -> softmax -> log (explicitly reproduces float32 overflow/underflow)
    naive_exp = torch.exp(extreme_logits)
    naive_probs = naive_exp / naive_exp.sum(dim=-1, keepdim=True)
    naive_ce = -torch.log(naive_probs.gather(1, targets.unsqueeze(1)).squeeze(1)).mean()

    # Exact PyTorch LogSumExp Cross-Entropy & our manual LogSumExp formula
    stable_ce = F.cross_entropy(extreme_logits, targets)
    manual_ce = manual_logsumexp_cross_entropy(extreme_logits, targets)
    # Float64 ground truth via shifted logits
    shifted_f64 = extreme_logits.double() - extreme_logits.double().max(dim=-1, keepdim=True).values
    ref_ce_f64 = F.cross_entropy(shifted_f64, targets)

    # Binary extreme logits (+/- 100): sigmoid(100) == 1.0 in float32 -> log(1 - 1.0) == log(0.0) == -inf
    # and 0.0 * (-inf) == NaN (exact IEEE-754 behavior!)
    bin_logits = torch.tensor([scale, -scale, scale, -scale], dtype=torch.float32)
    bin_targets = torch.tensor([1.0, 0.0, 0.0, 1.0], dtype=torch.float32)
    probs_sig = torch.sigmoid(bin_logits)
    # Exact IEEE-754: target=1, prob=1 -> (1-y)*log(1-p) = 0.0 * (-inf) = NaN!
    naive_bce_terms = -(bin_targets * torch.log(probs_sig) + (1.0 - bin_targets) * torch.log(1.0 - probs_sig))
    naive_bce = naive_bce_terms.mean()
    log_zero_val = float(torch.log(torch.tensor(0.0)).item())
    zero_times_neginf_val = float((torch.tensor(0.0) * torch.log(torch.tensor(0.0))).item())

    stable_bce = F.binary_cross_entropy_with_logits(bin_logits, bin_targets)
    manual_bce = manual_stable_bce_with_logits(bin_logits, bin_targets)

    return {
        "scale": float(scale),
        "ieee754_log_zero_is_neginf": math.isinf(log_zero_val) and log_zero_val < 0.0,
        "ieee754_zero_times_log_zero_is_nan": math.isnan(zero_times_neginf_val),
        "naive_ce_is_finite": bool(torch.isfinite(naive_ce).item()),
        "stable_ce": float(stable_ce.item()),
        "manual_logsumexp_ce": float(manual_ce.item()),
        "ce_abs_err_vs_f64": float(abs(stable_ce.item() - ref_ce_f64.item())),
        "manual_vs_pytorch_ce_err": float(abs(manual_ce.item() - stable_ce.item())),
        "naive_bce_is_finite": bool(torch.isfinite(naive_bce).item()),
        "stable_bce": float(stable_bce.item()),
        "manual_stable_bce": float(manual_bce.item()),
        "manual_vs_pytorch_bce_err": float(abs(manual_bce.item() - stable_bce.item())),
    }


def prove_adamw_vs_adam_l2_divergence(
    lr: float = 0.1,
    weight_decay: float = 0.2,
    steps: int = 12,
) -> dict[str, Any]:
    """Prove numerically in PyTorch that AdamW decoupled weight decay differs mathematically
    from L2-regularized Adam, especially under heterogeneous gradient scales."""
    # Two parameters with identical initial magnitude (2.0) but vastly different gradient scales (100x)
    init_vals = torch.tensor([2.0, 2.0], dtype=torch.float64)
    grads = torch.tensor([1e-3, 1.0], dtype=torch.float64)

    p_adam_l2 = init_vals.clone().requires_grad_(True)
    p_adamw = init_vals.clone().requires_grad_(True)

    opt_adam_l2 = torch.optim.Adam([p_adam_l2], lr=lr, weight_decay=weight_decay)
    opt_adamw = torch.optim.AdamW([p_adamw], lr=lr, weight_decay=weight_decay)

    # Pure closed-form 1-step check for AdamW vs Adam+L2 on exact same gradient
    adam_l2_traj = [p_adam_l2.detach().tolist()]
    adamw_traj = [p_adamw.detach().tolist()]

    for _ in range(steps):
        opt_adam_l2.zero_grad(set_to_none=True)
        opt_adamw.zero_grad(set_to_none=True)
        p_adam_l2.grad = grads.clone()
        p_adamw.grad = grads.clone()
        opt_adam_l2.step()
        opt_adamw.step()
        adam_l2_traj.append(p_adam_l2.detach().tolist())
        adamw_traj.append(p_adamw.detach().tolist())

    # Also verify exact closed-form single-step formula for decoupled AdamW at step 1
    # At step 1: m_hat = g, v_hat = g^2, so step is (1 - lr*wd)*w - lr * g / (|g| + eps)
    b1, b2, eps = 0.9, 0.999, 1e-8
    w0 = init_vals.clone()
    g0 = grads.clone()
    m1 = (1.0 - b1) * g0
    v1 = (1.0 - b2) * (g0 * g0)
    m_hat = m1 / (1.0 - b1)
    v_hat = v1 / (1.0 - b2)
    expected_adamw_step1 = w0 * (1.0 - lr * weight_decay) - lr * m_hat / (torch.sqrt(v_hat) + eps)

    # L2-coupled Adam adds wd*w0 to g0 BEFORE computing m1 and v1
    g_coupled = g0 + weight_decay * w0
    m1_c = (1.0 - b1) * g_coupled
    v1_c = (1.0 - b2) * (g_coupled * g_coupled)
    expected_adam_l2_step1 = w0 - lr * (m1_c / (1.0 - b1)) / (torch.sqrt(v1_c / (1.0 - b2)) + eps)

    step1_adamw_err = float((torch.tensor(adamw_traj[1], dtype=torch.float64) - expected_adamw_step1).abs().max().item())
    step1_adam_l2_err = float((torch.tensor(adam_l2_traj[1], dtype=torch.float64) - expected_adam_l2_step1).abs().max().item())

    # Notice: Under large gradient (index 1, g=1.0), Adam+L2 scales wd*w down by sqrt(v) ~ 1.4,
    # whereas AdamW applies full multiplicative decay (1 - lr*wd) regardless of gradient scale!
    final_l2_dist = float(torch.norm(p_adam_l2.detach() - p_adamw.detach()).item())
    # Compare weight shrinkage gap on the large-gradient coordinate (index 1)
    large_grad_shrink_adamw = float(init_vals[1].item() - p_adamw.detach()[1].item())
    large_grad_shrink_adam_l2 = float(init_vals[1].item() - p_adam_l2.detach()[1].item())

    return {
        "lr": lr,
        "weight_decay": weight_decay,
        "steps": steps,
        "adam_l2_final": [round(v, 6) for v in p_adam_l2.detach().tolist()],
        "adamw_final": [round(v, 6) for v in p_adamw.detach().tolist()],
        "final_l2_divergence": final_l2_dist,
        "step1_adamw_formula_err": step1_adamw_err,
        "step1_adam_l2_formula_err": step1_adam_l2_err,
        "large_grad_shrink_adamw": large_grad_shrink_adamw,
        "large_grad_shrink_adam_l2": large_grad_shrink_adam_l2,
        "adamw_decays_more_under_large_grad": large_grad_shrink_adamw > large_grad_shrink_adam_l2,
    }


def make_anisotropic_nonlinear_dataset(
    n_train: int = 240,
    n_val: int = 120,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate a 3-class nonlinear spiral dataset with heterogeneous feature scales (ill-conditioned
    curvature that highlights SGD vs Adam vs AdamW dynamics)."""
    rng = np.random.default_rng(seed)
    total = n_train + n_val
    n_classes = 3
    per_class = total // n_classes
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []

    for cls in range(n_classes):
        r = np.linspace(0.25, 1.35, per_class)
        theta = np.linspace(cls * 2.1, (cls + 1) * 2.1 + 1.4, per_class) + rng.normal(0.0, 0.16, size=per_class)
        # Anisotropic scaling across features to test adaptive vs momentum optimizers
        x0 = r * np.sin(theta) * 3.0
        x1 = r * np.cos(theta) * 0.45
        x2 = (r - 0.8) * np.sin(2.0 * theta) * 1.5 + rng.normal(0.0, 0.12, size=per_class)
        x3 = rng.normal(0.0, 0.5, size=per_class)  # Pure nuisance feature to test weight decay
        xs.append(np.stack([x0, x1, x2, x3], axis=1))
        ys.append(np.full(per_class, cls, dtype=np.int64))

    X = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    perm = rng.permutation(len(y))
    X, y = X[perm], y[perm]

    X_train_np, y_train_np = X[:n_train], y[:n_train]
    X_val_np, y_val_np = X[n_train : n_train + n_val], y[n_train : n_train + n_val]

    return (
        torch.tensor(X_train_np, dtype=torch.float32),
        torch.tensor(y_train_np, dtype=torch.long),
        torch.tensor(X_val_np, dtype=torch.float32),
        torch.tensor(y_val_np, dtype=torch.long),
    )


class CompactBenchmarkMLP(nn.Module):
    """Compact 3-layer PyTorch MLP for optimizer, schedule, and gradient-norm benchmarking."""

    def __init__(self, in_dim: int = 4, hidden_dim: int = 48, num_classes: int = 3) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, num_classes)
        for layer in (self.fc1, self.fc2):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)
        nn.init.xavier_normal_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(x))
        h = F.silu(self.fc2(h))
        return self.head(h)


def _train_single_optimizer(
    opt_name: str,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    config: LossesOptimizersConfig,
    device: torch.device,
) -> dict[str, Any]:
    """Train CompactBenchmarkMLP with Linear Warmup + Cosine Annealing + Global clip_grad_norm_
    and per-layer gradient-norm tracking."""
    torch.manual_seed(config.seed)
    model = CompactBenchmarkMLP(in_dim=X_train.shape[1], hidden_dim=config.hidden_dim, num_classes=3).to(device)

    X_tr = X_train.to(device)
    y_tr = y_train.to(device)
    X_va = X_val.to(device)
    y_va = y_val.to(device)

    if opt_name == "sgd_momentum":
        base_lr = 0.08
        optimizer: torch.optim.Optimizer = torch.optim.SGD(
            model.parameters(),
            lr=base_lr,
            momentum=0.9,
            weight_decay=config.weight_decay,
        )
    elif opt_name == "adam":
        base_lr = 0.015
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=base_lr,
            weight_decay=config.weight_decay,
        )
    elif opt_name == "adamw":
        base_lr = 0.015
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=base_lr,
            weight_decay=config.weight_decay,
        )
    else:
        raise ValueError(f"Unsupported optimizer name: {opt_name}")

    # Linear Warmup + Cosine Annealing via PyTorch SequentialLR
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.1,
        end_factor=1.0,
        total_iters=config.warmup_epochs,
    )
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, config.epochs - config.warmup_epochs),
        eta_min=base_lr * 0.05,
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[config.warmup_epochs],
    )

    gen = torch.Generator().manual_seed(config.seed + 17)
    train_losses: list[float] = []
    val_losses: list[float] = []
    val_accs: list[float] = []
    lr_history: list[float] = []
    global_grad_norms_pre: list[float] = []
    global_grad_norms_post: list[float] = []
    layer_grad_norms: dict[str, list[float]] = {"fc1": [], "fc2": [], "head": []}

    n_samples = X_tr.shape[0]
    for _epoch in range(config.epochs):
        model.train()
        lr_history.append(float(optimizer.param_groups[0]["lr"]))
        perm = torch.randperm(n_samples, generator=gen)
        epoch_loss = 0.0
        n_batches = 0
        ep_pre_norms: list[float] = []
        ep_post_norms: list[float] = []
        ep_layer_norms: dict[str, list[float]] = {"fc1": [], "fc2": [], "head": []}

        for start in range(0, n_samples, config.batch_size):
            idx = perm[start : start + config.batch_size]
            xb, yb = X_tr[idx], y_tr[idx]

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()

            pre_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.max_grad_norm).item())
            # Measure post-clip global norm explicitly
            post_sq = sum(
                float(p.grad.detach().pow(2).sum().item()) for p in model.parameters() if p.grad is not None
            )
            post_norm = math.sqrt(post_sq)
            ep_pre_norms.append(pre_norm)
            ep_post_norms.append(post_norm)

            for layer_name, module in (("fc1", model.fc1), ("fc2", model.fc2), ("head", model.head)):
                assert module.weight.grad is not None
                ep_layer_norms[layer_name].append(float(module.weight.grad.detach().norm().item()))

            optimizer.step()
            epoch_loss += float(loss.item())
            n_batches += 1

        scheduler.step()

        train_losses.append(epoch_loss / max(1, n_batches))
        global_grad_norms_pre.append(float(np.mean(ep_pre_norms)))
        global_grad_norms_post.append(float(np.max(ep_post_norms)))
        for layer_name in layer_grad_norms:
            layer_grad_norms[layer_name].append(float(np.mean(ep_layer_norms[layer_name])))

        model.eval()
        with torch.inference_mode():
            val_logits = model(X_va)
            v_loss = float(F.cross_entropy(val_logits, y_va).item())
            v_acc = float((val_logits.argmax(dim=-1) == y_va).float().mean().item())
            val_losses.append(v_loss)
            val_accs.append(v_acc)

    return {
        "base_lr": base_lr,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "val_accuracies": val_accs,
        "lr_history": lr_history,
        "grad_norms_pre_clip": global_grad_norms_pre,
        "grad_norms_post_clip_max": global_grad_norms_post,
        "layer_grad_norms": layer_grad_norms,
        "final_train_loss": train_losses[-1],
        "final_val_loss": val_losses[-1],
        "best_val_accuracy": max(val_accs),
        "final_val_accuracy": val_accs[-1],
        "max_post_clip_grad_norm": max(global_grad_norms_post),
    }


def run_losses_optimizers_benchmark(
    config: LossesOptimizersConfig | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run all three Station 03 experiments and return a structured report."""
    cfg = config or LossesOptimizersConfig()
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    stability = run_numerical_stability_audit(scale=cfg.extreme_logit_scale)
    adamw_proof = prove_adamw_vs_adam_l2_divergence()
    X_train, y_train, X_val, y_val = make_anisotropic_nonlinear_dataset(
        n_train=cfg.n_train,
        n_val=cfg.n_val,
        seed=cfg.seed,
    )

    optimizers: dict[str, Any] = {}
    for name in ("sgd_momentum", "adam", "adamw"):
        optimizers[name] = _train_single_optimizer(name, X_train, y_train, X_val, y_val, cfg, dev)

    return {
        "config": cfg.model_dump(),
        "device": str(dev),
        "numerical_stability": stability,
        "adamw_vs_adam_l2": adamw_proof,
        "optimizers": optimizers,
    }


def plot_losses_optimizers_diagnostics(
    report: dict[str, Any],
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Create a 3-panel diagnostic figure:
    1) Linear Warmup + Cosine Annealing LR schedule
    2) SGD+Momentum vs Adam vs AdamW Train & Val Loss curves
    3) Pre-clip global & per-layer gradient-norm trajectories with clip threshold."""
    opts = report["optimizers"]
    cfg = report["config"]
    epochs = list(range(1, len(opts["adamw"]["train_losses"]) + 1))

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), dpi=130)

    # Panel 1: Warmup + Cosine LR schedule (normalized by base_lr for clear comparison)
    ax0 = axes[0]
    adamw_lrs = opts["adamw"]["lr_history"]
    ax0.plot(epochs, adamw_lrs, marker="o", markersize=3, linewidth=2.0, color="#1f77b4", label="AdamW LR")
    ax0.axvline(cfg["warmup_epochs"], color="#d62728", linestyle="--", linewidth=1.2, label=f"Warmup end (ep {cfg['warmup_epochs']})")
    ax0.set_title("1. Linear Warmup + Cosine Annealing LR")
    ax0.set_xlabel("Epoch")
    ax0.set_ylabel("Learning Rate")
    ax0.grid(True, alpha=0.3)
    ax0.legend(fontsize=8)

    # Panel 2: Train & Validation Loss across SGD+Momentum, Adam, AdamW
    ax1 = axes[1]
    palette = {"sgd_momentum": "#ff7f0e", "adam": "#2ca02c", "adamw": "#1f77b4"}
    labels = {"sgd_momentum": "SGD+Mom", "adam": "Adam (L2)", "adamw": "AdamW"}
    for name in ("sgd_momentum", "adam", "adamw"):
        ax1.plot(epochs, opts[name]["train_losses"], linestyle="-", linewidth=1.8, color=palette[name], label=f"{labels[name]} Train")
        ax1.plot(epochs, opts[name]["val_losses"], linestyle="--", linewidth=1.5, color=palette[name], alpha=0.85, label=f"{labels[name]} Val")
    ax1.set_title("2. Train vs Validation Cross-Entropy Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7, ncol=2)

    # Panel 3: Gradient-Norm Trajectory (Pre-clip Global & Per-layer for AdamW)
    ax2 = axes[2]
    ax2.plot(epochs, opts["adamw"]["grad_norms_pre_clip"], linewidth=2.0, color="#1f77b4", label="AdamW Global (pre-clip)")
    ax2.plot(epochs, opts["sgd_momentum"]["grad_norms_pre_clip"], linewidth=1.5, color="#ff7f0e", alpha=0.85, label="SGD+Mom Global (pre-clip)")
    ax2.plot(epochs, opts["adamw"]["layer_grad_norms"]["fc1"], linestyle=":", linewidth=1.4, color="#9467bd", label="AdamW fc1 norm")
    ax2.plot(epochs, opts["adamw"]["layer_grad_norms"]["head"], linestyle=":", linewidth=1.4, color="#2ca02c", label="AdamW head norm")
    ax2.axhline(cfg["max_grad_norm"], color="#d62728", linestyle="--", linewidth=1.3, label=f"clip_grad_norm_ ({cfg['max_grad_norm']})")
    ax2.set_title("3. Gradient-Norm Trajectory & Clipping")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("L2 Gradient Norm")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=7)

    fig.tight_layout()
    if out_path is not None:
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_file, dpi=130, bbox_inches="tight")
    return fig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Station 03: Losses, LogSumExp Stability & AdamW Lab")
    parser.add_argument("--out", type=str, default=None, help="Optional PNG path for diagnostic plots.")
    args = parser.parse_args(argv)

    report = run_losses_optimizers_benchmark()
    stab = report["numerical_stability"]
    aw = report["adamw_vs_adam_l2"]
    opts = report["optimizers"]

    print("=== 1. Numerical Stability Audit (LogSumExp & IEEE-754) ===")
    print(
        f"  log(0)==-inf: {stab['ieee754_log_zero_is_neginf']} | 0*log(0)==NaN: {stab['ieee754_zero_times_log_zero_is_nan']}"
    )
    print(
        f"  Naive CE finite={stab['naive_ce_is_finite']} | Stable F.cross_entropy={stab['stable_ce']:.6f} "
        f"(err vs f64={stab['ce_abs_err_vs_f64']:.2e})"
    )
    print(
        f"  Naive BCE finite={stab['naive_bce_is_finite']} | Stable BCEWithLogits={stab['stable_bce']:.6f} "
        f"(err vs manual={stab['manual_vs_pytorch_bce_err']:.2e})"
    )

    print("\n=== 2. Decoupled AdamW vs L2-Coupled Adam Proof ===")
    print(
        f"  Adam+L2 final={aw['adam_l2_final']} | AdamW final={aw['adamw_final']} | "
        f"L2 divergence={aw['final_l2_divergence']:.4f}"
    )

    print("\n=== 3. Compact MLP Benchmark (Warmup+Cosine + clip_grad_norm_) ===")
    for name in ("sgd_momentum", "adam", "adamw"):
        m = opts[name]
        print(
            f"  {name:12s} | val_loss={m['final_val_loss']:.4f} | best_val_acc={m['best_val_accuracy']:.2%} | "
            f"max_post_clip_gnorm={m['max_post_clip_grad_norm']:.4f}"
        )

    if args.out is not None:
        fig = plot_losses_optimizers_diagnostics(report, out_path=args.out)
        plt.close(fig)
        print(f"Saved diagnostic plot to {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
