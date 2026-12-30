#!/usr/bin/env python3
"""Station 06 Lab: Deep Signal Propagation (12-Layer Plain vs Post-Norm vs Pre-Norm RMSNorm),
Exact Manual RMSNorm vs torch.nn.RMSNorm Verification, BatchNorm1d Failure-Mode Benchmarks
(batch_size=1 crash, non-IID train/eval shift, variable-length pad-token leakage), and
Dropout + AdamW Decoupled Weight-Decay Generalization Ablation."""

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


class RegNormConfig(BaseModel):
    """Validated configuration for Station 06 regularization & normalization lab."""

    model_config = ConfigDict(frozen=True)

    depth: int = Field(default=12, ge=6, le=24)
    hidden_dim: int = Field(default=32, ge=16, le=128)
    batch_size: int = Field(default=32, ge=8, le=128)
    in_dim: int = Field(default=16, ge=8, le=64)
    num_classes: int = Field(default=3, ge=2, le=10)
    n_train: int = Field(default=180, ge=60, le=600)
    n_val: int = Field(default=180, ge=60, le=600)
    ablation_epochs: int = Field(default=28, ge=15, le=150)
    dropout_p: float = Field(default=0.35, ge=0.05, lt=0.7)
    weight_decay: float = Field(default=0.45, ge=1e-4, le=1.0)
    lr: float = Field(default=6.0e-3, gt=0.0, le=0.2)
    eps: float = Field(default=1e-6, gt=0.0, le=1e-3)
    seed: int = Field(default=42, ge=0)


class ManualRMSNorm(nn.Module):
    """Manual Root Mean Square Layer Normalization: y = x / sqrt(mean(x^2) + eps) * gamma."""

    def __init__(self, normalized_shape: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.normalized_shape = int(normalized_shape)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.normalized_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight


def verify_manual_rmsnorm(dim: int = 32, eps: float = 1e-6, seed: int = 42, device: torch.device | None = None) -> dict[str, float | bool]:
    """Verify ManualRMSNorm forward & backward gradients against torch.nn.RMSNorm to < 1e-6."""
    dev = device or torch.device("cpu")
    torch.manual_seed(seed)

    x_manual = torch.randn(8, 6, dim, device=dev, dtype=torch.float32, requires_grad=True)
    x_ref = x_manual.detach().clone().requires_grad_(True)
    grad_out = torch.randn(8, 6, dim, device=dev, dtype=torch.float32)

    manual_norm = ManualRMSNorm(dim, eps=eps).to(dev)
    ref_norm = nn.RMSNorm(dim, eps=eps).to(dev)
    with torch.no_grad():
        gamma = torch.randn(dim, device=dev) * 0.5 + 1.0
        manual_norm.weight.copy_(gamma)
        ref_norm.weight.copy_(gamma)

    y_manual = manual_norm(x_manual)
    y_ref = ref_norm(x_ref)
    (y_manual * grad_out).mean().backward()
    (y_ref * grad_out).mean().backward()

    assert x_manual.grad is not None and x_ref.grad is not None
    assert manual_norm.weight.grad is not None and ref_norm.weight.grad is not None

    fwd_max_err = float((y_manual - y_ref).abs().max().item())
    dx_max_err = float((x_manual.grad - x_ref.grad).abs().max().item())
    dgamma_max_err = float((manual_norm.weight.grad - ref_norm.weight.grad).abs().max().item())

    return {
        "forward_max_abs_err": fwd_max_err,
        "dx_max_abs_err": dx_max_err,
        "dgamma_max_abs_err": dgamma_max_err,
        "matches_torch_rmsnorm": fwd_max_err < 1e-6 and dx_max_err < 1e-6 and dgamma_max_err < 1e-6,
    }


class DeepSignalNet(nn.Module):
    """12-layer deep PyTorch MLP supporting three normalization/residual regimes:
    - 'plain': Unnormalized plain deep MLP (severe depth gradient collapse)
    - 'post_norm': Post-Norm residual block Norm(x + F(x)) (LayerNorm on residual trunk)
    - 'pre_norm_rmsnorm': Pre-Norm residual block x + F(RMSNorm(x)) (clean identity Jacobian highway)
    """

    def __init__(self, depth: int, hidden_dim: int, mode: str, eps: float = 1e-6) -> None:
        super().__init__()
        if mode not in {"plain", "post_norm", "pre_norm_rmsnorm"}:
            raise ValueError(f"Unsupported mode: {mode!r}")
        self.depth = depth
        self.hidden_dim = hidden_dim
        self.mode = mode
        self.layers = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(depth)])
        if mode == "post_norm":
            self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim, eps=eps) for _ in range(depth)])
        elif mode == "pre_norm_rmsnorm":
            self.norms = nn.ModuleList([nn.RMSNorm(hidden_dim, eps=eps) for _ in range(depth)])
        else:
            self.norms = nn.ModuleList([nn.Identity() for _ in range(depth)])
        self.final_norm = nn.RMSNorm(hidden_dim, eps=eps) if mode == "pre_norm_rmsnorm" else nn.Identity()
        self.head = nn.Linear(hidden_dim, 4)

        # Standard init exposes plain-MLP depth collapse and Post-Norm residual attenuation vs Pre-Norm stability
        for lin in self.layers:
            scale = 0.72 if mode == "plain" else 1.15
            nn.init.normal_(lin.weight, mean=0.0, std=scale / math.sqrt(hidden_dim))
            nn.init.zeros_(lin.bias)
        nn.init.normal_(self.head.weight, mean=0.0, std=1.0 / math.sqrt(hidden_dim))
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for lin, norm in zip(self.layers, self.norms, strict=True):
            if self.mode == "plain":
                h = F.gelu(lin(h))
            elif self.mode == "post_norm":
                h = norm(h + F.gelu(lin(h)))
            else:
                h = h + F.gelu(lin(norm(h)))
        return self.head(self.final_norm(h))


def measure_deep_signal_propagation(
    depth: int = 12,
    hidden_dim: int = 32,
    batch_size: int = 32,
    eps: float = 1e-6,
    seed: int = 42,
    device: torch.device | None = None,
) -> dict[str, dict[str, Any]]:
    """Measure layerwise gradient norms across a 12-layer network for Plain, Post-Norm, and Pre-Norm RMSNorm."""
    dev = device or torch.device("cpu")
    torch.manual_seed(seed)
    x = torch.randn(batch_size, hidden_dim, device=dev)
    y = torch.randint(0, 4, (batch_size,), device=dev)

    results: dict[str, dict[str, Any]] = {}
    for mode in ("plain", "post_norm", "pre_norm_rmsnorm"):
        torch.manual_seed(seed + 7)
        net = DeepSignalNet(depth=depth, hidden_dim=hidden_dim, mode=mode, eps=eps).to(dev)
        net.train()
        logits = net(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()

        grad_norms = [
            float(layer.weight.grad.norm().item()) if layer.weight.grad is not None else 0.0
            for layer in net.layers
        ]
        eps_floor = 1e-12
        early_to_late = grad_norms[0] / max(grad_norms[-1], eps_floor)
        max_to_min = max(grad_norms) / max(min(grad_norms), eps_floor)
        results[mode] = {
            "layer_grad_norms": grad_norms,
            "first_layer_grad_norm": grad_norms[0],
            "last_layer_grad_norm": grad_norms[-1],
            "early_to_late_ratio": float(early_to_late),
            "max_to_min_ratio": float(max_to_min),
            "initial_loss": float(loss.item()),
        }
    return results


def benchmark_batchnorm_vs_rmsnorm_layernorm(
    dim: int = 16,
    eps: float = 1e-6,
    seed: int = 42,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Empirically prove three failure modes of BatchNorm1d where RMSNorm & LayerNorm stay exact:
    1) batch_size=1 raises ValueError in BatchNorm1d.train(), while RMSNorm/LayerNorm succeed.
    2) Non-IID batch distribution shift causes severe train-vs-eval output shift in BatchNorm1d.
    3) Variable-length masked sequences leak <PAD> token statistics into real tokens under BatchNorm1d.
    """
    dev = device or torch.device("cpu")
    torch.manual_seed(seed)

    bn = nn.BatchNorm1d(dim, eps=eps).to(dev)
    ln = nn.LayerNorm(dim, eps=eps).to(dev)
    rms = nn.RMSNorm(dim, eps=eps).to(dev)

    # 1) batch_size=1 in .train() mode
    single = torch.randn(1, dim, device=dev)
    bn.train()
    ln.train()
    rms.train()

    bn_bs1_raised = False
    bn_bs1_error = ""
    try:
        _ = bn(single)
    except ValueError as exc:
        bn_bs1_raised = True
        bn_bs1_error = str(exc)

    ln_bs1_finite = bool(torch.isfinite(ln(single)).all().item())
    rms_bs1_finite = bool(torch.isfinite(rms(single)).all().item())

    # 2) Non-IID train/eval distribution shift
    bn_shift = nn.BatchNorm1d(dim, eps=eps, momentum=0.1).to(dev)
    bn_shift.train()
    with torch.no_grad():
        for _ in range(15):
            # Running stats calibrated on N(0, 1) training batches
            _ = bn_shift(torch.randn(32, dim, device=dev))

        shifted_batch = torch.randn(16, dim, device=dev) * 0.8 + 3.5

        bn_shift.train()
        bn_train_out = bn_shift(shifted_batch)
        bn_shift.eval()
        bn_eval_out = bn_shift(shifted_batch)
        bn_shift_diff = float((bn_train_out - bn_eval_out).abs().max().item())

        ln.train()
        ln_train_out = ln(shifted_batch)
        ln.eval()
        ln_eval_out = ln(shifted_batch)
        ln_shift_diff = float((ln_train_out - ln_eval_out).abs().max().item())

        rms.train()
        rms_train_out = rms(shifted_batch)
        rms.eval()
        rms_eval_out = rms(shifted_batch)
        rms_shift_diff = float((rms_train_out - rms_eval_out).abs().max().item())

        # Batch independence test: perturb companion rows 1..15 and check sample 0 invariance
        perturbed_batch = shifted_batch.clone()
        perturbed_batch[1:] = perturbed_batch[1:] * 4.0 - 7.0
        bn_shift.train()
        bn_batch_dep = float((bn_shift(shifted_batch)[0] - bn_shift(perturbed_batch)[0]).abs().max().item())
        ln_batch_dep = float((ln(shifted_batch)[0] - ln(perturbed_batch)[0]).abs().max().item())
        rms_batch_dep = float((rms(shifted_batch)[0] - rms(perturbed_batch)[0]).abs().max().item())

    # 3) Variable-length sequence pad-token leakage: (B=4, T_short=6, D) vs (B=4, T_long=14, D)
    torch.manual_seed(seed + 19)
    bsz, valid_len, t_short, t_long = 4, 3, 6, 14
    real_tokens = torch.randn(bsz, valid_len, dim, device=dev) + 2.0

    seq_short = torch.zeros(bsz, t_short, dim, device=dev)
    seq_short[:, :valid_len, :] = real_tokens

    seq_long = torch.zeros(bsz, t_long, dim, device=dev)
    seq_long[:, :valid_len, :] = real_tokens

    bn_seq = nn.BatchNorm1d(dim, eps=eps).to(dev)
    bn_seq.train()
    with torch.no_grad():
        # BatchNorm1d expects (B, D, T) and pools statistics across both batch AND time (including <PAD> zeros!)
        bn_short_real = bn_seq(seq_short.transpose(1, 2)).transpose(1, 2)[:, :valid_len, :]
        bn_long_real = bn_seq(seq_long.transpose(1, 2)).transpose(1, 2)[:, :valid_len, :]
        bn_pad_leak = float((bn_short_real - bn_long_real).abs().max().item())

        ln_short_real = ln(seq_short)[:, :valid_len, :]
        ln_long_real = ln(seq_long)[:, :valid_len, :]
        ln_pad_leak = float((ln_short_real - ln_long_real).abs().max().item())

        rms_short_real = rms(seq_short)[:, :valid_len, :]
        rms_long_real = rms(seq_long)[:, :valid_len, :]
        rms_pad_leak = float((rms_short_real - rms_long_real).abs().max().item())

    return {
        "batch_size_1": {
            "batchnorm_raised_value_error": bn_bs1_raised,
            "batchnorm_error_message": bn_bs1_error,
            "layernorm_finite": ln_bs1_finite,
            "rmsnorm_finite": rms_bs1_finite,
        },
        "non_iid_shift_max_abs_diff": {
            "batchnorm": bn_shift_diff,
            "layernorm": ln_shift_diff,
            "rmsnorm": rms_shift_diff,
        },
        "batch_dependence_max_abs_diff": {
            "batchnorm": bn_batch_dep,
            "layernorm": ln_batch_dep,
            "rmsnorm": rms_batch_dep,
        },
        "pad_token_leakage_max_abs_diff": {
            "batchnorm": bn_pad_leak,
            "layernorm": ln_pad_leak,
            "rmsnorm": rms_pad_leak,
        },
    }


def _make_noisy_tabular_splits(
    n_train: int,
    n_val: int,
    in_dim: int,
    num_classes: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate a noisy nonlinear tabular classification dataset where only 4 features carry true signal
    and the remaining (in_dim - 4) features are nuisance noise that unregularized MLPs memorize."""
    rng = np.random.default_rng(seed)

    def _sample(n: int) -> tuple[np.ndarray, np.ndarray]:
        sig = rng.normal(0.0, 1.0, size=(n, 4))
        # True nonlinear class logits from 4 informative features
        l0 = 1.8 * sig[:, 0] + 1.2 * (sig[:, 1] ** 2 - 1.0) - 0.8 * sig[:, 2]
        l1 = -1.5 * sig[:, 0] + 1.7 * sig[:, 2] + 1.1 * sig[:, 3]
        l2 = -1.2 * (sig[:, 1] ** 2 - 1.0) - 1.4 * sig[:, 3] + 0.9 * sig[:, 0] * sig[:, 2]
        logits = np.stack([l0, l1, l2], axis=1)[:, :num_classes]
        logits = logits + rng.normal(0.0, 0.30, size=logits.shape)
        labels = np.argmax(logits, axis=1).astype(np.int64)
        noise = rng.normal(0.0, 1.0, size=(n, max(1, in_dim - 4)))
        x = np.concatenate([sig, noise], axis=1)
        return x, labels

    x_tr, y_tr = _sample(n_train)
    x_va, y_va = _sample(n_val)

    # Fit normalization strictly on train split (zero data leakage)
    mean = x_tr.mean(axis=0, keepdims=True)
    std = x_tr.std(axis=0, keepdims=True) + 1e-8
    x_tr = (x_tr - mean) / std
    x_va = (x_va - mean) / std

    return (
        torch.tensor(x_tr, dtype=torch.float32),
        torch.tensor(y_tr, dtype=torch.long),
        torch.tensor(x_va, dtype=torch.float32),
        torch.tensor(y_va, dtype=torch.long),
    )


class TabularPreNormRMSNet(nn.Module):
    """Compact Pre-Norm RMSNorm residual MLP with input/branch Inverted Dropout for tabular ablation."""

    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int, dropout_p: float, eps: float = 1e-6) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.norm1 = nn.RMSNorm(hidden_dim, eps=eps)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.drop1 = nn.Dropout(p=dropout_p)
        self.norm2 = nn.RMSNorm(hidden_dim, eps=eps)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.drop2 = nn.Dropout(p=dropout_p)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop1(F.gelu(self.in_proj(x)))
        h = h + self.drop2(F.gelu(self.fc1(self.norm1(h))))
        h = h + self.drop2(F.gelu(self.fc2(self.norm2(h))))
        return self.head(h)


def _build_adamw_param_groups(model: nn.Module, weight_decay: float) -> list[dict[str, Any]]:
    """Apply decoupled weight decay ONLY to >=2D weights, excluding biases and RMSNorm gamma."""
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "norm" in name or name.endswith("bias"):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    return [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]


def run_dropout_adamw_ablation(
    config: RegNormConfig,
    device: torch.device | None = None,
) -> dict[str, dict[str, Any]]:
    """Compare Unregularized (Dropout=0, WD=0) vs Regularized (Dropout + decoupled AdamW WD)
    on noisy high-dimensional tabular classification."""
    dev = device or torch.device("cpu")
    x_tr, y_tr, x_va, y_va = _make_noisy_tabular_splits(
        n_train=config.n_train,
        n_val=config.n_val,
        in_dim=config.in_dim,
        num_classes=config.num_classes,
        seed=config.seed,
    )
    x_tr, y_tr = x_tr.to(dev), y_tr.to(dev)
    x_va, y_va = x_va.to(dev), y_va.to(dev)

    runs: dict[str, dict[str, Any]] = {}
    specs = (
        ("unregularized", 0.0, 0.0),
        ("regularized", config.dropout_p, config.weight_decay),
    )
    for label, drop_p, wd in specs:
        torch.manual_seed(config.seed + 101)
        model = TabularPreNormRMSNet(
            in_dim=config.in_dim,
            hidden_dim=config.hidden_dim,
            num_classes=config.num_classes,
            dropout_p=drop_p,
            eps=config.eps,
        ).to(dev)
        optimizer = torch.optim.AdamW(_build_adamw_param_groups(model, weight_decay=wd), lr=config.lr)

        train_losses: list[float] = []
        val_losses: list[float] = []
        val_accs: list[float] = []
        perm_gen = torch.Generator().manual_seed(config.seed + 303)

        for _ in range(config.ablation_epochs):
            model.train()
            perm = torch.randperm(x_tr.shape[0], generator=perm_gen)
            for start in range(0, x_tr.shape[0], config.batch_size):
                idx = perm[start : start + config.batch_size].to(dev)
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(x_tr[idx]), y_tr[idx])
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.inference_mode():
                tr_logits = model(x_tr)
                va_logits = model(x_va)
                tr_loss = float(F.cross_entropy(tr_logits, y_tr).item())
                va_loss = float(F.cross_entropy(va_logits, y_va).item())
                va_acc = float((va_logits.argmax(dim=-1) == y_va).float().mean().item())
            train_losses.append(tr_loss)
            val_losses.append(va_loss)
            val_accs.append(va_acc)

        weight_l2 = float(
            math.sqrt(sum(float(p.detach().pow(2).sum().item()) for p in model.parameters() if p.ndim >= 2))
        )
        runs[label] = {
            "dropout_p": drop_p,
            "weight_decay": wd,
            "train_losses": train_losses,
            "val_losses": val_losses,
            "val_accs": val_accs,
            "final_train_loss": train_losses[-1],
            "final_val_loss": val_losses[-1],
            "best_val_loss": min(val_losses),
            "final_val_acc": val_accs[-1],
            "best_val_acc": max(val_accs),
            "final_gen_gap": val_losses[-1] - train_losses[-1],
            "weight_l2_norm": weight_l2,
        }
    return runs


def run_reg_and_norm_lab(
    config: RegNormConfig | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Execute the full Station 06 regularization & normalization diagnostic suite."""
    cfg = config or RegNormConfig()
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rmsnorm_check = verify_manual_rmsnorm(dim=cfg.hidden_dim, eps=cfg.eps, seed=cfg.seed, device=dev)
    signal_prop = measure_deep_signal_propagation(
        depth=cfg.depth,
        hidden_dim=cfg.hidden_dim,
        batch_size=cfg.batch_size,
        eps=cfg.eps,
        seed=cfg.seed,
        device=dev,
    )
    norm_bench = benchmark_batchnorm_vs_rmsnorm_layernorm(dim=16, eps=cfg.eps, seed=cfg.seed, device=dev)
    ablation = run_dropout_adamw_ablation(cfg, device=dev)

    return {
        "config": cfg.model_dump(),
        "device": str(dev),
        "rmsnorm_verification": rmsnorm_check,
        "deep_signal_propagation": signal_prop,
        "norm_benchmark": norm_bench,
        "regularization_ablation": ablation,
    }


def plot_reg_norm_diagnostics(report: dict[str, Any], out_path: str | Path | None = None) -> plt.Figure:
    """Create a 3-panel diagnostic figure:
    1) 12-layer gradient-norm profile: Plain vs Post-Norm Residual vs Pre-Norm RMSNorm Residual
    2) BatchNorm1d vs LayerNorm vs RMSNorm failure-mode sensitivity (non-IID shift & pad leakage)
    3) Dropout + AdamW decoupled weight-decay validation loss & generalization gap ablation."""
    sig = report["deep_signal_propagation"]
    bench = report["norm_benchmark"]
    ab = report["regularization_ablation"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), dpi=130)

    # Panel 1: 12-layer gradient norm profile
    ax0 = axes[0]
    layers = list(range(1, len(sig["plain"]["layer_grad_norms"]) + 1))
    ax0.semilogy(layers, sig["plain"]["layer_grad_norms"], marker="o", linewidth=2.0, color="#d62728", label="Plain 12L MLP (Collapse)")
    ax0.semilogy(layers, sig["post_norm"]["layer_grad_norms"], marker="s", linewidth=2.0, color="#ff7f0e", label="Post-Norm Residual")
    ax0.semilogy(layers, sig["pre_norm_rmsnorm"]["layer_grad_norms"], marker="^", linewidth=2.2, color="#2ca02c", label="Pre-Norm RMSNorm Residual")
    ax0.set_title("1. 12-Layer Gradient-Norm Profile")
    ax0.set_xlabel("Layer Index (1 = Earliest, 12 = Deepest)")
    ax0.set_ylabel("Weight Grad L2 Norm (log)")
    ax0.set_xticks(layers)
    ax0.grid(True, alpha=0.3, which="both")
    ax0.legend(fontsize=8)

    # Panel 2: BatchNorm vs LayerNorm vs RMSNorm shift & pad leakage
    ax1 = axes[1]
    labels = ["BatchNorm1d", "LayerNorm", "RMSNorm"]
    x_pos = np.arange(len(labels))
    width = 0.27
    shift_vals = [
        bench["non_iid_shift_max_abs_diff"]["batchnorm"],
        bench["non_iid_shift_max_abs_diff"]["layernorm"],
        bench["non_iid_shift_max_abs_diff"]["rmsnorm"],
    ]
    batch_vals = [
        bench["batch_dependence_max_abs_diff"]["batchnorm"],
        bench["batch_dependence_max_abs_diff"]["layernorm"],
        bench["batch_dependence_max_abs_diff"]["rmsnorm"],
    ]
    pad_vals = [
        bench["pad_token_leakage_max_abs_diff"]["batchnorm"],
        bench["pad_token_leakage_max_abs_diff"]["layernorm"],
        bench["pad_token_leakage_max_abs_diff"]["rmsnorm"],
    ]
    ax1.bar(x_pos - width, shift_vals, width=width, color="#d62728", label="Non-IID Train/Eval Shift")
    ax1.bar(x_pos, batch_vals, width=width, color="#ff7f0e", label="Batch Cross-Sample Coupling")
    ax1.bar(x_pos + width, pad_vals, width=width, color="#1f77b4", label="<PAD> Token Stat Leakage")
    ax1.set_title("2. Norm Failure-Mode Sensitivity (Lower = Better)")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Max Abs Output Perturbation")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(fontsize=7.5)

    # Panel 3: Dropout + AdamW WD ablation
    ax2 = axes[2]
    epochs = list(range(1, len(ab["regularized"]["val_losses"]) + 1))
    ax2.plot(epochs, ab["unregularized"]["val_losses"], linewidth=1.9, linestyle="--", color="#d62728", label="Val Loss (No Drop / WD=0)")
    ax2.plot(epochs, ab["regularized"]["val_losses"], linewidth=2.1, color="#2ca02c", label="Val Loss (Drop + AdamW WD)")
    ax2.plot(epochs, ab["unregularized"]["train_losses"], linewidth=1.3, linestyle=":", color="#d62728", alpha=0.75, label="Train Loss (Unreg)")
    ax2.plot(epochs, ab["regularized"]["train_losses"], linewidth=1.3, linestyle=":", color="#2ca02c", alpha=0.75, label="Train Loss (Reg)")
    ax2.set_title("3. Dropout + Decoupled AdamW Ablation")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Cross-Entropy Loss")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=7.5)

    fig.tight_layout()
    if out_path is not None:
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_file, dpi=130, bbox_inches="tight")
    return fig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Station 06: Deep Signal Propagation, RMSNorm, BatchNorm Pitfalls & AdamW Ablation")
    parser.add_argument("--out", type=str, default=None, help="Optional PNG path for diagnostic plots.")
    args = parser.parse_args(argv)

    report = run_reg_and_norm_lab()
    rv = report["rmsnorm_verification"]
    sig = report["deep_signal_propagation"]
    bench = report["norm_benchmark"]
    ab = report["regularization_ablation"]

    print("=== 1. Manual RMSNorm vs torch.nn.RMSNorm Verification ===")
    print(
        f"  fwd_err={rv['forward_max_abs_err']:.2e} | dx_err={rv['dx_max_abs_err']:.2e} | "
        f"dgamma_err={rv['dgamma_max_abs_err']:.2e} | exact_match={rv['matches_torch_rmsnorm']}"
    )

    print("\n=== 2. 12-Layer Deep Signal Propagation (Grad Norms) ===")
    for mode in ("plain", "post_norm", "pre_norm_rmsnorm"):
        s = sig[mode]
        print(
            f"  {mode:18s} | layer1={s['first_layer_grad_norm']:.3e} | layer12={s['last_layer_grad_norm']:.3e} | "
            f"early/late={s['early_to_late_ratio']:.3f} | max/min={s['max_to_min_ratio']:.2f}x"
        )

    print("\n=== 3. BatchNorm1d vs LayerNorm vs RMSNorm Failure-Mode Benchmark ===")
    print(f"  batch_size=1 in .train() -> BatchNorm ValueError={bench['batch_size_1']['batchnorm_raised_value_error']} | "
          f"LN_ok={bench['batch_size_1']['layernorm_finite']} | RMS_ok={bench['batch_size_1']['rmsnorm_finite']}")
    print(f"  Non-IID train/eval shift -> BN={bench['non_iid_shift_max_abs_diff']['batchnorm']:.4f} | "
          f"LN={bench['non_iid_shift_max_abs_diff']['layernorm']:.2e} | RMS={bench['non_iid_shift_max_abs_diff']['rmsnorm']:.2e}")
    print(f"  <PAD> token stat leakage -> BN={bench['pad_token_leakage_max_abs_diff']['batchnorm']:.4f} | "
          f"LN={bench['pad_token_leakage_max_abs_diff']['layernorm']:.2e} | RMS={bench['pad_token_leakage_max_abs_diff']['rmsnorm']:.2e}")

    print("\n=== 4. Dropout + Decoupled AdamW Generalization Ablation ===")
    for label in ("unregularized", "regularized"):
        r = ab[label]
        print(
            f"  {label:14s} | val_loss={r['final_val_loss']:.4f} | val_acc={r['final_val_acc']:.2%} | "
            f"gen_gap={r['final_gen_gap']:+.4f} | ||W||_2={r['weight_l2_norm']:.3f}"
        )

    if args.out is not None:
        fig = plot_reg_norm_diagnostics(report, out_path=args.out)
        plt.close(fig)
        print(f"Saved diagnostic plot to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
