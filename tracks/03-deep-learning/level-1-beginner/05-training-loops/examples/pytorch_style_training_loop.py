#!/usr/bin/env python3
"""Station 05 Lab: Canonical 5-Step PyTorch Training & Eval Contract on a Genuine 3-Class Nonlinear Spiral
Dataset using Dataset/DataLoader, Mandatory Overfit-a-Single-Batch Sanity Check, Early Stopping with
SafeTensors Best-Checkpoint Save/Restore, and Dropout + AdamW Weight-Decay Generalization Ablation."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader, Dataset

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

torch.set_num_threads(1)


class TrainingLoopConfig(BaseModel):
    """Validated configuration for Station 05 PyTorch training loop lab."""

    model_config = ConfigDict(frozen=True)

    n_per_class: int = Field(default=120, ge=40, le=500)
    noise_std: float = Field(default=0.18, ge=0.05, le=0.6)
    hidden_dim: int = Field(default=64, ge=16, le=256)
    batch_size: int = Field(default=32, ge=8, le=128)
    epochs: int = Field(default=55, ge=20, le=150)
    patience: int = Field(default=10, ge=3, le=40)
    min_delta: float = Field(default=1e-4, ge=0.0, le=1e-1)
    base_lr: float = Field(default=1.2e-2, gt=0.0, le=0.2)
    max_grad_norm: float = Field(default=1.5, gt=0.0, le=10.0)
    dropout_p: float = Field(default=0.20, ge=0.0, lt=0.8)
    weight_decay: float = Field(default=4e-2, ge=0.0, le=0.5)
    seed: int = Field(default=42, ge=0)


class SpiralDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Genuine 3-class nonlinear intertwined spiral dataset wrapped as a PyTorch Dataset."""

    def __init__(self, features: torch.Tensor, labels: torch.Tensor) -> None:
        self.features = features.float()
        self.labels = labels.long()

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[index], self.labels[index]


def make_spiral_splits(
    n_per_class: int = 100,
    noise_std: float = 0.22,
    seed: int = 42,
) -> tuple[SpiralDataset, SpiralDataset]:
    """Generate stratified train (70%) and validation (30%) 3-class nonlinear spirals."""
    rng = np.random.default_rng(seed)
    n_classes = 3
    tr_x_list: list[np.ndarray] = []
    tr_y_list: list[np.ndarray] = []
    va_x_list: list[np.ndarray] = []
    va_y_list: list[np.ndarray] = []

    n_train_cls = int(round(n_per_class * 0.70))

    for cls in range(n_classes):
        r = np.linspace(0.15, 1.35, n_per_class)
        # Intertwined nonlinear 3-arm spiral (linear classifier fails near chance)
        theta = np.linspace(cls * 2.1, (cls + 1) * 2.1 + 2.3, n_per_class) + rng.normal(0.0, noise_std, size=n_per_class)
        x0 = r * np.sin(theta) + rng.normal(0.0, noise_std * 0.25, size=n_per_class)
        x1 = r * np.cos(theta) + rng.normal(0.0, noise_std * 0.25, size=n_per_class)
        # Add 3 nuisance features so Dropout + AdamW weight decay ablation is clearly visible
        nuisance = rng.normal(0.0, 0.7, size=(n_per_class, 3))
        feats = np.concatenate([np.stack([x0, x1], axis=1), nuisance], axis=1)
        labels = np.full(n_per_class, cls, dtype=np.int64)

        perm = rng.permutation(n_per_class)
        feats, labels = feats[perm], labels[perm]

        tr_x_list.append(feats[:n_train_cls])
        tr_y_list.append(labels[:n_train_cls])
        va_x_list.append(feats[n_train_cls:])
        va_y_list.append(labels[n_train_cls:])

    X_tr = np.concatenate(tr_x_list, axis=0)
    y_tr = np.concatenate(tr_y_list, axis=0)
    X_va = np.concatenate(va_x_list, axis=0)
    y_va = np.concatenate(va_y_list, axis=0)

    # Fit standardization strictly on train split (zero leakage!)
    mean = X_tr.mean(axis=0, keepdims=True)
    std = X_tr.std(axis=0, keepdims=True) + 1e-8
    X_tr = (X_tr - mean) / std
    X_va = (X_va - mean) / std

    return (
        SpiralDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.long)),
        SpiralDataset(torch.tensor(X_va, dtype=torch.float32), torch.tensor(y_va, dtype=torch.long)),
    )


class SpiralMLPClassifier(nn.Module):
    """3-layer PyTorch MLP with LayerNorm, SiLU, and configurable inverted Dropout."""

    def __init__(self, in_dim: int = 4, hidden_dim: int = 64, num_classes: int = 3, dropout_p: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_dim, num_classes),
        )
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.kaiming_normal_(mod.weight, nonlinearity="relu")
                nn.init.zeros_(mod.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@torch.inference_mode()
def evaluate_model(model: nn.Module, loader: DataLoader[tuple[torch.Tensor, torch.Tensor]], device: torch.device) -> tuple[float, float]:
    """Strict evaluation contract: model.eval() + torch.inference_mode() with zero grad graph."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = F.cross_entropy(logits, yb, reduction="sum")
        total_loss += float(loss.item())
        correct += int((logits.argmax(dim=-1) == yb).sum().item())
        total += int(yb.shape[0])
    return total_loss / max(1, total), correct / max(1, total)


def overfit_single_batch(
    train_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    hidden_dim: int = 64,
    steps: int = 120,
    lr: float = 2e-2,
    seed: int = 42,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Mandatory pre-training sanity check: prove the model and canonical 5-step loop can collapse
    loss < 0.05 on a single fixed mini-batch (with dropout=0.0, weight_decay=0.0)."""
    dev = device or torch.device("cpu")
    torch.manual_seed(seed)
    xb, yb = next(iter(train_loader))
    xb, yb = xb.to(dev), yb.to(dev)

    model = SpiralMLPClassifier(in_dim=xb.shape[1], hidden_dim=hidden_dim, num_classes=3, dropout_p=0.0).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    losses: list[float] = []

    model.train()
    for _ in range(steps):
        # Canonical 5-step PyTorch training contract
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = F.cross_entropy(logits, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()
        losses.append(float(loss.item()))

    model.eval()
    with torch.inference_mode():
        final_logits = model(xb)
        final_loss = float(F.cross_entropy(final_logits, yb).item())
        final_acc = float((final_logits.argmax(dim=-1) == yb).float().mean().item())

    return {
        "batch_size": int(xb.shape[0]),
        "steps": steps,
        "initial_loss": losses[0],
        "final_loss": final_loss,
        "final_acc": final_acc,
        "loss_curve": losses,
        "passed": final_loss < 0.05 and final_acc >= 0.99,
    }


def train_with_early_stopping(
    train_ds: SpiralDataset,
    val_ds: SpiralDataset,
    *,
    dropout_p: float,
    weight_decay: float,
    checkpoint_path: Path,
    config: TrainingLoopConfig,
    device: torch.device,
) -> dict[str, Any]:
    """Run canonical 5-step PyTorch training loop with Linear Warmup + Cosine Annealing,
    global clip_grad_norm_, and Early Stopping that ACTUALLY saves and restores the best
    validation checkpoint via safetensors.torch.save_file / load_file."""
    torch.manual_seed(config.seed)
    train_gen = torch.Generator().manual_seed(config.seed + 101)
    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, generator=train_gen)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False)

    model = SpiralMLPClassifier(
        in_dim=train_ds.features.shape[1],
        hidden_dim=config.hidden_dim,
        num_classes=3,
        dropout_p=dropout_p,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.base_lr, weight_decay=weight_decay)
    warmup_epochs = max(3, config.epochs // 8)
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[
            torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs),
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max(1, config.epochs - warmup_epochs),
                eta_min=config.base_lr * 0.05,
            ),
        ],
        milestones=[warmup_epochs],
    )

    train_losses: list[float] = []
    val_losses: list[float] = []
    train_accs: list[float] = []
    val_accs: list[float] = []
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    wait = 0
    stopped_early = False

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, config.epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            # Canonical 5-step training contract
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.max_grad_norm)
            optimizer.step()

        scheduler.step()

        # Strict eval pass on both splits for clean generalization-gap tracking
        tr_loss, tr_acc = evaluate_model(model, train_loader, device)
        va_loss, va_acc = evaluate_model(model, val_loader, device)
        train_losses.append(tr_loss)
        val_losses.append(va_loss)
        train_accs.append(tr_acc)
        val_accs.append(va_acc)

        if va_loss < best_val_loss - config.min_delta:
            best_val_loss = va_loss
            best_val_acc = va_acc
            best_epoch = epoch
            wait = 0
            # ACTUALLY persist the best weights via SafeTensors (CPU contiguous tensors)
            state_cpu = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
            save_file(state_cpu, str(checkpoint_path))
        else:
            wait += 1
            if wait >= config.patience:
                stopped_early = True
                break

    # Capture end-of-run loss BEFORE restoration, then ACTUALLY restore best SafeTensors checkpoint
    pre_restore_val_loss, pre_restore_val_acc = evaluate_model(model, val_loader, device)
    restored_state = load_file(str(checkpoint_path), device=str(device))
    model.load_state_dict(restored_state)
    restored_val_loss, restored_val_acc = evaluate_model(model, val_loader, device)

    # Verify model.eval() determinism vs model.train() dropout stochasticity when dropout_p > 0
    probe_x = val_ds.features[:16].to(device)
    model.eval()
    with torch.inference_mode():
        eval_out_1 = model(probe_x)
        eval_out_2 = model(probe_x)
    eval_deterministic = bool(torch.allclose(eval_out_1, eval_out_2, atol=1e-7))

    model.train()
    torch.manual_seed(999)
    train_out_1 = model(probe_x).detach()
    train_out_2 = model(probe_x).detach()
    train_stochastic = not bool(torch.allclose(train_out_1, train_out_2, atol=1e-7))
    model.eval()

    # Generalization gap at final epoch and at best epoch
    best_idx = best_epoch - 1
    best_gen_gap = val_losses[best_idx] - train_losses[best_idx]
    final_gen_gap = val_losses[-1] - train_losses[-1]

    return {
        "dropout_p": dropout_p,
        "weight_decay": weight_decay,
        "epochs_ran": len(train_losses),
        "stopped_early": stopped_early,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_acc": best_val_acc,
        "pre_restore_val_loss": pre_restore_val_loss,
        "pre_restore_val_acc": pre_restore_val_acc,
        "restored_val_loss": restored_val_loss,
        "restored_val_acc": restored_val_acc,
        "checkpoint_restored_exact": abs(restored_val_loss - best_val_loss) < 1e-6,
        "eval_deterministic": eval_deterministic,
        "train_dropout_stochastic": train_stochastic,
        "best_generalization_gap": best_gen_gap,
        "final_generalization_gap": final_gen_gap,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "train_accs": train_accs,
        "val_accs": val_accs,
    }


def run_training_loops_lab(
    config: TrainingLoopConfig | None = None,
    checkpoint_dir: str | Path | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run the full Station 05 lab:
    1) Overfit-a-single-batch sanity test
    2) Regularized (Dropout + AdamW WD) training with SafeTensors early stopping save/restore
    3) Unregularized (Dropout=0, WD=0) ablation comparing generalization gap."""
    cfg = config or TrainingLoopConfig()
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds, val_ds = make_spiral_splits(n_per_class=cfg.n_per_class, noise_std=cfg.noise_std, seed=cfg.seed)

    sanity_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=False)
    overfit_report = overfit_single_batch(sanity_loader, hidden_dim=cfg.hidden_dim, seed=cfg.seed, device=dev)

    def _run_ablation(ckpt_root: Path) -> dict[str, Any]:
        reg_ckpt = ckpt_root / "best_regularized.safetensors"
        unreg_ckpt = ckpt_root / "best_unregularized.safetensors"
        regularized = train_with_early_stopping(
            train_ds,
            val_ds,
            dropout_p=cfg.dropout_p,
            weight_decay=cfg.weight_decay,
            checkpoint_path=reg_ckpt,
            config=cfg,
            device=dev,
        )
        unregularized = train_with_early_stopping(
            train_ds,
            val_ds,
            dropout_p=0.0,
            weight_decay=0.0,
            checkpoint_path=unreg_ckpt,
            config=cfg,
            device=dev,
        )
        return {
            "regularized": regularized,
            "unregularized": unregularized,
            "checkpoint_files_verified": reg_ckpt.is_file() and unreg_ckpt.is_file(),
        }

    if checkpoint_dir is not None:
        ablation = _run_ablation(Path(checkpoint_dir))
    else:
        with tempfile.TemporaryDirectory(prefix="sdc_t03_s05_") as tmp_dir:
            ablation = _run_ablation(Path(tmp_dir))

    return {
        "config": cfg.model_dump(),
        "device": str(dev),
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "overfit_single_batch": overfit_report,
        "regularized": ablation["regularized"],
        "unregularized": ablation["unregularized"],
        "checkpoint_files_verified": ablation["checkpoint_files_verified"],
    }


def plot_training_loop_diagnostics(
    report: dict[str, Any],
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Create a 3-panel diagnostic figure:
    1) Overfit-a-single-batch sanity collapse (< 0.05 threshold)
    2) Regularized train/val loss curve with SafeTensors best-checkpoint star
    3) Dropout + AdamW Weight Decay generalization gap ablation."""
    ov = report["overfit_single_batch"]
    reg = report["regularized"]
    unreg = report["unregularized"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), dpi=130)

    # Panel 1: Overfit-one-batch sanity collapse
    ax0 = axes[0]
    steps = list(range(1, len(ov["loss_curve"]) + 1))
    ax0.plot(steps, ov["loss_curve"], linewidth=2.0, color="#1f77b4", label="1-Batch Loss")
    ax0.axhline(0.05, color="#d62728", linestyle="--", linewidth=1.3, label="Sanity Gate (< 0.05)")
    ax0.set_title("1. Overfit-a-Single-Batch Sanity Test")
    ax0.set_xlabel("Optimization Step")
    ax0.set_ylabel("Cross-Entropy Loss")
    ax0.grid(True, alpha=0.3)
    ax0.legend(fontsize=8)

    # Panel 2: Regularized Train vs Val Loss with Best-Checkpoint Star
    ax1 = axes[1]
    ep_reg = list(range(1, len(reg["train_losses"]) + 1))
    ax1.plot(ep_reg, reg["train_losses"], linewidth=1.9, color="#1f77b4", label="Train Loss (Reg)")
    ax1.plot(ep_reg, reg["val_losses"], linewidth=1.9, color="#ff7f0e", label="Val Loss (Reg)")
    ax1.scatter(
        [reg["best_epoch"]],
        [reg["best_val_loss"]],
        marker="*",
        s=180,
        color="#2ca02c",
        zorder=5,
        label=f"Best SafeTensors Ckpt (ep {reg['best_epoch']})",
    )
    ax1.set_title("2. Train/Val Loss & Best Checkpoint Restore")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    # Panel 3: Dropout + Weight Decay Generalization Ablation
    ax2 = axes[2]
    ep_unreg = list(range(1, len(unreg["train_losses"]) + 1))
    gap_reg = [v - t for v, t in zip(reg["val_losses"], reg["train_losses"], strict=True)]
    gap_unreg = [v - t for v, t in zip(unreg["val_losses"], unreg["train_losses"], strict=True)]
    ax2.plot(ep_unreg, gap_unreg, linewidth=1.9, color="#d62728", linestyle="--", label="No Dropout / WD=0 Gap")
    ax2.plot(ep_reg, gap_reg, linewidth=2.0, color="#2ca02c", label=f"Dropout={reg['dropout_p']} / WD={reg['weight_decay']} Gap")
    ax2.axhline(0.0, color="#444444", linestyle=":", linewidth=1.0)
    ax2.set_title("3. Generalization Gap (Val - Train Loss)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Val Loss - Train Loss")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    if out_path is not None:
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_file, dpi=130, bbox_inches="tight")
    return fig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Station 05: Canonical PyTorch Training Loops & SafeTensors Checkpointing")
    parser.add_argument("--out", type=str, default=None, help="Optional PNG path for diagnostic plots.")
    args = parser.parse_args(argv)

    report = run_training_loops_lab()
    ov = report["overfit_single_batch"]
    reg = report["regularized"]
    unreg = report["unregularized"]

    print("=== 1. Mandatory Overfit-a-Single-Batch Sanity Test ===")
    print(f"  loss: {ov['initial_loss']:.4f} -> {ov['final_loss']:.4f} | acc={ov['final_acc']:.2%} | passed={ov['passed']}")

    print("\n=== 2. Early Stopping + SafeTensors Save/Restore & Generalization Ablation ===")
    for label, stats in (("Regularized (Drop+WD)", reg), ("Unregularized (0/0)  ", unreg)):
        print(
            f"  {label} | epochs={stats['epochs_ran']:2d} | best_ep={stats['best_epoch']:2d} | "
            f"restored_val_loss={stats['restored_val_loss']:.4f} | restored_val_acc={stats['restored_val_acc']:.2%} | "
            f"final_gen_gap={stats['final_generalization_gap']:+.4f} | exact_restore={stats['checkpoint_restored_exact']}"
        )

    if args.out is not None:
        fig = plot_training_loop_diagnostics(report, out_path=args.out)
        plt.close(fig)
        print(f"Saved diagnostic plot to {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
