"""Canonical PyTorch Trainer with AdamW, Warmup+Cosine LR, clip_grad_norm_, Overfit-One-Batch Gate,
Early Stopping with SafeTensors Save/Load, SHA-256 Manifest, and Pydantic v2 Benchmark Report."""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader

from .dataset import (
    DatasetBundle,
    build_dataloaders,
    make_nonlinear_rings_bundle,
    verify_no_radial_leakage,
)
from .models import (
    LinearBaseline,
    ReLUMLP,
    ResidualSiLUMLP,
    count_trainable_parameters,
)

torch.set_num_threads(1)


class BenchmarkConfig(BaseModel):
    """Validated benchmark hyperparameters."""

    model_config = ConfigDict(frozen=True)

    n_per_class: int = Field(default=160, ge=60, le=500)
    batch_size: int = Field(default=32, ge=8, le=128)
    epochs: int = Field(default=55, ge=20, le=150)
    warmup_epochs: int = Field(default=6, ge=2, le=20)
    patience: int = Field(default=12, ge=4, le=40)
    min_delta: float = Field(default=1e-4, ge=0.0, le=0.1)
    base_lr: float = Field(default=1.2e-2, gt=0.0, le=0.2)
    weight_decay: float = Field(default=1e-2, ge=0.0, le=0.5)
    dropout_p: float = Field(default=0.10, ge=0.0, lt=0.6)
    max_grad_norm: float = Field(default=1.5, gt=0.0, le=10.0)
    seed: int = Field(default=42, ge=0)


class OverfitSanityReport(BaseModel):
    """Mandatory overfit-one-batch sanity gate result."""

    model_config = ConfigDict(frozen=True)

    model_name: str
    initial_loss: float
    final_loss: float
    final_acc: float
    passed: bool


class CheckpointManifestEntry(BaseModel):
    """SafeTensors artifact metadata with cryptographic SHA-256 digest."""

    model_config = ConfigDict(frozen=True)

    model_name: str
    filename: str
    sha256: str = Field(min_length=64, max_length=64)
    size_bytes: int = Field(gt=0)
    logit_reload_exact: bool


class ModelBenchmarkEntry(BaseModel):
    """Unified evaluation metrics for one architecture."""

    model_config = ConfigDict(frozen=True)

    model_name: str
    num_params: int = Field(gt=0)
    epochs_ran: int = Field(ge=1)
    best_epoch: int = Field(ge=1)
    best_val_loss: float = Field(ge=0.0)
    best_val_acc: float = Field(ge=0.0, le=1.0)
    locked_test_loss: float = Field(ge=0.0)
    locked_test_acc: float = Field(ge=0.0, le=1.0)
    checkpoint: CheckpointManifestEntry


class NeuralBenchmarkReport(BaseModel):
    """Top-level Pydantic v2 capstone report."""

    model_config = ConfigDict(frozen=True)

    config: BenchmarkConfig
    device: str
    n_train: int
    n_val: int
    n_locked_test: int
    leakage_audit_passed: bool
    max_abs_corr_with_r_squared: float
    overfit_sanity: OverfitSanityReport
    results: list[ModelBenchmarkEntry]
    winner_by_val_loss: str


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest for a saved SafeTensors checkpoint file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


@torch.inference_mode()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> tuple[float, float]:
    """Strict model.eval() + torch.inference_mode() evaluation returning (mean_loss, accuracy)."""
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss_sum += float(F.cross_entropy(logits, yb, reduction="sum").item())
        correct += int((logits.argmax(dim=-1) == yb).sum().item())
        total += int(yb.shape[0])
    return loss_sum / max(1, total), correct / max(1, total)


def overfit_one_batch_check(
    train_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    in_dim: int = 4,
    num_classes: int = 3,
    steps: int = 120,
    lr: float = 2e-2,
    seed: int = 42,
    device: torch.device | None = None,
) -> OverfitSanityReport:
    """Mandatory pre-training gate: verify ResidualSiLUMLP collapses loss < 0.05 on 1 mini-batch."""
    dev = device or torch.device("cpu")
    torch.manual_seed(seed)
    xb, yb = next(iter(train_loader))
    xb, yb = xb.to(dev), yb.to(dev)

    model = ResidualSiLUMLP(in_dim=in_dim, hidden_dim=34, num_classes=num_classes, dropout_p=0.0).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)

    initial_loss = 0.0
    model.train()
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = F.cross_entropy(logits, yb)
        if step == 0:
            initial_loss = float(loss.item())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()

    model.eval()
    with torch.inference_mode():
        final_logits = model(xb)
        final_loss = float(F.cross_entropy(final_logits, yb).item())
        final_acc = float((final_logits.argmax(dim=-1) == yb).float().mean().item())

    return OverfitSanityReport(
        model_name="ResidualSiLUMLP",
        initial_loss=initial_loss,
        final_loss=final_loss,
        final_acc=final_acc,
        passed=(final_loss < 0.05 and final_acc >= 0.99),
    )


def verify_checkpoint_logit_parity(
    model_factory: type[nn.Module],
    model_kwargs: dict[str, int | float],
    checkpoint_path: Path,
    reference_logits: torch.Tensor,
    probe_x: torch.Tensor,
    device: torch.device,
) -> bool:
    """Instantiate a fresh model, load SafeTensors weights from disk, and verify exact logit parity."""
    fresh = model_factory(**model_kwargs).to(device)
    state = load_file(str(checkpoint_path), device=str(device))
    fresh.load_state_dict(state)
    fresh.eval()
    with torch.inference_mode():
        reloaded_logits = fresh(probe_x.to(device))
    return bool(torch.allclose(reloaded_logits, reference_logits, atol=1e-6, rtol=1e-5))


def _train_single_architecture(
    model_name: str,
    model_cls: type[nn.Module],
    model_kwargs: dict[str, int | float],
    bundle: DatasetBundle,
    checkpoint_dir: Path,
    config: BenchmarkConfig,
    device: torch.device,
) -> ModelBenchmarkEntry:
    """Train one architecture with AdamW + Warmup/Cosine LR + clip_grad_norm_ + Early Stopping,
    save best weights via SafeTensors + SHA-256 manifest, and evaluate on locked test."""
    torch.manual_seed(config.seed)
    model = model_cls(**model_kwargs).to(device)
    train_loader, val_loader, test_loader = build_dataloaders(bundle, batch_size=config.batch_size, seed=config.seed + 7)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.base_lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[
            torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=0.1,
                end_factor=1.0,
                total_iters=config.warmup_epochs,
            ),
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max(1, config.epochs - config.warmup_epochs),
                eta_min=config.base_lr * 0.05,
            ),
        ],
        milestones=[config.warmup_epochs],
    )

    ckpt_path = checkpoint_dir / f"{model_name.lower()}_best.safetensors"
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 1
    epochs_ran = 0
    wait = 0

    for epoch in range(1, config.epochs + 1):
        epochs_ran = epoch
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.max_grad_norm)
            optimizer.step()
        scheduler.step()

        va_loss, va_acc = evaluate_loader(model, val_loader, device)
        if va_loss < best_val_loss - config.min_delta:
            best_val_loss = va_loss
            best_val_acc = va_acc
            best_epoch = epoch
            wait = 0
            state_cpu = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
            save_file(state_cpu, str(ckpt_path))
        else:
            wait += 1
            if wait >= config.patience:
                break

    # Restore best SafeTensors checkpoint BEFORE touching locked_test!
    best_state = load_file(str(ckpt_path), device=str(device))
    model.load_state_dict(best_state)
    model.eval()

    # Exact logit reload parity check against a freshly constructed model instance
    probe_x = bundle.locked_test.features[:16]
    with torch.inference_mode():
        ref_logits = model(probe_x.to(device))
    logit_exact = verify_checkpoint_logit_parity(model_cls, model_kwargs, ckpt_path, ref_logits, probe_x, device)

    # Final locked-test evaluation
    test_loss, test_acc = evaluate_loader(model, test_loader, device)
    manifest = CheckpointManifestEntry(
        model_name=model_name,
        filename=ckpt_path.name,
        sha256=compute_file_sha256(ckpt_path),
        size_bytes=ckpt_path.stat().st_size,
        logit_reload_exact=logit_exact,
    )

    return ModelBenchmarkEntry(
        model_name=model_name,
        num_params=count_trainable_parameters(model),
        epochs_ran=epochs_ran,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        best_val_acc=best_val_acc,
        locked_test_loss=test_loss,
        locked_test_acc=test_acc,
        checkpoint=manifest,
    )


def run_neural_benchmark(
    config: BenchmarkConfig | None = None,
    checkpoint_dir: str | Path | None = None,
    device: torch.device | None = None,
) -> NeuralBenchmarkReport:
    """Execute the full Level 1 Capstone benchmark and return a validated NeuralBenchmarkReport."""
    cfg = config or BenchmarkConfig()
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bundle = make_nonlinear_rings_bundle(n_per_class=cfg.n_per_class, seed=cfg.seed)
    leakage_audit = verify_no_radial_leakage(bundle.train.features, bundle.feature_names)
    if not leakage_audit["leakage_free"]:
        raise RuntimeError(f"Radial feature leakage detected: {leakage_audit}")

    train_loader, _, _ = build_dataloaders(bundle, batch_size=cfg.batch_size, seed=cfg.seed)
    overfit_report = overfit_one_batch_check(
        train_loader,
        in_dim=bundle.train.features.shape[1],
        num_classes=3,
        seed=cfg.seed,
        device=dev,
    )
    if not overfit_report.passed:
        raise RuntimeError(f"Mandatory overfit-one-batch gate failed: {overfit_report}")

    specs: list[tuple[str, type[nn.Module], dict[str, int | float]]] = [
        ("LinearBaseline", LinearBaseline, {"in_dim": 4, "num_classes": 3}),
        ("ReLUMLP", ReLUMLP, {"in_dim": 4, "hidden_dim": 48, "num_classes": 3, "dropout_p": cfg.dropout_p}),
        ("ResidualSiLUMLP", ResidualSiLUMLP, {"in_dim": 4, "hidden_dim": 34, "num_classes": 3, "dropout_p": cfg.dropout_p}),
    ]

    def _run_all(root_dir: Path) -> list[ModelBenchmarkEntry]:
        root_dir.mkdir(parents=True, exist_ok=True)
        return [
            _train_single_architecture(name, cls, kwargs, bundle, root_dir, cfg, dev)
            for name, cls, kwargs in specs
        ]

    if checkpoint_dir is not None:
        entries = _run_all(Path(checkpoint_dir))
    else:
        with tempfile.TemporaryDirectory(prefix="sdc_t03_p1_") as tmp_dir:
            entries = _run_all(Path(tmp_dir))

    winner = min(entries, key=lambda e: e.best_val_loss).model_name

    return NeuralBenchmarkReport(
        config=cfg,
        device=str(dev),
        n_train=len(bundle.train),
        n_val=len(bundle.val),
        n_locked_test=len(bundle.locked_test),
        leakage_audit_passed=bool(leakage_audit["leakage_free"]),
        max_abs_corr_with_r_squared=float(leakage_audit["max_abs_corr_with_r_squared"]),
        overfit_sanity=overfit_report,
        results=entries,
        winner_by_val_loss=winner,
    )
