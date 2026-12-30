"""Pretraining, SafeTensors checkpointing, Two-Stage Transfer Learning, BF16 Autocast & ONNX Runtime Parity."""

from __future__ import annotations

import contextlib
import hashlib
import io
import logging
import tempfile
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import onnxscript
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader

from .backbones import TransferModel, build_transfer_model
from .dataset import make_domain_loaders

torch.set_num_threads(1)

ARCHITECTURES: tuple[str, ...] = ("conv1d_residual", "gru_packed", "rope_attention")


class TransferBenchmarkConfig(BaseModel):
    """Configuration for Track 03 Level 2 Capstone Transfer Benchmark."""

    model_config = ConfigDict(frozen=True)

    source_train: int = Field(default=160, ge=60)
    target_train: int = Field(default=15, ge=9)
    target_val: int = Field(default=75, ge=30)
    batch_size: int = Field(default=8, ge=4)
    pretrain_epochs: int = Field(default=12, ge=4)
    adapt_epochs: int = Field(default=18, ge=8)
    warmup_epochs: int = Field(default=6, ge=2)
    lr_backbone: float = Field(default=2e-4, gt=0.0)
    lr_head: float = Field(default=2e-3, gt=0.0)
    max_grad_norm: float = Field(default=1.5, gt=0.0)
    seed: int = 42


class StrategyMetrics(BaseModel):
    """Per-strategy adaptation telemetry."""

    model_config = ConfigDict(frozen=True)

    strategy: str
    val_acc: float
    val_loss: float
    backbone_weight_drift: float
    head_weight_drift: float
    mean_grad_norm: float
    trainable_params: int


class BackboneTransferSummary(BaseModel):
    """Per-backbone transfer summary across Scratch, Stage 1 Frozen Probe, and Stage 2 Diff-LR Fine-Tuning."""

    model_config = ConfigDict(frozen=True)

    arch_name: str
    backbone_params: int
    source_pretrain_acc: float
    pretrained_sha256: str
    scratch: StrategyMetrics
    frozen_linear_probe: StrategyMetrics
    differential_lr_finetune: StrategyMetrics


class TransferBenchmarkReport(BaseModel):
    """Complete Pydantic v2 report for Level 2 Capstone."""

    model_config = ConfigDict(frozen=True)

    seed: int
    param_budget_spread_ratio: float
    winner_arch: str
    winner_strategy: str
    winner_val_acc: float
    amp_bf16_max_diff: float
    winner_safetensors_sha256: str
    onnx_runtime_max_abs_diff: float
    onnx_bytes: int
    backbones: dict[str, BackboneTransferSummary]


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _snapshot(module: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in module.named_parameters()}


def _max_drift(module: nn.Module, snap: dict[str, torch.Tensor]) -> float:
    return max(float((v.detach() - snap[k]).abs().max().item()) for k, v in module.named_parameters())


def _evaluate(model: TransferModel, loader: DataLoader[Any], device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_n = 0
    with torch.no_grad():
        for x, lengths, pad_mask, y in loader:
            x, lengths, pad_mask, y = x.to(device), lengths.to(device), pad_mask.to(device), y.to(device)
            logits = model(x, lengths=lengths, pad_mask=pad_mask)
            loss = F.cross_entropy(logits, y, reduction="sum")
            total_loss += float(loss.item())
            total_correct += int((logits.argmax(dim=-1) == y).sum().item())
            total_n += int(y.shape[0])
    return total_correct / max(total_n, 1), total_loss / max(total_n, 1)


def _pretrain_backbone(
    arch_name: str,
    src_loader: DataLoader[Any],
    config: TransferBenchmarkConfig,
    ckpt_path: Path,
    device: torch.device,
) -> tuple[float, str]:
    _set_seed(config.seed)
    model = build_transfer_model(arch_name, num_classes=4).to(device)
    lr = 8e-3 if arch_name != "conv1d_residual" else 6e-3
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)

    model.train()
    for _ in range(config.pretrain_epochs):
        for x, lengths, pad_mask, y in src_loader:
            x, lengths, pad_mask, y = x.to(device), lengths.to(device), pad_mask.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x, lengths=lengths, pad_mask=pad_mask), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.max_grad_norm)
            opt.step()

    src_acc, _ = _evaluate(model, src_loader, device)
    state_cpu = {k: v.detach().cpu().contiguous() for k, v in model.backbone.state_dict().items()}
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(state_cpu, str(ckpt_path))
    return src_acc, _sha256(ckpt_path)


def _adapt_strategy(
    arch_name: str,
    strategy: str,
    pretrained_ckpt: Path,
    train_loader: DataLoader[Any],
    val_loader: DataLoader[Any],
    config: TransferBenchmarkConfig,
    device: torch.device,
) -> tuple[TransferModel, StrategyMetrics]:
    _set_seed(config.seed + 19)
    model = build_transfer_model(arch_name, num_classes=3).to(device)

    if strategy != "scratch":
        model.backbone.load_state_dict(load_file(str(pretrained_ckpt), device=str(device)))

    bb_snap = _snapshot(model.backbone)
    head_snap = _snapshot(model.head)

    if strategy == "scratch":
        opt = torch.optim.AdamW(model.parameters(), lr=config.lr_head, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.3, total_iters=max(config.warmup_epochs, 1))
    elif strategy in ("frozen_linear_probe", "differential_lr_finetune"):
        model.freeze_backbone()
        opt = torch.optim.AdamW(model.head.parameters(), lr=config.lr_head * 5.0, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.5, total_iters=3)
    else:
        raise ValueError(f"Unknown strategy: {strategy!r}")

    grad_norms: list[float] = []
    for epoch in range(config.adapt_epochs):
        if strategy == "differential_lr_finetune" and epoch == config.warmup_epochs:
            model.unfreeze_upper_backbone()
            bb_params = [p for p in model.backbone.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(
                [
                    {"params": bb_params, "lr": config.lr_backbone, "weight_decay": 1e-2},
                    {"params": list(model.head.parameters()), "lr": config.lr_head, "weight_decay": 1e-3},
                ]
            )
            sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.4, total_iters=3)

        model.train()
        if strategy in ("frozen_linear_probe", "differential_lr_finetune"):
            model.set_backbone_bn_eval()

        for x, lengths, pad_mask, y in train_loader:
            x, lengths, pad_mask, y = x.to(device), lengths.to(device), pad_mask.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x, lengths=lengths, pad_mask=pad_mask), y)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.max_grad_norm).item())
            grad_norms.append(gn)
            opt.step()
        sched.step()

    val_acc, val_loss = _evaluate(model, val_loader, device)
    metrics = StrategyMetrics(
        strategy=strategy,
        val_acc=val_acc,
        val_loss=val_loss,
        backbone_weight_drift=_max_drift(model.backbone, bb_snap),
        head_weight_drift=_max_drift(model.head, head_snap),
        mean_grad_norm=float(np.mean(grad_norms)) if grad_norms else 0.0,
        trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
    )
    return model, metrics


class _ONNXStaticWrapper(nn.Module):
    """Static-input wrapper for clean ONNX Runtime export verification."""

    def __init__(self, model: TransferModel) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def _export_and_verify_onnx(model: TransferModel, sample_x: torch.Tensor, onnx_path: Path) -> tuple[float, int]:
    wrapper = _ONNXStaticWrapper(model.eval().cpu()).eval()
    x_cpu = sample_x.detach().cpu()
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    assert onnxscript.__version__
    logging.getLogger("torch.onnx").setLevel(logging.ERROR)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        torch.onnx.export(
            wrapper,
            (x_cpu,),
            str(onnx_path),
            input_names=["signal"],
            output_names=["logits"],
            dynamo=True,
            external_data=False,
        )

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_logits = session.run(None, {"signal": x_cpu.numpy()})[0]
    with torch.no_grad():
        pt_logits = wrapper(x_cpu).numpy()
    max_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    return max_diff, int(onnx_path.stat().st_size)


def run_transfer_benchmark(
    config: TransferBenchmarkConfig | None = None,
    artifacts_dir: Path | None = None,
    device: torch.device | None = None,
) -> TransferBenchmarkReport:
    """Run complete 3-backbone x 3-strategy PyTorch transfer benchmark with SafeTensors, BF16, and ONNX parity."""
    cfg = config or TransferBenchmarkConfig()
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    temp_ctx: tempfile.TemporaryDirectory[str] | None = None
    if artifacts_dir is None:
        temp_ctx = tempfile.TemporaryDirectory(prefix="sdc_t03_p2_")
        root = Path(temp_ctx.name)
    else:
        root = artifacts_dir
        root.mkdir(parents=True, exist_ok=True)

    try:
        loaders = make_domain_loaders(
            source_train=cfg.source_train,
            target_train=cfg.target_train,
            target_val=cfg.target_val,
            batch_size=cfg.batch_size,
            seed=cfg.seed,
        )

        summaries: dict[str, BackboneTransferSummary] = {}
        param_counts: list[int] = []
        best_model: TransferModel | None = None
        best_key = ("", "", -1.0)

        for arch in ARCHITECTURES:
            pre_ckpt = root / f"{arch}_pretrained_backbone.safetensors"
            src_acc, pre_sha = _pretrain_backbone(arch, loaders["source_train"], cfg, pre_ckpt, dev)

            _, scratch_m = _adapt_strategy(
                arch, "scratch", pre_ckpt, loaders["target_train"], loaders["target_val"], cfg, dev
            )
            frozen_model, frozen_m = _adapt_strategy(
                arch, "frozen_linear_probe", pre_ckpt, loaders["target_train"], loaders["target_val"], cfg, dev
            )
            diff_model, diff_m = _adapt_strategy(
                arch, "differential_lr_finetune", pre_ckpt, loaders["target_train"], loaders["target_val"], cfg, dev
            )

            bb_params = diff_model.backbone_param_count()
            param_counts.append(bb_params)
            summaries[arch] = BackboneTransferSummary(
                arch_name=arch,
                backbone_params=bb_params,
                source_pretrain_acc=src_acc,
                pretrained_sha256=pre_sha,
                scratch=scratch_m,
                frozen_linear_probe=frozen_m,
                differential_lr_finetune=diff_m,
            )

            # Prefer differential_lr_finetune when tied or higher for export testing
            for strat_name, mdl, metr in (
                ("differential_lr_finetune", diff_model, diff_m),
                ("frozen_linear_probe", frozen_model, frozen_m),
            ):
                if metr.val_acc > best_key[2]:
                    best_key = (arch, strat_name, metr.val_acc)
                    best_model = mdl

        assert best_model is not None
        spread_ratio = (max(param_counts) - min(param_counts)) / max(min(param_counts), 1)

        # Save winner safely via SafeTensors
        winner_ckpt = root / f"winner_{best_key[0]}.safetensors"
        save_file({k: v.detach().cpu().contiguous() for k, v in best_model.state_dict().items()}, str(winner_ckpt))
        winner_sha = _sha256(winner_ckpt)

        # Exercise torch.amp.autocast(cpu, bfloat16) & ONNX Runtime export parity
        sample_x = torch.randn(8, 4, 28)
        best_cpu = best_model.eval().cpu()
        with torch.no_grad():
            fp32_out = best_cpu(sample_x)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
                    bf16_out = best_cpu(sample_x)
            bf16_diff = float((fp32_out - bf16_out.float()).abs().max().item())

        onnx_diff, onnx_bytes = _export_and_verify_onnx(best_cpu, sample_x, root / f"winner_{best_key[0]}.onnx")

        return TransferBenchmarkReport(
            seed=cfg.seed,
            param_budget_spread_ratio=spread_ratio,
            winner_arch=best_key[0],
            winner_strategy=best_key[1],
            winner_val_acc=best_key[2],
            amp_bf16_max_diff=bf16_diff,
            winner_safetensors_sha256=winner_sha,
            onnx_runtime_max_abs_diff=onnx_diff,
            onnx_bytes=onnx_bytes,
            backbones=summaries,
        )
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()
