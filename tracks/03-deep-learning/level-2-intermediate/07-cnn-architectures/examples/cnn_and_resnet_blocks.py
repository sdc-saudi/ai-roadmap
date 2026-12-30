#!/usr/bin/env python3
"""Station 07 Lab: Exact Receptive Field Calculator Verified via PyTorch Autograd Support,
Depthwise-Separable vs Standard Conv2d Parameter/MAC Reduction Analysis, and Multi-Channel
16x16 Spatial-Motif Classification comparing PlainCNN, ResNetPreAct, ConvNeXt, and FlatMLP."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from torch.utils.data import DataLoader, Dataset

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

torch.set_num_threads(1)


class ConvLayerSpec(BaseModel):
    """Validated specification of one 2D convolutional layer for receptive-field analysis."""

    model_config = ConfigDict(frozen=True)

    kernel_size: int = Field(ge=1, le=15)
    stride: int = Field(default=1, ge=1, le=4)
    dilation: int = Field(default=1, ge=1, le=8)
    padding: int = Field(default=0, ge=0, le=16)


class CNNLabConfig(BaseModel):
    """Validated configuration for Station 07 CNN architectures lab."""

    model_config = ConfigDict(frozen=True)

    image_size: int = Field(default=16, ge=12, le=32)
    in_channels: int = Field(default=3, ge=2, le=8)
    num_classes: int = Field(default=3, ge=2, le=10)
    hidden_channels: int = Field(default=12, ge=8, le=64)
    n_train: int = Field(default=96, ge=48, le=480)
    n_val: int = Field(default=48, ge=24, le=240)
    batch_size: int = Field(default=16, ge=8, le=64)
    epochs: int = Field(default=10, ge=6, le=60)
    lr: float = Field(default=1.0e-2, gt=0.0, le=0.1)
    seed: int = Field(default=42, ge=0)


def compute_conv2d_output_size(size: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1) -> int:
    """Exact 2D convolution output dimension: floor((H + 2P - d*(K - 1) - 1) / S) + 1."""
    return (size + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1


def compute_receptive_field(layers: list[ConvLayerSpec]) -> dict[str, Any]:
    """Exact analytical receptive-field recurrence:
    r_l = r_{l-1} + (k_l - 1) * d_l * j_{l-1},  j_l = j_{l-1} * s_l,  with r_0 = 1, j_0 = 1."""
    r = 1
    j = 1
    history: list[dict[str, int]] = []
    for idx, spec in enumerate(layers, start=1):
        r = r + (spec.kernel_size - 1) * spec.dilation * j
        j = j * spec.stride
        history.append({"layer": idx, "receptive_field": r, "effective_stride": j})
    return {
        "receptive_field": r,
        "effective_stride": j,
        "per_layer": history,
    }


def measure_empirical_receptive_field(
    layers: list[ConvLayerSpec],
    input_size: int = 23,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Empirically verify theoretical receptive field via PyTorch autograd gradient support:
    compute nonzero |d(y_center)/dx| footprint of a positive-weight Conv2d stack."""
    dev = device or torch.device("cpu")
    modules: list[nn.Module] = []
    for spec in layers:
        conv = nn.Conv2d(
            in_channels=1,
            out_channels=1,
            kernel_size=spec.kernel_size,
            stride=spec.stride,
            padding=spec.padding,
            dilation=spec.dilation,
            bias=False,
        ).to(dev)
        # Positive constant weights eliminate accidental cancellation so exact support is revealed
        with torch.no_grad():
            conv.weight.fill_(1.0 / (spec.kernel_size * spec.kernel_size))
        modules.append(conv)
    stack = nn.Sequential(*modules)

    x = torch.zeros(1, 1, input_size, input_size, device=dev, requires_grad=True)
    y = stack(x)
    cy, cx = y.shape[2] // 2, y.shape[3] // 2
    y[0, 0, cy, cx].backward()

    assert x.grad is not None
    grad_map = x.grad[0, 0].detach().abs().cpu().numpy()
    nz_y, nz_x = np.where(grad_map > 1e-12)
    emp_h = int(nz_y.max() - nz_y.min() + 1)
    emp_w = int(nz_x.max() - nz_x.min() + 1)
    theory = compute_receptive_field(layers)

    return {
        "theoretical_rf": int(theory["receptive_field"]),
        "effective_stride": int(theory["effective_stride"]),
        "empirical_rf_h": emp_h,
        "empirical_rf_w": emp_w,
        "output_shape": [int(y.shape[2]), int(y.shape[3])],
        "exact_match": emp_h == theory["receptive_field"] and emp_w == theory["receptive_field"],
        "grad_heatmap": grad_map.tolist(),
    }


class DepthwiseSeparableConv2d(nn.Module):
    """Depthwise Conv2d (groups=in_channels) followed by 1x1 Pointwise Conv2d."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int | None = None) -> None:
        super().__init__()
        pad = kernel_size // 2 if padding is None else padding
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=pad,
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


def benchmark_depthwise_separable(
    in_channels: int = 32,
    out_channels: int = 64,
    spatial_size: int = 16,
    kernel_sizes: tuple[int, ...] = (3, 5, 7),
) -> list[dict[str, float | int | bool]]:
    """Verify exact parameter & MAC reduction ratio (1/C_out + 1/k^2) of Depthwise-Separable vs Standard Conv2d."""
    rows: list[dict[str, float | int | bool]] = []
    for k in kernel_sizes:
        std_conv = nn.Conv2d(in_channels, out_channels, kernel_size=k, padding=k // 2, bias=False)
        dw_sep = DepthwiseSeparableConv2d(in_channels, out_channels, kernel_size=k, padding=k // 2)

        std_params = sum(p.numel() for p in std_conv.parameters())
        dw_params = sum(p.numel() for p in dw_sep.parameters())

        # MACs for stride=1 same-padded Conv2d on (H, W)
        hw = spatial_size * spatial_size
        std_macs = hw * in_channels * out_channels * k * k
        dw_macs = hw * (in_channels * k * k + in_channels * out_channels)

        param_ratio = dw_params / std_params
        mac_ratio = dw_macs / std_macs
        theoretical_ratio = (1.0 / out_channels) + (1.0 / (k * k))

        rows.append(
            {
                "kernel_size": k,
                "std_params": int(std_params),
                "dw_sep_params": int(dw_params),
                "std_macs": int(std_macs),
                "dw_sep_macs": int(dw_macs),
                "param_ratio": float(param_ratio),
                "mac_ratio": float(mac_ratio),
                "theoretical_ratio": float(theoretical_ratio),
                "exact_formula_match": abs(param_ratio - theoretical_ratio) < 1e-6 and abs(mac_ratio - theoretical_ratio) < 1e-6,
            }
        )
    return rows


class SpatialMotifDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Multi-channel 16x16 synthetic spatial-motif classification dataset with random spatial translations."""

    def __init__(self, images: torch.Tensor, labels: torch.Tensor) -> None:
        self.images = images.float()
        self.labels = labels.long()

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.images[idx], self.labels[idx]


def make_spatial_motif_splits(
    n_train: int = 144,
    n_val: int = 72,
    image_size: int = 16,
    in_channels: int = 3,
    seed: int = 42,
) -> tuple[SpatialMotifDataset, SpatialMotifDataset]:
    """Generate 3-class multi-channel 16x16 images with 5x5 motifs placed at random spatial locations.
    All 3 classes share identical channel-wise mean energy so a bag-of-averages or flattened MLP
    fails without translation-equivariant spatial filters!"""
    rng = np.random.default_rng(seed)

    # 3 distinct 5x5 spatial patterns with matched total intensity (equal sum per channel!)
    m0 = np.zeros((5, 5), dtype=np.float32)
    m0[:, 2] = 1.0  # Vertical bar (5 active pixels)
    m0[2, 1] = 1.0
    m0[2, 3] = 1.0  # Plus-shaped vertical motif (7 active)

    m1 = np.zeros((5, 5), dtype=np.float32)
    for i in range(5):
        m1[i, i] = 1.0  # Main diagonal (5 active)
    m1[0, 4] = 1.0
    m1[4, 0] = 1.0  # Corners (7 active)

    m2 = np.zeros((5, 5), dtype=np.float32)
    m2[0, 1:4] = 1.0
    m2[4, 1:4] = 1.0
    m2[2, 0] = 1.0  # Split horizontal top/bottom frame (7 active)

    motifs = [m0, m1, m2]

    def _build(n_samples: int, split_offset: int) -> tuple[torch.Tensor, torch.Tensor]:
        imgs = rng.normal(0.0, 0.25, size=(n_samples, in_channels, image_size, image_size)).astype(np.float32)
        labels = np.array([(i + split_offset) % 3 for i in range(n_samples)], dtype=np.int64)
        rng.shuffle(labels)

        margin = image_size - 5
        for i in range(n_samples):
            cls = int(labels[i])
            y0 = int(rng.integers(0, margin + 1))
            x0 = int(rng.integers(0, margin + 1))
            pat = motifs[cls] * 2.2
            # Inject the same spatial pattern across all channels with balanced signs so channel means alone cannot separate classes
            imgs[i, 0, y0 : y0 + 5, x0 : x0 + 5] += pat
            imgs[i, 1, y0 : y0 + 5, x0 : x0 + 5] -= 0.7 * pat
            imgs[i, 2, y0 : y0 + 5, x0 : x0 + 5] += 0.8 * np.rot90(pat, k=1)
        return torch.tensor(imgs, dtype=torch.float32), torch.tensor(labels, dtype=torch.long)

    tr_x, tr_y = _build(n_train, split_offset=0)
    va_x, va_y = _build(n_val, split_offset=1)
    return SpatialMotifDataset(tr_x, tr_y), SpatialMotifDataset(va_x, va_y)


class ResNetPreActBlock(nn.Module):
    """Pre-activation residual block: GroupNorm -> GELU -> Conv3x3 -> GroupNorm -> GELU -> Conv3x3 + skip."""

    def __init__(self, channels: int, groups: int = 4) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.gelu(self.norm1(x)))
        h = self.conv2(F.gelu(self.norm2(h)))
        return x + h


class ConvNeXtBlock(nn.Module):
    """Modern ConvNeXt block: 7x7 depthwise Conv2d -> LayerNorm -> 4x inverted bottleneck GELU -> residual skip."""

    def __init__(self, channels: int, expansion: int = 4) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(channels, channels, kernel_size=7, padding=3, groups=channels)
        self.norm = nn.LayerNorm(channels)
        self.pwconv1 = nn.Linear(channels, channels * expansion)
        self.pwconv2 = nn.Linear(channels * expansion, channels)
        self.gamma = nn.Parameter(1e-2 * torch.ones(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.dwconv(x)
        h = h.permute(0, 2, 3, 1)  # (B, H, W, C) for channels-last LayerNorm + MLP
        h = self.norm(h)
        h = self.pwconv2(F.gelu(self.pwconv1(h)))
        h = h * self.gamma
        h = h.permute(0, 3, 1, 2)  # Back to (B, C, H, W)
        return residual + h


class PlainCNN(nn.Module):
    """Multi-channel plain CNN without residual skips."""

    def __init__(self, in_channels: int = 3, hidden_channels: int = 16, num_classes: int = 3) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, hidden_channels),
            nn.GELU(),
        )
        self.head = nn.Linear(hidden_channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        pooled = feat.amax(dim=(2, 3))
        return self.head(pooled)


class ResNetPreActNet(nn.Module):
    """Multi-channel CNN built from pre-activation ResNet blocks."""

    def __init__(self, in_channels: int = 3, hidden_channels: int = 16, num_classes: int = 3) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            ResNetPreActBlock(hidden_channels, groups=4),
            ResNetPreActBlock(hidden_channels, groups=4),
            nn.GroupNorm(4, hidden_channels),
            nn.GELU(),
        )
        self.head = nn.Linear(hidden_channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        pooled = feat.amax(dim=(2, 3))
        return self.head(pooled)


class ConvNeXtNet(nn.Module):
    """Multi-channel CNN built from 7x7 depthwise ConvNeXt blocks."""

    def __init__(self, in_channels: int = 3, hidden_channels: int = 16, num_classes: int = 3) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            ConvNeXtBlock(hidden_channels, expansion=4),
            ConvNeXtBlock(hidden_channels, expansion=4),
            nn.GroupNorm(4, hidden_channels),
            nn.GELU(),
        )
        self.head = nn.Linear(hidden_channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        pooled = feat.amax(dim=(2, 3))
        return self.head(pooled)


class FlatMLPBaseline(nn.Module):
    """Parameter-matched flattened MLP baseline lacking spatial translation equivariance."""

    def __init__(self, in_channels: int = 3, image_size: int = 16, hidden_dim: int = 12, num_classes: int = 3) -> None:
        super().__init__()
        flat_dim = in_channels * image_size * image_size
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def measure_translation_equivariance(
    model: nn.Module,
    image_size: int = 16,
    in_channels: int = 3,
    shift: tuple[int, int] = (3, 4),
    seed: int = 42,
    device: torch.device | None = None,
) -> float:
    """Measure translation invariance of logits on a centered isolated motif shifted by (dy, dx).
    Lower L1 logit discrepancy indicates stronger translation equivariance/invariance."""
    dev = device or torch.device("cpu")
    torch.manual_seed(seed)
    x = torch.zeros(4, in_channels, image_size, image_size, device=dev)
    # Place a localized 3x3 motif in the interior so shifting by (3, 4) avoids boundary clipping
    x[:, :, 4:7, 4:7] = torch.randn(4, in_channels, 3, 3, device=dev)
    x_shifted = torch.roll(x, shifts=shift, dims=(2, 3))

    model.eval()
    with torch.inference_mode():
        y_orig = model(x)
        y_shift = model(x_shifted)
    return float((y_orig - y_shift).abs().mean().item())


def _train_and_eval_model(
    model: nn.Module,
    train_ds: SpatialMotifDataset,
    val_ds: SpatialMotifDataset,
    config: CNNLabConfig,
    device: torch.device,
) -> dict[str, Any]:
    model = model.to(device)
    gen = torch.Generator().manual_seed(config.seed + 17)
    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, generator=gen)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=1e-2)
    train_losses: list[float] = []
    val_losses: list[float] = []
    val_accs: list[float] = []

    for _ in range(config.epochs):
        model.train()
        tr_sum, tr_n = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            optimizer.step()
            tr_sum += float(loss.item()) * yb.shape[0]
            tr_n += int(yb.shape[0])

        model.eval()
        va_sum, va_corr, va_n = 0.0, 0, 0
        with torch.inference_mode():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                va_sum += float(F.cross_entropy(logits, yb, reduction="sum").item())
                va_corr += int((logits.argmax(dim=-1) == yb).sum().item())
                va_n += int(yb.shape[0])

        train_losses.append(tr_sum / max(1, tr_n))
        val_losses.append(va_sum / max(1, va_n))
        val_accs.append(va_corr / max(1, va_n))

    equiv_err = measure_translation_equivariance(
        model,
        image_size=config.image_size,
        in_channels=config.in_channels,
        seed=config.seed,
        device=device,
    )
    return {
        "num_params": int(sum(p.numel() for p in model.parameters())),
        "train_losses": train_losses,
        "val_losses": val_losses,
        "val_accs": val_accs,
        "final_val_loss": val_losses[-1],
        "best_val_acc": max(val_accs),
        "final_val_acc": val_accs[-1],
        "translation_invariance_err": equiv_err,
    }


def run_cnn_architectures_lab(
    config: CNNLabConfig | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run full Station 07 lab: autograd receptive field verification, depthwise-separable FLOP/param
    analysis, and PlainCNN / ResNetPreAct / ConvNeXt / FlatMLP training & translation equivariance benchmark."""
    cfg = config or CNNLabConfig()
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Exact receptive field verified via PyTorch autograd support
    strided_specs = [
        ConvLayerSpec(kernel_size=3, stride=1, dilation=1, padding=1),
        ConvLayerSpec(kernel_size=3, stride=2, dilation=1, padding=1),
        ConvLayerSpec(kernel_size=3, stride=1, dilation=1, padding=1),
    ]
    dilated_specs = [
        ConvLayerSpec(kernel_size=3, stride=1, dilation=1, padding=1),
        ConvLayerSpec(kernel_size=3, stride=1, dilation=2, padding=2),
        ConvLayerSpec(kernel_size=3, stride=1, dilation=4, padding=4),
    ]
    rf_strided = measure_empirical_receptive_field(strided_specs, input_size=21, device=dev)
    rf_dilated = measure_empirical_receptive_field(dilated_specs, input_size=21, device=dev)

    # 2. Depthwise-Separable vs Standard Conv2d parameter & MAC reduction
    dw_bench = benchmark_depthwise_separable(in_channels=32, out_channels=64, spatial_size=cfg.image_size)

    # 3. Multi-channel 16x16 spatial-motif classification & translation equivariance
    train_ds, val_ds = make_spatial_motif_splits(
        n_train=cfg.n_train,
        n_val=cfg.n_val,
        image_size=cfg.image_size,
        in_channels=cfg.in_channels,
        seed=cfg.seed,
    )

    models_report: dict[str, dict[str, Any]] = {}
    builders = (
        ("plain_cnn", lambda: PlainCNN(cfg.in_channels, cfg.hidden_channels, cfg.num_classes)),
        ("resnet_preact", lambda: ResNetPreActNet(cfg.in_channels, cfg.hidden_channels, cfg.num_classes)),
        ("convnext", lambda: ConvNeXtNet(cfg.in_channels, cfg.hidden_channels, cfg.num_classes)),
        ("flat_mlp", lambda: FlatMLPBaseline(cfg.in_channels, cfg.image_size, hidden_dim=12, num_classes=cfg.num_classes)),
    )
    for name, builder in builders:
        torch.manual_seed(cfg.seed + 55)
        models_report[name] = _train_and_eval_model(builder(), train_ds, val_ds, cfg, dev)

    return {
        "config": cfg.model_dump(),
        "device": str(dev),
        "receptive_field": {
            "strided_stack": rf_strided,
            "dilated_stack": rf_dilated,
        },
        "depthwise_separable": dw_bench,
        "models": models_report,
    }


def plot_cnn_diagnostics(report: dict[str, Any], out_path: str | Path | None = None) -> plt.Figure:
    """Create a 3-panel diagnostic figure:
    1) Empirical PyTorch autograd receptive-field support heatmap (dilated 3x3 stack -> 15x15)
    2) Depthwise-Separable vs Standard Conv2d parameter & MAC reduction across k=3, 5, 7
    3) Validation accuracy curves: PlainCNN vs ResNetPreAct vs ConvNeXt vs FlatMLP."""
    rf_d = report["receptive_field"]["dilated_stack"]
    dw_rows = report["depthwise_separable"]
    mods = report["models"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), dpi=130)

    # Panel 1: Empirical autograd receptive-field heatmap
    ax0 = axes[0]
    hmap = np.array(rf_d["grad_heatmap"], dtype=np.float32)
    im = ax0.imshow(np.log1p(hmap * 500.0), cmap="magma", interpolation="nearest")
    ax0.set_title(f"1. Autograd RF Support ({rf_d['empirical_rf_h']}x{rf_d['empirical_rf_w']} == {rf_d['theoretical_rf']})")
    ax0.set_xlabel("Input X Coordinate")
    ax0.set_ylabel("Input Y Coordinate")
    fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.04)

    # Panel 2: Depthwise-Separable FLOP/Param ratio
    ax1 = axes[1]
    ks = [f"{r['kernel_size']}x{r['kernel_size']}" for r in dw_rows]
    x_pos = np.arange(len(ks))
    width = 0.34
    std_k_macs = [r["std_macs"] / 1e6 for r in dw_rows]
    dw_k_macs = [r["dw_sep_macs"] / 1e6 for r in dw_rows]
    ax1.bar(x_pos - width / 2, std_k_macs, width=width, color="#1f77b4", label="Standard Conv2d (MMACs)")
    ax1.bar(x_pos + width / 2, dw_k_macs, width=width, color="#2ca02c", label="Depthwise-Separable (MMACs)")
    for idx, r in enumerate(dw_rows):
        ax1.text(idx, max(std_k_macs[idx], dw_k_macs[idx]) * 1.03, f"{r['mac_ratio']:.1%}", ha="center", fontsize=8)
    ax1.set_title("2. Depthwise-Separable MACs (C=32->64)")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(ks)
    ax1.set_xlabel("Kernel Size (k x k)")
    ax1.set_ylabel("Mega-MACs (16x16 map)")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(fontsize=8)

    # Panel 3: Training validation accuracy curves
    ax2 = axes[2]
    epochs = list(range(1, len(mods["convnext"]["val_accs"]) + 1))
    palette = [
        ("convnext", "ConvNeXt (7x7 DW)", "#2ca02c", "-"),
        ("resnet_preact", "ResNet PreAct", "#1f77b4", "-"),
        ("plain_cnn", "PlainCNN (3x3)", "#ff7f0e", "-."),
        ("flat_mlp", "FlatMLP (No Equiv.)", "#d62728", "--"),
    ]
    for key, label, color, ls in palette:
        m = mods[key]
        ax2.plot(epochs, m["val_accs"], linewidth=2.0, linestyle=ls, color=color, label=f"{label} ({m['num_params']:,}p)")
    ax2.set_title("3. Translated 16x16 Motif Val Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation Accuracy")
    ax2.set_ylim(0.2, 1.05)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=7.5, loc="lower right")

    fig.tight_layout()
    if out_path is not None:
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_file, dpi=130, bbox_inches="tight")
    return fig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Station 07: Receptive Field Autograd, Depthwise-Separable Conv & ResNet/ConvNeXt")
    parser.add_argument("--out", type=str, default=None, help="Optional PNG path for diagnostic plots.")
    args = parser.parse_args(argv)

    report = run_cnn_architectures_lab()

    print("=== 1. Analytical vs Empirical Autograd Receptive Field ===")
    for name, rf in report["receptive_field"].items():
        print(
            f"  {name:14s} | theory={rf['theoretical_rf']:2d} | empirical={rf['empirical_rf_h']}x{rf['empirical_rf_w']} | "
            f"stride={rf['effective_stride']} | exact_match={rf['exact_match']}"
        )

    print("\n=== 2. Depthwise-Separable vs Standard Conv2d Reduction ===")
    for row in report["depthwise_separable"]:
        print(
            f"  k={row['kernel_size']} | std_params={row['std_params']:6d} -> dw_sep={row['dw_sep_params']:5d} "
            f"({row['param_ratio']:.4f} vs theory {row['theoretical_ratio']:.4f}) | exact={row['exact_formula_match']}"
        )

    print("\n=== 3. Multi-Channel 16x16 Spatial-Motif Benchmark & Translation Equivariance ===")
    for name, m in report["models"].items():
        print(
            f"  {name:14s} | params={m['num_params']:6d} | best_val_acc={m['best_val_acc']:.2%} | "
            f"final_val_acc={m['final_val_acc']:.2%} | shift_logit_err={m['translation_invariance_err']:.4f}"
        )

    if args.out is not None:
        fig = plot_cnn_diagnostics(report, out_path=args.out)
        plt.close(fig)
        print(f"Saved diagnostic plot to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
