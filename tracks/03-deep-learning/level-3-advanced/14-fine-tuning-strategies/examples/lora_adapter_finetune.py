#!/usr/bin/env python3
"""Station 14: Real PyTorch LoRA, DoRA, QLoRA 4-bit VRAM Accounting & SafeTensors Adapter Lab.

Demonstrates:
1. LoRALinear(nn.Module): frozen base W0, Kaiming-uniform A, zero-init B (exact max_diff == 0.0
   at step 0), alpha/r scaling, and zero-overhead weight merge W' = W0 + (alpha/r) B A verified
   bit-tight (< 1e-5).
2. DoRALinear(nn.Module): Weight-Decomposed Low-Rank Adaptation
   W' = m * (W0 + (alpha/r) B A) / ||W0 + (alpha/r) B A||_c decoupling learnable magnitude m
   from low-rank directional updates, with exact merge parity (< 1e-5).
3. Exact QLoRA 4-bit NF4 + AdamW optimizer-state VRAM accounting across Full-FT, LoRA, DoRA,
   and QLoRA for a 7B parameter model (and arbitrary model budgets).
4. Compact pretrained PyTorch adaptation benchmark (Full-FT vs LoRA vs DoRA) plus adapter-only
   SafeTensors checkpoint saving/reloading with SHA-256 verification and exact parity.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import math
import tempfile
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from safetensors.torch import load_file, save_file

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class PeftLabConfig(BaseModel):
    """Configuration for Station 14 PyTorch PEFT (LoRA / DoRA / QLoRA) lab."""

    model_config = ConfigDict(frozen=True)

    in_dim: int = Field(default=24, ge=8)
    hidden_dim: int = Field(default=48, ge=16)
    num_classes: int = Field(default=4, ge=2)
    rank: int = Field(default=4, ge=1)
    alpha: float = Field(default=8.0, gt=0.0)
    pretrain_samples: int = Field(default=240, ge=64)
    adapt_train_samples: int = Field(default=160, ge=32)
    adapt_val_samples: int = Field(default=120, ge=32)
    pretrain_epochs: int = Field(default=35, ge=5)
    adapt_epochs: int = Field(default=45, ge=10)
    lr_full: float = Field(default=3e-3, gt=0.0)
    lr_peft: float = Field(default=1.2e-2, gt=0.0)
    seed: int = Field(default=42)


class MethodAdaptMetrics(BaseModel):
    """Adaptation metrics for a single fine-tuning strategy."""

    model_config = ConfigDict(frozen=True)

    method: str
    total_params: int
    trainable_params: int
    trainable_pct: float
    step0_max_diff: float
    base_weight_drift: float
    merge_max_abs_diff: float
    val_accuracy: float
    final_loss: float
    loss_curve: list[float]


class ModelVramBudgetRow(BaseModel):
    """Analytical VRAM breakdown (GiB) for a model under a given PEFT strategy."""

    model_config = ConfigDict(frozen=True)

    strategy: str
    params_billions: float
    trainable_ratio: float
    base_weights_gib: float
    adapter_weights_gib: float
    gradients_gib: float
    optimizer_states_gib: float
    total_state_gib: float
    savings_vs_full_pct: float


class SafeTensorsAdapterAudit(BaseModel):
    """Adapter-only SafeTensors serialization and reload parity metrics."""

    model_config = ConfigDict(frozen=True)

    full_model_bytes: int
    adapter_only_bytes: int
    size_reduction_pct: float
    adapter_sha256: str
    reload_max_abs_diff: float


class PeftLabReport(BaseModel):
    """Complete structured report for Station 14."""

    model_config = ConfigDict(frozen=True)

    device: str
    rank: int
    alpha: float
    pretrain_source_acc: float
    zero_shot_target_acc: float
    full_ft: MethodAdaptMetrics
    lora: MethodAdaptMetrics
    dora: MethodAdaptMetrics
    vram_7b_table: list[ModelVramBudgetRow]
    safetensors_audit: SafeTensorsAdapterAudit


class LoRALinear(nn.Module):
    """Real PyTorch LoRA linear wrapper with frozen W0, Kaiming A, zero B, and exact merge."""

    def __init__(
        self,
        base_linear: nn.Linear,
        rank: int = 4,
        alpha: float = 8.0,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        self.base = copy.deepcopy(base_linear)
        for p in self.base.parameters():
            p.requires_grad = False

        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)

        self.lora_A = nn.Parameter(torch.empty(rank, self.in_features, dtype=base_linear.weight.dtype))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank, dtype=base_linear.weight.dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))

    def effective_weight(self) -> torch.Tensor:
        return self.base.weight + self.scaling * (self.lora_B @ self.lora_A)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        delta_out = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        return base_out + delta_out

    @torch.no_grad()
    def merge_weights(self) -> nn.Linear:
        """Fold W' = W0 + (alpha / r) B @ A into a standard zero-overhead nn.Linear."""
        merged = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        merged.weight.copy_(self.effective_weight())
        if self.base.bias is not None and merged.bias is not None:
            merged.bias.copy_(self.base.bias)
        return merged


class DoRALinear(nn.Module):
    """Weight-Decomposed Low-Rank Adaptation (DoRA): W' = m * (W0 + s*B@A) / ||W0 + s*B@A||_c."""

    def __init__(
        self,
        base_linear: nn.Linear,
        rank: int = 4,
        alpha: float = 8.0,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("DoRA rank must be positive")
        self.base = copy.deepcopy(base_linear)
        for p in self.base.parameters():
            p.requires_grad = False

        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.eps = eps

        self.lora_A = nn.Parameter(torch.empty(rank, self.in_features, dtype=base_linear.weight.dtype))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank, dtype=base_linear.weight.dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))

        # Per-output-channel magnitude vector m initialized to ||W0||_c so step 0 == base_linear
        init_mag = self.base.weight.detach().norm(p=2, dim=1, keepdim=True)
        self.magnitude = nn.Parameter(init_mag.clone())

    def effective_weight(self) -> torch.Tensor:
        directional = self.base.weight + self.scaling * (self.lora_B @ self.lora_A)
        col_norm = directional.norm(p=2, dim=1, keepdim=True).clamp_min(self.eps)
        return self.magnitude * (directional / col_norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.effective_weight(), self.base.bias)

    @torch.no_grad()
    def merge_weights(self) -> nn.Linear:
        """Fold decomposed magnitude + directional weight into a standard zero-overhead nn.Linear."""
        merged = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        merged.weight.copy_(self.effective_weight())
        if self.base.bias is not None and merged.bias is not None:
            merged.bias.copy_(self.base.bias)
        return merged


class CompactPreNormMLP(nn.Module):
    """Compact Pre-Norm MLP with 3 linear projections suitable for Full-FT, LoRA, and DoRA."""

    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(self.norm1(x)))
        h = h + F.silu(self.fc2(self.norm2(h)))
        return self.head(h)


def wrap_model_with_peft(
    pretrained_model: CompactPreNormMLP,
    mode: str,
    rank: int,
    alpha: float,
) -> CompactPreNormMLP:
    """Clone pretrained_model and replace fc1, fc2, head with LoRALinear or DoRALinear."""
    adapted = copy.deepcopy(pretrained_model)
    if mode == "full":
        for p in adapted.parameters():
            p.requires_grad = True
        return adapted

    for p in adapted.parameters():
        p.requires_grad = False

    wrapper_cls = LoRALinear if mode == "lora" else DoRALinear
    adapted.fc1 = wrapper_cls(adapted.fc1, rank=rank, alpha=alpha)  # type: ignore[assignment]
    adapted.fc2 = wrapper_cls(adapted.fc2, rank=rank, alpha=alpha)  # type: ignore[assignment]
    adapted.head = wrapper_cls(adapted.head, rank=rank, alpha=alpha)  # type: ignore[assignment]
    return adapted


@torch.no_grad()
def merge_peft_model(model: CompactPreNormMLP) -> CompactPreNormMLP:
    """Return a pure CompactPreNormMLP with all LoRA/DoRA adapters folded into nn.Linear."""
    merged = copy.deepcopy(model)
    for attr in ("fc1", "fc2", "head"):
        layer = getattr(merged, attr)
        if isinstance(layer, (LoRALinear, DoRALinear)):
            setattr(merged, attr, layer.merge_weights())
    return merged


def extract_adapter_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Extract strictly trainable adapter tensors (lora_A, lora_B, magnitude) for compact storage."""
    return {
        name: param.detach().cpu().contiguous()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def make_domain_adaptation_data(
    cfg: PeftLabConfig,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate deterministic source pretraining data and low-rank rotated target domain data."""
    gen = torch.Generator().manual_seed(cfg.seed)
    prototypes = torch.randn(cfg.num_classes, cfg.in_dim, generator=gen) * 1.15
    prototypes = F.normalize(prototypes, dim=-1) * 2.2

    def _sample(n: int, protos: torch.Tensor, noise_std: float) -> tuple[torch.Tensor, torch.Tensor]:
        labels = torch.arange(n) % cfg.num_classes
        perm = torch.randperm(n, generator=gen)
        labels = labels[perm]
        x = protos[labels] + torch.randn(n, cfg.in_dim, generator=gen) * noise_std
        return x.to(device), labels.to(device)

    x_src, y_src = _sample(cfg.pretrain_samples, prototypes, noise_std=0.65)

    # Low-rank orthogonal-like shift + nonlinear interaction to simulate target domain shift
    u_shift = torch.randn(cfg.in_dim, 3, generator=gen)
    v_shift = torch.randn(3, cfg.in_dim, generator=gen)
    low_rank_delta = 0.25 * (u_shift @ v_shift)
    target_protos = prototypes @ (torch.eye(cfg.in_dim) + low_rank_delta)
    # Permute two class directions partially so zero-shot accuracy drops meaningfully
    target_protos = target_protos.clone()
    target_protos[0], target_protos[1] = 0.35 * target_protos[0] + 0.9 * target_protos[1], -0.8 * target_protos[0] + 0.4 * target_protos[1]

    x_tgt_tr, y_tgt_tr = _sample(cfg.adapt_train_samples, target_protos, noise_std=0.55)
    x_tgt_va, y_tgt_va = _sample(cfg.adapt_val_samples, target_protos, noise_std=0.55)
    return x_src, y_src, x_tgt_tr, y_tgt_tr, x_tgt_va, y_tgt_va


def compute_vram_budget_table(
    params_billions: float = 7.0,
    lora_trainable_ratio: float = 0.006,
    dora_extra_ratio: float = 0.0002,
) -> list[ModelVramBudgetRow]:
    """Exact BF16 / QLoRA 4-bit NF4 + AdamW optimizer-state VRAM accounting in GiB.

    Byte assumptions per parameter:
    - BF16 weights: 2 bytes; NF4 double-quantized base weights: 0.55 bytes (~4.4 bits/param).
    - Trainable gradients (BF16): 2 bytes per trainable parameter.
    - AdamW states (FP32 master + m + v): 12 bytes per trainable parameter.
    """
    psi = params_billions * 1e9
    gib = float(1024**3)

    full_total = (16.0 * psi) / gib

    specs = [
        ("Full Fine-Tuning (BF16 + AdamW)", 1.0, 2.0, 0.0),
        ("LoRA (BF16 Base + r=16 All-Linear)", lora_trainable_ratio, 2.0, 2.0),
        ("DoRA (BF16 Base + r=16 + Magnitude)", lora_trainable_ratio + dora_extra_ratio, 2.0, 2.0),
        ("QLoRA (4-bit NF4 Base + r=16 BF16)", lora_trainable_ratio, 0.55, 2.0),
    ]
    rows: list[ModelVramBudgetRow] = []
    for name, ratio, base_bpp, adapter_bpp in specs:
        base_gib = (base_bpp * psi) / gib
        adapt_w_gib = (adapter_bpp * ratio * psi) / gib
        grad_gib = (2.0 * ratio * psi) / gib
        opt_gib = (12.0 * ratio * psi) / gib
        total_gib = base_gib + adapt_w_gib + grad_gib + opt_gib
        savings = (1.0 - total_gib / full_total) * 100.0
        rows.append(
            ModelVramBudgetRow(
                strategy=name,
                params_billions=params_billions,
                trainable_ratio=round(ratio, 6),
                base_weights_gib=round(base_gib, 3),
                adapter_weights_gib=round(adapt_w_gib, 3),
                gradients_gib=round(grad_gib, 3),
                optimizer_states_gib=round(opt_gib, 3),
                total_state_gib=round(total_gib, 3),
                savings_vs_full_pct=round(savings, 2),
            )
        )
    return rows


def _evaluate_acc(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    with torch.inference_mode():
        preds = model(x).argmax(dim=-1)
        return float((preds == y).float().mean().item())


def _snapshot_frozen_base(model: CompactPreNormMLP) -> dict[str, torch.Tensor]:
    snap: dict[str, torch.Tensor] = {}
    for attr in ("fc1", "fc2", "head"):
        layer = getattr(model, attr)
        if isinstance(layer, (LoRALinear, DoRALinear)):
            snap[attr] = layer.base.weight.detach().clone()
    return snap


def _max_frozen_drift(model: CompactPreNormMLP, snap: dict[str, torch.Tensor]) -> float:
    if not snap:
        return 0.0
    max_d = 0.0
    for attr, ref in snap.items():
        layer = getattr(model, attr)
        diff = float((layer.base.weight.detach() - ref).abs().max().item())
        max_d = max(max_d, diff)
    return max_d


def _adapt_strategy(
    pretrained: CompactPreNormMLP,
    mode: str,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    cfg: PeftLabConfig,
) -> tuple[CompactPreNormMLP, MethodAdaptMetrics]:
    _seed_everything(cfg.seed + (0 if mode == "full" else 1 if mode == "lora" else 2))
    model = wrap_model_with_peft(pretrained, mode=mode, rank=cfg.rank, alpha=cfg.alpha)

    # Step-0 parity check against frozen pretrained model
    pretrained.eval()
    model.eval()
    with torch.inference_mode():
        step0_diff = float((model(x_va) - pretrained(x_va)).abs().max().item())

    frozen_snap = _snapshot_frozen_base(model)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    lr = cfg.lr_full if mode == "full" else cfg.lr_peft
    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-2)

    losses: list[float] = []
    model.train()
    for _ in range(cfg.adapt_epochs):
        opt.zero_grad(set_to_none=True)
        logits = model(x_tr)
        loss = F.cross_entropy(logits, y_tr)
        loss.backward()
        opt.step()
        losses.append(round(float(loss.item()), 5))

    drift = _max_frozen_drift(model, frozen_snap)
    val_acc = _evaluate_acc(model, x_va, y_va)

    if mode in ("lora", "dora"):
        merged = merge_peft_model(model)
        model.eval()
        merged.eval()
        with torch.inference_mode():
            merge_diff = float((model(x_va) - merged(x_va)).abs().max().item())
    else:
        merge_diff = 0.0

    total_p = sum(p.numel() for p in model.parameters())
    train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)

    metrics = MethodAdaptMetrics(
        method=mode,
        total_params=total_p,
        trainable_params=train_p,
        trainable_pct=round((train_p / total_p) * 100.0, 2),
        step0_max_diff=step0_diff,
        base_weight_drift=drift,
        merge_max_abs_diff=merge_diff,
        val_accuracy=round(val_acc, 4),
        final_loss=losses[-1],
        loss_curve=losses,
    )
    return model, metrics


def run_peft_lab(
    config: PeftLabConfig | None = None,
    device: torch.device | None = None,
) -> PeftLabReport:
    """Execute the full Station 14 PEFT (LoRA, DoRA, QLoRA, SafeTensors) lab."""
    cfg = config or PeftLabConfig()
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _seed_everything(cfg.seed)

    x_src, y_src, x_tgt_tr, y_tgt_tr, x_tgt_va, y_tgt_va = make_domain_adaptation_data(cfg, dev)

    # 1. Pretrain compact model on source domain
    pretrained = CompactPreNormMLP(cfg.in_dim, cfg.hidden_dim, cfg.num_classes).to(dev)
    opt = torch.optim.AdamW(pretrained.parameters(), lr=5e-3, weight_decay=1e-2)
    pretrained.train()
    for _ in range(cfg.pretrain_epochs):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(pretrained(x_src), y_src)
        loss.backward()
        opt.step()

    pretrain_acc = _evaluate_acc(pretrained, x_src, y_src)
    zero_shot_acc = _evaluate_acc(pretrained, x_tgt_va, y_tgt_va)

    # 2. Adapt via Full-FT, LoRA, and DoRA
    _, full_metrics = _adapt_strategy(pretrained, "full", x_tgt_tr, y_tgt_tr, x_tgt_va, y_tgt_va, cfg)
    lora_model, lora_metrics = _adapt_strategy(pretrained, "lora", x_tgt_tr, y_tgt_tr, x_tgt_va, y_tgt_va, cfg)
    _, dora_metrics = _adapt_strategy(pretrained, "dora", x_tgt_tr, y_tgt_tr, x_tgt_va, y_tgt_va, cfg)

    # 3. Adapter-only SafeTensors save/reload verification
    with tempfile.TemporaryDirectory(prefix="sdc_t03_s14_st_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        full_file = tmp_path / "full_model.safetensors"
        adapter_file = tmp_path / "lora_adapter.safetensors"

        full_tensors = {k: v.detach().cpu().contiguous() for k, v in pretrained.state_dict().items()}
        adapter_tensors = extract_adapter_state_dict(lora_model)
        save_file(full_tensors, str(full_file))
        save_file(adapter_tensors, str(adapter_file))

        full_bytes = full_file.stat().st_size
        adapter_bytes = adapter_file.stat().st_size
        adapter_sha = _sha256_file(adapter_file)

        # Reload into fresh LoRA wrapper around frozen pretrained base
        reloaded = wrap_model_with_peft(pretrained, mode="lora", rank=cfg.rank, alpha=cfg.alpha).to(dev)
        loaded_tensors = load_file(str(adapter_file), device=str(dev))
        missing, unexpected = reloaded.load_state_dict(loaded_tensors, strict=False)
        assert not unexpected, f"Unexpected adapter keys: {unexpected}"
        assert all("lora_" not in k for k in missing), f"Missing LoRA keys: {missing}"

        lora_model.eval()
        reloaded.eval()
        with torch.inference_mode():
            reload_diff = float((lora_model(x_tgt_va) - reloaded(x_tgt_va)).abs().max().item())

        st_audit = SafeTensorsAdapterAudit(
            full_model_bytes=full_bytes,
            adapter_only_bytes=adapter_bytes,
            size_reduction_pct=round((1.0 - adapter_bytes / full_bytes) * 100.0, 2),
            adapter_sha256=adapter_sha,
            reload_max_abs_diff=reload_diff,
        )

    vram_table = compute_vram_budget_table(params_billions=7.0, lora_trainable_ratio=0.006)

    return PeftLabReport(
        device=str(dev),
        rank=cfg.rank,
        alpha=cfg.alpha,
        pretrain_source_acc=round(pretrain_acc, 4),
        zero_shot_target_acc=round(zero_shot_acc, 4),
        full_ft=full_metrics,
        lora=lora_metrics,
        dora=dora_metrics,
        vram_7b_table=vram_table,
        safetensors_audit=st_audit,
    )


def plot_peft_diagnostics(
    report: PeftLabReport,
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Render 3-panel PEFT diagnostics: loss curves, accuracy vs trainable %, and 7B VRAM breakdown."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), dpi=130)

    # Panel 1: Adaptation Loss Curves
    ax = axes[0]
    epochs = np.arange(1, len(report.full_ft.loss_curve) + 1)
    ax.plot(epochs, report.full_ft.loss_curve, label=f"Full FT ({report.full_ft.trainable_pct:.0f}%)", lw=2.0, color="#1F4E79")
    ax.plot(epochs, report.lora.loss_curve, label=f"LoRA r={report.rank} ({report.lora.trainable_pct:.1f}%)", lw=2.2, color="#1B8A5A")
    ax.plot(epochs, report.dora.loss_curve, label=f"DoRA r={report.rank} ({report.dora.trainable_pct:.1f}%)", lw=2.2, ls="--", color="#D97706")
    ax.set_title("Target Adaptation Loss (PyTorch)")
    ax.set_xlabel("Adaptation Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    # Panel 2: Zero-Shot vs Full-FT vs LoRA vs DoRA Target Accuracy
    ax = axes[1]
    labels = ["Zero-Shot\nBase", "Full FT\n(100%)", f"LoRA\n({report.lora.trainable_pct:.1f}%)", f"DoRA\n({report.dora.trainable_pct:.1f}%)"]
    accs = [
        report.zero_shot_target_acc * 100.0,
        report.full_ft.val_accuracy * 100.0,
        report.lora.val_accuracy * 100.0,
        report.dora.val_accuracy * 100.0,
    ]
    colors = ["#94A3B8", "#1F4E79", "#1B8A5A", "#D97706"]
    bars = ax.bar(labels, accs, color=colors, width=0.58)
    for b, val in zip(bars, accs, strict=True):
        ax.text(b.get_x() + b.get_width() / 2.0, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, 112)
    ax.set_ylabel("Target Validation Accuracy (%)")
    ax.set_title("Target Accuracy vs Trainable Params")
    ax.grid(axis="y", alpha=0.25)

    # Panel 3: 7B Model State VRAM Breakdown (Stacked Bar)
    ax = axes[2]
    short_names = ["Full FT\n(BF16)", "LoRA\n(BF16)", "DoRA\n(BF16)", "QLoRA\n(4-bit NF4)"]
    x_pos = np.arange(len(short_names))
    base_v = np.array([r.base_weights_gib for r in report.vram_7b_table])
    adapt_v = np.array([r.adapter_weights_gib for r in report.vram_7b_table])
    grad_v = np.array([r.gradients_gib for r in report.vram_7b_table])
    opt_v = np.array([r.optimizer_states_gib for r in report.vram_7b_table])

    ax.bar(x_pos, base_v, label="Base Weights", color="#334155")
    ax.bar(x_pos, adapt_v, bottom=base_v, label="Adapter Weights", color="#10B981")
    ax.bar(x_pos, grad_v, bottom=base_v + adapt_v, label="Gradients", color="#F59E0B")
    ax.bar(x_pos, opt_v, bottom=base_v + adapt_v + grad_v, label="AdamW States (FP32)", color="#EF4444")
    for idx, row in enumerate(report.vram_7b_table):
        ax.text(idx, row.total_state_gib + 1.8, f"{row.total_state_gib:.1f} GiB", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.axhline(16.0, color="#0284C7", ls=":", lw=1.4, label="T4 / 16 GiB Ceiling")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(short_names, fontsize=8.5)
    ax.set_ylabel("State VRAM (GiB)")
    ax.set_title("7B Model State VRAM: Full-FT vs PEFT")
    ax.set_ylim(0, max(r.total_state_gib for r in report.vram_7b_table) * 1.18)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper right")

    fig.tight_layout()
    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, format="png", dpi=130)
    return fig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Station 14 PyTorch LoRA / DoRA / QLoRA Lab")
    parser.add_argument("--out", type=str, default=None, help="Optional PNG output path for diagnostic plots.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    args = parser.parse_args(argv)

    torch.set_num_threads(1)
    report = run_peft_lab(PeftLabConfig(seed=args.seed))
    print(f"Device: {report.device} | Source Pretrain Acc: {report.pretrain_source_acc:.2%} | Zero-Shot Target Acc: {report.zero_shot_target_acc:.2%}")
    for m in (report.full_ft, report.lora, report.dora):
        print(
            f"  {m.method.upper():4s} | trainable={m.trainable_params:4d}/{m.total_params} ({m.trainable_pct:5.2f}%) "
            f"| step0_diff={m.step0_max_diff:.2e} | base_drift={m.base_weight_drift:.2e} "
            f"| merge_diff={m.merge_max_abs_diff:.2e} | target_val_acc={m.val_accuracy:.2%}"
        )
    print("\n7B Model State VRAM Breakdown (BF16 / 4-bit NF4 + AdamW):")
    for row in report.vram_7b_table:
        print(
            f"  {row.strategy:<36s} | total={row.total_state_gib:6.2f} GiB "
            f"(base={row.base_weights_gib:5.2f}, opt={row.optimizer_states_gib:5.2f}) | savings={row.savings_vs_full_pct:5.2f}%"
        )
    st = report.safetensors_audit
    print(
        f"\nSafeTensors Adapter Checkpoint: full={st.full_model_bytes:,} B vs adapter={st.adapter_only_bytes:,} B "
        f"({st.size_reduction_pct:.1f}% smaller) | reload_diff={st.reload_max_abs_diff:.2e} | sha256={st.adapter_sha256[:12]}..."
    )
    if args.out:
        fig = plot_peft_diagnostics(report, out_path=args.out)
        plt.close(fig)
        print(f"Saved diagnostic PNG to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
