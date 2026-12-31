"""Pre-Norm RMSNorm + SwiGLU PyTorch backbone, compact Student model, and domain-shift benchmark."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNormSwiGLUBlock(nn.Module):
    """Pre-Norm Residual block with nn.RMSNorm and SwiGLU gated FFN projections."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(d_model)
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        gated = F.silu(self.gate_proj(h)) * self.up_proj(h)
        return x + self.down_proj(gated)


class PreNormSwiGLUBackbone(nn.Module):
    """Multi-layer Pre-Norm RMSNorm + SwiGLU backbone."""

    def __init__(self, in_dim: int = 24, d_model: int = 48, d_ff: int = 96, n_blocks: int = 2) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, d_model)
        self.blocks = nn.ModuleList([RMSNormSwiGLUBlock(d_model, d_ff) for _ in range(n_blocks)])
        self.final_norm = nn.RMSNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for block in self.blocks:
            h = block(h)
        return self.final_norm(h)


class SwiGLUClassifier(nn.Module):
    """Classifier over PreNormSwiGLUBackbone exposing both logits and penultimate hidden features."""

    def __init__(
        self,
        in_dim: int = 24,
        d_model: int = 48,
        d_ff: int = 96,
        n_blocks: int = 2,
        num_classes: int = 4,
    ) -> None:
        super().__init__()
        self.backbone = PreNormSwiGLUBackbone(in_dim=in_dim, d_model=d_model, d_ff=d_ff, n_blocks=n_blocks)
        self.head = nn.Linear(d_model, num_classes)

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.backbone(x)
        return self.head(feat), feat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_features(x)
        return logits


class CompactStudentClassifier(nn.Module):
    """Edge-sized Student classifier (~12x smaller than SwiGLU Teacher) for Knowledge Distillation."""

    def __init__(self, in_dim: int = 24, hidden_dim: int = 16, num_classes: int = 4) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.silu(self.fc1(self.norm(x)))
        return self.head(h), h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_features(x)
        return logits


@dataclass(frozen=True)
class DomainBenchmarkSplit:
    """Deterministic source pretraining and shifted target adaptation tensors."""

    x_src: torch.Tensor
    y_src: torch.Tensor
    x_tgt_train: torch.Tensor
    y_tgt_train: torch.Tensor
    x_tgt_val: torch.Tensor
    y_tgt_val: torch.Tensor
    x_kd_train: torch.Tensor
    y_kd_train_noisy: torch.Tensor


def make_l3_domain_benchmark(
    in_dim: int = 24,
    num_classes: int = 4,
    source_samples: int = 320,
    target_train_samples: int = 180,
    target_val_samples: int = 160,
    seed: int = 42,
    device: torch.device | None = None,
) -> DomainBenchmarkSplit:
    """Create a multi-modal source domain and low-rank shifted target domain for PEFT & KD."""
    dev = device or torch.device("cpu")
    gen = torch.Generator().manual_seed(seed)

    p1 = F.normalize(torch.randn(num_classes, in_dim, generator=gen), dim=-1) * 2.35
    p2 = F.normalize(torch.randn(num_classes, in_dim, generator=gen), dim=-1) * 2.35

    def _draw(n: int, c1: torch.Tensor, c2: torch.Tensor, noise_std: float, label_noise: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
        y = torch.arange(n) % num_classes
        y = y[torch.randperm(n, generator=gen)]
        mode = torch.randint(0, 2, (n,), generator=gen).bool()
        centers = torch.where(mode.unsqueeze(1), c1[y], c2[y])
        x = centers + torch.randn(n, in_dim, generator=gen) * noise_std
        if label_noise > 0.0:
            flip = torch.rand(n, generator=gen) < label_noise
            rand_y = torch.randint(0, num_classes, (n,), generator=gen)
            y = torch.where(flip, rand_y, y)
        return x.to(dev), y.to(dev)

    x_src, y_src = _draw(source_samples, p1, p2, noise_std=0.6)

    # Low-rank domain shift + partial class rotation so zero-shot accuracy drops meaningfully
    u = torch.randn(in_dim, 3, generator=gen)
    v = torch.randn(3, in_dim, generator=gen)
    shift = torch.eye(in_dim) + 0.25 * (u @ v)
    t1 = (p1 @ shift).clone()
    t2 = (p2 @ shift).clone()
    t1[0], t1[1] = 0.3 * t1[0] + 0.9 * t1[1], -0.85 * t1[0] + 0.35 * t1[1]
    t2[0], t2[1] = 0.3 * t2[0] + 0.9 * t2[1], -0.85 * t2[0] + 0.35 * t2[1]

    x_tgt_tr, y_tgt_tr = _draw(target_train_samples, t1, t2, noise_std=0.58)
    x_tgt_va, y_tgt_va = _draw(target_val_samples, t1, t2, noise_std=0.58)
    # Compact, slightly noisy student subset to highlight Teacher->Student KD resilience
    x_kd_tr, y_kd_tr = _draw(100, t1, t2, noise_std=0.62, label_noise=0.20)

    return DomainBenchmarkSplit(
        x_src=x_src,
        y_src=y_src,
        x_tgt_train=x_tgt_tr,
        y_tgt_train=y_tgt_tr,
        x_tgt_val=x_tgt_va,
        y_tgt_val=y_tgt_va,
        x_kd_train=x_kd_tr,
        y_kd_train_noisy=y_kd_tr,
    )
