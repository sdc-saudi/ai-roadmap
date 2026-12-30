"""Three clean PyTorch nn.Module architectures: LinearBaseline, ReLUMLP, and Pre-Norm ResidualSiLUMLP
with tightly matched parameter budgets across the nonlinear architectures."""

from __future__ import annotations

import torch
import torch.nn as nn


class LinearBaseline(nn.Module):
    """Pure linear classifier establishing the linear-separability floor."""

    def __init__(self, in_dim: int = 4, num_classes: int = 3) -> None:
        super().__init__()
        self.head = nn.Linear(in_dim, num_classes)
        nn.init.xavier_normal_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class ReLUMLP(nn.Module):
    """Standard 2-hidden-layer ReLU MLP with Kaiming initialization and Dropout."""

    def __init__(
        self,
        in_dim: int = 4,
        hidden_dim: int = 48,
        num_classes: int = 3,
        dropout_p: float = 0.10,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_dim, num_classes),
        )
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.kaiming_normal_(mod.weight, nonlinearity="relu")
                nn.init.zeros_(mod.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualSiLUMLP(nn.Module):
    """Pre-Norm LayerNorm + Residual Skip Connection + SiLU + Dropout MLP matched to ReLUMLP's budget."""

    def __init__(
        self,
        in_dim: int = 4,
        hidden_dim: int = 34,
        num_classes: int = 3,
        dropout_p: float = 0.10,
    ) -> None:
        super().__init__()
        self.stem = nn.Linear(in_dim, hidden_dim)
        self.pre_norm = nn.LayerNorm(hidden_dim)
        self.res_block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Dropout(p=dropout_p),
        )
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, num_classes)

        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.kaiming_normal_(mod.weight, nonlinearity="relu")
                nn.init.zeros_(mod.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = h + self.res_block(self.pre_norm(h))
        return self.head(self.final_norm(h))


def count_trainable_parameters(model: nn.Module) -> int:
    """Count trainable scalar parameters in a PyTorch nn.Module."""
    return sum(int(p.numel()) for p in model.parameters() if p.requires_grad)


def build_model_suite(
    in_dim: int = 4,
    num_classes: int = 3,
    dropout_p: float = 0.10,
    seed: int = 42,
) -> dict[str, nn.Module]:
    """Instantiate the three benchmark architectures deterministically under matched MLP budgets."""
    torch.manual_seed(seed)
    linear = LinearBaseline(in_dim=in_dim, num_classes=num_classes)
    torch.manual_seed(seed)
    relu_mlp = ReLUMLP(in_dim=in_dim, hidden_dim=48, num_classes=num_classes, dropout_p=dropout_p)
    torch.manual_seed(seed)
    res_silu_mlp = ResidualSiLUMLP(in_dim=in_dim, hidden_dim=34, num_classes=num_classes, dropout_p=dropout_p)
    return {
        "LinearBaseline": linear,
        "ReLUMLP": relu_mlp,
        "ResidualSiLUMLP": res_silu_mlp,
    }
