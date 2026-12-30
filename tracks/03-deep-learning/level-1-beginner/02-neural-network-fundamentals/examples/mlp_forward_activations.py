#!/usr/bin/env python3
"""Station 02 Lab: Variance-Preserving Init (Glorot/Xavier vs Kaiming/He), Dying-ReLU & SwiGLU."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field
from torch import nn


class NNFundamentalsConfig(BaseModel):
    """Configuration for deterministic 12-layer init variance and activation benchmarks."""

    depth: int = Field(default=12, ge=4, le=24)
    width: int = Field(default=64, ge=16, le=256)
    probe_batch: int = Field(default=128, ge=32, le=512)
    n_train: int = Field(default=256, ge=64, le=2048)
    n_val: int = Field(default=128, ge=32, le=1024)
    epochs: int = Field(default=45, ge=10, le=300)
    seed: int = Field(default=42, ge=0)


def configure_deterministic_torch(seed: int = 42) -> torch.device:
    """Enforce single-threaded CPU execution and deterministic seeds."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def xavier_normal_std(fan_in: int, fan_out: int) -> float:
    """True Glorot/Xavier Normal std: sqrt(2 / (fan_in + fan_out)) — NOT LeCun sqrt(1 / fan_in)."""
    if fan_in <= 0 or fan_out <= 0:
        raise ValueError("fan_in and fan_out must be positive integers.")
    return math.sqrt(2.0 / (fan_in + fan_out))


def kaiming_normal_std(fan_in: int) -> float:
    """True Kaiming/He Normal std for ReLU-family activations: sqrt(2 / fan_in)."""
    if fan_in <= 0:
        raise ValueError("fan_in must be a positive integer.")
    return math.sqrt(2.0 / fan_in)


class DeepProbeMLP(nn.Module):
    """12-layer MLP recording per-layer forward activation std and backward gradient std."""

    def __init__(
        self,
        depth: int = 12,
        width: int = 64,
        init_scheme: str = "kaiming",
        activation: str = "relu",
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.activation_name = activation
        self.layers = nn.ModuleList([nn.Linear(width, width, bias=True) for _ in range(depth)])
        self._init_weights(init_scheme, seed)

    def _init_weights(self, scheme: str, seed: int) -> None:
        gen = torch.Generator().manual_seed(seed)
        for layer in self.layers:
            assert isinstance(layer, nn.Linear)
            fan_in, fan_out = layer.in_features, layer.out_features
            if scheme == "bad_small":
                std = 0.05
            elif scheme == "bad_large":
                std = 0.50
            elif scheme == "xavier":
                std = xavier_normal_std(fan_in, fan_out)
            elif scheme == "kaiming":
                std = kaiming_normal_std(fan_in)
            else:
                raise ValueError(f"Unknown init_scheme: {scheme}")
            with torch.no_grad():
                layer.weight.normal_(0.0, std, generator=gen)
                layer.bias.zero_()

    def _apply_act(self, x: torch.Tensor) -> torch.Tensor:
        if self.activation_name == "tanh":
            return torch.tanh(x)
        if self.activation_name == "relu":
            return F.relu(x)
        if self.activation_name == "silu":
            return F.silu(x)
        if self.activation_name == "gelu":
            return F.gelu(x)
        raise ValueError(f"Unknown activation: {self.activation_name}")

    def measure_trajectories(self, x: torch.Tensor) -> dict[str, list[float]]:
        """Run one forward + backward pass and return per-layer activation std and weight grad std."""
        self.zero_grad(set_to_none=True)
        act_stds: list[float] = []
        h = x
        for layer in self.layers:
            h = self._apply_act(layer(h))
            act_stds.append(float(h.detach().std().item()))

        loss = (h**2).mean()
        loss.backward()
        grad_stds = [
            float(layer.weight.grad.detach().std().item()) if layer.weight.grad is not None else 0.0
            for layer in self.layers
        ]
        return {"activation_stds": act_stds, "gradient_stds": grad_stds}


def run_init_variance_experiment(config: NNFundamentalsConfig) -> dict[str, Any]:
    """Compare bad_small, bad_large, Xavier(Tanh), and Kaiming(ReLU) across 12 layers."""
    configure_deterministic_torch(config.seed)
    gen = torch.Generator().manual_seed(config.seed)
    x = torch.randn(config.probe_batch, config.width, generator=gen, dtype=torch.float32)

    specs = [
        ("bad_small_relu", "bad_small", "relu"),
        ("bad_large_relu", "bad_large", "relu"),
        ("xavier_tanh", "xavier", "tanh"),
        ("kaiming_relu", "kaiming", "relu"),
    ]
    trajectories: dict[str, dict[str, list[float]]] = {}
    for label, scheme, act in specs:
        net = DeepProbeMLP(depth=config.depth, width=config.width, init_scheme=scheme, activation=act, seed=config.seed)
        trajectories[label] = net.measure_trajectories(x)

    # Explicitly verify Xavier vs LeCun difference on non-square layer (128 -> 32)
    lecun_rect = math.sqrt(1.0 / 128)
    xavier_rect = xavier_normal_std(128, 32)
    kaiming_rect = kaiming_normal_std(128)

    return {
        "depth": config.depth,
        "width": config.width,
        "rect_128_32_stds": {
            "lecun": lecun_rect,
            "xavier_glorot": xavier_rect,
            "kaiming_he": kaiming_rect,
        },
        "trajectories": trajectories,
    }


class SwiGLUFFN(nn.Module):
    """Modern gated feed-forward block: SwiGLU(x) = (SiLU(x W_g) * (x W_v)) W_o."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(in_dim, hidden_dim, bias=True)
        self.w_value = nn.Linear(in_dim, hidden_dim, bias=True)
        self.w_out = nn.Linear(hidden_dim, out_dim, bias=True)
        self._init_kaiming()

    def _init_kaiming(self) -> None:
        for linear in (self.w_gate, self.w_value, self.w_out):
            nn.init.kaiming_normal_(linear.weight, nonlinearity="relu")
            nn.init.zeros_(linear.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gated = F.silu(self.w_gate(x)) * self.w_value(x)
        return self.w_out(gated), gated


class ActivationClassifier(nn.Module):
    """Compact 2-block classifier supporting ReLU, GELU, SiLU, or SwiGLU hidden transforms."""

    def __init__(self, in_dim: int = 2, hidden_dim: int = 48, num_classes: int = 2, activation: str = "relu") -> None:
        super().__init__()
        self.activation = activation
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        nn.init.kaiming_normal_(self.in_proj.weight, nonlinearity="relu")
        nn.init.zeros_(self.in_proj.bias)

        if activation == "swiglu":
            # Keep parameter budget comparable (~2/3 hidden width inside 3-matrix SwiGLU)
            inner = max(16, (2 * hidden_dim) // 3)
            self.block: nn.Module = SwiGLUFFN(hidden_dim, inner, hidden_dim)
        else:
            self.block = nn.Linear(hidden_dim, hidden_dim)
            nn.init.kaiming_normal_(self.block.weight, nonlinearity="relu")
            nn.init.zeros_(self.block.bias)
        self.head = nn.Linear(hidden_dim, num_classes)
        nn.init.xavier_normal_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def _act(self, z: torch.Tensor) -> torch.Tensor:
        if self.activation == "relu":
            return F.relu(z)
        if self.activation == "gelu":
            return F.gelu(z)
        if self.activation == "silu":
            return F.silu(z)
        return F.silu(z)

    def forward_with_hidden(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h1 = self._act(self.in_proj(x))
        if isinstance(self.block, SwiGLUFFN):
            h2, gated = self.block(h1)
            return self.head(h2), gated
        h2 = self._act(self.block(h1))
        return self.head(h2), h2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_hidden(x)
        return logits


def make_concentric_xor_dataset(n_samples: int = 320, seed: int = 42) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a nonlinear 2D concentric-rings + quadrant XOR classification dataset."""
    gen = torch.Generator().manual_seed(seed)
    angles = torch.rand(n_samples, generator=gen) * (2.0 * math.pi)
    half = n_samples // 2
    r_inner = 0.45 + 0.14 * torch.randn(half, generator=gen)
    r_outer = 1.15 + 0.14 * torch.randn(n_samples - half, generator=gen)
    radii = torch.cat([r_inner, r_outer], dim=0)

    x1 = radii * torch.cos(angles)
    x2 = radii * torch.sin(angles)
    features = torch.stack([x1, x2], dim=1)
    # Class 1 if inner ring in quadrants 1/3 OR outer ring in quadrants 2/4 (nonlinear XOR-ring boundary)
    is_outer = torch.cat([torch.zeros(half, dtype=torch.bool), torch.ones(n_samples - half, dtype=torch.bool)])
    quad_sign = (x1 * x2) > 0.0
    labels = (is_outer ^ quad_sign).to(torch.long)

    perm = torch.randperm(n_samples, generator=gen)
    return features[perm], labels[perm]


def measure_dying_relu_pathology(seed: int = 42) -> dict[str, Any]:
    """Trigger dying ReLU via negative bias shift + aggressive step and contrast against GELU/SiLU/SwiGLU."""
    configure_deterministic_torch(seed)
    x_val, _ = make_concentric_xor_dataset(n_samples=160, seed=seed + 10)
    results: dict[str, float] = {}

    for act in ("relu", "gelu", "silu", "swiglu"):
        torch.manual_seed(seed)
        model = ActivationClassifier(in_dim=2, hidden_dim=48, num_classes=2, activation=act)
        # Apply severe negative bias shock (simulating an oversized gradient step early in training)
        with torch.no_grad():
            model.in_proj.bias.fill_(-4.5)
            if isinstance(model.block, SwiGLUFFN):
                model.block.w_gate.bias.fill_(-4.5)
            else:
                model.block.bias.fill_(-4.5)

        model.eval()
        with torch.no_grad():
            _, hidden = model.forward_with_hidden(x_val)
            # Dead neuron = outputs exact zero across every validation sample
            dead_mask = (hidden.abs().max(dim=0).values == 0.0)
            results[act] = float(dead_mask.float().mean().item())

    return results


def benchmark_activations_on_nonlinear_task(config: NNFundamentalsConfig) -> dict[str, Any]:
    """Train ReLU, GELU, SiLU, and SwiGLU classifiers on the nonlinear ring-XOR task."""
    device = configure_deterministic_torch(config.seed)
    x_train, y_train = make_concentric_xor_dataset(config.n_train, seed=config.seed)
    x_val, y_val = make_concentric_xor_dataset(config.n_val, seed=config.seed + 77)
    x_train, y_train = x_train.to(device), y_train.to(device)
    x_val, y_val = x_val.to(device), y_val.to(device)

    metrics: dict[str, dict[str, Any]] = {}
    for act in ("relu", "gelu", "silu", "swiglu"):
        torch.manual_seed(config.seed)
        model = ActivationClassifier(in_dim=2, hidden_dim=48, num_classes=2, activation=act).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.012, weight_decay=5e-3)
        loss_fn = nn.CrossEntropyLoss()

        model.train()
        for _ in range(config.epochs):
            opt.zero_grad(set_to_none=True)
            logits = model(x_train)
            loss = loss_fn(logits, y_train)
            loss.backward()
            opt.step()

        model.eval()
        with torch.inference_mode():
            val_logits, val_hidden = model.forward_with_hidden(x_val)
            val_loss = float(loss_fn(val_logits, y_val).item())
            val_acc = float((val_logits.argmax(dim=-1) == y_val).float().mean().item())
            dead_frac = float((val_hidden.abs().max(dim=0).values == 0.0).float().mean().item())

        metrics[act] = {
            "val_accuracy": val_acc,
            "val_loss": val_loss,
            "dead_neuron_fraction": dead_frac,
            "num_params": sum(p.numel() for p in model.parameters()),
        }

    return metrics


def run_nn_fundamentals_benchmark(config: NNFundamentalsConfig | None = None) -> dict[str, Any]:
    """Run complete Station 02 init-variance, dying-ReLU, and SwiGLU activation benchmark."""
    cfg = config or NNFundamentalsConfig()
    device = configure_deterministic_torch(cfg.seed)
    return {
        "device": str(device),
        "config": cfg.model_dump(),
        "init_variance": run_init_variance_experiment(cfg),
        "dying_relu_shock": measure_dying_relu_pathology(seed=cfg.seed),
        "activation_benchmark": benchmark_activations_on_nonlinear_task(cfg),
    }


def plot_nn_fundamentals_diagnostics(report: dict[str, Any], out_path: Path | None = None) -> Any:
    """Create 3-panel diagnostic figure: 12-layer activation std, gradient std, and activation comparison."""
    import matplotlib

    if out_path is not None:
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3), dpi=130)
    depth = report["init_variance"]["depth"]
    layers = np.arange(1, depth + 1)
    trajs = report["init_variance"]["trajectories"]

    styles = [
        ("bad_small_relu", "Bad Small (std=0.05)", "o:", "#C62828"),
        ("bad_large_relu", "Bad Large (std=0.50)", "x--", "#EF6C00"),
        ("xavier_tanh", "Xavier/Glorot (Tanh)", "s-", "#1565C0"),
        ("kaiming_relu", "Kaiming/He (ReLU)", "^-", "#2E7D32"),
    ]

    # Panel 1: Forward activation std across 12 layers
    ax0 = axes[0]
    for key, label, fmt, color in styles:
        vals = [max(v, 1e-12) for v in trajs[key]["activation_stds"]]
        ax0.plot(layers, vals, fmt, color=color, linewidth=2.0, markersize=5, label=label)
    ax0.set_yscale("log")
    ax0.set_xlabel("Layer Index")
    ax0.set_ylabel("Activation Std (log)")
    ax0.set_title("12-Layer Forward Activation Variance")
    ax0.grid(True, alpha=0.3)
    ax0.legend(fontsize=8)

    # Panel 2: Backward gradient std across 12 layers
    ax1 = axes[1]
    for key, label, fmt, color in styles:
        vals = [max(v, 1e-12) for v in trajs[key]["gradient_stds"]]
        ax1.plot(layers, vals, fmt, color=color, linewidth=2.0, markersize=5, label=label)
    ax1.set_yscale("log")
    ax1.set_xlabel("Layer Index")
    ax1.set_ylabel("Weight Grad Std (log)")
    ax1.set_title("12-Layer Backward Gradient Stability")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    # Panel 3: Validation accuracy & dying-ReLU shock dead-neuron ratio
    ax2 = axes[2]
    acts = ["relu", "gelu", "silu", "swiglu"]
    x = np.arange(len(acts))
    accs = [report["activation_benchmark"][a]["val_accuracy"] for a in acts]
    dead_shock = [report["dying_relu_shock"][a] for a in acts]
    w = 0.36
    ax2.bar(x - w / 2, accs, width=w, color="#2E7D32", label="Val Accuracy (Ring-XOR)")
    ax2.bar(x + w / 2, dead_shock, width=w, color="#C62828", label="Dead Neurons (Bias Shock)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([a.upper() for a in acts])
    ax2.set_ylim(0.0, 1.15)
    ax2.set_ylabel("Ratio [0, 1]")
    ax2.set_title("Activation Accuracy vs Dying-Neuron Risk")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
    return fig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Station 02 PyTorch Init Variance & Activations Lab")
    parser.add_argument("--out", type=Path, default=None, help="Optional PNG output path for diagnostic figure.")
    args = parser.parse_args(argv)

    report = run_nn_fundamentals_benchmark()
    trajs = report["init_variance"]["trajectories"]
    shock = report["dying_relu_shock"]
    bench = report["activation_benchmark"]

    print(f"Device: {report['device']} | torch={torch.__version__}")
    print(
        f"12-Layer Last Act Std -> bad_small={trajs['bad_small_relu']['activation_stds'][-1]:.2e}, "
        f"bad_large={trajs['bad_large_relu']['activation_stds'][-1]:.2e}, "
        f"xavier_tanh={trajs['xavier_tanh']['activation_stds'][-1]:.3f}, "
        f"kaiming_relu={trajs['kaiming_relu']['activation_stds'][-1]:.3f}"
    )
    print(
        "Bias-Shock Dead Neuron Fraction -> "
        + ", ".join(f"{k}={v:.2%}" for k, v in shock.items())
    )
    print(
        "Ring-XOR Val Accuracy -> "
        + ", ".join(f"{k}={bench[k]['val_accuracy']:.2%} ({bench[k]['num_params']} params)" for k in bench)
    )

    if args.out is not None:
        plot_nn_fundamentals_diagnostics(report, out_path=args.out)
        print(f"Saved diagnostic plot to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
