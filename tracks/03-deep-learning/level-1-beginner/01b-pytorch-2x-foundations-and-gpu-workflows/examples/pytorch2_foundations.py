#!/usr/bin/env python3
"""Station 01b Lab: Modern PyTorch 2.x Foundations, SafeTensors Checkpointing & GPU Workflows."""

from __future__ import annotations

import argparse
import hashlib
import random
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pydantic import BaseModel, Field
from safetensors.torch import load_file, save_file
from torch import nn
from torch.utils.data import DataLoader, Dataset


class PyTorch2LabConfig(BaseModel):
    """Configuration for deterministic PyTorch 2.x engineering foundations benchmark."""

    num_samples: int = Field(default=256, ge=32, le=4096)
    in_features: int = Field(default=16, ge=4, le=128)
    hidden_dim: int = Field(default=32, ge=8, le=256)
    num_classes: int = Field(default=4, ge=2, le=32)
    batch_size: int = Field(default=32, ge=4, le=256)
    eval_repeats: int = Field(default=25, ge=5, le=200)
    seed: int = Field(default=42, ge=0)


class CheckpointManifest(BaseModel):
    """Immutable metadata contract recorded alongside a zero-pickle SafeTensors checkpoint."""

    format: str = "safetensors"
    sha256: str
    num_tensors: int
    total_parameters: int
    bitwise_parity: bool


def configure_deterministic_runtime(seed: int = 42) -> torch.device:
    """Set single-thread CPU discipline and deterministic seeds; select best available device."""
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return select_device("auto")


def select_device(prefer: str = "auto") -> torch.device:
    """Device-agnostic accelerator selector supporting CUDA, Apple MPS, and CPU fallback."""
    if prefer == "cpu":
        return torch.device("cpu")
    if prefer == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if prefer == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ParameterBufferDemoModule(nn.Module):
    """Contrasts nn.Parameter, register_buffer, and an unregistered plain tensor attribute."""

    def __init__(self, in_features: int = 8, out_features: int = 4) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.linspace(0.1, 0.8, steps=out_features * in_features).reshape(out_features, in_features))
        self.register_buffer("running_scale", torch.ones(out_features, dtype=torch.float32))
        # Anti-pattern: plain tensor attribute is invisible to state_dict() and .to(device/dtype)!
        self.plain_attr = torch.ones(out_features, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x @ self.weight.t()) * self.running_scale


def audit_parameter_buffer_discipline(seed: int = 42) -> dict[str, Any]:
    """Prove why plain attributes miss state_dict() and .to() while Parameter and buffer stay tracked."""
    configure_deterministic_runtime(seed)
    mod = ParameterBufferDemoModule(in_features=8, out_features=4)
    state_keys = set(mod.state_dict().keys())
    param_keys = {name for name, _ in mod.named_parameters()}
    buffer_keys = {name for name, _ in mod.named_buffers()}

    # Cast module to float64 via .to() — mirrors .to(device) traversal across registered tensors
    mod_fp64 = mod.to(dtype=torch.float64)
    return {
        "state_dict_keys": sorted(state_keys),
        "weight_in_params": "weight" in param_keys,
        "weight_in_state_dict": "weight" in state_keys,
        "buffer_in_buffers": "running_scale" in buffer_keys,
        "buffer_in_state_dict": "running_scale" in state_keys,
        "buffer_requires_grad": bool(mod.running_scale.requires_grad),
        "plain_in_state_dict": "plain_attr" in state_keys,
        "plain_in_params_or_buffers": ("plain_attr" in param_keys) or ("plain_attr" in buffer_keys),
        "weight_moved_to_fp64": mod_fp64.weight.dtype == torch.float64,
        "buffer_moved_to_fp64": mod_fp64.running_scale.dtype == torch.float64,
        "plain_stuck_at_fp32": mod_fp64.plain_attr.dtype == torch.float32,
    }


class SyntheticTabularDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Deterministic in-memory Dataset returning (features, class_label) tensor pairs."""

    def __init__(self, num_samples: int = 256, in_features: int = 16, num_classes: int = 4, seed: int = 42) -> None:
        gen = torch.Generator().manual_seed(seed)
        self.features = torch.randn(num_samples, in_features, generator=gen, dtype=torch.float32)
        proj = torch.randn(in_features, num_classes, generator=gen, dtype=torch.float32)
        self.labels = (self.features @ proj).argmax(dim=-1).to(torch.long)

    def __len__(self) -> int:
        return int(self.features.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.labels[idx]


def seed_worker(worker_id: int) -> None:
    """Deterministic worker_init_fn for multi-worker PyTorch DataLoaders."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed + worker_id)
    random.seed(worker_seed + worker_id)


def build_seeded_dataloader(
    dataset: Dataset[Any],
    batch_size: int = 32,
    seed: int = 42,
    device: torch.device | None = None,
) -> DataLoader[Any]:
    """Create a reproducible DataLoader with explicit Generator and device-aware pin_memory."""
    gen = torch.Generator().manual_seed(seed)
    use_pin = device is not None and device.type == "cuda"
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=use_pin,
        worker_init_fn=seed_worker,
        generator=gen,
    )


def verify_dataloader_reproducibility(config: PyTorch2LabConfig) -> dict[str, Any]:
    """Prove two independently seeded DataLoaders emit bitwise-identical shuffled batches."""
    ds = SyntheticTabularDataset(
        num_samples=config.num_samples,
        in_features=config.in_features,
        num_classes=config.num_classes,
        seed=config.seed,
    )
    device = select_device("auto")
    loader_a = build_seeded_dataloader(ds, batch_size=config.batch_size, seed=config.seed, device=device)
    loader_b = build_seeded_dataloader(ds, batch_size=config.batch_size, seed=config.seed, device=device)
    loader_diff = build_seeded_dataloader(ds, batch_size=config.batch_size, seed=config.seed + 1, device=device)

    batches_a = list(loader_a)
    batches_b = list(loader_b)
    batches_diff = list(loader_diff)

    exact_match = all(
        torch.equal(xa, xb) and torch.equal(ya, yb)
        for (xa, ya), (xb, yb) in zip(batches_a, batches_b, strict=True)
    )
    different_seed_differs = not torch.equal(batches_a[0][1], batches_diff[0][1])

    return {
        "num_batches": len(batches_a),
        "first_batch_shape": tuple(batches_a[0][0].shape),
        "same_seed_exact_match": exact_match,
        "different_seed_changes_order": different_seed_differs,
        "pin_memory_enabled": bool(loader_a.pin_memory),
        "non_blocking_recommended": device.type == "cuda",
    }


class CompactClassifier(nn.Module):
    """Compact MLP with BatchNorm1d and Dropout to demonstrate train/eval and inference_mode."""

    def __init__(self, in_features: int = 16, hidden_dim: int = 32, num_classes: int = 4) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.drop = nn.Dropout(p=0.35)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.bn1(self.fc1(x)))
        h = self.drop(h)
        return self.fc2(h)


def benchmark_train_eval_inference_modes(config: PyTorch2LabConfig) -> dict[str, Any]:
    """Quantify Dropout/BatchNorm shifts, running_mean mutation, and inference_mode vs no_grad."""
    device = configure_deterministic_runtime(config.seed)
    model = CompactClassifier(config.in_features, config.hidden_dim, config.num_classes).to(device)
    gen = torch.Generator().manual_seed(config.seed)
    x = torch.randn(config.batch_size, config.in_features, generator=gen).to(device)

    # 1. model.train() -> stochastic Dropout + BatchNorm running_mean updates
    model.train()
    rm_before_train = model.bn1.running_mean.clone()
    t0 = time.perf_counter()
    train_outs = [model(x).detach() for _ in range(config.eval_repeats)]
    train_ms = (time.perf_counter() - t0) * 1000.0 / config.eval_repeats
    rm_after_train = model.bn1.running_mean.clone()
    train_out_std = float(torch.stack(train_outs, dim=0).std(dim=0).mean().item())
    bn_mutated_in_train = not torch.equal(rm_before_train, rm_after_train)

    # 2. model.eval() + torch.no_grad()
    model.eval()
    rm_before_eval = model.bn1.running_mean.clone()
    t1 = time.perf_counter()
    with torch.no_grad():
        nograd_outs = [model(x) for _ in range(config.eval_repeats)]
    nograd_ms = (time.perf_counter() - t1) * 1000.0 / config.eval_repeats
    nograd_is_inference = bool(nograd_outs[0].is_inference())

    # 3. model.eval() + torch.inference_mode()
    t2 = time.perf_counter()
    with torch.inference_mode():
        infer_outs = [model(x) for _ in range(config.eval_repeats)]
    infer_ms = (time.perf_counter() - t2) * 1000.0 / config.eval_repeats
    rm_after_eval = model.bn1.running_mean.clone()

    eval_out_std = float(torch.stack(infer_outs, dim=0).std(dim=0).mean().item())
    bn_frozen_in_eval = torch.equal(rm_before_eval, rm_after_eval)
    infer_exact_parity = torch.equal(nograd_outs[0], infer_outs[0])

    return {
        "train_mean_output_std": train_out_std,
        "eval_mean_output_std": eval_out_std,
        "bn_mutated_in_train": bn_mutated_in_train,
        "bn_frozen_in_eval": bn_frozen_in_eval,
        "nograd_requires_grad": bool(nograd_outs[0].requires_grad),
        "nograd_is_inference": nograd_is_inference,
        "inference_mode_requires_grad": bool(infer_outs[0].requires_grad),
        "inference_mode_is_inference": bool(infer_outs[0].is_inference()),
        "nograd_vs_inference_parity": infer_exact_parity,
        "train_ms_per_batch": train_ms,
        "eval_nograd_ms_per_batch": nograd_ms,
        "eval_inference_ms_per_batch": infer_ms,
    }


def save_and_verify_safetensors_checkpoint(
    model: nn.Module,
    checkpoint_path: Path,
) -> CheckpointManifest:
    """Save nn.Module state_dict via SafeTensors (zero pickle), compute SHA-256, and verify bitwise reload."""
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(state, str(checkpoint_path))

    digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    reloaded = load_file(str(checkpoint_path))
    parity = set(state.keys()) == set(reloaded.keys()) and all(
        torch.equal(state[k], reloaded[k]) for k in state
    )
    total_params = sum(p.numel() for p in model.parameters())
    return CheckpointManifest(
        sha256=digest,
        num_tensors=len(reloaded),
        total_parameters=total_params,
        bitwise_parity=parity,
    )


def estimate_training_memory_mb(num_params: int, precision: str = "bf16_amp") -> dict[str, float]:
    """Analytical memory breakdown (MB) for weights, gradients, and AdamW FP32 states."""
    mb = 1024.0 * 1024.0
    if precision == "fp32":
        weights_mb = (num_params * 4.0) / mb
        grads_mb = (num_params * 4.0) / mb
        opt_mb = (num_params * 8.0) / mb  # m and v in FP32
    else:
        # Mixed precision AMP: FP32 master weights (4B) + BF16/FP16 copy (2B) + grads (2B) + AdamW m,v (8B)
        weights_mb = (num_params * 6.0) / mb
        grads_mb = (num_params * 2.0) / mb
        opt_mb = (num_params * 8.0) / mb
    return {
        "weights_mb": weights_mb,
        "grads_mb": grads_mb,
        "optimizer_states_mb": opt_mb,
        "total_mb": weights_mb + grads_mb + opt_mb,
    }


def preview_amp_and_compile_workflow(config: PyTorch2LabConfig) -> dict[str, Any]:
    """Demonstrate device-agnostic torch.amp.autocast(bfloat16) and torch.compile readiness checklist."""
    device = select_device("auto")
    model = CompactClassifier(config.in_features, config.hidden_dim, config.num_classes).to(device).eval()
    gen = torch.Generator().manual_seed(config.seed)
    x = torch.randn(config.batch_size, config.in_features, generator=gen).to(device)

    amp_dtype = torch.bfloat16
    with torch.inference_mode(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype):
        amp_out = model(x)

    return {
        "device": str(device),
        "amp_output_dtype": str(amp_out.dtype),
        "amp_used_bfloat16": amp_out.dtype == torch.bfloat16,
        "torch_compile_available": hasattr(torch, "compile"),
        "ci_execution_mode": "eager_cpu_safe",
        "graph_break_hazards": [
            "Calling .item() or .numpy() inside forward()",
            "Data-dependent Python control flow (if tensor.sum() > 0:)",
            "Dynamic input shapes without dynamic=True",
        ],
    }


def run_pytorch2_foundations_benchmark(config: PyTorch2LabConfig | None = None) -> dict[str, Any]:
    """Run all 5 PyTorch 2.x engineering checks cleanly without leaving temp files."""
    cfg = config or PyTorch2LabConfig()
    device = configure_deterministic_runtime(cfg.seed)
    model = CompactClassifier(cfg.in_features, cfg.hidden_dim, cfg.num_classes)

    with tempfile.TemporaryDirectory(prefix="sdc_t03_s01b_") as tmp_dir:
        ckpt_path = Path(tmp_dir) / "compact_classifier.safetensors"
        manifest = save_and_verify_safetensors_checkpoint(model, ckpt_path)

    memory_profiles = {
        "10M_fp32": estimate_training_memory_mb(10_000_000, precision="fp32"),
        "100M_fp32": estimate_training_memory_mb(100_000_000, precision="fp32"),
        "1B_bf16_amp": estimate_training_memory_mb(1_000_000_000, precision="bf16_amp"),
    }

    return {
        "device": str(device),
        "config": cfg.model_dump(),
        "module_audit": audit_parameter_buffer_discipline(seed=cfg.seed),
        "dataloader": verify_dataloader_reproducibility(cfg),
        "modes": benchmark_train_eval_inference_modes(cfg),
        "checkpoint": manifest.model_dump(),
        "amp_compile": preview_amp_and_compile_workflow(cfg),
        "memory_profiles": memory_profiles,
    }


def plot_pytorch2_diagnostics(report: dict[str, Any], out_path: Path | None = None) -> Any:
    """Create 2-panel diagnostic plot: memory footprint breakdown + train/eval/inference_mode variance & latency."""
    import matplotlib

    if out_path is not None:
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=130)

    # Panel 1: Stacked training memory footprint (Weights vs Grads vs AdamW Optimizer States)
    ax0 = axes[0]
    models = ["10M (FP32)", "100M (FP32)", "1B (BF16 AMP)"]
    keys = ["10M_fp32", "100M_fp32", "1B_bf16_amp"]
    weights_gb = [report["memory_profiles"][k]["weights_mb"] / 1024.0 for k in keys]
    grads_gb = [report["memory_profiles"][k]["grads_mb"] / 1024.0 for k in keys]
    opt_gb = [report["memory_profiles"][k]["optimizer_states_mb"] / 1024.0 for k in keys]

    x = np.arange(len(models))
    ax0.bar(x, weights_gb, label="Weights", color="#1B5E20", width=0.52)
    ax0.bar(x, grads_gb, bottom=weights_gb, label="Gradients", color="#1565C0", width=0.52)
    bottom_opt = [w + g for w, g in zip(weights_gb, grads_gb, strict=True)]
    ax0.bar(x, opt_gb, bottom=bottom_opt, label="AdamW States (m, v)", color="#EF6C00", width=0.52)
    ax0.set_xticks(x)
    ax0.set_xticklabels(models)
    ax0.set_ylabel("Memory Footprint (GB)")
    ax0.set_title("Training Memory Breakdown (Weights + Grads + AdamW)")
    ax0.grid(True, axis="y", alpha=0.3)
    ax0.legend()

    # Panel 2: train() vs eval()+no_grad() vs eval()+inference_mode() latency and output std
    ax1 = axes[1]
    modes = report["modes"]
    mode_labels = ["train()\n(Dropout ON)", "eval() +\nno_grad()", "eval() +\ninference_mode()"]
    latencies = [
        modes["train_ms_per_batch"],
        modes["eval_nograd_ms_per_batch"],
        modes["eval_inference_ms_per_batch"],
    ]
    stds = [modes["train_mean_output_std"], 0.0, modes["eval_mean_output_std"]]

    bars = ax1.bar(mode_labels, latencies, color=["#C62828", "#0277BD", "#2E7D32"], width=0.5)
    ax1.set_ylabel("Mean Batch Latency (ms)")
    ax1.set_title("Mode Latency & Output Variance (Dropout + BatchNorm)")
    ax1.grid(True, axis="y", alpha=0.3)
    for bar, lat, std in zip(bars, latencies, stds, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            lat * 1.03,
            f"{lat:.3f} ms\nstd={std:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
    return fig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Station 01b PyTorch 2.x Foundations & GPU Workflows Lab")
    parser.add_argument("--out", type=Path, default=None, help="Optional PNG output path for diagnostic figure.")
    args = parser.parse_args(argv)

    report = run_pytorch2_foundations_benchmark()
    audit = report["module_audit"]
    dl = report["dataloader"]
    modes = report["modes"]
    ckpt = report["checkpoint"]
    amp = report["amp_compile"]

    print(f"Device: {report['device']} | torch={torch.__version__}")
    print(
        f"Module Audit: param_moved={audit['weight_moved_to_fp64']}, buffer_moved={audit['buffer_moved_to_fp64']}, "
        f"plain_in_state_dict={audit['plain_in_state_dict']}, plain_stuck_fp32={audit['plain_stuck_at_fp32']}"
    )
    print(
        f"DataLoader: batches={dl['num_batches']}, deterministic_parity={dl['same_seed_exact_match']}, "
        f"diff_seed_changes={dl['different_seed_changes_order']}"
    )
    print(
        f"Modes: train_std={modes['train_mean_output_std']:.4f}, eval_std={modes['eval_mean_output_std']:.4f}, "
        f"inference_mode={modes['inference_mode_is_inference']}, bn_frozen={modes['bn_frozen_in_eval']}"
    )
    print(
        f"SafeTensors: bitwise_parity={ckpt['bitwise_parity']}, tensors={ckpt['num_tensors']}, "
        f"sha256={ckpt['sha256'][:16]}..."
    )
    print(f"AMP/Compile: amp_dtype={amp['amp_output_dtype']}, compile_available={amp['torch_compile_available']}")

    if args.out is not None:
        plot_pytorch2_diagnostics(report, out_path=args.out)
        print(f"Saved diagnostic plot to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
