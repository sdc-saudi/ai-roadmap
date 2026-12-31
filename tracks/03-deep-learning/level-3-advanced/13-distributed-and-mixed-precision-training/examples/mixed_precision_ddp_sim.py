#!/usr/bin/env python3
"""Station 13 Lab: IEEE-754 FP16 vs BF16 Real Tensor Audit, PyTorch AMP (BF16 autocast + GradScaler),
Exact Gradient Accumulation Parity (LayerNorm vs Unscaled Bug vs BatchNorm), and DDP/ZeRO/FSDP2 Analyzer.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field

torch.set_num_threads(1)


class DistributedAmpConfig(BaseModel):
    """Deterministic configuration for Station 13 Distributed & Mixed-Precision Training Lab."""

    model_config = ConfigDict(frozen=True)

    input_dim: int = Field(default=16, ge=8)
    hidden_dim: int = Field(default=48, ge=16)
    output_dim: int = Field(default=4, ge=2)
    micro_batch_size: int = Field(default=16, ge=4)
    accum_steps: int = Field(default=4, ge=2)
    model_params_billions: float = Field(default=7.0, gt=0.1)
    gpu_counts: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)
    seed: int = 42


class DistributedAmpReport(BaseModel):
    """Structured Pydantic v2 verification summary for Station 13."""

    model_config = ConfigDict(frozen=True)

    fp16_smallest_normal: float
    fp16_smallest_subnormal: float
    fp16_max_finite: float
    bf16_smallest_normal: float
    bf16_max_finite: float
    fp16_subnormal_is_nonzero: bool
    fp16_below_subnormal_is_zero: bool
    bf16_tiny_is_nonzero: bool
    amp_bf16_output_dtype: str
    amp_master_param_dtype: str
    amp_bf16_loss_abs_diff: float
    scaler_raw_fp16_underflowed: bool
    scaler_rescued_rel_err: float
    scaler_overflow_step_skipped: bool
    scaler_backed_off_scale: float
    scaler_grown_scale: float
    grad_accum_exact_max_diff: float
    grad_accum_unscaled_ratio: float
    grad_accum_batchnorm_max_diff: float
    ddp_allreduce_max_diff: float
    ddp_7b_gb_per_gpu_8n: float
    zero1_7b_gb_per_gpu_8n: float
    zero2_7b_gb_per_gpu_8n: float
    fsdp2_7b_gb_per_gpu_8n: float
    ring_allreduce_comm_factor_8n: float


def set_deterministic_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def inspect_ieee754_fp16_vs_bf16() -> dict[str, Any]:
    """Directly verify IEEE-754 float16 vs bfloat16 limits using torch.finfo and real tensors."""
    f16_info = torch.finfo(torch.float16)
    bf16_info = torch.finfo(torch.bfloat16)

    # Exact IEEE-754 float16 subnormal boundary: 2^-24 (~5.96e-8) > 0, while 2^-26 underflows to 0.0
    subnormal_val = 2.0**-24
    underflow_val = 2.0**-26
    tiny_bf16_val = 1.0e-30

    fp16_sub = float(torch.tensor(subnormal_val, dtype=torch.float16).item())
    fp16_under = float(torch.tensor(underflow_val, dtype=torch.float16).item())
    bf16_tiny = float(torch.tensor(tiny_bf16_val, dtype=torch.bfloat16).item())

    # Sweep magnitudes from 1e-36 to 1e5 for diagnostic plotting
    exponents = np.linspace(-36.0, 5.0, 120)
    mags = 10.0**exponents
    fp16_rel_err: list[float] = []
    bf16_rel_err: list[float] = []
    for m in mags:
        t16 = float(torch.tensor(m, dtype=torch.float16).item())
        tbf = float(torch.tensor(m, dtype=torch.bfloat16).item())
        err16 = 1.0 if (not math.isfinite(t16) or t16 == 0.0) else abs(t16 - m) / m
        errbf = 1.0 if (not math.isfinite(tbf) or tbf == 0.0) else abs(tbf - m) / m
        fp16_rel_err.append(min(err16, 1.0))
        bf16_rel_err.append(min(errbf, 1.0))

    return {
        "fp16_smallest_normal": float(f16_info.tiny),  # 2^-14 ~= 6.1035e-5
        "fp16_smallest_subnormal": float(fp16_sub),  # 2^-24 ~= 5.9605e-8
        "fp16_max_finite": float(f16_info.max),  # 65504.0
        "bf16_smallest_normal": float(bf16_info.tiny),  # 2^-126 ~= 1.175e-38
        "bf16_max_finite": float(bf16_info.max),  # ~3.39e38
        "fp16_subnormal_is_nonzero": fp16_sub > 0.0,
        "fp16_below_subnormal_is_zero": fp16_under == 0.0,
        "bf16_tiny_is_nonzero": bf16_tiny > 0.0,
        "sweep_exponents": exponents.tolist(),
        "fp16_rel_err": fp16_rel_err,
        "bf16_rel_err": bf16_rel_err,
    }


@dataclass
class DeterministicGradScaler:
    """Deterministic GradScaler state machine operating on real PyTorch FP16 tensors."""

    scale: float = 65536.0
    growth_factor: float = 2.0
    backoff_factor: float = 0.5
    growth_interval: int = 3
    good_steps: int = 0

    def quantize_scaled_fp16(self, grad_fp32: torch.Tensor) -> torch.Tensor:
        """Scale FP32 gradient and cast to real torch.float16."""
        return (grad_fp32 * self.scale).to(torch.float16)

    def unscale_and_step(self, scaled_grad_fp16: torch.Tensor) -> tuple[bool, torch.Tensor | None]:
        """Detect inf/NaN, skip step & backoff by 0.5 on overflow, or unscale and grow after clean steps."""
        scaled_fp32 = scaled_grad_fp16.float()
        if not bool(torch.isfinite(scaled_fp32).all().item()):
            self.scale = max(1.0, self.scale * self.backoff_factor)
            self.good_steps = 0
            return False, None
        unscaled = scaled_fp32 / self.scale
        self.good_steps += 1
        if self.good_steps >= self.growth_interval:
            self.scale *= self.growth_factor
            self.good_steps = 0
        return True, unscaled


def run_amp_and_gradscaler_audit(config: DistributedAmpConfig, device: torch.device) -> dict[str, Any]:
    """Run real torch.amp.autocast(BF16) forward pass + deterministic FP16 GradScaler rescue & backoff."""
    set_deterministic_seed(config.seed)
    model = nn.Sequential(
        nn.Linear(config.input_dim, config.hidden_dim),
        nn.LayerNorm(config.hidden_dim),
        nn.SiLU(),
        nn.Linear(config.hidden_dim, config.output_dim),
    ).to(device)
    x = torch.randn(config.micro_batch_size, config.input_dim, device=device)
    y = torch.randint(0, config.output_dim, (config.micro_batch_size,), device=device)

    out_fp32 = model(x)
    loss_fp32 = float(F.cross_entropy(out_fp32, y).item())

    amp_device_type = "cuda" if device.type == "cuda" else "cpu"
    with torch.amp.autocast(device_type=amp_device_type, dtype=torch.bfloat16):
        out_bf16 = model(x)
        loss_bf16 = F.cross_entropy(out_bf16.float(), y)
    loss_bf16.backward()

    # Deterministic FP16 GradScaler rescue of sub-subnormal gradients (< 2^-25 ~= 2.98e-8)
    tiny_grad = torch.tensor([1.5e-8, -2.0e-8], dtype=torch.float32)
    raw_fp16 = tiny_grad.to(torch.float16)
    raw_underflowed = bool((raw_fp16 == 0.0).all().item())

    scaler = DeterministicGradScaler(scale=65536.0, growth_factor=2.0, backoff_factor=0.5, growth_interval=3)
    scaled_fp16 = scaler.quantize_scaled_fp16(tiny_grad)
    ok_rescue, rescued = scaler.unscale_and_step(scaled_fp16)
    assert ok_rescue and rescued is not None
    rescued_rel_err = float(((rescued - tiny_grad).abs() / tiny_grad.abs()).max().item())

    # Inject overflow (> 65504 in FP16 -> inf) to verify step skip & 0.5x backoff
    overflow_fp16 = scaler.quantize_scaled_fp16(torch.tensor([10.0, 1.0], dtype=torch.float32))
    ok_overflow, _ = scaler.unscale_and_step(overflow_fp16)
    backed_off_scale = scaler.scale

    # Run 3 clean steps to verify growth_factor=2.0 recovery
    for _ in range(3):
        ok_clean, _ = scaler.unscale_and_step(scaler.quantize_scaled_fp16(tiny_grad))
        assert ok_clean
    grown_scale = scaler.scale

    master_dtype = str(next(model.parameters()).dtype).replace("torch.", "")
    out_dtype = str(out_bf16.dtype).replace("torch.", "")

    return {
        "amp_bf16_output_dtype": out_dtype,
        "amp_master_param_dtype": master_dtype,
        "amp_bf16_loss_abs_diff": abs(loss_fp32 - float(loss_bf16.item())),
        "scaler_raw_fp16_underflowed": raw_underflowed,
        "scaler_rescued_rel_err": rescued_rel_err,
        "scaler_overflow_step_skipped": not ok_overflow,
        "scaler_backed_off_scale": backed_off_scale,
        "scaler_grown_scale": grown_scale,
    }


def _build_norm_mlp(config: DistributedAmpConfig, norm_kind: str) -> nn.Module:
    norm_layer: nn.Module = (
        nn.LayerNorm(config.hidden_dim) if norm_kind == "layernorm" else nn.BatchNorm1d(config.hidden_dim)
    )
    return nn.Sequential(
        nn.Linear(config.input_dim, config.hidden_dim),
        norm_layer,
        nn.GELU(),
        nn.Linear(config.hidden_dim, config.output_dim),
    )


def _flatten_grads(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.grad.detach().reshape(-1) for p in model.parameters() if p.grad is not None])


def run_gradient_accumulation_audit(config: DistributedAmpConfig, device: torch.device) -> dict[str, Any]:
    """Prove exact K=4 gradient accumulation parity on LayerNorm, expose missing '/ K' bug & BatchNorm failure."""
    set_deterministic_seed(config.seed + 11)
    k_steps = config.accum_steps
    total_batch = config.micro_batch_size * k_steps
    x = torch.randn(total_batch, config.input_dim, device=device)
    y = torch.randint(0, config.output_dim, (total_batch,), device=device)

    # 1. LayerNorm MLP: Full batch vs Proper (loss / K) vs Buggy (missing / K)
    base_ln = _build_norm_mlp(config, "layernorm").to(device)
    init_state = {k: v.detach().clone() for k, v in base_ln.state_dict().items()}

    # Full batch
    base_ln.zero_grad(set_to_none=True)
    F.cross_entropy(base_ln(x), y).backward()
    g_full = _flatten_grads(base_ln).clone()

    # Exact micro-batch accumulation with loss / K
    m_accum = _build_norm_mlp(config, "layernorm").to(device)
    m_accum.load_state_dict(init_state)
    m_accum.zero_grad(set_to_none=True)
    for step in range(k_steps):
        s = step * config.micro_batch_size
        e = s + config.micro_batch_size
        (F.cross_entropy(m_accum(x[s:e]), y[s:e]) / float(k_steps)).backward()
    g_accum = _flatten_grads(m_accum).clone()

    # Buggy micro-batch accumulation missing / K
    m_bug = _build_norm_mlp(config, "layernorm").to(device)
    m_bug.load_state_dict(init_state)
    m_bug.zero_grad(set_to_none=True)
    for step in range(k_steps):
        s = step * config.micro_batch_size
        e = s + config.micro_batch_size
        F.cross_entropy(m_bug(x[s:e]), y[s:e]).backward()
    g_bug = _flatten_grads(m_bug).clone()

    exact_max_diff = float((g_full - g_accum).abs().max().item())
    unscaled_ratio = float((g_bug.norm() / g_full.norm().clamp(min=1e-12)).item())

    # 2. BatchNorm1d MLP: micro-batch statistics break exact equivalence
    base_bn = _build_norm_mlp(config, "batchnorm").to(device)
    bn_state = {k: v.detach().clone() for k, v in base_bn.state_dict().items()}
    base_bn.train()
    base_bn.zero_grad(set_to_none=True)
    F.cross_entropy(base_bn(x), y).backward()
    g_bn_full = _flatten_grads(base_bn).clone()

    m_bn_accum = _build_norm_mlp(config, "batchnorm").to(device)
    m_bn_accum.load_state_dict(bn_state)
    m_bn_accum.train()
    m_bn_accum.zero_grad(set_to_none=True)
    for step in range(k_steps):
        s = step * config.micro_batch_size
        e = s + config.micro_batch_size
        (F.cross_entropy(m_bn_accum(x[s:e]), y[s:e]) / float(k_steps)).backward()
    g_bn_accum = _flatten_grads(m_bn_accum).clone()
    bn_max_diff = float((g_bn_full - g_bn_accum).abs().max().item())

    return {
        "exact_max_diff": exact_max_diff,
        "unscaled_ratio": unscaled_ratio,
        "unscaled_max_diff": float((g_bug - g_full).abs().max().item()),
        "batchnorm_max_diff": bn_max_diff,
        "full_grad_norm": float(g_full.norm().item()),
        "accum_grad_norm": float(g_accum.norm().item()),
        "bug_grad_norm": float(g_bug.norm().item()),
    }


def ddp_ring_allreduce_mean(worker_grads: list[torch.Tensor]) -> torch.Tensor:
    """Exact Ring All-Reduce gradient averaging across N data-parallel ranks."""
    stacked = torch.stack(worker_grads, dim=0)
    return stacked.mean(dim=0)


def analyze_ddp_zero_fsdp2_memory(
    params_billions: float = 7.0,
    gpu_counts: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64),
) -> dict[str, Any]:
    """Exact analytical per-GPU VRAM (GB) for mixed-precision AdamW (2P weights + 2P grads + 12P opt = 16P)."""
    psi = params_billions * 1e9
    gib = float(1024**3)
    ddp_gb: list[float] = []
    zero1_gb: list[float] = []
    zero2_gb: list[float] = []
    fsdp2_gb: list[float] = []
    ring_comm_gb: list[float] = []
    fsdp2_comm_gb: list[float] = []

    for n in gpu_counts:
        # Weights=2P (BF16), Grads=2P (BF16), AdamW FP32 master+m+v = 12P
        ddp_bytes = 16.0 * psi
        z1_bytes = (4.0 + 12.0 / n) * psi
        z2_bytes = (2.0 + 14.0 / n) * psi
        z3_bytes = (16.0 / n) * psi
        # Ring All-Reduce volume per GPU for BF16 grads (2P bytes): 2 * (N-1)/N * 2P
        comm_ar_bytes = 2.0 * ((n - 1.0) / n) * (2.0 * psi)
        # ZeRO-3 / FSDP2 adds forward All-Gather of weights (1.5x DDP comm volume)
        comm_z3_bytes = 3.0 * ((n - 1.0) / n) * (2.0 * psi)

        ddp_gb.append(ddp_bytes / gib)
        zero1_gb.append(z1_bytes / gib)
        zero2_gb.append(z2_bytes / gib)
        fsdp2_gb.append(z3_bytes / gib)
        ring_comm_gb.append(comm_ar_bytes / gib)
        fsdp2_comm_gb.append(comm_z3_bytes / gib)

    return {
        "params_billions": params_billions,
        "gpu_counts": list(gpu_counts),
        "ddp_gb": ddp_gb,
        "zero1_gb": zero1_gb,
        "zero2_gb": zero2_gb,
        "fsdp2_gb": fsdp2_gb,
        "ring_comm_gb": ring_comm_gb,
        "fsdp2_comm_gb": fsdp2_comm_gb,
    }


def run_distributed_amp_lab(
    config: DistributedAmpConfig | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run complete Station 13 lab: IEEE-754, AMP/GradScaler, GradAccum, and DDP/ZeRO/FSDP2."""
    cfg = config or DistributedAmpConfig()
    dev = device or torch.device("cpu")
    set_deterministic_seed(cfg.seed)

    ieee = inspect_ieee754_fp16_vs_bf16()
    amp = run_amp_and_gradscaler_audit(cfg, device=dev)
    accum = run_gradient_accumulation_audit(cfg, device=dev)
    mem = analyze_ddp_zero_fsdp2_memory(params_billions=cfg.model_params_billions, gpu_counts=cfg.gpu_counts)

    # Verify DDP Ring All-Reduce mean across 8 workers
    worker_grads = [torch.randn(32, device=dev) for _ in range(8)]
    synced = ddp_ring_allreduce_mean(worker_grads)
    ref_mean = sum(worker_grads) / 8.0
    allreduce_diff = float((synced - ref_mean).abs().max().item())

    idx8 = mem["gpu_counts"].index(8)
    ring_factor_8 = 2.0 * (8 - 1) / 8.0  # 1.75

    summary = DistributedAmpReport(
        fp16_smallest_normal=ieee["fp16_smallest_normal"],
        fp16_smallest_subnormal=ieee["fp16_smallest_subnormal"],
        fp16_max_finite=ieee["fp16_max_finite"],
        bf16_smallest_normal=ieee["bf16_smallest_normal"],
        bf16_max_finite=ieee["bf16_max_finite"],
        fp16_subnormal_is_nonzero=ieee["fp16_subnormal_is_nonzero"],
        fp16_below_subnormal_is_zero=ieee["fp16_below_subnormal_is_zero"],
        bf16_tiny_is_nonzero=ieee["bf16_tiny_is_nonzero"],
        amp_bf16_output_dtype=amp["amp_bf16_output_dtype"],
        amp_master_param_dtype=amp["amp_master_param_dtype"],
        amp_bf16_loss_abs_diff=amp["amp_bf16_loss_abs_diff"],
        scaler_raw_fp16_underflowed=amp["scaler_raw_fp16_underflowed"],
        scaler_rescued_rel_err=amp["scaler_rescued_rel_err"],
        scaler_overflow_step_skipped=amp["scaler_overflow_step_skipped"],
        scaler_backed_off_scale=amp["scaler_backed_off_scale"],
        scaler_grown_scale=amp["scaler_grown_scale"],
        grad_accum_exact_max_diff=accum["exact_max_diff"],
        grad_accum_unscaled_ratio=accum["unscaled_ratio"],
        grad_accum_batchnorm_max_diff=accum["batchnorm_max_diff"],
        ddp_allreduce_max_diff=allreduce_diff,
        ddp_7b_gb_per_gpu_8n=mem["ddp_gb"][idx8],
        zero1_7b_gb_per_gpu_8n=mem["zero1_gb"][idx8],
        zero2_7b_gb_per_gpu_8n=mem["zero2_gb"][idx8],
        fsdp2_7b_gb_per_gpu_8n=mem["fsdp2_gb"][idx8],
        ring_allreduce_comm_factor_8n=ring_factor_8,
    )

    return {
        "summary": summary.model_dump(),
        "ieee754": ieee,
        "amp": amp,
        "grad_accum": accum,
        "memory": mem,
    }


def plot_distributed_amp_diagnostics(
    report: dict[str, Any],
    out_path: str | Path | None = None,
) -> Any:
    """Create 3-panel plot: IEEE-754 FP16 vs BF16 Underflow, GradAccum Parity vs Bugs, DDP/ZeRO/FSDP2 VRAM."""
    import matplotlib

    if out_path is not None:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=130)

    # Panel 1: IEEE-754 FP16 vs BF16 Relative Error & Underflow Boundary
    ax1 = axes[0]
    ieee = report["ieee754"]
    exps = np.array(ieee["sweep_exponents"])
    ax1.plot(exps, ieee["fp16_rel_err"], color="#d62728", lw=2.2, label="FP16 (5-bit exp, 10-bit mant)")
    ax1.plot(exps, ieee["bf16_rel_err"], color="#1f77b4", lw=2.2, ls="--", label="BF16 (8-bit exp, 7-bit mant)")
    ax1.axvline(math.log10(2.0**-14), color="#ff7f0e", ls=":", lw=1.4, label="FP16 min normal (2^-14)")
    ax1.axvline(math.log10(2.0**-24), color="#9467bd", ls=":", lw=1.4, label="FP16 min subnormal (2^-24)")
    ax1.set_title("IEEE-754 Real Tensor Range: FP16 vs BF16")
    ax1.set_xlabel("log10(|x|) Magnitude")
    ax1.set_ylabel("Relative Representation Error (1.0 = Underflow/Inf)")
    ax1.set_ylim(-0.04, 1.08)
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=7.3, loc="center right")

    # Panel 2: Gradient Accumulation Parity vs Missing / K Bug vs BatchNorm
    ax2 = axes[1]
    acc = report["grad_accum"]
    labels = ["LayerNorm\n(loss / K)", "BatchNorm\n(loss / K)", "LayerNorm\n(missing / K)"]
    diffs = [
        max(acc["exact_max_diff"], 1e-8),
        max(acc["batchnorm_max_diff"], 1e-8),
        max(acc["unscaled_max_diff"], 1e-8),
    ]
    colors = ["#2ca02c", "#ff7f0e", "#d62728"]
    bars = ax2.bar(labels, diffs, color=colors, width=0.55)
    ax2.set_yscale("log")
    ax2.set_ylim(1e-8, max(diffs) * 10.0)
    for bar, val in zip(bars, diffs, strict=True):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, val * 1.35, f"{val:.1e}", ha="center", va="bottom", fontsize=8.5)
    ax2.set_title("Gradient Accumulation Max |diff| vs Full Batch (K=4)")
    ax2.set_ylabel("Max Abs Grad Diff (log scale)")
    ax2.grid(axis="y", alpha=0.25)

    # Panel 3: DDP vs ZeRO-1/2/3 (FSDP2) Per-GPU State Memory for 7B Model
    ax3 = axes[2]
    mem = report["memory"]
    ns = mem["gpu_counts"]
    ax3.plot(ns, mem["ddp_gb"], "o-", color="#d62728", lw=2.0, label="DDP (16P replicated)")
    ax3.plot(ns, mem["zero1_gb"], "s--", color="#ff7f0e", lw=2.0, label="ZeRO-1 (4P + 12P/N)")
    ax3.plot(ns, mem["zero2_gb"], "^-.", color="#9467bd", lw=2.0, label="ZeRO-2 (2P + 14P/N)")
    ax3.plot(ns, mem["fsdp2_gb"], "D-", color="#1f77b4", lw=2.2, label="ZeRO-3 / FSDP2 (16P/N)")
    ax3.axhline(80.0, color="#2ca02c", ls=":", lw=1.4, label="80 GB H100 VRAM ceiling")
    ax3.set_xscale("log", base=2)
    ax3.set_xticks(ns)
    ax3.set_xticklabels([str(n) for n in ns])
    ax3.set_title(f"Per-GPU State VRAM ({mem['params_billions']:.0f}B BF16+AdamW Model)")
    ax3.set_xlabel("Number of GPUs (N)")
    ax3.set_ylabel("State Memory per GPU (GiB)")
    ax3.grid(alpha=0.25)
    ax3.legend(fontsize=7.5, loc="upper right")

    fig.tight_layout()
    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=130)
        plt.close(fig)
    return fig


def main() -> int:
    parser = argparse.ArgumentParser(description="Station 13: IEEE-754, AMP/GradScaler, GradAccum & DDP/FSDP2 Lab")
    parser.add_argument("--out", type=str, default="", help="Optional path to save diagnostic PNG.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report = run_distributed_amp_lab(device=device)
    s = report["summary"]

    print(
        f"[IEEE-754] FP16 min_normal={s['fp16_smallest_normal']:.4e} | "
        f"min_subnormal={s['fp16_smallest_subnormal']:.4e} (nonzero={s['fp16_subnormal_is_nonzero']}) | "
        f"below_2^-25_zero={s['fp16_below_subnormal_is_zero']} | BF16 min_normal={s['bf16_smallest_normal']:.3e}"
    )
    print(
        f"[AMP + GradScaler] autocast_out={s['amp_bf16_output_dtype']} | master={s['amp_master_param_dtype']} | "
        f"raw_fp16_underflow={s['scaler_raw_fp16_underflowed']} | rescued_rel_err={s['scaler_rescued_rel_err']:.2e} | "
        f"backoff={s['scaler_backed_off_scale']:.0f} -> grown={s['scaler_grown_scale']:.0f}"
    )
    print(
        f"[GradAccum K=4] exact_diff={s['grad_accum_exact_max_diff']:.2e} | "
        f"missing_/K_ratio={s['grad_accum_unscaled_ratio']:.4f}x | "
        f"batchnorm_diff={s['grad_accum_batchnorm_max_diff']:.4e}"
    )
    print(
        f"[7B @ 8 GPUs] DDP={s['ddp_7b_gb_per_gpu_8n']:.1f} GiB | ZeRO-1={s['zero1_7b_gb_per_gpu_8n']:.1f} GiB | "
        f"ZeRO-2={s['zero2_7b_gb_per_gpu_8n']:.1f} GiB | FSDP2={s['fsdp2_7b_gb_per_gpu_8n']:.1f} GiB | "
        f"AllReduce_diff={s['ddp_allreduce_max_diff']:.2e}"
    )

    if args.out:
        plot_distributed_amp_diagnostics(report, out_path=args.out)
        print(f"Saved diagnostic plot to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
