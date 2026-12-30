#!/usr/bin/env python3
"""Station 18: Real PyTorch Activation Checkpointing, 3D Parallelism (FSDP2/TP/PP) & Modern Scaling Laws Lab.

Demonstrates:
1. Real `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`:
   builds an 8-block Pre-Norm RMSNorm+SwiGLU residual stack and verifies exact numerical
   gradient parity (`max_grad_abs_diff < 1e-5`) between standard backprop and activation-
   checkpointed backprop, while quantifying O(L) vs O(sqrt(L)) vs O(1) activation VRAM
   and the ~1/3 extra recomputation FLOP trade-off.
2. Exact Binary GiB (2^30 bytes) 3D Parallelism (DDP/ZeRO/FSDP2/TP/PP) & Modern Interconnects:
   models per-GPU VRAM for 7B and 70B models against H100 (80 GiB) and B200 (192 GiB) ceilings,
   computes 1F1B Pipeline Parallelism bubble fraction (p-1)/(p-1+m), and benchmarks Ring
   AllReduce communication & scaling efficiency on H100 NVLink (900 GB/s), B200 NVLink 5
   (1800 GB/s), InfiniBand NDR (400 Gbps), and 100GbE.
3. Modern Scaling Laws (Chinchilla vs Inference-Optimal Over-Training vs Test-Time Compute):
   contrasts Chinchilla compute-optimal C = 6*N*D (D ~ 20*N) against iso-loss total lifetime
   TCO C_total = 6*N*D + 2*N*D_inf (proving over-training D >> 20*N minimizes total cost at
   high serving query volume) and test-time compute allocation.
"""

from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from torch.utils.checkpoint import checkpoint

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BYTES_PER_MIB = 1024**2
BYTES_PER_GIB = 1024**3


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class TrainingScaleConfig(BaseModel):
    """Configuration for Station 18 activation checkpointing, 3D parallelism & scaling laws lab."""

    model_config = ConfigDict(frozen=True)

    num_blocks: int = Field(default=8, ge=4)
    d_model: int = Field(default=32, ge=16)
    d_ff: int = Field(default=64, ge=32)
    batch_size: int = Field(default=8, ge=4)
    seq_len: int = Field(default=12, ge=4)
    seed: int = Field(default=42)


class ActivationCheckpointingAudit(BaseModel):
    """Exact gradient parity and memory/FLOP scaling for PyTorch activation checkpointing."""

    model_config = ConfigDict(frozen=True)

    num_blocks: int
    standard_loss: float
    checkpointed_loss: float
    loss_abs_diff: float
    max_grad_abs_diff: float
    parity_passed: bool
    depths: list[int]
    standard_act_gib_by_depth: list[float]
    sqrt_ckpt_act_gib_by_depth: list[float]
    full_ckpt_act_gib_by_depth: list[float]
    recompute_flop_multiplier: float


class ParallelPlanRow(BaseModel):
    """Exact binary GiB (2^30 bytes) per-GPU memory & feasibility plan."""

    model_config = ConfigDict(frozen=True)

    label: str
    params_b: float
    dp_size: int
    tp_size: int
    pp_size: int
    zero_stage: int
    weights_gib: float
    grads_gib: float
    optimizer_gib: float
    activations_gib: float
    total_gib: float
    pp_bubble_fraction: float
    fits_h100_80gib: bool
    fits_b200_192gib: bool


class InterconnectAllReduceRow(BaseModel):
    """Ring AllReduce communication latency and scaling efficiency across modern interconnects."""

    model_config = ConfigDict(frozen=True)

    interconnect: str
    bidirectional_gb_s: float
    unidirectional_gb_s: float
    allreduce_ms: float
    scaling_efficiency: float


class IsoLossTcoPoint(BaseModel):
    """Iso-loss model allocation comparing training FLOPs vs lifetime serving FLOPs."""

    model_config = ConfigDict(frozen=True)

    tokens_per_param: float
    params_b: float
    tokens_t: float
    train_flops_e23: float
    serve_flops_e23: float
    total_tco_flops_e23: float


class ScalingLawsAudit(BaseModel):
    """Chinchilla compute-optimal vs inference-optimal over-training & test-time compute."""

    model_config = ConfigDict(frozen=True)

    chinchilla_budget_flops: float
    chinchilla_params_b: float
    chinchilla_tokens_b: float
    target_loss: float
    lifetime_serve_tokens_t: float
    tco_curve: list[IsoLossTcoPoint]
    chinchilla_tco_e23: float
    best_overtrained_ratio: float
    best_overtrained_params_b: float
    best_overtrained_tco_e23: float
    tco_savings_pct: float
    test_time_extra_flops_ratio: float


class TrainingAtScaleReport(BaseModel):
    """Aggregated Station 18 activation checkpointing, 3D parallelism & scaling laws report."""

    model_config = ConfigDict(frozen=True)

    device: str
    checkpointing: ActivationCheckpointingAudit
    plans_7b: list[ParallelPlanRow]
    plans_70b: list[ParallelPlanRow]
    interconnects_7b: list[InterconnectAllReduceRow]
    scaling_laws: ScalingLawsAudit


class PreNormSwiGLUBlock(nn.Module):
    """Pre-Norm RMSNorm + SwiGLU residual block matching modern LLM layers."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        return x + self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))


class DeepPreNormResidualStack(nn.Module):
    """8-layer Pre-Norm residual stack supporting non-reentrant activation checkpointing."""

    def __init__(self, num_blocks: int, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([PreNormSwiGLUBlock(d_model, d_ff) for _ in range(num_blocks)])
        self.out_norm = nn.RMSNorm(d_model)
        self.head = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor, use_checkpoint: bool = False) -> torch.Tensor:
        h = x
        for block in self.blocks:
            h = checkpoint(block, h, use_reentrant=False) if use_checkpoint else block(h)
        return self.head(self.out_norm(h))


def verify_activation_checkpointing(
    cfg: TrainingScaleConfig,
    device: torch.device,
) -> ActivationCheckpointingAudit:
    """Verify exact gradient parity between standard and checkpointed backprop + analytical VRAM curves."""
    _seed_everything(cfg.seed)
    base_stack = DeepPreNormResidualStack(cfg.num_blocks, cfg.d_model, cfg.d_ff).to(device)
    ckpt_stack = copy.deepcopy(base_stack)

    x = torch.randn(cfg.batch_size, cfg.seq_len, cfg.d_model, device=device)
    target = torch.randn_like(x)

    # Standard backprop
    out_std = base_stack(x, use_checkpoint=False)
    loss_std = F.mse_loss(out_std, target)
    loss_std.backward()

    # Non-reentrant checkpointed backprop
    out_ckpt = ckpt_stack(x, use_checkpoint=True)
    loss_ckpt = F.mse_loss(out_ckpt, target)
    loss_ckpt.backward()

    max_grad_diff = 0.0
    for (_, p_std), (_, p_ckpt) in zip(base_stack.named_parameters(), ckpt_stack.named_parameters(), strict=True):
        assert p_std.grad is not None and p_ckpt.grad is not None
        diff = float((p_std.grad - p_ckpt.grad).abs().max().item())
        if diff > max_grad_diff:
            max_grad_diff = diff

    loss_diff = abs(float(loss_std.item()) - float(loss_ckpt.item()))

    # Analytical activation VRAM curves across depth L for 70B-class layer (B=4, S=2048, d=8192, H=64, d_ff=28672, BF16)
    b, s, d, h, d_ff, elem = 4, 2048, 8192, 64, 28672, 2
    # Per-layer full activation bytes (scores + projections + SwiGLU intermediates)
    full_layer_bytes = (2 * b * h * s * s + 7 * b * s * d + 3 * b * s * d_ff) * elem
    # Single boundary residual tensor saved per checkpointed block: B * S * d * bytes
    boundary_bytes = b * s * d * elem

    depths = [8, 16, 32, 64, 80]
    std_gib: list[float] = []
    sqrt_gib: list[float] = []
    full_ckpt_gib: list[float] = []
    for depth in depths:
        std_gib.append(round((depth * full_layer_bytes) / BYTES_PER_GIB, 2))
        seg = math.sqrt(depth)
        sqrt_gib.append(round((seg * boundary_bytes + seg * full_layer_bytes) / BYTES_PER_GIB, 2))
        full_ckpt_gib.append(round((depth * boundary_bytes + full_layer_bytes) / BYTES_PER_GIB, 2))

    # Standard fwd+bwd = 1 fwd + 2 bwd = 3x fwd; full checkpointing adds 1 extra fwd recompute = 4/3 = 1.333x
    return ActivationCheckpointingAudit(
        num_blocks=cfg.num_blocks,
        standard_loss=round(float(loss_std.item()), 6),
        checkpointed_loss=round(float(loss_ckpt.item()), 6),
        loss_abs_diff=round(loss_diff, 9),
        max_grad_abs_diff=round(max_grad_diff, 9),
        parity_passed=(max_grad_diff < 1e-5 and loss_diff < 1e-6),
        depths=depths,
        standard_act_gib_by_depth=std_gib,
        sqrt_ckpt_act_gib_by_depth=sqrt_gib,
        full_ckpt_act_gib_by_depth=full_ckpt_gib,
        recompute_flop_multiplier=round(4.0 / 3.0, 4),
    )


def plan_3d_parallel_memory(
    label: str,
    params_b: float,
    dp_size: int,
    tp_size: int,
    pp_size: int,
    zero_stage: int,
    micro_batches: int = 16,
    base_act_gib: float = 12.0,
    checkpointed: bool = True,
) -> ParallelPlanRow:
    """Exact binary GiB (2^30 bytes) per-GPU memory planner for DDP / ZeRO / FSDP2 / TP / PP.

    Mixed-precision AdamW model state = 16 bytes/param:
      - BF16 weights: 2 B/param
      - BF16 gradients: 2 B/param
      - FP32 master weights + Adam m & v: 12 B/param
    Model parallelism (TP * PP) shards weights/grads/optimizer first; DP ZeRO/FSDP2 shards across DP ranks.
    """
    if zero_stage not in (0, 1, 2, 3):
        raise ValueError("zero_stage must be 0, 1, 2, or 3")

    total_params = params_b * 1e9
    mp_shard = float(tp_size * pp_size)
    p_per_mp = total_params / mp_shard

    w_bytes = p_per_mp * 2.0 / (dp_size if zero_stage == 3 else 1)
    g_bytes = p_per_mp * 2.0 / (dp_size if zero_stage >= 2 else 1)
    opt_bytes = p_per_mp * 12.0 / (dp_size if zero_stage >= 1 else 1)

    # Activation memory scales inversely with TP (sequence/tensor parallel) & PP, and shrinks ~5x under checkpointing
    ckpt_factor = 0.20 if checkpointed else 1.0
    act_gib = (base_act_gib * ckpt_factor) / (tp_size * pp_size)

    w_gib = w_bytes / BYTES_PER_GIB
    g_gib = g_bytes / BYTES_PER_GIB
    opt_gib = opt_bytes / BYTES_PER_GIB
    total_gib = w_gib + g_gib + opt_gib + act_gib

    pp_bubble = (pp_size - 1) / (pp_size - 1 + micro_batches) if pp_size > 1 else 0.0

    return ParallelPlanRow(
        label=label,
        params_b=params_b,
        dp_size=dp_size,
        tp_size=tp_size,
        pp_size=pp_size,
        zero_stage=zero_stage,
        weights_gib=round(w_gib, 2),
        grads_gib=round(g_gib, 2),
        optimizer_gib=round(opt_gib, 2),
        activations_gib=round(act_gib, 2),
        total_gib=round(total_gib, 2),
        pp_bubble_fraction=round(pp_bubble, 4),
        fits_h100_80gib=(total_gib <= 80.0),
        fits_b200_192gib=(total_gib <= 192.0),
    )


def ring_allreduce_time_ms(
    params_b: float,
    num_gpus: int,
    unidirectional_gb_s: float,
    bytes_per_grad: int = 2,
) -> float:
    """Ring AllReduce per-GPU transferred bytes: 2 * ((N - 1) / N) * M_bytes over unidirectional link."""
    if num_gpus <= 1:
        return 0.0
    total_bytes = params_b * 1e9 * bytes_per_grad
    transferred_bytes = 2.0 * ((num_gpus - 1) / num_gpus) * total_bytes
    bw_bytes_per_ms = (unidirectional_gb_s * 1e9) / 1000.0
    return round(transferred_bytes / bw_bytes_per_ms, 3)


def analyze_interconnects(params_b: float = 7.0, num_gpus: int = 8, compute_ms: float = 180.0) -> list[InterconnectAllReduceRow]:
    """Compare Ring AllReduce latency & scaling efficiency across modern 2026 interconnects."""
    # (Name, Bidirectional GB/s, Unidirectional GB/s)
    fabrics = [
        ("B200 NVLink 5 (1800 GB/s bi)", 1800.0, 900.0),
        ("H100 NVLink 4 (900 GB/s bi)", 900.0, 450.0),
        ("InfiniBand NDR (400 Gbps)", 100.0, 50.0),
        ("100GbE Ethernet (100 Gbps)", 25.0, 12.5),
    ]
    rows: list[InterconnectAllReduceRow] = []
    for name, bi_gbs, uni_gbs in fabrics:
        comm_ms = ring_allreduce_time_ms(params_b, num_gpus, uni_gbs, bytes_per_grad=2)
        eff = compute_ms / (compute_ms + comm_ms)
        rows.append(
            InterconnectAllReduceRow(
                interconnect=name,
                bidirectional_gb_s=bi_gbs,
                unidirectional_gb_s=uni_gbs,
                allreduce_ms=comm_ms,
                scaling_efficiency=round(eff, 4),
            )
        )
    return rows


def chinchilla_optimal_allocation(flops_budget: float, tokens_per_param: float = 20.0) -> tuple[float, float]:
    """Given C = 6*N*D and D = k*N, solve N* = sqrt(C / (6*k)) and D* = k*N*."""
    n_opt = math.sqrt(flops_budget / (6.0 * tokens_per_param))
    d_opt = tokens_per_param * n_opt
    return n_opt, d_opt


def analyze_modern_scaling_laws(
    chinchilla_budget_flops: float = 1.0e23,
    lifetime_serve_tokens: float = 1.2e13,
) -> ScalingLawsAudit:
    """Compare Chinchilla compute-optimal vs inference-optimal over-training on Hoffmann parametric loss."""
    # Hoffmann et al. (2022) Chinchilla parametric loss constants:
    # L(N, D) = E + A / N^alpha + B / D^beta
    e_irred, a_const, b_const, alpha, beta = 1.69, 406.4, 410.7, 0.34, 0.28

    n_chin, d_chin = chinchilla_optimal_allocation(chinchilla_budget_flops, tokens_per_param=20.0)
    target_loss = e_irred + a_const / (n_chin**alpha) + b_const / (d_chin**beta)

    # For each over-training ratio k = D / N, solve iso-loss equation:
    # A / N^alpha + B / (k*N)^beta = target_loss - E via binary search in log(N)
    excess_loss = target_loss - e_irred
    ratios = [10.0, 20.0, 50.0, 100.0, 200.0, 400.0, 800.0]
    curve: list[IsoLossTcoPoint] = []

    for k in ratios:
        lo, hi = math.log(1e7), math.log(1e13)
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            n_val = math.exp(mid)
            d_val = k * n_val
            lhs = a_const / (n_val**alpha) + b_const / (d_val**beta)
            if lhs > excess_loss:
                lo = mid
            else:
                hi = mid
        n_iso = math.exp(0.5 * (lo + hi))
        d_iso = k * n_iso
        train_flops = 6.0 * n_iso * d_iso
        # Inference forward FLOPs ~ 2 * N * D_inf
        serve_flops = 2.0 * n_iso * lifetime_serve_tokens
        total_flops = train_flops + serve_flops
        curve.append(
            IsoLossTcoPoint(
                tokens_per_param=k,
                params_b=round(n_iso / 1e9, 2),
                tokens_t=round(d_iso / 1e12, 3),
                train_flops_e23=round(train_flops / 1e23, 3),
                serve_flops_e23=round(serve_flops / 1e23, 3),
                total_tco_flops_e23=round(total_flops / 1e23, 3),
            )
        )

    chin_point = next(pt for pt in curve if pt.tokens_per_param == 20.0)
    best_point = min(curve, key=lambda pt: pt.total_tco_flops_e23)
    savings_pct = round(100.0 * (1.0 - best_point.total_tco_flops_e23 / chin_point.total_tco_flops_e23), 2)

    # Test-time compute ratio: spending 8x reasoning tokens on a 3x smaller model vs 1x pass on a 3x larger model
    # (2 * N_small * 8) / (2 * (3 * N_small) * 1) = 8 / 3 = 2.667x per hard query, applied selectively to hard queries
    tt_ratio = round((2.0 * 1.0 * 8.0) / (2.0 * 3.0 * 1.0), 3)

    return ScalingLawsAudit(
        chinchilla_budget_flops=chinchilla_budget_flops,
        chinchilla_params_b=round(n_chin / 1e9, 2),
        chinchilla_tokens_b=round(d_chin / 1e9, 1),
        target_loss=round(target_loss, 4),
        lifetime_serve_tokens_t=round(lifetime_serve_tokens / 1e12, 1),
        tco_curve=curve,
        chinchilla_tco_e23=chin_point.total_tco_flops_e23,
        best_overtrained_ratio=best_point.tokens_per_param,
        best_overtrained_params_b=best_point.params_b,
        best_overtrained_tco_e23=best_point.total_tco_flops_e23,
        tco_savings_pct=savings_pct,
        test_time_extra_flops_ratio=tt_ratio,
    )


def run_training_at_scale_lab(
    config: TrainingScaleConfig | None = None,
    device: torch.device | None = None,
) -> TrainingAtScaleReport:
    """Execute the full Station 18 Activation Checkpointing, 3D Parallelism & Scaling Laws lab."""
    cfg = config or TrainingScaleConfig()
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_audit = verify_activation_checkpointing(cfg, dev)

    plans_7b = [
        plan_3d_parallel_memory("DDP (ZeRO-0, 8x)", 7.0, dp_size=8, tp_size=1, pp_size=1, zero_stage=0, base_act_gib=18.0),
        plan_3d_parallel_memory("ZeRO-1 (8x)", 7.0, dp_size=8, tp_size=1, pp_size=1, zero_stage=1, base_act_gib=18.0),
        plan_3d_parallel_memory("ZeRO-2 (8x)", 7.0, dp_size=8, tp_size=1, pp_size=1, zero_stage=2, base_act_gib=18.0),
        plan_3d_parallel_memory("FSDP2 / ZeRO-3 (8x)", 7.0, dp_size=8, tp_size=1, pp_size=1, zero_stage=3, base_act_gib=18.0),
    ]

    plans_70b = [
        plan_3d_parallel_memory("DDP (ZeRO-0)", 70.0, dp_size=8, tp_size=1, pp_size=1, zero_stage=0, base_act_gib=60.0),
        plan_3d_parallel_memory("ZeRO-2 (8x)", 70.0, dp_size=8, tp_size=1, pp_size=1, zero_stage=2, base_act_gib=60.0),
        plan_3d_parallel_memory("FSDP2 (8x)", 70.0, dp_size=8, tp_size=1, pp_size=1, zero_stage=3, base_act_gib=60.0),
        plan_3d_parallel_memory("FSDP2 (32x)", 70.0, dp_size=32, tp_size=1, pp_size=1, zero_stage=3, base_act_gib=60.0),
        plan_3d_parallel_memory("3D: FSDP2+TP8+PP4 (64x)", 70.0, dp_size=2, tp_size=8, pp_size=4, zero_stage=3, micro_batches=16, base_act_gib=60.0),
    ]

    interconnects_7b = analyze_interconnects(params_b=7.0, num_gpus=8, compute_ms=180.0)
    scaling_laws = analyze_modern_scaling_laws(chinchilla_budget_flops=1.0e23, lifetime_serve_tokens=1.2e13)

    return TrainingAtScaleReport(
        device=str(dev),
        checkpointing=ckpt_audit,
        plans_7b=plans_7b,
        plans_70b=plans_70b,
        interconnects_7b=interconnects_7b,
        scaling_laws=scaling_laws,
    )


def plot_training_at_scale(
    report: TrainingAtScaleReport,
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Render 3-panel scale diagnostics: checkpointing memory, 70B VRAM plans, and Chinchilla vs TCO."""
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6), dpi=130)

    # Panel 1: Activation Memory vs Transformer Depth L (Standard vs sqrt(L) vs Full Checkpointing)
    ax = axes[0]
    ck = report.checkpointing
    ax.plot(ck.depths, ck.standard_act_gib_by_depth, "o-", color="#d62728", linewidth=2.0, label="Standard Backprop O(L)")
    ax.plot(ck.depths, ck.sqrt_ckpt_act_gib_by_depth, "s--", color="#ff7f0e", linewidth=1.8, label="Sqrt(L) Segment Ckpt")
    ax.plot(ck.depths, ck.full_ckpt_act_gib_by_depth, "^-", color="#2ca02c", linewidth=2.0, label="Per-Block Ckpt (~1.33x FLOPs)")
    ax.axhline(80.0, color="#6b7280", linestyle=":", linewidth=1.3, label="H100 80 GiB Ceiling")
    ax.set_xlabel("Transformer Depth (Layers L)")
    ax.set_ylabel("Activation Memory (Binary GiB)")
    ax.set_title(f"Activation Checkpointing\nGrad Parity max_diff={ck.max_grad_abs_diff:.1e}")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel 2: 70B Model Per-GPU VRAM (Binary GiB) across DDP / ZeRO / FSDP2 / 3D Parallel
    ax = axes[1]
    labels = [p.label.replace(" (", "\n(") for p in report.plans_70b]
    totals = [p.total_gib for p in report.plans_70b]
    bar_cols = ["#2ca02c" if p.fits_h100_80gib else ("#ff7f0e" if p.fits_b200_192gib else "#d62728") for p in report.plans_70b]
    bars = ax.bar(range(len(labels)), totals, color=bar_cols, alpha=0.88)
    ax.axhline(80.0, color="#1f77b4", linestyle="--", linewidth=1.3, label="H100 (80 GiB)")
    ax.axhline(192.0, color="#9467bd", linestyle=":", linewidth=1.5, label="B200 (192 GiB)")
    ax.set_yscale("log")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("Per-GPU VRAM (Binary GiB, log)")
    ax.set_title("70B Training VRAM Across Parallelism")
    for b_bar, val in zip(bars, totals, strict=True):
        ax.text(b_bar.get_x() + b_bar.get_width() / 2, val * 1.12, f"{val:.0f}", ha="center", fontsize=8)
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel 3: Chinchilla Compute-Optimal vs Inference-Optimal Over-Training Iso-Loss TCO
    ax = axes[2]
    sl = report.scaling_laws
    ratios = [pt.tokens_per_param for pt in sl.tco_curve]
    train_c = [pt.train_flops_e23 for pt in sl.tco_curve]
    serve_c = [pt.serve_flops_e23 for pt in sl.tco_curve]
    total_c = [pt.total_tco_flops_e23 for pt in sl.tco_curve]
    ax.semilogx(ratios, total_c, "o-", color="#111111", linewidth=2.2, label="Total TCO (Train+Serve)")
    ax.semilogx(ratios, train_c, "s--", color="#1f77b4", linewidth=1.6, label="Training FLOPs (6ND)")
    ax.semilogx(ratios, serve_c, "^:", color="#d62728", linewidth=1.6, label=f"Serving FLOPs ({sl.lifetime_serve_tokens_t:.0f}T tok)")
    ax.axvline(20.0, color="#6b7280", linestyle="--", linewidth=1.2, label="Chinchilla (20 tok/param)")
    ax.axvline(sl.best_overtrained_ratio, color="#2ca02c", linestyle="-.", linewidth=1.3, label=f"TCO Min ({sl.best_overtrained_ratio:.0f}x)")
    ax.set_xlabel("Training Ratio D / N (Tokens per Param, log)")
    ax.set_ylabel("Iso-Loss Compute (1e23 FLOPs)")
    ax.set_title(f"Over-Training Saves {sl.tco_savings_pct:.1f}% Lifetime TCO")
    ax.legend(fontsize=7.2, loc="upper right")
    ax.grid(True, which="both", alpha=0.22)

    fig.tight_layout()
    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=140, bbox_inches="tight")
    return fig


def main() -> int:
    parser = argparse.ArgumentParser(description="Station 18: Activation Checkpointing, 3D Parallelism & Scaling Laws Lab")
    parser.add_argument("--out", type=str, default=None, help="Optional PNG path for 3-panel diagnostic figure")
    args = parser.parse_args()

    torch.set_num_threads(1)
    report = run_training_at_scale_lab()
    ck = report.checkpointing
    print(f"[Station 18] Device={report.device}")
    print(
        f"Activation Checkpointing ({ck.num_blocks} blocks) | loss_diff={ck.loss_abs_diff:.2e} | "
        f"max_grad_diff={ck.max_grad_abs_diff:.2e} | parity={ck.parity_passed} | "
        f"L=80 act VRAM: {ck.standard_act_gib_by_depth[-1]} GiB -> {ck.full_ckpt_act_gib_by_depth[-1]} GiB"
    )
    print("70B Parallelism Plans (Binary GiB = 2^30 bytes):")
    for row in report.plans_70b:
        print(
            f"  {row.label:<26} | total={row.total_gib:>7.2f} GiB | PP_bubble={row.pp_bubble_fraction:.1%} | "
            f"H100(80G)={row.fits_h100_80gib} | B200(192G)={row.fits_b200_192gib}"
        )
    print("7B Ring AllReduce (8 GPUs, compute=180ms):")
    for ic in report.interconnects_7b:
        print(f"  {ic.interconnect:<30} | comm={ic.allreduce_ms:>7.2f} ms | eff={ic.scaling_efficiency:.1%}")
    sl = report.scaling_laws
    print(
        f"Scaling Laws | Chinchilla (1e23 FLOPs): {sl.chinchilla_params_b}B params / {sl.chinchilla_tokens_b}B tokens | "
        f"Iso-Loss TCO (50T serve): Chinchilla={sl.chinchilla_tco_e23}e23 vs "
        f"Overtrained ({sl.best_overtrained_ratio:.0f}x, {sl.best_overtrained_params_b}B)={sl.best_overtrained_tco_e23}e23 "
        f"(savings={sl.tco_savings_pct:.1f}%)"
    )

    if args.out:
        fig = plot_training_at_scale(report, out_path=args.out)
        plt.close(fig)
        print(f"Saved diagnostic plot to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
