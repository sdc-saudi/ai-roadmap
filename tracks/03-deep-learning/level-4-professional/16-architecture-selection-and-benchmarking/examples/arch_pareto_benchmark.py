#!/usr/bin/env python3
"""Station 16: Real PyTorch Sparse MoE, Activation-RAM/Roofline Analyzer, torch.profiler & Dynamo Graph-Break Lab.

Demonstrates:
1. Sparse Mixture-of-Experts (MoE) Top-k Router + Switch Auxiliary Load-Balancing Loss:
   trains a real PyTorch SparseMoEFFN without load-balancing (diagnosing expert collapse where
   1-2 experts monopolize tokens) vs. with auxiliary load-balancing loss
   (L_aux = alpha * E * sum(f_e * P_e)), and compares active parameters and validation accuracy
   against a matched Dense FFN baseline.
2. Exact Transformer Activation-RAM & Roofline Arithmetic-Intensity Analyzer:
   computes per-layer activation memory including the B * H * S^2 attention score/softmax tensors
   and SwiGLU/MLP intermediates, plus exact Roofline OI = FLOPs / Bytes on H100 SXM BF16 specs
   to separate memory-bandwidth-bound ops (RMSNorm, SiLU, Decode) from compute-bound GEMMs.
3. Real torch.profiler.profile (CPU self-time operator breakdown) & torch._dynamo.explain:
   catches host-device sync graph breaks (`if x.sum().item() > 0:`) vs. graph-break-free
   vectorized `torch.where(...)` (`graph_break_count == 0`) with numerical parity.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from torch.profiler import ProfilerActivity, profile

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BYTES_PER_MIB = 1024**2
BYTES_PER_GIB = 1024**3


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class ArchBenchmarkConfig(BaseModel):
    """Configuration for Station 16 architecture selection & profiling lab."""

    model_config = ConfigDict(frozen=True)

    d_model: int = Field(default=24, ge=16)
    d_ff_expert: int = Field(default=32, ge=16)
    num_experts: int = Field(default=6, ge=4)
    top_k: int = Field(default=2, ge=1)
    num_classes: int = Field(default=6, ge=4)
    n_train: int = Field(default=288, ge=128)
    n_val: int = Field(default=144, ge=64)
    epochs: int = Field(default=32, ge=20)
    aux_loss_alpha: float = Field(default=0.9, gt=0.0)
    seed: int = Field(default=42)


class MoeTrainingAudit(BaseModel):
    """Outcome of unregularized (collapsed) vs load-balanced Sparse MoE & Dense baseline."""

    model_config = ConfigDict(frozen=True)

    num_experts: int
    top_k: int
    dense_total_params: int
    dense_active_params: int
    dense_val_acc: float
    moe_total_params: int
    moe_active_params_per_token: int
    active_param_ratio: float
    collapsed_expert_shares: list[float]
    collapsed_max_share: float
    collapsed_norm_entropy: float
    collapsed_val_acc: float
    balanced_expert_shares: list[float]
    balanced_max_share: float
    balanced_norm_entropy: float
    balanced_val_acc: float


class TransformerActivationReport(BaseModel):
    """Exact per-layer and full-stack Transformer activation RAM breakdown in binary MiB/GiB."""

    model_config = ConfigDict(frozen=True)

    batch_size: int
    seq_len: int
    d_model: int
    num_heads: int
    num_layers: int
    d_ff: int
    bytes_per_elem: int
    swiglu: bool
    attn_scores_mib_per_layer: float
    mlp_intermediates_mib_per_layer: float
    projections_norm_mib_per_layer: float
    total_act_mib: float
    total_act_gib: float
    attn_scores_share_pct: float


class RooflineOpSpec(BaseModel):
    """Single operator Roofline arithmetic intensity and attainable throughput on an accelerator."""

    model_config = ConfigDict(frozen=True)

    name: str
    flops: float
    memory_bytes: float
    arithmetic_intensity: float
    attainable_tflops: float
    regime: str


class MeasuredArchCandidate(BaseModel):
    """Real measured PyTorch model latency, parameter count, and validation accuracy."""

    model_config = ConfigDict(frozen=True)

    name: str
    total_params: int
    active_params: int
    val_accuracy: float
    measured_latency_ms: float
    pareto_optimal: bool


class ProfilerOpEntry(BaseModel):
    """Top CPU operator captured from torch.profiler.profile."""

    model_config = ConfigDict(frozen=True)

    name: str
    self_cpu_time_us: float
    calls: int


class GraphBreakAudit(BaseModel):
    """torch._dynamo.explain audit comparing host-device sync break vs torch.where clean graph."""

    model_config = ConfigDict(frozen=True)

    broken_graph_count: int
    broken_graph_break_count: int
    broken_reason_summary: str
    clean_graph_count: int
    clean_graph_break_count: int
    output_max_abs_diff: float
    eager_compiled_max_abs_diff: float


class ArchBenchmarkReport(BaseModel):
    """Aggregated Station 16 architecture selection, Roofline, and profiling report."""

    model_config = ConfigDict(frozen=True)

    device: str
    moe_audit: MoeTrainingAudit
    act_ram_s512: TransformerActivationReport
    act_ram_s2048: TransformerActivationReport
    act_ram_h8_vs_h32_ratio: float
    h100_peak_tflops: float
    h100_hbm_bw_gb_s: float
    h100_ridge_point_flops_per_byte: float
    roofline_ops: list[RooflineOpSpec]
    pareto_candidates: list[MeasuredArchCandidate]
    profiler_top_ops: list[ProfilerOpEntry]
    graph_break_audit: GraphBreakAudit


class SwiGLUExpert(nn.Module):
    """Compact SwiGLU Feed-Forward expert block."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class SparseMoEFFN(nn.Module):
    """Real PyTorch Sparse Top-k Mixture-of-Experts FFN with Switch load-balancing loss."""

    def __init__(self, d_model: int, d_ff_expert: int, num_experts: int, top_k: int = 2) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_ff_expert = d_ff_expert
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(d_model, num_experts)
        self.experts = nn.ModuleList([SwiGLUExpert(d_model, d_ff_expert) for _ in range(num_experts)])

    def active_params_per_token(self) -> int:
        router_params = sum(p.numel() for p in self.router.parameters())
        one_expert_params = sum(p.numel() for p in self.experts[0].parameters())
        return router_params + self.top_k * one_expert_params

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Route tokens to top-k experts; return (output, switch_aux_loss, expert_token_fractions)."""
        logits = self.router(x)  # (N, E)
        probs = F.softmax(logits, dim=-1)  # (N, E)
        topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)  # (N, k)
        topk_weights = topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        # Compute f_e (fraction of routing slots assigned to expert e) and P_e (mean router probability)
        one_hot = F.one_hot(topk_idx, num_classes=self.num_experts).float()  # (N, k, E)
        f_e = one_hot.sum(dim=(0, 1)) / (x.shape[0] * self.top_k)  # (E,)
        p_e = probs.mean(dim=0)  # (E,)
        aux_loss = float(self.num_experts) * torch.sum(f_e * p_e)

        out = torch.zeros_like(x)
        for expert_id, expert in enumerate(self.experts):
            mask = topk_idx == expert_id  # (N, k)
            token_indices, slot_indices = torch.where(mask)
            if token_indices.numel() == 0:
                continue
            expert_out = expert(x[token_indices])
            gate_w = topk_weights[token_indices, slot_indices].unsqueeze(-1)
            out.index_add_(0, token_indices, expert_out * gate_w)

        return out, aux_loss, f_e.detach()


class MoeClassifier(nn.Module):
    """Compact classifier wrapping a Pre-Norm SparseMoEFFN layer."""

    def __init__(self, d_model: int, d_ff_expert: int, num_experts: int, top_k: int, num_classes: int) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(d_model)
        self.moe = SparseMoEFFN(d_model, d_ff_expert, num_experts, top_k)
        self.head = nn.Linear(d_model, num_classes)

    def active_params_per_token(self) -> int:
        norm_p = sum(p.numel() for p in self.norm.parameters())
        head_p = sum(p.numel() for p in self.head.parameters())
        return norm_p + self.moe.active_params_per_token() + head_p

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h, aux_loss, shares = self.moe(self.norm(x))
        return self.head(x + h), aux_loss, shares


class DenseSwiGLUClassifier(nn.Module):
    """Dense FFN baseline with total capacity matched to full MoE (all experts active per token)."""

    def __init__(self, d_model: int, d_ff_total: int, num_classes: int) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(d_model)
        self.ffn = SwiGLUExpert(d_model, d_ff_total)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x + self.ffn(self.norm(x)))


class CompactCNN1DClassifier(nn.Module):
    """Lightweight 1D CNN baseline for real Pareto latency/accuracy comparison."""

    def __init__(self, d_model: int, num_classes: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 12, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(12, 12, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.head = nn.Linear(12 * d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x.unsqueeze(1)).flatten(1)
        return self.head(h)


class SmallMLPClassifier(nn.Module):
    """Tiny MLP baseline for Pareto frontier lower-latency anchor."""

    def __init__(self, d_model: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, 16), nn.SiLU(), nn.Linear(16, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _make_multiregime_dataset(
    cfg: ArchBenchmarkConfig,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build deterministic multi-cluster nonlinear data where specialized experts excel."""
    gen = torch.Generator().manual_seed(cfg.seed)
    n_total = cfg.n_train + cfg.n_val
    # 6 distinct prototypes with quadratic/signed interactions
    centers = torch.randn(cfg.num_classes, cfg.d_model, generator=gen) * 1.4
    labels = torch.arange(n_total) % cfg.num_classes
    perm = torch.randperm(n_total, generator=gen)
    labels = labels[perm]

    noise = torch.randn(n_total, cfg.d_model, generator=gen) * 0.92
    x = centers[labels] + noise
    # Add regime-specific nonlinear modulation on paired coordinates
    x[:, :6] = x[:, :6] + 0.55 * torch.sin(x[:, 6:12] * 1.7)

    x_tr, y_tr = x[: cfg.n_train].to(device), labels[: cfg.n_train].to(device)
    x_va, y_va = x[cfg.n_train :].to(device), labels[cfg.n_train :].to(device)
    return x_tr, y_tr, x_va, y_va


def _normalized_entropy(shares: list[float]) -> float:
    n = len(shares)
    ent = -sum(p * math.log(p) for p in shares if p > 1e-12)
    return ent / math.log(n)


def _train_moe_variant(
    cfg: ArchBenchmarkConfig,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    aux_alpha: float,
    device: torch.device,
) -> tuple[MoeClassifier, list[float], float]:
    """Train SparseMoEFFN with identical skewed router init to expose collapse vs aux balancing."""
    _seed_everything(cfg.seed + 10)
    model = MoeClassifier(cfg.d_model, cfg.d_ff_expert, cfg.num_experts, cfg.top_k, cfg.num_classes).to(device)
    # Realistic mild initial router skew that triggers winner-take-all collapse without aux loss
    with torch.no_grad():
        bias_init = torch.linspace(3.4, -2.4, steps=cfg.num_experts, device=device)
        model.moe.router.bias.copy_(bias_init)

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-2, weight_decay=1e-3)
    for _ in range(cfg.epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        logits, aux_loss, _ = model(x_tr)
        loss = F.cross_entropy(logits, y_tr) + aux_alpha * aux_loss
        loss.backward()
        opt.step()

    model.eval()
    with torch.inference_mode():
        logits, _, shares = model(x_va)
        val_acc = float((logits.argmax(dim=-1) == y_va).float().mean().item())
        shares_list = [round(float(v), 4) for v in shares.cpu().tolist()]
    return model, shares_list, round(val_acc, 4)


def _measure_forward_latency_ms(
    model: nn.Module,
    sample_x: torch.Tensor,
    warmup: int = 4,
    iters: int = 18,
) -> float:
    """Measure real median forward latency in milliseconds with warmup."""
    model.eval()
    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(sample_x)
        if sample_x.device.type == "cuda":
            torch.cuda.synchronize()
        times_ms: list[float] = []
        for _ in range(iters):
            t0 = time.perf_counter()
            _ = model(sample_x)
            if sample_x.device.type == "cuda":
                torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.median(times_ms)), 4)


def compute_pareto_frontier(candidates: list[MeasuredArchCandidate]) -> list[MeasuredArchCandidate]:
    """Identify non-dominated models (maximizing val_accuracy while minimizing measured_latency_ms)."""
    out: list[MeasuredArchCandidate] = []
    for c in candidates:
        dominated = any(
            (q.val_accuracy >= c.val_accuracy and q.measured_latency_ms <= c.measured_latency_ms)
            and (q.val_accuracy > c.val_accuracy or q.measured_latency_ms < c.measured_latency_ms)
            for q in candidates
        )
        out.append(c.model_copy(update={"pareto_optimal": not dominated}))
    return out


def compute_transformer_activation_ram(
    batch_size: int,
    seq_len: int,
    d_model: int,
    num_heads: int,
    num_layers: int,
    d_ff: int,
    bytes_per_elem: int = 2,
    swiglu: bool = True,
) -> TransformerActivationReport:
    """Exact Transformer training activation RAM per layer (including B*H*S^2 and SwiGLU/MLP intermediates).

    Per layer (no activation checkpointing):
    - Attention score & softmax/dropout matrices: 2 * B * H * S^2 * bytes
    - Q/K/V + attention output + 2x RMSNorm + residual buffers: 7 * B * S * d_model * bytes
    - MLP intermediates:
        SwiGLU (gate, up, silu(gate)*up): 3 * B * S * d_ff * bytes
        Standard MLP (pre-act, post-act): 2 * B * S * d_ff * bytes
    """
    attn_scores_bytes = 2 * batch_size * num_heads * seq_len * seq_len * bytes_per_elem
    proj_norm_bytes = 7 * batch_size * seq_len * d_model * bytes_per_elem
    mlp_factor = 3 if swiglu else 2
    mlp_bytes = mlp_factor * batch_size * seq_len * d_ff * bytes_per_elem

    per_layer_bytes = attn_scores_bytes + proj_norm_bytes + mlp_bytes
    total_bytes = num_layers * per_layer_bytes
    return TransformerActivationReport(
        batch_size=batch_size,
        seq_len=seq_len,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        d_ff=d_ff,
        bytes_per_elem=bytes_per_elem,
        swiglu=swiglu,
        attn_scores_mib_per_layer=round(attn_scores_bytes / BYTES_PER_MIB, 3),
        mlp_intermediates_mib_per_layer=round(mlp_bytes / BYTES_PER_MIB, 3),
        projections_norm_mib_per_layer=round(proj_norm_bytes / BYTES_PER_MIB, 3),
        total_act_mib=round(total_bytes / BYTES_PER_MIB, 3),
        total_act_gib=round(total_bytes / BYTES_PER_GIB, 4),
        attn_scores_share_pct=round(100.0 * attn_scores_bytes / per_layer_bytes, 2),
    )


def analyze_roofline_ops(
    peak_tflops: float = 989.0,
    hbm_bw_gb_s: float = 3350.0,
) -> tuple[float, list[RooflineOpSpec]]:
    """Compute exact Roofline arithmetic intensity (FLOPs/Byte) on H100 SXM BF16 hardware."""
    ridge_point = (peak_tflops * 1e12) / (hbm_bw_gb_s * 1e9)
    b, s, d, d_ff = 16, 2048, 4096, 11008
    elem = 2.0  # BF16

    raw_ops = [
        # Elementwise RMSNorm: ~5 FLOPs/elem, reads x + weight, writes y -> 2*B*S*d*2 bytes
        ("RMSNorm (Elementwise)", 5.0 * b * s * d, 2.0 * b * s * d * elem),
        # SwiGLU Elementwise Gate: silu(g)*u ~ 4 FLOPs/elem, reads g,u + writes out -> 3*B*S*d_ff*2 bytes
        ("SiLU*Up Gate (Elementwise)", 4.0 * b * s * d_ff, 3.0 * b * s * d_ff * elem),
        # Autoregressive Decode GEMV (B=1, single token): reads entire W (d*d_ff*2), 2*d*d_ff FLOPs -> OI ~ 1.0
        ("Decode MLP GEMV (B=1)", 2.0 * 1 * d * d_ff, (d * d_ff + d + d_ff) * elem),
        # FlashAttention Prefill (S=4096, tiled in SRAM, HBM traffic ~ 4*B*S*d*2, FLOPs = 4*B*S^2*d)
        ("FlashAttn Prefill (S=4096)", 4.0 * 4 * (4096**2) * d, 4.0 * 4 * 4096 * d * elem),
        # Prefill MLP GEMM (M=B*S=32768, K=d=4096, N=d_ff=11008)
        ("Prefill MLP GEMM (B=16,S=2K)", 2.0 * (b * s) * d * d_ff, ((b * s) * d + d * d_ff + (b * s) * d_ff) * elem),
    ]

    specs: list[RooflineOpSpec] = []
    for name, flops, mem_bytes in raw_ops:
        oi = flops / mem_bytes
        attainable = min(peak_tflops, (oi * hbm_bw_gb_s) / 1000.0)
        regime = "compute-bound" if oi >= ridge_point else "memory-bound"
        specs.append(
            RooflineOpSpec(
                name=name,
                flops=flops,
                memory_bytes=mem_bytes,
                arithmetic_intensity=round(oi, 2),
                attainable_tflops=round(attainable, 2),
                regime=regime,
            )
        )
    return round(ridge_point, 2), specs


class GraphBreakRouterModule(nn.Module):
    """Anti-pattern: data-dependent Python branch `.item()` triggers a Dynamo graph break."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.proj_a = nn.Linear(d_model, d_model)
        self.proj_b = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.sum().item() > 0.0:
            return F.silu(self.proj_a(x))
        return F.silu(self.proj_b(x))


class GraphCleanRouterModule(nn.Module):
    """Graph-break-free equivalent using vectorized `torch.where(...)` without host-device sync."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.proj_a = nn.Linear(d_model, d_model)
        self.proj_b = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cond = x.sum() > 0.0
        return torch.where(cond, F.silu(self.proj_a(x)), F.silu(self.proj_b(x)))


def run_profiler_and_dynamo_audit(
    moe_model: MoeClassifier,
    sample_x: torch.Tensor,
) -> tuple[list[ProfilerOpEntry], GraphBreakAudit]:
    """Run real torch.profiler CPU breakdown and torch._dynamo.explain graph-break check.

    Note: In CI/pytest we strictly use `torch._dynamo.explain` and `backend='eager'`
    (never `backend='inductor'`) to stay fast and compiler-toolchain independent.
    On Colab T4/A100 GPUs, learners can switch to `torch.compile(model, backend='inductor')`.
    """
    moe_cpu = moe_model.to("cpu").eval()
    x_cpu = sample_x.to("cpu")

    # 1. Real torch.profiler CPU operator self-time breakdown
    with torch.inference_mode():
        _ = moe_cpu(x_cpu)  # warmup
        with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
            for _ in range(12):
                _ = moe_cpu(x_cpu)

    top_events = sorted(prof.key_averages(), key=lambda e: e.self_cpu_time_total, reverse=True)
    profiler_ops: list[ProfilerOpEntry] = []
    for ev in top_events:
        if ev.self_cpu_time_total <= 0:
            continue
        profiler_ops.append(
            ProfilerOpEntry(
                name=ev.key[:34],
                self_cpu_time_us=round(float(ev.self_cpu_time_total), 2),
                calls=int(ev.count),
            )
        )
        if len(profiler_ops) == 6:
            break

    # 2. Real torch._dynamo.explain graph-break diagnosis (CPU, zero inductor overhead)
    import logging

    torch._dynamo.reset()
    torch._logging.set_logs(graph_breaks=False, dynamo=logging.ERROR)
    logging.getLogger("torch._dynamo").setLevel(logging.ERROR)
    _seed_everything(99)
    d = x_cpu.shape[-1]
    broken_mod = GraphBreakRouterModule(d).eval()
    clean_mod = GraphCleanRouterModule(d).eval()
    clean_mod.proj_a.load_state_dict(broken_mod.proj_a.state_dict())
    clean_mod.proj_b.load_state_dict(broken_mod.proj_b.state_dict())

    probe_x = x_cpu[:8]
    exp_broken = torch._dynamo.explain(broken_mod)(probe_x)
    exp_clean = torch._dynamo.explain(clean_mod)(probe_x)

    compiled_eager = torch.compile(clean_mod, backend="eager")
    with torch.inference_mode():
        y_broken = broken_mod(probe_x)
        y_clean = clean_mod(probe_x)
        y_compiled = compiled_eager(probe_x)
        max_diff = float((y_broken - y_clean).abs().max().item())
        eager_diff = float((y_clean - y_compiled).abs().max().item())

    reason_str = (
        str(exp_broken.break_reasons[0].reason).splitlines()[0]
        if exp_broken.break_reasons
        else "Graph break detected"
    )
    gb_audit = GraphBreakAudit(
        broken_graph_count=int(exp_broken.graph_count),
        broken_graph_break_count=int(exp_broken.graph_break_count),
        broken_reason_summary=reason_str[:120],
        clean_graph_count=int(exp_clean.graph_count),
        clean_graph_break_count=int(exp_clean.graph_break_count),
        output_max_abs_diff=round(max_diff, 8),
        eager_compiled_max_abs_diff=round(eager_diff, 8),
    )
    return profiler_ops, gb_audit


def run_arch_benchmark_lab(
    config: ArchBenchmarkConfig | None = None,
    device: torch.device | None = None,
) -> ArchBenchmarkReport:
    """Execute the complete Station 16 MoE, Activation-RAM, Roofline, Profiler & Dynamo lab."""
    cfg = config or ArchBenchmarkConfig()
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x_tr, y_tr, x_va, y_va = _make_multiregime_dataset(cfg, dev)

    # 1. Train Dense baseline (matched total FFN capacity = num_experts * d_ff_expert)
    _seed_everything(cfg.seed + 1)
    dense_model = DenseSwiGLUClassifier(cfg.d_model, cfg.num_experts * cfg.d_ff_expert, cfg.num_classes).to(dev)
    opt_dense = torch.optim.AdamW(dense_model.parameters(), lr=2.5e-2, weight_decay=1e-3)
    for _ in range(cfg.epochs):
        opt_dense.zero_grad(set_to_none=True)
        loss = F.cross_entropy(dense_model(x_tr), y_tr)
        loss.backward()
        opt_dense.step()
    dense_model.eval()
    with torch.inference_mode():
        dense_val_acc = round(float((dense_model(x_va).argmax(dim=-1) == y_va).float().mean().item()), 4)

    # 2. Train Collapsed MoE (aux_alpha=0.0) vs Balanced MoE (aux_alpha=cfg.aux_loss_alpha)
    _, col_shares, col_acc = _train_moe_variant(cfg, x_tr, y_tr, x_va, y_va, aux_alpha=0.0, device=dev)
    bal_moe, bal_shares, bal_acc = _train_moe_variant(
        cfg, x_tr, y_tr, x_va, y_va, aux_alpha=cfg.aux_loss_alpha, device=dev
    )

    dense_params = sum(p.numel() for p in dense_model.parameters())
    moe_total_params = sum(p.numel() for p in bal_moe.parameters())
    moe_active_params = bal_moe.active_params_per_token()

    moe_audit = MoeTrainingAudit(
        num_experts=cfg.num_experts,
        top_k=cfg.top_k,
        dense_total_params=dense_params,
        dense_active_params=dense_params,
        dense_val_acc=dense_val_acc,
        moe_total_params=moe_total_params,
        moe_active_params_per_token=moe_active_params,
        active_param_ratio=round(moe_active_params / moe_total_params, 4),
        collapsed_expert_shares=col_shares,
        collapsed_max_share=round(max(col_shares), 4),
        collapsed_norm_entropy=round(_normalized_entropy(col_shares), 4),
        collapsed_val_acc=col_acc,
        balanced_expert_shares=bal_shares,
        balanced_max_share=round(max(bal_shares), 4),
        balanced_norm_entropy=round(_normalized_entropy(bal_shares), 4),
        balanced_val_acc=bal_acc,
    )

    # 3. Train SmallMLP & CompactCNN1D for real measured Pareto frontier (zero invented accuracies!)
    _seed_everything(cfg.seed + 2)
    small_mlp = SmallMLPClassifier(cfg.d_model, cfg.num_classes).to(dev)
    opt_mlp = torch.optim.AdamW(small_mlp.parameters(), lr=2.5e-2, weight_decay=1e-3)
    for _ in range(cfg.epochs):
        opt_mlp.zero_grad(set_to_none=True)
        F.cross_entropy(small_mlp(x_tr), y_tr).backward()
        opt_mlp.step()
    small_mlp.eval()
    with torch.inference_mode():
        mlp_acc = round(float((small_mlp(x_va).argmax(dim=-1) == y_va).float().mean().item()), 4)

    _seed_everything(cfg.seed + 3)
    cnn_model = CompactCNN1DClassifier(cfg.d_model, cfg.num_classes).to(dev)
    opt_cnn = torch.optim.AdamW(cnn_model.parameters(), lr=2.5e-2, weight_decay=1e-3)
    for _ in range(cfg.epochs):
        opt_cnn.zero_grad(set_to_none=True)
        F.cross_entropy(cnn_model(x_tr), y_tr).backward()
        opt_cnn.step()
    cnn_model.eval()
    with torch.inference_mode():
        cnn_acc = round(float((cnn_model(x_va).argmax(dim=-1) == y_va).float().mean().item()), 4)

    raw_candidates = [
        MeasuredArchCandidate(
            name="Small-MLP",
            total_params=sum(p.numel() for p in small_mlp.parameters()),
            active_params=sum(p.numel() for p in small_mlp.parameters()),
            val_accuracy=mlp_acc,
            measured_latency_ms=_measure_forward_latency_ms(small_mlp, x_va),
            pareto_optimal=False,
        ),
        MeasuredArchCandidate(
            name="Compact-CNN1D",
            total_params=sum(p.numel() for p in cnn_model.parameters()),
            active_params=sum(p.numel() for p in cnn_model.parameters()),
            val_accuracy=cnn_acc,
            measured_latency_ms=_measure_forward_latency_ms(cnn_model, x_va),
            pareto_optimal=False,
        ),
        MeasuredArchCandidate(
            name="Dense-SwiGLU",
            total_params=dense_params,
            active_params=dense_params,
            val_accuracy=dense_val_acc,
            measured_latency_ms=_measure_forward_latency_ms(dense_model, x_va),
            pareto_optimal=False,
        ),
        MeasuredArchCandidate(
            name="Sparse-MoE (Top-2)",
            total_params=moe_total_params,
            active_params=moe_active_params,
            val_accuracy=bal_acc,
            measured_latency_ms=_measure_forward_latency_ms(bal_moe, x_va),
            pareto_optimal=False,
        ),
    ]
    pareto_candidates = compute_pareto_frontier(raw_candidates)

    # 4. Exact Transformer Activation RAM (Llama-3-8B scale: d=4096, H=32, L=32, d_ff=14336, B=4)
    act_s512 = compute_transformer_activation_ram(
        batch_size=4, seq_len=512, d_model=4096, num_heads=32, num_layers=32, d_ff=14336, bytes_per_elem=2, swiglu=True
    )
    act_s2048 = compute_transformer_activation_ram(
        batch_size=4, seq_len=2048, d_model=4096, num_heads=32, num_layers=32, d_ff=14336, bytes_per_elem=2, swiglu=True
    )
    act_h8 = compute_transformer_activation_ram(
        batch_size=4, seq_len=2048, d_model=4096, num_heads=8, num_layers=32, d_ff=14336, bytes_per_elem=2, swiglu=True
    )
    h_ratio = round(act_s2048.attn_scores_mib_per_layer / act_h8.attn_scores_mib_per_layer, 4)

    # 5. Roofline Analysis (H100 SXM BF16)
    peak_tf, bw_gbs = 989.0, 3350.0
    ridge_oi, roofline_ops = analyze_roofline_ops(peak_tflops=peak_tf, hbm_bw_gb_s=bw_gbs)

    # 6. Real torch.profiler & torch._dynamo.explain audit
    profiler_ops, gb_audit = run_profiler_and_dynamo_audit(bal_moe, x_va)

    return ArchBenchmarkReport(
        device=str(dev),
        moe_audit=moe_audit,
        act_ram_s512=act_s512,
        act_ram_s2048=act_s2048,
        act_ram_h8_vs_h32_ratio=h_ratio,
        h100_peak_tflops=peak_tf,
        h100_hbm_bw_gb_s=bw_gbs,
        h100_ridge_point_flops_per_byte=ridge_oi,
        roofline_ops=roofline_ops,
        pareto_candidates=pareto_candidates,
        profiler_top_ops=profiler_ops,
        graph_break_audit=gb_audit,
    )


def plot_arch_pareto_benchmark(
    report: ArchBenchmarkReport,
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Render 3-panel diagnostic figure: MoE routing balance, H100 Roofline, and Profiler breakdown."""
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6), dpi=130)

    # Panel 1: MoE Expert Collapse vs Switch Auxiliary Load-Balancing
    ax = axes[0]
    m = report.moe_audit
    idx = np.arange(m.num_experts)
    w = 0.36
    ax.bar(idx - w / 2, m.collapsed_expert_shares, width=w, color="#d62728", alpha=0.88, label="No Aux Loss (Collapsed)")
    ax.bar(idx + w / 2, m.balanced_expert_shares, width=w, color="#1f77b4", alpha=0.90, label="Switch Aux Loss (Balanced)")
    ax.axhline(1.0 / m.num_experts, color="#2ca02c", linestyle="--", linewidth=1.3, label="Uniform Ideal (1/E)")
    ax.set_xticks(idx)
    ax.set_xticklabels([f"E{i}" for i in idx])
    ax.set_ylabel("Token Routing Share (f_e)")
    ax.set_title(f"Sparse MoE Routing (Active {m.active_param_ratio:.0%} Params)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel 2: H100 SXM BF16 Log-Log Roofline Chart
    ax = axes[1]
    oi_grid = np.logspace(-0.5, 4.0, 200)
    roof = np.minimum(report.h100_peak_tflops, (oi_grid * report.h100_hbm_bw_gb_s) / 1000.0)
    ax.loglog(oi_grid, roof, color="#111111", linewidth=2.0, label="H100 SXM BF16 Roofline")
    ax.axvline(
        report.h100_ridge_point_flops_per_byte,
        color="#ff7f0e",
        linestyle=":",
        linewidth=1.4,
        label=f"Ridge OI={report.h100_ridge_point_flops_per_byte:.0f}",
    )
    for op in report.roofline_ops:
        color = "#d62728" if op.regime == "memory-bound" else "#2ca02c"
        ax.scatter(op.arithmetic_intensity, op.attainable_tflops, s=62, color=color, zorder=5)
        short_lbl = op.name.split("(")[0].strip()
        ax.annotate(short_lbl, (op.arithmetic_intensity, op.attainable_tflops), xytext=(4, -10), textcoords="offset points", fontsize=7.5)
    ax.set_xlabel("Arithmetic Intensity (FLOPs / Byte)")
    ax.set_ylabel("Attainable Throughput (TFLOP/s)")
    ax.set_title("Roofline: Memory-Bound vs Compute-Bound")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, which="both", alpha=0.22)

    # Panel 3: Real torch.profiler CPU Operator Breakdown + Graph-Break Audit
    ax = axes[2]
    ops = report.profiler_top_ops[:5]
    names = [o.name.replace("aten::", "") for o in ops][::-1]
    times = [o.self_cpu_time_us for o in ops][::-1]
    ax.barh(names, times, color="#6366f1", alpha=0.88)
    ax.set_xlabel("Self CPU Time (us)")
    gb = report.graph_break_audit
    ax.set_title(
        f"torch.profiler Top Ops\nDynamo Breaks: Broken={gb.broken_graph_break_count} vs Clean={gb.clean_graph_break_count}"
    )
    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=140, bbox_inches="tight")
    return fig


def main() -> int:
    parser = argparse.ArgumentParser(description="Station 16: MoE, Roofline, torch.profiler & Dynamo Graph-Break Lab")
    parser.add_argument("--out", type=str, default=None, help="Optional PNG path for 3-panel diagnostic figure")
    args = parser.parse_args()

    torch.set_num_threads(1)
    report = run_arch_benchmark_lab()

    m = report.moe_audit
    print(f"[Station 16] Device={report.device}")
    print(
        f"MoE Routing | Collapsed max_share={m.collapsed_max_share:.2%}, H_norm={m.collapsed_norm_entropy:.3f}, "
        f"acc={m.collapsed_val_acc:.2%} | Balanced max_share={m.balanced_max_share:.2%}, "
        f"H_norm={m.balanced_norm_entropy:.3f}, acc={m.balanced_val_acc:.2%}"
    )
    print(
        f"Params | Dense={m.dense_total_params:,} (acc={m.dense_val_acc:.2%}) vs "
        f"MoE total={m.moe_total_params:,}, active/token={m.moe_active_params_per_token:,} ({m.active_param_ratio:.1%})"
    )
    print(
        f"Activation RAM (32L, B=4, H=32, SwiGLU) | S=512: {report.act_ram_s512.total_act_gib:.2f} GiB "
        f"(Attn {report.act_ram_s512.attn_scores_share_pct:.1f}%) -> "
        f"S=2048: {report.act_ram_s2048.total_act_gib:.2f} GiB (Attn {report.act_ram_s2048.attn_scores_share_pct:.1f}%)"
    )
    print(
        f"Dynamo Explain | Broken: {report.graph_break_audit.broken_graph_break_count} breaks "
        f"({report.graph_break_audit.broken_graph_count} graphs) vs "
        f"Clean torch.where: {report.graph_break_audit.clean_graph_break_count} breaks "
        f"(max_diff={report.graph_break_audit.output_max_abs_diff:.2e})"
    )

    if args.out:
        fig = plot_arch_pareto_benchmark(report, out_path=args.out)
        plt.close(fig)
        print(f"Saved diagnostic plot to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
