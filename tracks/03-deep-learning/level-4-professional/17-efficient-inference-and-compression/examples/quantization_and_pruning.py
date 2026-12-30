#!/usr/bin/env python3
"""Station 17: Real PyTorch Quantization (PTQ/QAT/Outliers), Structured Pruning & ONNX Runtime Export Lab.

Demonstrates:
1. Affine/Symmetric Quantization & Outlier-Channel Degradation + QAT (STE):
   trains a real PyTorch MLP, injects realistic outlier weight channels, and proves
   per-channel INT8, blockwise NF4, and simulated FP8 E4M3 dramatically outperform
   naive per-tensor INT8 PTQ (in MSE and SQNR dB). Then demonstrates Quantization-Aware
   Training (QAT) with Straight-Through Estimator (STE) recovering INT4 accuracy over naive PTQ.
2. Unstructured Mask Sparsity vs. True Structured Channel Pruning (torch.nn.utils.prune):
   contrasts `prune.l1_unstructured` (zeroes weights while dense tensor shape & param count
   remain unchanged) against physical structured neuron pruning (rebuilding compact `nn.Linear`
   layers that genuinely shrink parameter count and dense FLOPs).
3. Portable `torch.onnx.export` (`onnxscript`) + `onnxruntime` Parity & GQA KV-Cache Sizing:
   exports the compact structured-pruned PyTorch model to ONNX and verifies exact numerical
   parity in `onnxruntime.InferenceSession` (`max_abs_diff < 1e-4`), plus binary GiB KV-Cache
   comparison across MHA, GQA, and FP8 KV-Cache.
"""

from __future__ import annotations

import argparse
import copy
import math
import tempfile
from pathlib import Path

import matplotlib
import numpy as np
import onnxruntime as ort
import onnxscript
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.prune as prune
from pydantic import BaseModel, ConfigDict, Field

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BYTES_PER_GIB = 1024**3

# Exact QLoRA NormalFloat 4-bit (NF4) 16-level quantile codebook in [-1, 1]
NF4_CODEBOOK = torch.tensor(
    [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ],
    dtype=torch.float32,
)


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class CompressionLabConfig(BaseModel):
    """Configuration for Station 17 quantization, pruning & ONNX export lab."""

    model_config = ConfigDict(frozen=True)

    d_in: int = Field(default=16, ge=8)
    hidden_dim: int = Field(default=32, ge=16)
    num_classes: int = Field(default=4, ge=2)
    n_train: int = Field(default=320, ge=128)
    n_val: int = Field(default=128, ge=64)
    base_epochs: int = Field(default=38, ge=20)
    qat_epochs: int = Field(default=28, ge=15)
    prune_ratio: float = Field(default=0.50, gt=0.1, lt=0.8)
    outlier_scale: float = Field(default=28.0, ge=5.0)
    seed: int = Field(default=42)


class QuantizationSchemeMetric(BaseModel):
    """Reconstruction MSE & SQNR (dB) on outlier-injected weight matrix."""

    model_config = ConfigDict(frozen=True)

    scheme: str
    bits_per_weight: float
    full_matrix_mse: float
    normal_channels_mse: float
    normal_channels_sqnr_db: float


class QatRecoveryAudit(BaseModel):
    """Accuracy comparison across FP32, naive INT4 PTQ, and STE QAT."""

    model_config = ConfigDict(frozen=True)

    fp32_val_acc: float
    ptq_int8_per_channel_val_acc: float
    ptq_int4_per_tensor_val_acc: float
    qat_int4_ste_val_acc: float
    qat_recovery_gain: float


class PruningComparisonAudit(BaseModel):
    """Unstructured mask sparsity vs true physical structured channel pruning."""

    model_config = ConfigDict(frozen=True)

    original_params: int
    original_dense_flops: int
    unstructured_zero_fraction: float
    unstructured_physical_params: int
    unstructured_dense_flops: int
    unstructured_val_acc: float
    structured_physical_params: int
    structured_dense_flops: int
    structured_param_reduction_pct: float
    structured_flop_reduction_pct: float
    structured_val_acc: float


class OnnxExportAudit(BaseModel):
    """Portable torch.onnx.export (onnxscript) and ONNX Runtime CPU parity audit."""

    model_config = ConfigDict(frozen=True)

    onnxscript_version: str
    onnx_size_kb: float
    input_shape: list[int]
    output_shape: list[int]
    max_abs_diff: float
    parity_passed: bool


class KvCacheAudit(BaseModel):
    """Exact binary GiB KV-Cache comparison across MHA, GQA, and FP8 KV-Cache."""

    model_config = ConfigDict(frozen=True)

    mha_fp16_gib: float
    gqa_fp16_gib: float
    gqa_fp8_gib: float
    mha_to_gqa_ratio: float
    mha_to_gqa_fp8_ratio: float


class CompressionLabReport(BaseModel):
    """Aggregated Station 17 quantization, pruning, ONNX Runtime & KV-Cache report."""

    model_config = ConfigDict(frozen=True)

    device: str
    outlier_quant_metrics: list[QuantizationSchemeMetric]
    per_channel_vs_per_tensor_mse_ratio: float
    qat_audit: QatRecoveryAudit
    pruning_audit: PruningComparisonAudit
    onnx_audit: OnnxExportAudit
    kv_cache_audit: KvCacheAudit


class CompactClassifierMLP(nn.Module):
    """Clean 3-layer MLP for quantization, structured pruning, and ONNX export."""

    def __init__(self, d_in: int, h1: int, h2: int, num_classes: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_in, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        return self.fc3(h)


def count_mlp_params_and_flops(model: CompactClassifierMLP) -> tuple[int, int]:
    """Return exact (total_params, single_sample_dense_flops) for a 3-layer MLP."""
    params = sum(p.numel() for p in model.parameters())
    flops = 0
    for m in (model.fc1, model.fc2, model.fc3):
        flops += 2 * m.in_features * m.out_features
    return params, flops


def quantize_per_tensor_symmetric(w: torch.Tensor, bits: int = 8) -> tuple[torch.Tensor, float]:
    """Symmetric per-tensor quantization: q = clamp(round(w / s), -qmax, qmax), w_hat = q * s."""
    qmax = float((1 << (bits - 1)) - 1)
    max_abs = float(w.abs().max().item())
    scale = (max_abs / qmax) if max_abs > 1e-12 else 1.0
    q = torch.clamp(torch.round(w / scale), -qmax, qmax)
    return q * scale, scale


def quantize_per_tensor_affine(w: torch.Tensor, bits: int = 8) -> tuple[torch.Tensor, float, int]:
    """Asymmetric/affine per-tensor quantization with explicit scale s and zero-point z."""
    qmin, qmax = 0, (1 << bits) - 1
    w_min = float(w.min().item())
    w_max = float(w.max().item())
    scale = (w_max - w_min) / float(qmax - qmin) if (w_max - w_min) > 1e-12 else 1.0
    zero_point = int(max(qmin, min(qmax, round(-w_min / scale))))
    q = torch.clamp(torch.round(w / scale) + zero_point, qmin, qmax)
    return (q - zero_point) * scale, scale, zero_point


def quantize_per_channel_symmetric(w: torch.Tensor, bits: int = 8, axis: int = 0) -> torch.Tensor:
    """Symmetric per-output-channel quantization isolating outlier channels cleanly."""
    qmax = float((1 << (bits - 1)) - 1)
    reduce_dims = tuple(d for d in range(w.ndim) if d != axis)
    max_abs = w.abs().amax(dim=reduce_dims, keepdim=True).clamp_min(1e-12)
    scale = max_abs / qmax
    q = torch.clamp(torch.round(w / scale), -qmax, qmax)
    return q * scale


def quantize_blockwise_nf4_sim(w: torch.Tensor, block_size: int = 16) -> torch.Tensor:
    """Simulated QLoRA blockwise NormalFloat 4-bit (NF4) quantization."""
    orig_shape = w.shape
    flat = w.reshape(-1)
    pad = (-flat.numel()) % block_size
    if pad > 0:
        flat = F.pad(flat, (0, pad))
    blocks = flat.view(-1, block_size)
    absmax = blocks.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    normed = blocks / absmax
    codebook = NF4_CODEBOOK.to(device=w.device, dtype=w.dtype)
    idx = (normed.unsqueeze(-1) - codebook.view(1, 1, -1)).abs().argmin(dim=-1)
    deq = codebook[idx] * absmax
    return deq.reshape(-1)[: w.numel()].view(orig_shape)


def quantize_fp8_e4m3_sim(w: torch.Tensor) -> torch.Tensor:
    """Simulated FP8 E4M3 (1 sign, 4 exponent, 3 mantissa bits, max=448.0) per-channel quantization."""
    max_fp8 = 448.0
    absmax = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    scale = absmax / max_fp8
    scaled = (w / scale).clamp(-max_fp8, max_fp8)
    # 3-bit mantissa quantization in floating-point exponent domain
    sign = torch.sign(scaled)
    mag = scaled.abs().clamp_min(1e-9)
    exp = torch.floor(torch.log2(mag)).clamp(-9.0, 8.0)
    step = torch.pow(2.0, exp - 3.0)
    quant_mag = torch.round(mag / step) * step
    return (sign * torch.where(scaled.abs() < 2.0**-9, torch.zeros_like(quant_mag), quant_mag)) * scale


def compute_sqnr_db(orig: torch.Tensor, recon: torch.Tensor) -> float:
    """Signal-to-Quantization-Noise Ratio in decibels: 10 * log10(||W||^2 / ||W - W_hat||^2)."""
    signal_power = float(torch.mean(orig.pow(2)).item())
    noise_power = float(torch.mean((orig - recon).pow(2)).item())
    if noise_power <= 1e-15:
        return 100.0
    return round(10.0 * math.log10(max(signal_power, 1e-15) / noise_power), 2)


def fake_quant_ste_symmetric(w: torch.Tensor, bits: int = 4) -> torch.Tensor:
    """Straight-Through Estimator (STE) fake quantization: exact quantized forward, identity backward."""
    qmax = float((1 << (bits - 1)) - 1)
    scale = w.detach().abs().max().clamp_min(1e-8) / qmax
    w_q = torch.clamp(torch.round(w / scale), -qmax, qmax) * scale
    return w + (w_q - w).detach()


class QatLinearSTE(nn.Module):
    """Linear layer with STE fake-quantized weights for Quantization-Aware Training (QAT)."""

    def __init__(self, linear: nn.Linear, bits: int = 4) -> None:
        super().__init__()
        self.weight = nn.Parameter(linear.weight.detach().clone())
        self.bias = nn.Parameter(linear.bias.detach().clone()) if linear.bias is not None else None
        self.bits = bits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_q = fake_quant_ste_symmetric(self.weight, bits=self.bits)
        return F.linear(x, w_q, self.bias)


class QatMLP(nn.Module):
    """3-layer MLP wrapping QatLinearSTE layers for INT4 QAT fine-tuning."""

    def __init__(self, base: CompactClassifierMLP, bits: int = 4) -> None:
        super().__init__()
        self.fc1 = QatLinearSTE(base.fc1, bits=bits)
        self.fc2 = QatLinearSTE(base.fc2, bits=bits)
        self.fc3 = QatLinearSTE(base.fc3, bits=bits)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        return self.fc3(h)


def _make_classification_dataset(
    cfg: CompressionLabConfig,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(cfg.seed)
    n_total = cfg.n_train + cfg.n_val
    centers = torch.randn(cfg.num_classes, cfg.d_in, generator=gen) * 1.15
    y = (torch.arange(n_total) % cfg.num_classes)[torch.randperm(n_total, generator=gen)]
    x = centers[y] + torch.randn(n_total, cfg.d_in, generator=gen) * 0.45
    return (
        x[: cfg.n_train].to(device),
        y[: cfg.n_train].to(device),
        x[cfg.n_train :].to(device),
        y[cfg.n_train :].to(device),
    )


def _eval_accuracy(model: nn.Module, x_va: torch.Tensor, y_va: torch.Tensor) -> float:
    model.eval()
    with torch.inference_mode():
        preds = model(x_va).argmax(dim=-1)
        return round(float((preds == y_va).float().mean().item()), 4)


def _apply_ptq_copy(
    base_model: CompactClassifierMLP,
    bits: int,
    per_channel: bool,
) -> CompactClassifierMLP:
    q_model = copy.deepcopy(base_model)
    with torch.no_grad():
        for layer in (q_model.fc1, q_model.fc2, q_model.fc3):
            if per_channel:
                layer.weight.copy_(quantize_per_channel_symmetric(layer.weight, bits=bits, axis=0))
            else:
                q_w, _ = quantize_per_tensor_symmetric(layer.weight, bits=bits)
                layer.weight.copy_(q_w)
    return q_model


def physically_prune_mlp_channels(
    base_model: CompactClassifierMLP,
    prune_ratio: float,
) -> CompactClassifierMLP:
    """True structured neuron pruning: remove lowest L1-norm hidden channels and rebuild smaller nn.Linear layers."""
    with torch.no_grad():
        # Prune output channels of fc1 (which are input channels of fc2)
        score1 = base_model.fc1.weight.abs().sum(dim=1)
        k1 = max(4, int(round(base_model.fc1.out_features * (1.0 - prune_ratio))))
        keep1 = torch.topk(score1, k=k1, largest=True).indices.sort().values

        # Prune output channels of fc2 (which are input channels of fc3)
        score2 = base_model.fc2.weight[:, keep1].abs().sum(dim=1)
        k2 = max(4, int(round(base_model.fc2.out_features * (1.0 - prune_ratio))))
        keep2 = torch.topk(score2, k=k2, largest=True).indices.sort().values

        pruned = CompactClassifierMLP(
            d_in=base_model.fc1.in_features,
            h1=k1,
            h2=k2,
            num_classes=base_model.fc3.out_features,
        ).to(base_model.fc1.weight.device)

        pruned.fc1.weight.copy_(base_model.fc1.weight[keep1])
        pruned.fc1.bias.copy_(base_model.fc1.bias[keep1])
        pruned.fc2.weight.copy_(base_model.fc2.weight[keep2][:, keep1])
        pruned.fc2.bias.copy_(base_model.fc2.bias[keep2])
        pruned.fc3.weight.copy_(base_model.fc3.weight[:, keep2])
        pruned.fc3.bias.copy_(base_model.fc3.bias)
    return pruned


def export_and_verify_onnx(
    model: nn.Module,
    sample_x: torch.Tensor,
    export_dir: str | Path | None = None,
) -> OnnxExportAudit:
    """Export compact PyTorch model via `torch.onnx.export(..., dynamo=True)` and verify ONNX Runtime parity."""
    model_cpu = copy.deepcopy(model).to("cpu").eval()
    x_cpu = sample_x[:8].to("cpu").contiguous()

    def _run_export(target_dir: Path) -> OnnxExportAudit:
        import contextlib
        import io
        import logging

        onnx_path = target_dir / "compact_pruned_mlp.onnx"
        logging.getLogger("torch.onnx").setLevel(logging.ERROR)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            torch.onnx.export(
                model_cpu,
                (x_cpu,),
                str(onnx_path),
                input_names=["features"],
                output_names=["logits"],
                dynamo=True,
                verbose=False,
            )
        size_kb = round(onnx_path.stat().st_size / 1024.0, 2)
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        ort_out = sess.run(None, {"features": x_cpu.numpy()})[0]
        with torch.inference_mode():
            pt_out = model_cpu(x_cpu).numpy()
        max_diff = float(np.max(np.abs(ort_out - pt_out)))
        return OnnxExportAudit(
            onnxscript_version=str(onnxscript.__version__),
            onnx_size_kb=size_kb,
            input_shape=list(x_cpu.shape),
            output_shape=list(ort_out.shape),
            max_abs_diff=round(max_diff, 8),
            parity_passed=max_diff < 1e-4,
        )

    if export_dir is not None:
        return _run_export(Path(export_dir))
    with tempfile.TemporaryDirectory() as tmp_d:
        return _run_export(Path(tmp_d))


def kv_cache_gib(
    layers: int,
    kv_heads: int,
    head_dim: int,
    seq_len: int,
    batch_size: int,
    bytes_per_elem: int = 2,
) -> float:
    """Exact binary GiB (2^30 bytes) KV-Cache footprint: 2 * L * H_kv * d_head * S * B * bytes."""
    total_bytes = 2 * layers * kv_heads * head_dim * seq_len * batch_size * bytes_per_elem
    return round(total_bytes / BYTES_PER_GIB, 4)


def run_compression_lab(
    config: CompressionLabConfig | None = None,
    device: torch.device | None = None,
    onnx_export_dir: str | Path | None = None,
) -> CompressionLabReport:
    """Execute the full Station 17 PTQ/QAT/Outliers, Pruning & ONNX Runtime lab."""
    cfg = config or CompressionLabConfig()
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _seed_everything(cfg.seed)
    x_tr, y_tr, x_va, y_va = _make_classification_dataset(cfg, dev)

    # 1. Train base FP32 MLP
    base_model = CompactClassifierMLP(cfg.d_in, cfg.hidden_dim, cfg.hidden_dim, cfg.num_classes).to(dev)
    opt = torch.optim.AdamW(base_model.parameters(), lr=2.5e-2, weight_decay=1e-3)
    for _ in range(cfg.base_epochs):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(base_model(x_tr), y_tr).backward()
        opt.step()
    fp32_acc = _eval_accuracy(base_model, x_va, y_va)

    # 2. Outlier-Channel Quantization Degradation Benchmark
    w_outlier = base_model.fc2.weight.detach().clone()
    w_outlier[0] = w_outlier[0] * cfg.outlier_scale  # Inject emergent outlier channel 0
    normal_slice = w_outlier[1:]

    q_pt8, _ = quantize_per_tensor_symmetric(w_outlier, bits=8)
    q_aff8, _, _ = quantize_per_tensor_affine(w_outlier, bits=8)
    q_pc8 = quantize_per_channel_symmetric(w_outlier, bits=8, axis=0)
    q_nf4 = quantize_blockwise_nf4_sim(w_outlier, block_size=16)
    q_fp8 = quantize_fp8_e4m3_sim(w_outlier)

    schemes = [
        ("Per-Tensor INT8 (Sym)", 8.0, q_pt8),
        ("Per-Tensor INT8 (Affine)", 8.0, q_aff8),
        ("Per-Channel INT8", 8.0, q_pc8),
        ("Blockwise NF4 (4-bit)", 4.25, q_nf4),
        ("Simulated FP8 E4M3", 8.0, q_fp8),
    ]
    outlier_metrics: list[QuantizationSchemeMetric] = []
    for name, bpw, recon in schemes:
        full_mse = float(F.mse_loss(recon, w_outlier).item())
        norm_mse = float(F.mse_loss(recon[1:], normal_slice).item())
        outlier_metrics.append(
            QuantizationSchemeMetric(
                scheme=name,
                bits_per_weight=bpw,
                full_matrix_mse=round(full_mse, 7),
                normal_channels_mse=round(norm_mse, 7),
                normal_channels_sqnr_db=compute_sqnr_db(normal_slice, recon[1:]),
            )
        )
    pt_norm_mse = outlier_metrics[0].normal_channels_mse
    pc_norm_mse = max(outlier_metrics[2].normal_channels_mse, 1e-12)
    mse_ratio = round(pt_norm_mse / pc_norm_mse, 2)

    # 3. PTQ vs QAT (STE) on aggressive per-tensor INT4 with an outlier-stressed weight distribution
    stressed_base = copy.deepcopy(base_model)
    with torch.no_grad():
        # Inject one large outlier weight in fc1 & fc2 (orthogonal/extreme value) to expose naive INT4 PTQ collapse
        stressed_base.fc1.weight[0, 0] = stressed_base.fc1.weight.abs().max() * 12.0
        stressed_base.fc2.weight[0, 0] = stressed_base.fc2.weight.abs().max() * 12.0

    ptq_int8_pc = _apply_ptq_copy(base_model, bits=8, per_channel=True)
    ptq_int8_pc_acc = _eval_accuracy(ptq_int8_pc, x_va, y_va)

    ptq_int4_pt = _apply_ptq_copy(stressed_base, bits=4, per_channel=False)
    ptq_int4_pt_acc = _eval_accuracy(ptq_int4_pt, x_va, y_va)

    qat_model = QatMLP(stressed_base, bits=4).to(dev)
    opt_qat = torch.optim.AdamW(qat_model.parameters(), lr=2.5e-2, weight_decay=1e-3)
    for _ in range(cfg.qat_epochs):
        opt_qat.zero_grad(set_to_none=True)
        F.cross_entropy(qat_model(x_tr), y_tr).backward()
        opt_qat.step()
    qat_int4_acc = _eval_accuracy(qat_model, x_va, y_va)

    qat_audit = QatRecoveryAudit(
        fp32_val_acc=fp32_acc,
        ptq_int8_per_channel_val_acc=ptq_int8_pc_acc,
        ptq_int4_per_tensor_val_acc=ptq_int4_pt_acc,
        qat_int4_ste_val_acc=qat_int4_acc,
        qat_recovery_gain=round(qat_int4_acc - ptq_int4_pt_acc, 4),
    )

    # 4. Unstructured L1 Mask Sparsity vs True Physical Structured Channel Pruning
    orig_params, orig_flops = count_mlp_params_and_flops(base_model)

    unstruct_model = copy.deepcopy(base_model)
    prune.l1_unstructured(unstruct_model.fc1, name="weight", amount=cfg.prune_ratio)
    prune.l1_unstructured(unstruct_model.fc2, name="weight", amount=cfg.prune_ratio)
    prune.remove(unstruct_model.fc1, "weight")
    prune.remove(unstruct_model.fc2, "weight")
    unstruct_params, unstruct_flops = count_mlp_params_and_flops(unstruct_model)
    zero_count = int((unstruct_model.fc1.weight == 0).sum().item() + (unstruct_model.fc2.weight == 0).sum().item())
    total_pruned_weights = unstruct_model.fc1.weight.numel() + unstruct_model.fc2.weight.numel()
    unstruct_zero_frac = round(zero_count / total_pruned_weights, 4)
    unstruct_acc = _eval_accuracy(unstruct_model, x_va, y_va)

    struct_model = physically_prune_mlp_channels(base_model, prune_ratio=cfg.prune_ratio)
    opt_st = torch.optim.AdamW(struct_model.parameters(), lr=1.5e-2, weight_decay=1e-3)
    for _ in range(25):
        opt_st.zero_grad(set_to_none=True)
        F.cross_entropy(struct_model(x_tr), y_tr).backward()
        opt_st.step()
    struct_params, struct_flops = count_mlp_params_and_flops(struct_model)
    struct_acc = _eval_accuracy(struct_model, x_va, y_va)

    pruning_audit = PruningComparisonAudit(
        original_params=orig_params,
        original_dense_flops=orig_flops,
        unstructured_zero_fraction=unstruct_zero_frac,
        unstructured_physical_params=unstruct_params,
        unstructured_dense_flops=unstruct_flops,
        unstructured_val_acc=unstruct_acc,
        structured_physical_params=struct_params,
        structured_dense_flops=struct_flops,
        structured_param_reduction_pct=round(100.0 * (1.0 - struct_params / orig_params), 2),
        structured_flop_reduction_pct=round(100.0 * (1.0 - struct_flops / orig_flops), 2),
        structured_val_acc=struct_acc,
    )

    # 5. Portable ONNX Export (onnxscript) + ONNX Runtime Parity
    onnx_audit = export_and_verify_onnx(struct_model, x_va, export_dir=onnx_export_dir)

    # 6. Exact Binary GiB KV-Cache Sizing (32L, d_head=128, S=4096, B=8)
    mha_fp16 = kv_cache_gib(layers=32, kv_heads=32, head_dim=128, seq_len=4096, batch_size=8, bytes_per_elem=2)
    gqa_fp16 = kv_cache_gib(layers=32, kv_heads=8, head_dim=128, seq_len=4096, batch_size=8, bytes_per_elem=2)
    gqa_fp8 = kv_cache_gib(layers=32, kv_heads=8, head_dim=128, seq_len=4096, batch_size=8, bytes_per_elem=1)
    kv_audit = KvCacheAudit(
        mha_fp16_gib=mha_fp16,
        gqa_fp16_gib=gqa_fp16,
        gqa_fp8_gib=gqa_fp8,
        mha_to_gqa_ratio=round(mha_fp16 / gqa_fp16, 2),
        mha_to_gqa_fp8_ratio=round(mha_fp16 / gqa_fp8, 2),
    )

    return CompressionLabReport(
        device=str(dev),
        outlier_quant_metrics=outlier_metrics,
        per_channel_vs_per_tensor_mse_ratio=mse_ratio,
        qat_audit=qat_audit,
        pruning_audit=pruning_audit,
        onnx_audit=onnx_audit,
        kv_cache_audit=kv_audit,
    )


def plot_quantization_and_pruning(
    report: CompressionLabReport,
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Render 3-panel compression diagnostics: outlier SQNR, QAT STE recovery, and pruning params/FLOPs."""
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6), dpi=130)

    # Panel 1: Outlier-Channel Quantization SQNR (dB)
    ax = axes[0]
    labels = [m.scheme.replace(" (", "\n(") for m in report.outlier_quant_metrics]
    sqnrs = [m.normal_channels_sqnr_db for m in report.outlier_quant_metrics]
    colors = ["#d62728", "#e377c2", "#2ca02c", "#1f77b4", "#9467bd"]
    bars = ax.bar(range(len(labels)), sqnrs, color=colors, alpha=0.88)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("Normal-Channel SQNR (dB, higher=better)")
    ax.set_title(f"Outlier Isolation (Per-Ch MSE {report.per_channel_vs_per_tensor_mse_ratio:.0f}x Lower)")
    for b_bar, val in zip(bars, sqnrs, strict=True):
        ax.text(b_bar.get_x() + b_bar.get_width() / 2, val + 0.6, f"{val:.1f}", ha="center", fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panel 2: Accuracy Recovery (FP32 vs INT4 PTQ vs INT4 QAT STE vs Structured Pruned)
    ax = axes[1]
    q = report.qat_audit
    p = report.pruning_audit
    acc_names = ["FP32\nBase", "INT8\nPer-Ch", "INT4\nPTQ", "INT4\nQAT (STE)", "Structured\nPruned"]
    acc_vals = [
        q.fp32_val_acc * 100,
        q.ptq_int8_per_channel_val_acc * 100,
        q.ptq_int4_per_tensor_val_acc * 100,
        q.qat_int4_ste_val_acc * 100,
        p.structured_val_acc * 100,
    ]
    bar_cols = ["#4b5563", "#1f77b4", "#d62728", "#2ca02c", "#ff7f0e"]
    bars = ax.bar(acc_names, acc_vals, color=bar_cols, alpha=0.90)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Validation Accuracy (%)")
    ax.set_title(f"QAT (STE) Recovery (+{q.qat_recovery_gain * 100:.1f} pts vs INT4 PTQ)")
    for b_bar, val in zip(bars, acc_vals, strict=True):
        ax.text(b_bar.get_x() + b_bar.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panel 3: Unstructured Mask vs Physical Structured Pruning (% Remaining Params & Dense FLOPs)
    ax = axes[2]
    cats = ["Original\nDense", "Unstructured\nMask (50%)", "Structured\nPruned (50%)"]
    x_pos = np.arange(len(cats))
    w = 0.34
    params_pct = [
        100.0,
        100.0 * p.unstructured_physical_params / p.original_params,
        100.0 * p.structured_physical_params / p.original_params,
    ]
    flops_pct = [
        100.0,
        100.0 * p.unstructured_dense_flops / p.original_dense_flops,
        100.0 * p.structured_dense_flops / p.original_dense_flops,
    ]
    ax.bar(x_pos - w / 2, params_pct, width=w, color="#1f77b4", label="Physical Params (%)")
    ax.bar(x_pos + w / 2, flops_pct, width=w, color="#ff7f0e", label="Dense FLOPs (%)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Remaining Footprint (%)")
    ax.set_title(f"Structured Shrinks Real FLOPs\nONNX Parity max_diff={report.onnx_audit.max_abs_diff:.1e}")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=140, bbox_inches="tight")
    return fig


def main() -> int:
    parser = argparse.ArgumentParser(description="Station 17: Quantization (PTQ/QAT), Pruning & ONNX Runtime Lab")
    parser.add_argument("--out", type=str, default=None, help="Optional PNG path for 3-panel diagnostic figure")
    args = parser.parse_args()

    torch.set_num_threads(1)
    report = run_compression_lab()
    print(f"[Station 17] Device={report.device}")
    for m in report.outlier_quant_metrics:
        print(
            f"  {m.scheme:<26} | {m.bits_per_weight:>4.2f} bpw | "
            f"Normal MSE={m.normal_channels_mse:.7f} | SQNR={m.normal_channels_sqnr_db:>5.2f} dB"
        )
    q = report.qat_audit
    print(
        f"Accuracy | FP32={q.fp32_val_acc:.2%} | INT8-PC={q.ptq_int8_per_channel_val_acc:.2%} | "
        f"INT4-PTQ={q.ptq_int4_per_tensor_val_acc:.2%} -> INT4-QAT(STE)={q.qat_int4_ste_val_acc:.2%}"
    )
    p = report.pruning_audit
    print(
        f"Pruning | Unstructured (zero={p.unstructured_zero_fraction:.1%}) params={p.unstructured_physical_params} "
        f"vs Structured params={p.structured_physical_params} (-{p.structured_param_reduction_pct:.1f}%), "
        f"FLOPs=-{p.structured_flop_reduction_pct:.1f}%, acc={p.structured_val_acc:.2%}"
    )
    o = report.onnx_audit
    print(f"ONNX Runtime Parity | size={o.onnx_size_kb} KB | max_abs_diff={o.max_abs_diff:.2e} | passed={o.parity_passed}")
    kv = report.kv_cache_audit
    print(
        f"KV-Cache (32L, S=4096, B=8) | MHA-FP16={kv.mha_fp16_gib} GiB vs GQA-FP16={kv.gqa_fp16_gib} GiB "
        f"({kv.mha_to_gqa_ratio}x) vs GQA-FP8={kv.gqa_fp8_gib} GiB ({kv.mha_to_gqa_fp8_ratio}x)"
    )

    if args.out:
        fig = plot_quantization_and_pruning(report, out_path=args.out)
        plt.close(fig)
        print(f"Saved diagnostic plot to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
