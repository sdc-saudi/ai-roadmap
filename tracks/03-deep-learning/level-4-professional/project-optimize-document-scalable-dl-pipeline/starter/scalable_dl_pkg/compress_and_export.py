"""LoRA adaptation & zero-overhead merge, per-channel INT8 audit, SafeTensors manifest & ONNX Runtime parity."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import logging
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
import onnxscript
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

from .data_and_model import compute_streaming_sha256

torch.set_num_threads(1)


class CompressionExportAudit(BaseModel):
    """Structured audit of LoRA merge parity, INT8 quantization, SafeTensors SHA-256 & ONNX parity."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    lora_trainable_params: int
    lora_merge_max_abs_diff: float
    fp32_weight_bytes: int
    int8_weight_bytes: int
    int8_compression_ratio: float
    int8_avg_sqnr_db: float
    int8_val_accuracy: float
    safetensors_path: str
    safetensors_sha256: str
    safetensors_roundtrip_diff: float
    onnx_path: str
    onnxscript_version: str
    onnx_max_abs_diff: float
    onnx_parity_passed: bool


class LoRALinear(nn.Module):
    """Low-Rank Adaptation wrapper for nn.Linear supporting exact zero-overhead weight merging."""

    def __init__(self, base_linear: nn.Linear, rank: int = 4, alpha: float = 8.0) -> None:
        super().__init__()
        self.base = base_linear
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.rank = rank
        self.scaling = alpha / float(rank)
        self.lora_a = nn.Parameter(
            torch.empty(rank, base_linear.in_features, device=base_linear.weight.device)
        )
        self.lora_b = nn.Parameter(
            torch.zeros(base_linear.out_features, rank, device=base_linear.weight.device)
        )
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scaling * F.linear(F.linear(x, self.lora_a), self.lora_b)

    def to_merged_linear(self) -> nn.Linear:
        """Fold W' = W_0 + (alpha / r) * B @ A into a standard nn.Linear with zero inference overhead."""
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        with torch.no_grad():
            delta_w = self.scaling * (self.lora_b @ self.lora_a)
            merged.weight.copy_(self.base.weight + delta_w)
            if self.base.bias is not None and merged.bias is not None:
                merged.bias.copy_(self.base.bias)
        return merged


def inject_lora_adapters(model: nn.Module, rank: int = 4, alpha: float = 8.0) -> int:
    """Freeze base weights and inject LoRALinear into all SwiGLU projections; return trainable param count."""
    for p in model.parameters():
        p.requires_grad_(False)

    for blk in getattr(model, "blocks", []):
        for attr in ("gate_proj", "up_proj", "down_proj"):
            layer = getattr(blk, attr)
            if isinstance(layer, nn.Linear):
                setattr(blk, attr, LoRALinear(layer, rank=rank, alpha=alpha))

    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def merge_lora_weights(model: nn.Module, probe_x: torch.Tensor) -> tuple[nn.Module, float]:
    """Merge LoRA adapters back into standard nn.Linear layers and verify logit parity (< 1e-5)."""
    model.eval()
    with torch.no_grad():
        before_logits = model(probe_x)

    merged = copy.deepcopy(model)
    for blk in getattr(merged, "blocks", []):
        for attr in ("gate_proj", "up_proj", "down_proj"):
            layer = getattr(blk, attr)
            if isinstance(layer, LoRALinear):
                setattr(blk, attr, layer.to_merged_linear())

    merged.eval()
    with torch.no_grad():
        after_logits = merged(probe_x)
        max_diff = float((before_logits - after_logits).abs().max().item())
    return merged, max_diff


def audit_per_channel_int8(
    model: nn.Module,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
) -> tuple[int, int, float, float, float]:
    """Simulate per-output-channel symmetric INT8 weight quantization and measure SQNR & val accuracy."""
    q_model = copy.deepcopy(model).eval()
    fp32_bytes = 0
    int8_bytes = 0
    sqnr_list: list[float] = []

    with torch.no_grad():
        for module in q_model.modules():
            if isinstance(module, nn.Linear):
                w = module.weight.detach()
                out_ch = w.shape[0]
                fp32_bytes += w.numel() * 4
                # INT8 weights (1 byte each) + per-channel FP32 scale (4 bytes per output channel)
                int8_bytes += w.numel() * 1 + out_ch * 4

                scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
                q = torch.clamp(torch.round(w / scale), -127, 127)
                w_deq = q * scale
                sig_power = float((w ** 2).sum().item())
                err_power = float(((w - w_deq) ** 2).sum().item())
                sqnr_db = 10.0 * math.log10(max(sig_power, 1e-12) / max(err_power, 1e-12))
                sqnr_list.append(sqnr_db)
                module.weight.copy_(w_deq)

        val_acc = float((q_model(x_val).argmax(dim=-1) == y_val).float().mean().item())

    ratio = fp32_bytes / float(max(1, int8_bytes))
    avg_sqnr = float(np.mean(sqnr_list)) if sqnr_list else 0.0
    return fp32_bytes, int8_bytes, round(ratio, 3), round(avg_sqnr, 2), round(val_acc, 4)


def export_safetensors_with_manifest(
    model: nn.Module,
    out_dir: str | Path,
    probe_x: torch.Tensor,
) -> tuple[Path, str, float]:
    """Save merged weights strictly as SafeTensors, write SHA-256 manifest, and verify zero-diff reload."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    st_path = target / "scalable_swiglu_merged.safetensors"

    model_cpu = copy.deepcopy(model).to("cpu").eval()
    state = {k: v.detach().cpu().contiguous() for k, v in model_cpu.state_dict().items()}
    safetensors_save_file(state, str(st_path))
    st_sha = compute_streaming_sha256(st_path)

    manifest = {
        "format": "safetensors",
        "filename": st_path.name,
        "sha256": st_sha,
        "num_tensors": len(state),
        "pickle_free": True,
    }
    (target / "checkpoint_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Roundtrip numerical verification
    reloaded = copy.deepcopy(model_cpu)
    reloaded.load_state_dict(safetensors_load_file(str(st_path)))
    reloaded.eval()
    probe_cpu = probe_x.detach().cpu()
    with torch.no_grad():
        diff = float((model_cpu(probe_cpu) - reloaded(probe_cpu)).abs().max().item())
    return st_path, st_sha, diff


def export_to_onnx(
    model: nn.Module,
    sample_x: torch.Tensor,
    onnx_path: str | Path,
) -> Path:
    """Export merged PyTorch model using `torch.onnx.export(..., dynamo=True)` (onnxscript)."""
    path = Path(onnx_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = copy.deepcopy(model).to("cpu").eval()
    x_cpu = sample_x[:8].detach().to("cpu").contiguous()

    logging.getLogger("torch.onnx").setLevel(logging.ERROR)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        torch.onnx.export(
            model_cpu,
            (x_cpu,),
            str(path),
            input_names=["features"],
            output_names=["logits"],
            dynamo=True,
            verbose=False,
        )
    return path


def verify_onnx_parity(
    model: nn.Module,
    onnx_path: str | Path,
    sample_x: torch.Tensor,
    *,
    max_allowed_diff: float = 1e-4,
    injected_skew: float = 0.0,
) -> tuple[float, bool]:
    """Compare PyTorch CPU logits against ONNX Runtime InferenceSession logits."""
    model_cpu = copy.deepcopy(model).to("cpu").eval()
    x_cpu = sample_x[:8].detach().to("cpu").contiguous()
    with torch.no_grad():
        pt_logits = model_cpu(x_cpu).numpy()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    ort_logits = np.asarray(sess.run(None, {input_name: x_cpu.numpy()})[0], dtype=np.float32)
    if injected_skew != 0.0:
        ort_logits = ort_logits + injected_skew

    max_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    return round(max_diff, 8), bool(max_diff < max_allowed_diff)


def get_onnxscript_version() -> str:
    return str(getattr(onnxscript, "__version__", "unknown"))
