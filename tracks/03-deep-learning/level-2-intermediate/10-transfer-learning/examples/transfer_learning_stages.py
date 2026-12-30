#!/usr/bin/env python3
"""Station 10 Lab: Two-Stage Transfer Learning, BN-Eval Proof, AMP (BF16 vs FP16), Pathology Hooks & ONNX Export."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import logging
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import onnxscript
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from safetensors.torch import load_file, save_file

torch.set_num_threads(1)


class TransferLabConfig(BaseModel):
    """Deterministic configuration for Station 10 Transfer Learning & Export Lab."""

    model_config = ConfigDict(frozen=True)

    in_channels: int = Field(default=4, ge=2)
    seq_len: int = Field(default=32, ge=16)
    hidden_channels: int = Field(default=20, ge=8)
    source_classes: int = Field(default=4, ge=3)
    target_classes: int = Field(default=3, ge=2)
    source_train: int = Field(default=240, ge=80)
    target_train: int = Field(default=24, ge=12)
    target_val: int = Field(default=96, ge=30)
    pretrain_epochs: int = Field(default=15, ge=5)
    adapt_epochs: int = Field(default=24, ge=10)
    warmup_epochs: int = Field(default=8, ge=2)
    batch_size: int = Field(default=8, ge=4)
    lr_backbone: float = Field(default=1e-4, gt=0.0)
    lr_head: float = Field(default=1e-3, gt=0.0)
    seed: int = 42


class TransferLabReport(BaseModel):
    """Structured Pydantic v2 verification report for Station 10."""

    model_config = ConfigDict(frozen=True)

    source_pretrain_acc: float
    scratch_val_acc: float
    frozen_probe_val_acc: float
    differential_finetune_val_acc: float
    frozen_backbone_weight_drift: float
    differential_backbone_weight_drift: float
    bn_eval_running_mean_drift: float
    bn_train_running_mean_drift: float
    amp_bf16_max_diff: float
    fp16_underflow_zero: bool
    fp16_overflow_inf: bool
    bf16_preserves_range: bool
    anomaly_detected: bool
    hook_caught_explosion: bool
    safetensors_sha256: str
    onnx_runtime_max_abs_diff: float


def set_deterministic_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def _inject_motif(seq: np.ndarray, channel: int, pos: int, kind: str, amp: float = 2.6) -> None:
    """Inject localized temporal motifs of length 6 into a single channel."""
    t = np.linspace(0.0, 1.0, 6, dtype=np.float32)
    if kind == "pos_pulse":
        pattern = amp * np.sin(np.pi * t)
    elif kind == "neg_pulse":
        pattern = -amp * np.sin(np.pi * t)
    elif kind == "oscillation":
        pattern = amp * np.sin(3.0 * np.pi * t)
    else:  # rising_ramp
        pattern = amp * (2.0 * t - 1.0)
    seq[channel, pos : pos + 6] += pattern


def make_source_signal_dataset(
    n_samples: int,
    seq_len: int = 32,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate rich 4-channel, 4-class source domain signals for offline pretraining."""
    rng = np.random.default_rng(seed)
    xs = rng.normal(0.0, 0.45, size=(n_samples, 4, seq_len)).astype(np.float32)
    ys = np.zeros(n_samples, dtype=np.int64)

    for i in range(n_samples):
        cls = i % 4
        ys[i] = cls
        pos1 = int(rng.integers(2, seq_len - 8))
        pos2 = int(rng.integers(2, seq_len - 8))
        if cls == 0:
            _inject_motif(xs[i], 0, pos1, "pos_pulse", amp=2.8)
            _inject_motif(xs[i], 1, pos2, "pos_pulse", amp=2.2)
        elif cls == 1:
            _inject_motif(xs[i], 0, pos1, "neg_pulse", amp=2.8)
            _inject_motif(xs[i], 1, pos2, "neg_pulse", amp=2.2)
        elif cls == 2:
            _inject_motif(xs[i], 2, pos1, "oscillation", amp=2.8)
            _inject_motif(xs[i], 3, pos2, "oscillation", amp=2.2)
        else:
            _inject_motif(xs[i], 2, pos1, "rising_ramp", amp=2.8)
            _inject_motif(xs[i], 3, pos2, "rising_ramp", amp=2.2)

    perm = rng.permutation(n_samples)
    return torch.from_numpy(xs[perm]), torch.from_numpy(ys[perm])


def make_target_signal_dataset(
    n_samples: int,
    seq_len: int = 32,
    seed: int = 123,
    domain_shift: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate scarce 4-channel, 3-class target domain composing source motifs under heavier noise."""
    rng = np.random.default_rng(seed)
    xs = rng.normal(domain_shift, 0.85, size=(n_samples, 4, seq_len)).astype(np.float32)
    ys = np.zeros(n_samples, dtype=np.int64)

    for i in range(n_samples):
        cls = i % 3
        ys[i] = cls
        pos_a = int(rng.integers(2, seq_len - 8))
        pos_b = int(rng.integers(2, seq_len - 8))
        if cls == 0:
            _inject_motif(xs[i], 0, pos_a, "pos_pulse", amp=2.7)
            _inject_motif(xs[i], 2, pos_b, "oscillation", amp=2.3)
        elif cls == 1:
            _inject_motif(xs[i], 0, pos_a, "neg_pulse", amp=2.7)
            _inject_motif(xs[i], 2, pos_b, "rising_ramp", amp=2.3)
        else:
            _inject_motif(xs[i], 1, pos_a, "pos_pulse", amp=2.5)
            _inject_motif(xs[i], 3, pos_b, "rising_ramp", amp=2.5)

    perm = rng.permutation(n_samples)
    return torch.from_numpy(xs[perm]), torch.from_numpy(ys[perm])


class ResidualConv1dBlock(nn.Module):
    """Compact residual 1D convolutional block with BatchNorm1d and SiLU."""

    def __init__(self, channels: int, kernel_size: int = 5) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.silu(x + h)


class Conv1dResidualBackbone(nn.Module):
    """Pretrainable Conv1d residual feature extractor outputting pooled representations."""

    def __init__(self, in_channels: int = 4, hidden_channels: int = 20) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, hidden_channels, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(hidden_channels),
            nn.SiLU(),
        )
        self.block1 = ResidualConv1dBlock(hidden_channels, kernel_size=5)
        self.block2 = ResidualConv1dBlock(hidden_channels, kernel_size=3)
        self.embed_dim = hidden_channels * 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.block1(h)
        h = self.block2(h)
        avg_pool = h.mean(dim=-1)
        max_pool = h.amax(dim=-1)
        return torch.cat([avg_pool, max_pool], dim=-1)


class TransferClassifier(nn.Module):
    """Modular feature extractor (backbone) + linear classification head."""

    def __init__(self, in_channels: int, hidden_channels: int, num_classes: int) -> None:
        super().__init__()
        self.backbone = Conv1dResidualBackbone(in_channels=in_channels, hidden_channels=hidden_channels)
        self.head = nn.Linear(self.backbone.embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))

    def freeze_backbone(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_upper_block(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.backbone.block2.parameters():
            param.requires_grad = True

    def set_backbone_bn_eval(self) -> None:
        for module in self.backbone.modules():
            if isinstance(module, nn.BatchNorm1d):
                module.eval()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _eval_accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    with torch.no_grad():
        preds = model(x).argmax(dim=-1)
        return float((preds == y).float().mean().item())


def pretrain_and_save_backbone(
    config: TransferLabConfig,
    save_path: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Pretrain Conv1dResidualBackbone on source domain and save safely via SafeTensors."""
    set_deterministic_seed(config.seed)
    x_src, y_src = make_source_signal_dataset(config.source_train, seq_len=config.seq_len, seed=config.seed)
    x_src, y_src = x_src.to(device), y_src.to(device)

    model = TransferClassifier(config.in_channels, config.hidden_channels, config.source_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-3, weight_decay=1e-3)

    model.train()
    n = x_src.shape[0]
    for _ in range(config.pretrain_epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, config.batch_size):
            idx = perm[i : i + config.batch_size]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x_src[idx]), y_src[idx])
            loss.backward()
            opt.step()

    src_acc = _eval_accuracy(model, x_src, y_src)
    state_cpu = {k: v.detach().cpu().contiguous() for k, v in model.backbone.state_dict().items()}
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(state_cpu, str(save_path))

    return {
        "source_pretrain_acc": src_acc,
        "checkpoint_path": str(save_path),
        "safetensors_sha256": _sha256_file(save_path),
    }


def verify_batchnorm_eval_vs_train_drift(
    config: TransferLabConfig,
    backbone_ckpt: Path,
    device: torch.device,
) -> dict[str, float]:
    """Prove frozen BatchNorm in .train() corrupts running stats on shifted target batches, while .eval() preserves 0.0 drift."""
    x_shifted, _ = make_target_signal_dataset(
        config.batch_size,
        seq_len=config.seq_len,
        seed=config.seed + 99,
        domain_shift=2.2,
    )
    x_shifted = x_shifted.to(device)

    # Case A: requires_grad=False but accidentally left in .train() mode
    m_train = TransferClassifier(config.in_channels, config.hidden_channels, config.target_classes).to(device)
    m_train.backbone.load_state_dict(load_file(str(backbone_ckpt), device=str(device)))
    m_train.freeze_backbone()
    orig_mean = m_train.backbone.stem[1].running_mean.clone()
    m_train.train()
    with torch.no_grad():
        for _ in range(3):
            _ = m_train(x_shifted)
    train_drift = float((m_train.backbone.stem[1].running_mean - orig_mean).abs().max().item())

    # Case B: requires_grad=False AND BatchNorm properly frozen in .eval() mode
    m_eval = TransferClassifier(config.in_channels, config.hidden_channels, config.target_classes).to(device)
    m_eval.backbone.load_state_dict(load_file(str(backbone_ckpt), device=str(device)))
    m_eval.freeze_backbone()
    m_eval.train()
    m_eval.set_backbone_bn_eval()
    orig_mean_eval = m_eval.backbone.stem[1].running_mean.clone()
    with torch.no_grad():
        for _ in range(3):
            _ = m_eval(x_shifted)
    eval_drift = float((m_eval.backbone.stem[1].running_mean - orig_mean_eval).abs().max().item())

    return {
        "bn_train_running_mean_drift": train_drift,
        "bn_eval_running_mean_drift": eval_drift,
    }


def _backbone_param_snapshot(model: TransferClassifier) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.backbone.named_parameters()}


def _backbone_max_drift(model: TransferClassifier, snap: dict[str, torch.Tensor]) -> float:
    return max(float((v.detach() - snap[k]).abs().max().item()) for k, v in model.backbone.named_parameters())


def train_target_strategy(
    strategy: str,
    config: TransferLabConfig,
    backbone_ckpt: Path,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    device: torch.device,
) -> tuple[TransferClassifier, dict[str, Any]]:
    """Train one of {scratch, frozen_linear_probe, differential_lr_finetune} on scarce target data."""
    set_deterministic_seed(config.seed + 17)
    model = TransferClassifier(config.in_channels, config.hidden_channels, config.target_classes).to(device)

    if strategy != "scratch":
        model.backbone.load_state_dict(load_file(str(backbone_ckpt), device=str(device)))
    init_snap = _backbone_param_snapshot(model)

    if strategy == "scratch":
        opt = torch.optim.AdamW(model.parameters(), lr=config.lr_head, weight_decay=1e-2)
    elif strategy in ("frozen_linear_probe", "differential_lr_finetune"):
        model.freeze_backbone()
        opt = torch.optim.AdamW(model.head.parameters(), lr=config.lr_head * 6.0, weight_decay=1e-3)
    else:
        raise ValueError(f"Unknown transfer strategy: {strategy}")

    val_curve: list[float] = []
    n = x_train.shape[0]
    for epoch in range(config.adapt_epochs):
        if strategy == "differential_lr_finetune" and epoch == config.warmup_epochs:
            model.unfreeze_upper_block()
            backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(
                [
                    {"params": backbone_params, "lr": config.lr_backbone, "weight_decay": 1e-2},
                    {"params": list(model.head.parameters()), "lr": config.lr_head, "weight_decay": 1e-3},
                ]
            )

        model.train()
        if strategy in ("frozen_linear_probe", "differential_lr_finetune"):
            model.set_backbone_bn_eval()

        perm = torch.randperm(n, device=device)
        for i in range(0, n, config.batch_size):
            idx = perm[i : i + config.batch_size]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x_train[idx]), y_train[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt.step()

        val_curve.append(_eval_accuracy(model, x_val, y_val))

    return model, {
        "strategy": strategy,
        "val_acc_curve": val_curve,
        "final_val_acc": val_curve[-1],
        "best_val_acc": max(val_curve),
        "backbone_weight_drift": _backbone_max_drift(model, init_snap),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_params": sum(p.numel() for p in model.parameters()),
    }


def run_amp_bfloat16_vs_fp16_check(
    model: TransferClassifier,
    x_sample: torch.Tensor,
) -> dict[str, Any]:
    """Exercise torch.amp.autocast(cpu, bfloat16) and contrast BF16 dynamic range against FP16 underflow/overflow."""
    model.eval()
    x_cpu = x_sample.detach().cpu()
    model_cpu = model.cpu()
    with torch.no_grad():
        fp32_out = model_cpu(x_cpu)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            bf16_out = model_cpu(x_cpu)
        max_diff = float((fp32_out - bf16_out.float()).abs().max().item())

    small_val = 1e-8
    large_val = 1e5
    fp16_small = float(torch.tensor(small_val, dtype=torch.float16).item())
    fp16_large = float(torch.tensor(large_val, dtype=torch.float16).item())
    bf16_small = float(torch.tensor(small_val, dtype=torch.bfloat16).item())
    bf16_large = float(torch.tensor(large_val, dtype=torch.bfloat16).item())

    return {
        "amp_bf16_max_diff": max_diff,
        "fp16_underflow_zero": fp16_small == 0.0,
        "fp16_overflow_inf": not np.isfinite(fp16_large),
        "bf16_preserves_range": (bf16_small > 0.0) and np.isfinite(bf16_large),
        "fp16_small": fp16_small,
        "bf16_small": bf16_small,
    }


def run_pathology_debugging_lab(
    config: TransferLabConfig,
    device: torch.device,
) -> dict[str, Any]:
    """Demonstrate forward/backward hooks and torch.autograd.detect_anomaly catching exploding & NaN steps."""
    set_deterministic_seed(config.seed + 31)
    model = TransferClassifier(config.in_channels, config.hidden_channels, config.target_classes).to(device)
    model.train()

    layer_targets = [
        ("stem_conv", model.backbone.stem[0]),
        ("block1_conv2", model.backbone.block1.conv2),
        ("block2_conv2", model.backbone.block2.conv2),
        ("head", model.head),
    ]

    def _profile_step(x_in: torch.Tensor, y_in: torch.Tensor) -> tuple[dict[str, float], dict[str, float]]:
        act_norms: dict[str, float] = {}
        grad_norms: dict[str, float] = {}
        handles = []

        for name, mod in layer_targets:
            def _fwd_hook(_m: nn.Module, _inp: Any, out: torch.Tensor, n: str = name) -> None:
                act_norms[n] = float(out.detach().float().norm().item())

            def _bwd_hook(_m: nn.Module, _grad_in: Any, grad_out: tuple[torch.Tensor | None, ...], n: str = name) -> None:
                g = grad_out[0]
                grad_norms[n] = float(g.detach().float().norm().item()) if g is not None else 0.0

            handles.append(mod.register_forward_hook(_fwd_hook))
            handles.append(mod.register_full_backward_hook(_bwd_hook))

        try:
            model.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x_in), y_in)
            loss.backward()
        finally:
            for h in handles:
                h.remove()
        return act_norms, grad_norms

    x_ok = torch.randn(8, config.in_channels, config.seq_len, device=device, requires_grad=True)
    y_ok = torch.randint(0, config.target_classes, (8,), device=device)
    healthy_act, healthy_grad = _profile_step(x_ok, y_ok)

    # Deliberately trigger exploding activation/gradient pathology
    with torch.no_grad():
        saved_head_w = model.head.weight.clone()
        model.head.weight.mul_(1e5)
    x_explode = (x_ok.detach() * 50.0).requires_grad_(True)
    exploding_act, exploding_grad = _profile_step(x_explode, y_ok)
    with torch.no_grad():
        model.head.weight.copy_(saved_head_w)

    hook_caught_explosion = exploding_act["head"] > healthy_act["head"] * 1000.0

    import warnings

    # Deliberately trigger NaN in backward pass and catch via torch.autograd.detect_anomaly()
    anomaly_detected = False
    anomaly_message = ""
    x_bad = torch.randn(4, config.in_channels, config.seq_len, device=device, requires_grad=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with torch.autograd.detect_anomaly():
            try:
                logits = model(x_bad)
                # Deliberate sqrt of negative number inside loss to force NaN backward
                bad_loss = torch.sqrt(logits - logits.abs() - 1.0).sum()
                bad_loss.backward()
            except RuntimeError as exc:
                anomaly_detected = True
                anomaly_message = str(exc).splitlines()[0]

    return {
        "layer_names": [name for name, _ in layer_targets],
        "healthy_act_norms": healthy_act,
        "healthy_grad_norms": healthy_grad,
        "exploding_act_norms": exploding_act,
        "exploding_grad_norms": exploding_grad,
        "hook_caught_explosion": hook_caught_explosion,
        "anomaly_detected": anomaly_detected,
        "anomaly_message": anomaly_message,
    }


def export_to_onnx_and_verify_parity(
    model: TransferClassifier,
    x_eval: torch.Tensor,
    onnx_path: Path,
) -> dict[str, Any]:
    """Export fine-tuned PyTorch model via torch.onnx.export (onnxscript) and verify ONNX Runtime parity (< 1e-4)."""
    model_cpu = model.eval().cpu()
    x_cpu = x_eval.detach().cpu()
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    logging.getLogger("torch.onnx").setLevel(logging.ERROR)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        torch.onnx.export(
            model_cpu,
            (x_cpu,),
            str(onnx_path),
            input_names=["signal"],
            output_names=["logits"],
            dynamo=True,
            external_data=False,
        )

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_logits = session.run(None, {"signal": x_cpu.numpy()})[0]
    with torch.no_grad():
        pt_logits = model_cpu(x_cpu).numpy()

    max_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    return {
        "onnx_path": str(onnx_path),
        "onnx_bytes": onnx_path.stat().st_size,
        "onnxscript_version": onnxscript.__version__,
        "onnx_runtime_max_abs_diff": max_diff,
        "pt_sample_logits": pt_logits[:12].ravel().tolist(),
        "ort_sample_logits": ort_logits[:12].ravel().tolist(),
    }


def run_transfer_learning_lab(
    config: TransferLabConfig | None = None,
    work_dir: Path | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Execute complete Station 10 lab: Pretrain -> SafeTensors -> 3 Adaptations -> AMP -> Hooks -> ONNX."""
    cfg = config or TransferLabConfig()
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    temp_ctx: tempfile.TemporaryDirectory[str] | None = None
    if work_dir is None:
        temp_ctx = tempfile.TemporaryDirectory(prefix="sdc_t03_s10_")
        root = Path(temp_ctx.name)
    else:
        root = work_dir
        root.mkdir(parents=True, exist_ok=True)

    try:
        backbone_ckpt = root / "pretrained_backbone.safetensors"
        pretrain_info = pretrain_and_save_backbone(cfg, backbone_ckpt, dev)
        bn_info = verify_batchnorm_eval_vs_train_drift(cfg, backbone_ckpt, dev)

        x_tgt_tr, y_tgt_tr = make_target_signal_dataset(cfg.target_train, seq_len=cfg.seq_len, seed=cfg.seed + 10)
        x_tgt_va, y_tgt_va = make_target_signal_dataset(cfg.target_val, seq_len=cfg.seq_len, seed=cfg.seed + 20)
        x_tgt_tr, y_tgt_tr = x_tgt_tr.to(dev), y_tgt_tr.to(dev)
        x_tgt_va, y_tgt_va = x_tgt_va.to(dev), y_tgt_va.to(dev)

        _, scratch_res = train_target_strategy("scratch", cfg, backbone_ckpt, x_tgt_tr, y_tgt_tr, x_tgt_va, y_tgt_va, dev)
        _, frozen_res = train_target_strategy(
            "frozen_linear_probe", cfg, backbone_ckpt, x_tgt_tr, y_tgt_tr, x_tgt_va, y_tgt_va, dev
        )
        finetuned_model, diff_res = train_target_strategy(
            "differential_lr_finetune", cfg, backbone_ckpt, x_tgt_tr, y_tgt_tr, x_tgt_va, y_tgt_va, dev
        )

        # Save fine-tuned model safely via SafeTensors (zero pickle)
        finetuned_ckpt = root / "finetuned_classifier.safetensors"
        save_file({k: v.detach().cpu().contiguous() for k, v in finetuned_model.state_dict().items()}, str(finetuned_ckpt))

        amp_info = run_amp_bfloat16_vs_fp16_check(finetuned_model, x_tgt_va[:16])
        pathology_info = run_pathology_debugging_lab(cfg, dev)
        onnx_info = export_to_onnx_and_verify_parity(finetuned_model, x_tgt_va[:16], root / "finetuned_classifier.onnx")

        summary = TransferLabReport(
            source_pretrain_acc=pretrain_info["source_pretrain_acc"],
            scratch_val_acc=scratch_res["final_val_acc"],
            frozen_probe_val_acc=frozen_res["final_val_acc"],
            differential_finetune_val_acc=diff_res["final_val_acc"],
            frozen_backbone_weight_drift=frozen_res["backbone_weight_drift"],
            differential_backbone_weight_drift=diff_res["backbone_weight_drift"],
            bn_eval_running_mean_drift=bn_info["bn_eval_running_mean_drift"],
            bn_train_running_mean_drift=bn_info["bn_train_running_mean_drift"],
            amp_bf16_max_diff=amp_info["amp_bf16_max_diff"],
            fp16_underflow_zero=amp_info["fp16_underflow_zero"],
            fp16_overflow_inf=amp_info["fp16_overflow_inf"],
            bf16_preserves_range=amp_info["bf16_preserves_range"],
            anomaly_detected=pathology_info["anomaly_detected"],
            hook_caught_explosion=pathology_info["hook_caught_explosion"],
            safetensors_sha256=_sha256_file(finetuned_ckpt),
            onnx_runtime_max_abs_diff=onnx_info["onnx_runtime_max_abs_diff"],
        )

        return {
            "config": cfg.model_dump(),
            "summary": summary.model_dump(),
            "pretrain": pretrain_info,
            "bn_drift": bn_info,
            "strategies": {
                "scratch": scratch_res,
                "frozen_linear_probe": frozen_res,
                "differential_lr_finetune": diff_res,
            },
            "amp": amp_info,
            "pathology": pathology_info,
            "onnx": onnx_info,
        }
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


def plot_transfer_diagnostics(report: dict[str, Any], out_path: Path | None = None) -> Any:
    """Render 3-panel diagnostic figure: Transfer Val Curves, Hook Norms + BN Drift, and ONNX Parity."""
    import matplotlib

    if out_path is not None:
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), dpi=130)

    # Panel 1: Target Validation Accuracy Curves
    strats = report["strategies"]
    epochs = np.arange(1, len(strats["scratch"]["val_acc_curve"]) + 1)
    axes[0].plot(epochs, strats["scratch"]["val_acc_curve"], "--", linewidth=2.0, label="From Scratch (24 samples)")
    axes[0].plot(epochs, strats["frozen_linear_probe"]["val_acc_curve"], linewidth=2.2, label="Stage 1: Frozen Probe (BN eval)")
    axes[0].plot(
        epochs,
        strats["differential_lr_finetune"]["val_acc_curve"],
        linewidth=2.4,
        label="Stage 2: Diff-LR Fine-Tune (1e-4 / 1e-3)",
    )
    axes[0].axvline(report["config"]["warmup_epochs"], color="gray", linestyle=":", linewidth=1.2, label="Unfreeze Epoch")
    axes[0].set_title("Scarce Target Adaptation (N=24 Train)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Target Validation Accuracy")
    axes[0].set_ylim(0.25, 1.05)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7.5, loc="lower right")

    # Panel 2: Layerwise Activation Norms (Healthy vs Exploding Pathology Hooks)
    path = report["pathology"]
    layers = path["layer_names"]
    x_idx = np.arange(len(layers))
    h_vals = [max(path["healthy_act_norms"][k], 1e-6) for k in layers]
    e_vals = [max(path["exploding_act_norms"][k], 1e-6) for k in layers]
    width = 0.36
    axes[1].bar(x_idx - width / 2, h_vals, width=width, label="Healthy Step")
    axes[1].bar(x_idx + width / 2, e_vals, width=width, color="#d62728", label="Exploding Pathology")
    axes[1].set_yscale("log")
    axes[1].set_xticks(x_idx)
    axes[1].set_xticklabels(layers, rotation=15, fontsize=8.5)
    axes[1].set_title("Forward Hook Diagnostics (Log Activation Norm)")
    axes[1].set_ylabel("L2 Activation Norm (log)")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)

    # Panel 3: PyTorch vs ONNX Runtime Parity Scatter
    pt_vals = np.array(report["onnx"]["pt_sample_logits"])
    ort_vals = np.array(report["onnx"]["ort_sample_logits"])
    lo = float(min(pt_vals.min(), ort_vals.min())) - 0.5
    hi = float(max(pt_vals.max(), ort_vals.max())) + 0.5
    axes[2].plot([lo, hi], [lo, hi], "k--", linewidth=1.2, label="y = x (Exact Parity)")
    axes[2].scatter(pt_vals, ort_vals, color="#2ca02c", alpha=0.85, s=36, label="PyTorch vs ONNX Runtime")
    axes[2].set_title("Zero-Pickle ONNX Runtime Parity & BN Control")
    axes[2].set_xlabel("PyTorch Logits")
    axes[2].set_ylabel("ONNX Runtime Logits")
    axes[2].grid(True, alpha=0.3)
    s = report["summary"]
    axes[2].text(
        0.04,
        0.95,
        f"ONNX max diff: {s['onnx_runtime_max_abs_diff']:.2e}\n"
        f"BF16 diff: {s['amp_bf16_max_diff']:.2e}\n"
        f"BN eval drift: {s['bn_eval_running_mean_drift']:.1e}\n"
        f"BN train drift: {s['bn_train_running_mean_drift']:.3f}",
        transform=axes[2].transAxes,
        va="top",
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f7f9fc", "edgecolor": "#cbd5e1"},
    )
    axes[2].legend(fontsize=7.8, loc="lower right")

    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
    return fig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Station 10: Transfer Learning, AMP, Pathology Hooks & ONNX Lab")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to save diagnostic PNG figure.")
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report = run_transfer_learning_lab(device=device)
    s = report["summary"]
    print(f"[Pretrain] source_acc={s['source_pretrain_acc']:.1%} | safetensors_sha256={s['safetensors_sha256'][:12]}...")
    print(
        f"[Target Val Acc] scratch={s['scratch_val_acc']:.1%} | "
        f"frozen_probe={s['frozen_probe_val_acc']:.1%} | "
        f"diff_lr_finetune={s['differential_finetune_val_acc']:.1%}"
    )
    print(
        f"[BN Drift] eval_mode={s['bn_eval_running_mean_drift']:.2e} | "
        f"train_mode={s['bn_train_running_mean_drift']:.4f}"
    )
    print(
        f"[AMP & Pathology] bf16_diff={s['amp_bf16_max_diff']:.2e} | "
        f"fp16_underflow={s['fp16_underflow_zero']} | anomaly_caught={s['anomaly_detected']} | "
        f"hook_explosion={s['hook_caught_explosion']}"
    )
    print(f"[ONNX Runtime] max_abs_diff={s['onnx_runtime_max_abs_diff']:.2e}")

    if args.out is not None:
        plot_transfer_diagnostics(report, out_path=args.out)
        print(f"Saved diagnostic PNG to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
