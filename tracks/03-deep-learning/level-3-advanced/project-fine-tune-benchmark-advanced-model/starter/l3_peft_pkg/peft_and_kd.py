"""Full-FT vs LoRA (r=4) vs DoRA (r=4) vs Teacher->Student KD, VRAM accounting & SafeTensors audit."""

from __future__ import annotations

import copy
import hashlib
import math
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from safetensors.torch import load_file, save_file

from .backbone import (
    CompactStudentClassifier,
    SwiGLUClassifier,
    make_l3_domain_benchmark,
)


def _seed_all(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class LoRALinear(nn.Module):
    """Frozen-base LoRA linear projection with Kaiming A, zero B, and zero-overhead merge."""

    def __init__(self, base: nn.Linear, rank: int = 4, alpha: float = 8.0) -> None:
        super().__init__()
        self.base = copy.deepcopy(base)
        for p in self.base.parameters():
            p.requires_grad = False
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(rank)

        self.lora_A = nn.Parameter(torch.empty(rank, self.in_features, dtype=base.weight.dtype))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank, dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))

    def effective_weight(self) -> torch.Tensor:
        return self.base.weight + self.scaling * (self.lora_B @ self.lora_A)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling

    @torch.no_grad()
    def merge_weights(self) -> nn.Linear:
        merged = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        merged.weight.copy_(self.effective_weight())
        if self.base.bias is not None and merged.bias is not None:
            merged.bias.copy_(self.base.bias)
        return merged


class DoRALinear(nn.Module):
    """Weight-Decomposed Low-Rank Adaptation (DoRA) decoupling magnitude m from direction."""

    def __init__(self, base: nn.Linear, rank: int = 4, alpha: float = 8.0, eps: float = 1e-8) -> None:
        super().__init__()
        self.base = copy.deepcopy(base)
        for p in self.base.parameters():
            p.requires_grad = False
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(rank)
        self.eps = eps

        self.lora_A = nn.Parameter(torch.empty(rank, self.in_features, dtype=base.weight.dtype))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank, dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))
        self.magnitude = nn.Parameter(self.base.weight.detach().norm(p=2, dim=1, keepdim=True).clone())

    def effective_weight(self) -> torch.Tensor:
        directional = self.base.weight + self.scaling * (self.lora_B @ self.lora_A)
        col_norm = directional.norm(p=2, dim=1, keepdim=True).clamp_min(self.eps)
        return self.magnitude * (directional / col_norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.effective_weight(), self.base.bias)

    @torch.no_grad()
    def merge_weights(self) -> nn.Linear:
        merged = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        merged.weight.copy_(self.effective_weight())
        if self.base.bias is not None and merged.bias is not None:
            merged.bias.copy_(self.base.bias)
        return merged


class L3PEFTBenchmarkConfig(BaseModel):
    """Configuration for the Track 03 Level 3 Capstone PEFT & KD benchmark."""

    model_config = ConfigDict(frozen=True)

    in_dim: int = Field(default=24, ge=8)
    d_model: int = Field(default=48, ge=16)
    d_ff: int = Field(default=96, ge=32)
    n_blocks: int = Field(default=2, ge=1)
    num_classes: int = Field(default=4, ge=2)
    lora_rank: int = Field(default=4, ge=1)
    lora_alpha: float = Field(default=8.0, gt=0.0)
    pretrain_epochs: int = Field(default=38, ge=10)
    adapt_epochs: int = Field(default=48, ge=10)
    kd_epochs: int = Field(default=85, ge=20)
    kd_temperature: float = Field(default=3.0, gt=0.0)
    kd_alpha: float = Field(default=0.72, gt=0.0, lt=1.0)
    kd_feature_gamma: float = Field(default=0.35, ge=0.0)
    seed: int = Field(default=42)


class StrategyBenchmarkRow(BaseModel):
    """Quantitative metrics for Full-FT, LoRA, or DoRA on the SwiGLU classifier."""

    model_config = ConfigDict(frozen=True)

    strategy: str
    total_params: int
    trainable_params: int
    trainable_pct: float
    bf16_adamw_state_kib: float
    step0_max_diff: float
    base_weight_drift: float
    merge_max_abs_diff: float
    val_accuracy: float
    final_loss: float
    max_grad_norm: float


class DistillationSummary(BaseModel):
    """Teacher (merged LoRA SwiGLU) -> Compact Student KD benchmark metrics."""

    model_config = ConfigDict(frozen=True)

    teacher_params: int
    student_params: int
    compression_ratio: float
    teacher_val_acc: float
    scratch_student_val_acc: float
    distilled_student_val_acc: float
    kd_gain_pp: float


class AdapterCheckpointAudit(BaseModel):
    """SafeTensors adapter-only and merged checkpoint verification with SHA-256 digests."""

    model_config = ConfigDict(frozen=True)

    adapter_file_bytes: int
    merged_file_bytes: int
    adapter_vs_merged_reduction_pct: float
    adapter_sha256: str
    merged_sha256: str
    adapter_reload_max_abs_diff: float
    merged_reload_max_abs_diff: float


class VramProjectionRow(BaseModel):
    """Scaled 7B parameter model state VRAM accounting (GiB) across Full-FT, LoRA, DoRA, QLoRA."""

    model_config = ConfigDict(frozen=True)

    strategy: str
    total_state_gib: float
    savings_vs_full_pct: float


class L3PEFTBenchmarkReport(BaseModel):
    """Pydantic v2 structured report emitted by the Level 3 Capstone harness."""

    model_config = ConfigDict(frozen=True)

    device: str
    lora_rank: int
    lora_alpha: float
    source_pretrain_acc: float
    zero_shot_target_acc: float
    full_ft: StrategyBenchmarkRow
    lora: StrategyBenchmarkRow
    dora: StrategyBenchmarkRow
    distillation: DistillationSummary
    checkpoint_audit: AdapterCheckpointAudit
    scaled_7b_vram: list[VramProjectionRow]


def _wrap_swiglu_peft(pretrained: SwiGLUClassifier, mode: str, rank: int, alpha: float) -> SwiGLUClassifier:
    adapted = copy.deepcopy(pretrained)
    if mode == "full":
        for p in adapted.parameters():
            p.requires_grad = True
        return adapted

    for p in adapted.parameters():
        p.requires_grad = False

    cls = LoRALinear if mode == "lora" else DoRALinear
    # Inject adapters on all SwiGLU linear projections (gate/up/down) + head
    for block in adapted.backbone.blocks:
        block.gate_proj = cls(block.gate_proj, rank=rank, alpha=alpha)  # type: ignore[assignment]
        block.up_proj = cls(block.up_proj, rank=rank, alpha=alpha)  # type: ignore[assignment]
        block.down_proj = cls(block.down_proj, rank=rank, alpha=alpha)  # type: ignore[assignment]
    adapted.head = cls(adapted.head, rank=rank, alpha=alpha)  # type: ignore[assignment]
    return adapted


@torch.no_grad()
def _merge_swiglu_peft(model: SwiGLUClassifier) -> SwiGLUClassifier:
    merged = copy.deepcopy(model)
    for block in merged.backbone.blocks:
        for attr in ("gate_proj", "up_proj", "down_proj"):
            layer = getattr(block, attr)
            if isinstance(layer, (LoRALinear, DoRALinear)):
                setattr(block, attr, layer.merge_weights())
    if isinstance(merged.head, (LoRALinear, DoRALinear)):
        merged.head = merged.head.merge_weights()
    return merged


def _frozen_base_snapshot(model: SwiGLUClassifier) -> dict[str, torch.Tensor]:
    snap: dict[str, torch.Tensor] = {}
    for idx, block in enumerate(model.backbone.blocks):
        for attr in ("gate_proj", "up_proj", "down_proj"):
            layer = getattr(block, attr)
            if isinstance(layer, (LoRALinear, DoRALinear)):
                snap[f"b{idx}.{attr}"] = layer.base.weight.detach().clone()
    if isinstance(model.head, (LoRALinear, DoRALinear)):
        snap["head"] = model.head.base.weight.detach().clone()
    return snap


def _frozen_drift(model: SwiGLUClassifier, snap: dict[str, torch.Tensor]) -> float:
    if not snap:
        return 0.0
    max_d = 0.0
    for idx, block in enumerate(model.backbone.blocks):
        for attr in ("gate_proj", "up_proj", "down_proj"):
            key = f"b{idx}.{attr}"
            if key in snap:
                diff = float((getattr(block, attr).base.weight.detach() - snap[key]).abs().max().item())
                max_d = max(max_d, diff)
    if "head" in snap:
        diff = float((model.head.base.weight.detach() - snap["head"]).abs().max().item())
        max_d = max(max_d, diff)
    return max_d


def _eval_acc(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    with torch.inference_mode():
        return float((model(x).argmax(dim=-1) == y).float().mean().item())


def _bf16_adamw_state_kib(total_params: int, trainable_params: int, is_full: bool) -> float:
    # Full BF16: 16 bytes/param; PEFT BF16: 2 bytes/frozen_base + 16 bytes/trainable_adapter
    frozen_base = 0 if is_full else (total_params - trainable_params)
    total_bytes = 2 * frozen_base + 16 * trainable_params
    return round(total_bytes / 1024.0, 2)


def compute_scaled_vram_projections(
    params_billions: float = 7.0,
    lora_ratio: float = 0.006,
    dora_extra: float = 0.0002,
) -> list[VramProjectionRow]:
    """Exact 7B model BF16/NF4 + AdamW VRAM accounting in GiB."""
    psi = params_billions * 1e9
    gib = float(1024**3)
    full_gib = (16.0 * psi) / gib
    entries = [
        ("Full-FT (BF16 + AdamW)", full_gib),
        ("LoRA (BF16 + r=16 All-Linear)", (2.0 * psi + 16.0 * lora_ratio * psi) / gib),
        ("DoRA (BF16 + r=16 + Magnitude)", (2.0 * psi + 16.0 * (lora_ratio + dora_extra) * psi) / gib),
        ("QLoRA (4-bit NF4 + r=16 BF16)", (0.55 * psi + 16.0 * lora_ratio * psi) / gib),
    ]
    return [
        VramProjectionRow(
            strategy=name,
            total_state_gib=round(val, 3),
            savings_vs_full_pct=round((1.0 - val / full_gib) * 100.0, 2),
        )
        for name, val in entries
    ]


def _run_adaptation_strategy(
    pretrained: SwiGLUClassifier,
    mode: str,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    cfg: L3PEFTBenchmarkConfig,
) -> tuple[SwiGLUClassifier, StrategyBenchmarkRow]:
    offset = 0 if mode == "full" else 1 if mode == "lora" else 2
    _seed_all(cfg.seed + offset)
    model = _wrap_swiglu_peft(pretrained, mode=mode, rank=cfg.lora_rank, alpha=cfg.lora_alpha)

    pretrained.eval()
    model.eval()
    with torch.inference_mode():
        step0_diff = float((model(x_va) - pretrained(x_va)).abs().max().item())

    snap = _frozen_base_snapshot(model)
    trainable = [p for p in model.parameters() if p.requires_grad]
    lr = 4e-3 if mode == "full" else 1.4e-2
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-2)

    max_gnorm = 0.0
    final_loss = 0.0
    model.train()
    for _ in range(cfg.adapt_epochs):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x_tr), y_tr)
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 2.0).item())
        max_gnorm = max(max_gnorm, gnorm)
        opt.step()
        final_loss = float(loss.item())

    drift = _frozen_drift(model, snap)
    val_acc = _eval_acc(model, x_va, y_va)

    if mode in ("lora", "dora"):
        merged = _merge_swiglu_peft(model)
        model.eval()
        merged.eval()
        with torch.inference_mode():
            merge_diff = float((model(x_va) - merged(x_va)).abs().max().item())
    else:
        merge_diff = 0.0

    total_p = sum(p.numel() for p in model.parameters())
    train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)

    row = StrategyBenchmarkRow(
        strategy=mode,
        total_params=total_p,
        trainable_params=train_p,
        trainable_pct=round((train_p / total_p) * 100.0, 2),
        bf16_adamw_state_kib=_bf16_adamw_state_kib(total_p, train_p, is_full=(mode == "full")),
        step0_max_diff=step0_diff,
        base_weight_drift=drift,
        merge_max_abs_diff=merge_diff,
        val_accuracy=round(val_acc, 4),
        final_loss=round(final_loss, 5),
        max_grad_norm=round(max_gnorm, 4),
    )
    return model, row


def _run_teacher_student_kd(
    teacher_merged: SwiGLUClassifier,
    x_kd_tr: torch.Tensor,
    y_kd_tr_noisy: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    cfg: L3PEFTBenchmarkConfig,
    device: torch.device,
) -> DistillationSummary:
    teacher_merged.eval()
    for p in teacher_merged.parameters():
        p.requires_grad = False
    with torch.inference_mode():
        t_val_logits, _ = teacher_merged.forward_with_features(x_val)
        teacher_acc = float((t_val_logits.argmax(dim=-1) == y_val).float().mean().item())
        t_logits, t_feat = teacher_merged.forward_with_features(x_kd_tr)

    _seed_all(cfg.seed + 50)
    student_scratch = CompactStudentClassifier(cfg.in_dim, hidden_dim=14, num_classes=cfg.num_classes).to(device)
    student_kd = copy.deepcopy(student_scratch)
    feat_proj = nn.Linear(14, cfg.d_model).to(device)

    s_opt = torch.optim.AdamW(student_scratch.parameters(), lr=1.5e-2, weight_decay=1e-3)
    for _ in range(cfg.kd_epochs):
        s_opt.zero_grad(set_to_none=True)
        F.cross_entropy(student_scratch(x_kd_tr), y_kd_tr_noisy).backward()
        s_opt.step()

    kd_opt = torch.optim.AdamW(
        list(student_kd.parameters()) + list(feat_proj.parameters()),
        lr=1.5e-2,
        weight_decay=1e-3,
    )
    tau = cfg.kd_temperature
    soft_t = F.softmax(t_logits / tau, dim=-1)
    t_feat_norm = F.normalize(t_feat, dim=-1)
    for _ in range(cfg.kd_epochs):
        kd_opt.zero_grad(set_to_none=True)
        s_logits, s_feat = student_kd.forward_with_features(x_kd_tr)
        loss_ce = F.cross_entropy(s_logits, y_kd_tr_noisy)
        loss_kl = F.kl_div(F.log_softmax(s_logits / tau, dim=-1), soft_t, reduction="batchmean") * (tau**2)
        loss_feat = F.mse_loss(F.normalize(feat_proj(s_feat), dim=-1), t_feat_norm)
        loss = (1.0 - cfg.kd_alpha) * loss_ce + cfg.kd_alpha * loss_kl + cfg.kd_feature_gamma * loss_feat
        loss.backward()
        kd_opt.step()

    scratch_acc = _eval_acc(student_scratch, x_val, y_val)
    kd_acc = _eval_acc(student_kd, x_val, y_val)
    t_params = sum(p.numel() for p in teacher_merged.parameters())
    s_params = sum(p.numel() for p in student_kd.parameters())

    return DistillationSummary(
        teacher_params=t_params,
        student_params=s_params,
        compression_ratio=round(t_params / s_params, 2),
        teacher_val_acc=round(teacher_acc, 4),
        scratch_student_val_acc=round(scratch_acc, 4),
        distilled_student_val_acc=round(kd_acc, 4),
        kd_gain_pp=round((kd_acc - scratch_acc) * 100.0, 2),
    )


def _save_and_verify_safetensors(
    pretrained: SwiGLUClassifier,
    lora_model: SwiGLUClassifier,
    merged_lora: SwiGLUClassifier,
    x_val: torch.Tensor,
    cfg: L3PEFTBenchmarkConfig,
    artifacts_dir: Path,
    device: torch.device,
) -> AdapterCheckpointAudit:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    adapter_path = artifacts_dir / "lora_adapter_only.safetensors"
    merged_path = artifacts_dir / "swiglu_lora_merged.safetensors"

    adapter_sd = {k: v.detach().cpu().contiguous() for k, v in lora_model.named_parameters() if v.requires_grad}
    merged_sd = {k: v.detach().cpu().contiguous() for k, v in merged_lora.state_dict().items()}
    save_file(adapter_sd, str(adapter_path))
    save_file(merged_sd, str(merged_path))

    adapter_bytes = adapter_path.stat().st_size
    merged_bytes = merged_path.stat().st_size

    # Verify adapter-only reload over frozen base
    reloaded_adapter = _wrap_swiglu_peft(pretrained, mode="lora", rank=cfg.lora_rank, alpha=cfg.lora_alpha).to(device)
    loaded_a = load_file(str(adapter_path), device=str(device))
    missing, unexpected = reloaded_adapter.load_state_dict(loaded_a, strict=False)
    assert not unexpected
    assert all("lora_" not in k for k in missing)

    # Verify merged full checkpoint reload into fresh SwiGLUClassifier
    reloaded_merged = SwiGLUClassifier(cfg.in_dim, cfg.d_model, cfg.d_ff, cfg.n_blocks, cfg.num_classes).to(device)
    reloaded_merged.load_state_dict(load_file(str(merged_path), device=str(device)), strict=True)

    lora_model.eval()
    reloaded_adapter.eval()
    merged_lora.eval()
    reloaded_merged.eval()
    with torch.inference_mode():
        ref_out = lora_model(x_val)
        adapter_reload_diff = float((ref_out - reloaded_adapter(x_val)).abs().max().item())
        merged_reload_diff = float((merged_lora(x_val) - reloaded_merged(x_val)).abs().max().item())

    return AdapterCheckpointAudit(
        adapter_file_bytes=adapter_bytes,
        merged_file_bytes=merged_bytes,
        adapter_vs_merged_reduction_pct=round((1.0 - adapter_bytes / merged_bytes) * 100.0, 2),
        adapter_sha256=_sha256_file(adapter_path),
        merged_sha256=_sha256_file(merged_path),
        adapter_reload_max_abs_diff=adapter_reload_diff,
        merged_reload_max_abs_diff=merged_reload_diff,
    )


def run_l3_peft_benchmark(
    config: L3PEFTBenchmarkConfig | None = None,
    artifacts_dir: str | Path | None = None,
    device: torch.device | None = None,
) -> L3PEFTBenchmarkReport:
    """Execute the full Level 3 Capstone benchmark (Pretrain -> Full-FT/LoRA/DoRA -> KD -> SafeTensors)."""
    cfg = config or L3PEFTBenchmarkConfig()
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _seed_all(cfg.seed)

    split = make_l3_domain_benchmark(in_dim=cfg.in_dim, num_classes=cfg.num_classes, seed=cfg.seed, device=dev)

    # 1. Pretrain Pre-Norm RMSNorm + SwiGLU classifier on source domain
    pretrained = SwiGLUClassifier(cfg.in_dim, cfg.d_model, cfg.d_ff, cfg.n_blocks, cfg.num_classes).to(dev)
    opt = torch.optim.AdamW(pretrained.parameters(), lr=6e-3, weight_decay=1e-2)
    for _ in range(cfg.pretrain_epochs):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(pretrained(split.x_src), split.y_src).backward()
        opt.step()

    src_acc = _eval_acc(pretrained, split.x_src, split.y_src)
    zs_acc = _eval_acc(pretrained, split.x_tgt_val, split.y_tgt_val)

    # 2. Adapt via Full-FT, LoRA (r=4), and DoRA (r=4)
    _, full_row = _run_adaptation_strategy(pretrained, "full", split.x_tgt_train, split.y_tgt_train, split.x_tgt_val, split.y_tgt_val, cfg)
    lora_model, lora_row = _run_adaptation_strategy(pretrained, "lora", split.x_tgt_train, split.y_tgt_train, split.x_tgt_val, split.y_tgt_val, cfg)
    _, dora_row = _run_adaptation_strategy(pretrained, "dora", split.x_tgt_train, split.y_tgt_train, split.x_tgt_val, split.y_tgt_val, cfg)

    merged_lora = _merge_swiglu_peft(lora_model)

    # 3. Distill adapted merged LoRA Teacher -> compact Student
    kd_summary = _run_teacher_student_kd(
        merged_lora,
        split.x_kd_train,
        split.y_kd_train_noisy,
        split.x_tgt_val,
        split.y_tgt_val,
        cfg,
        dev,
    )

    # 4. Save & verify adapter-only + merged SafeTensors checkpoints with SHA-256
    if artifacts_dir is not None:
        ckpt_audit = _save_and_verify_safetensors(
            pretrained, lora_model, merged_lora, split.x_tgt_val, cfg, Path(artifacts_dir), dev
        )
    else:
        with tempfile.TemporaryDirectory(prefix="sdc_t03_p3_ckpt_") as tmp_d:
            ckpt_audit = _save_and_verify_safetensors(
                pretrained, lora_model, merged_lora, split.x_tgt_val, cfg, Path(tmp_d), dev
            )

    return L3PEFTBenchmarkReport(
        device=str(dev),
        lora_rank=cfg.lora_rank,
        lora_alpha=cfg.lora_alpha,
        source_pretrain_acc=round(src_acc, 4),
        zero_shot_target_acc=round(zs_acc, 4),
        full_ft=full_row,
        lora=lora_row,
        dora=dora_row,
        distillation=kd_summary,
        checkpoint_audit=ckpt_audit,
        scaled_7b_vram=compute_scaled_vram_projections(),
    )
