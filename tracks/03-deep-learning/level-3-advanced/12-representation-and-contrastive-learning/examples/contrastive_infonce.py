#!/usr/bin/env python3
"""Station 12 Lab: PyTorch Symmetric InfoNCE / NT-Xent, Sigmoid Pairwise Contrastive Loss (SigLIP),
SVD Effective-Rank Representation Collapse Audit, and Frozen Linear-Probe vs Random Encoder.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field

torch.set_num_threads(1)


class ContrastiveLabConfig(BaseModel):
    """Deterministic configuration for Station 12 Representation & Contrastive Learning Lab."""

    model_config = ConfigDict(frozen=True)

    n_classes: int = Field(default=6, ge=4)
    train_per_class: int = Field(default=48, ge=16)
    test_per_class: int = Field(default=24, ge=8)
    input_dim: int = Field(default=16, ge=8)
    hidden_dim: int = Field(default=48, ge=16)
    rep_dim: int = Field(default=16, ge=8)
    proj_dim: int = Field(default=16, ge=8)
    ssl_epochs: int = Field(default=50, ge=15)
    batch_size: int = Field(default=64, ge=16)
    ssl_lr: float = Field(default=1.0e-2, gt=0.0)
    tau: float = Field(default=0.15, gt=0.01)
    siglip_init_t: float = Field(default=10.0, gt=0.5)
    siglip_init_b: float = Field(default=-6.0)
    labeled_per_class: int = Field(default=4, ge=2)
    probe_epochs: int = Field(default=80, ge=20)
    probe_lr: float = Field(default=4e-2, gt=0.0)
    seed: int = 42


class ContrastiveLabReport(BaseModel):
    """Structured Pydantic v2 verification summary for Station 12."""

    model_config = ConfigDict(frozen=True)

    infonce_symmetry_max_diff: float
    infonce_oneway_asymmetry_diff: float
    infonce_initial_loss: float
    infonce_final_loss: float
    siglip_initial_loss: float
    siglip_final_loss: float
    collapsed_effective_rank: float
    collapsed_mean_dim_std: float
    infonce_effective_rank: float
    infonce_mean_dim_std: float
    siglip_effective_rank: float
    siglip_mean_dim_std: float
    random_frozen_probe_acc: float
    collapsed_frozen_probe_acc: float
    infonce_frozen_probe_acc: float
    siglip_frozen_probe_acc: float
    full_finetune_scarce_acc: float


def set_deterministic_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def make_multicluster_signal_dataset(
    config: ContrastiveLabConfig,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Create multi-cluster signal data with semantic dimensions + high-variance nuisance distractors.

    Just like visual background clutter in SimCLR/DINOv2, the first 6 coordinates carry the
    compact semantic class signal while the remaining dimensions carry strong nuisance variation.
    """
    rng = np.random.default_rng(config.seed)
    semantic_dim = 6
    nuisance_dim = config.input_dim - semantic_dim
    protos = np.eye(semantic_dim, dtype=np.float32) * 1.4
    if config.n_classes > semantic_dim:
        extra = rng.normal(0.0, 1.0, size=(config.n_classes - semantic_dim, semantic_dim)).astype(np.float32)
        extra = extra / (np.linalg.norm(extra, axis=1, keepdims=True) + 1e-8) * 1.4
        protos = np.vstack([protos, extra])
    else:
        protos = protos[: config.n_classes]

    # Orthogonal rotation across semantic dims only, keeping nuisance dims high-variance
    q_sem, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(semantic_dim, semantic_dim)).astype(np.float32))

    def _sample_split(per_class: int) -> tuple[torch.Tensor, torch.Tensor]:
        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        for c in range(config.n_classes):
            sem = (protos[c] + rng.normal(0.0, 0.22, size=(per_class, semantic_dim)).astype(np.float32)) @ q_sem
            # Strong nuisance clutter (std=2.6) swamps untrained random encoders on scarce labels
            nuis = rng.normal(0.0, 2.6, size=(per_class, nuisance_dim)).astype(np.float32)
            obs = np.concatenate([sem, nuis], axis=1)
            xs.append(obs)
            ys.append(np.full(per_class, c, dtype=np.int64))
        x_all = np.concatenate(xs, axis=0)
        y_all = np.concatenate(ys, axis=0)
        perm = rng.permutation(len(x_all))
        return torch.from_numpy(x_all[perm]).to(device), torch.from_numpy(y_all[perm]).to(device)

    x_train, y_train = _sample_split(config.train_per_class)
    x_test, y_test = _sample_split(config.test_per_class)

    scarce_idx: list[int] = []
    y_np = y_train.detach().cpu().numpy()
    for c in range(config.n_classes):
        cls_indices = np.where(y_np == c)[0][: config.labeled_per_class]
        scarce_idx.extend(cls_indices.tolist())
    scarce_t = torch.tensor(scarce_idx, dtype=torch.long, device=device)

    return {
        "x_train": x_train,
        "y_train": y_train,
        "x_test": x_test,
        "y_test": y_test,
        "x_scarce": x_train[scarce_t],
        "y_scarce": y_train[scarce_t],
    }


def augment_signal_view(x: torch.Tensor, noise_std: float = 0.16, mask_prob: float = 0.10) -> torch.Tensor:
    """Domain-aware SSL view augmentation: mild semantic jitter + heavy nuisance perturbation."""
    out = x.clone()
    # Mild jitter + light masking on semantic dims (0:6), strong nuisance re-sampling on clutter dims (6:)
    sem_mask = (torch.rand_like(out[:, :6]) > mask_prob).to(x.dtype)
    out[:, :6] = (out[:, :6] + torch.randn_like(out[:, :6]) * noise_std) * sem_mask
    if out.shape[1] > 6:
        out[:, 6:] = torch.randn_like(out[:, 6:]) * 2.6
    return out


class ContrastiveEncoder(nn.Module):
    """Backbone encoder h = f(x) + L2-normalized projection head z = g(h)/||g(h)||_2."""

    def __init__(self, input_dim: int, hidden_dim: int, rep_dim: int, proj_dim: int) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, rep_dim),
            nn.LayerNorm(rep_dim),
            nn.GELU(),
        )
        self.projector = nn.Sequential(
            nn.Linear(rep_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, proj_dim),
        )

    def encode_representation(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor, normalize: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(x)
        z = self.projector(h)
        if normalize:
            z = F.normalize(z, p=2, dim=-1)
        return h, z


def one_way_infonce_loss(z1: torch.Tensor, z2: torch.Tensor, tau: float = 0.15) -> torch.Tensor:
    """Directional InfoNCE loss L_{1->2} (NOT symmetric in general)."""
    u = F.normalize(z1, p=2, dim=-1)
    v = F.normalize(z2, p=2, dim=-1)
    logits = (u @ v.T) / tau
    targets = torch.arange(u.shape[0], device=u.device)
    return F.cross_entropy(logits, targets)


def symmetric_infonce_loss(z1: torch.Tensor, z2: torch.Tensor, tau: float = 0.15) -> torch.Tensor:
    """True Symmetric InfoNCE / NT-Xent: 0.5 * (L_{1->2} + L_{2->1})."""
    return 0.5 * (one_way_infonce_loss(z1, z2, tau=tau) + one_way_infonce_loss(z2, z1, tau=tau))


def siglip_pairwise_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    logit_scale: torch.Tensor,
    logit_bias: torch.Tensor,
) -> torch.Tensor:
    """SigLIP Sigmoid Pairwise Contrastive Loss removing global batch-softmax coupling."""
    u = F.normalize(z1, p=2, dim=-1)
    v = F.normalize(z2, p=2, dim=-1)
    n = u.shape[0]
    logits = logit_scale * (u @ v.T) + logit_bias
    # z_ij = +1 on diagonal (positive pairs), -1 off-diagonal (negative pairs)
    labels = 2.0 * torch.eye(n, device=u.device, dtype=u.dtype) - 1.0
    return F.softplus(-labels * logits).sum() / float(n)


def compute_collapse_diagnostics(embeddings: torch.Tensor) -> dict[str, Any]:
    """Audit representation collapse via SVD effective rank exp(H(sigma_tilde)) and per-dim std.

    Uses raw (uncentered) SVD so a constant collapsed representation z_i ~= c yields a single
    dominant singular value (effective_rank ~= 1.0), whereas spread representations yield high rank.
    """
    z = embeddings.detach().float()
    svals = torch.linalg.svdvals(z)
    s_sum = float(svals.sum().item())
    if s_sum < 1e-12:
        probs = torch.zeros_like(svals)
        probs[0] = 1.0
        eff_rank = 1.0
    else:
        probs = svals / s_sum
        entropy = -(probs * (probs.clamp(min=1e-12)).log()).sum()
        eff_rank = float(torch.exp(entropy).item())
    dim_std = z.std(dim=0)
    z_norm = F.normalize(z, p=2, dim=-1)
    pdist_sq = torch.pdist(z_norm, p=2).pow(2)
    uniformity = float(torch.log(torch.exp(-2.0 * pdist_sq).mean().clamp(min=1e-12)).item())
    return {
        "effective_rank": eff_rank,
        "mean_dim_std": float(dim_std.mean().item()),
        "min_dim_std": float(dim_std.min().item()),
        "uniformity": uniformity,
        "normalized_svals": (probs.detach().cpu().numpy()).tolist(),
    }


def verify_infonce_symmetry(seed: int = 42, tau: float = 0.15) -> dict[str, float]:
    """Prove exact symmetry of symmetric_infonce_loss vs asymmetry of one_way_infonce_loss."""
    set_deterministic_seed(seed)
    z1 = torch.randn(16, 12)
    # Deliberately skewed cluster structure in z2 so row-wise vs col-wise softmax differ
    z2 = torch.randn(16, 12) * 0.25 + torch.tensor([2.0] + [0.0] * 11)
    sym_ab = float(symmetric_infonce_loss(z1, z2, tau=tau).item())
    sym_ba = float(symmetric_infonce_loss(z2, z1, tau=tau).item())
    one_ab = float(one_way_infonce_loss(z1, z2, tau=tau).item())
    one_ba = float(one_way_infonce_loss(z2, z1, tau=tau).item())
    return {
        "symmetry_max_diff": abs(sym_ab - sym_ba),
        "oneway_asymmetry_diff": abs(one_ab - one_ba),
    }


def train_ssl_encoder(
    x_train: torch.Tensor,
    config: ContrastiveLabConfig,
    *,
    objective: str,
    device: torch.device,
) -> tuple[ContrastiveEncoder, list[float]]:
    """Train ContrastiveEncoder using 'infonce', 'siglip', or 'naive_mse_collapse'."""
    seed_offset = {"infonce": 10, "siglip": 20, "naive_mse_collapse": 30}[objective]
    set_deterministic_seed(config.seed + seed_offset)

    encoder = ContrastiveEncoder(
        input_dim=config.input_dim,
        hidden_dim=config.hidden_dim,
        rep_dim=config.rep_dim,
        proj_dim=config.proj_dim,
    ).to(device)

    params: list[nn.Parameter] = list(encoder.parameters())
    log_t = nn.Parameter(torch.tensor(math.log(config.siglip_init_t), device=device))
    bias = nn.Parameter(torch.tensor(config.siglip_init_b, device=device))
    if objective == "siglip":
        params.extend([log_t, bias])

    opt = torch.optim.AdamW(params, lr=config.ssl_lr, weight_decay=1e-4)
    n = x_train.shape[0]
    epoch_losses: list[float] = []

    for _ in range(config.ssl_epochs):
        encoder.train()
        perm = torch.randperm(n, device=device)
        running = 0.0
        n_batches = 0
        for start in range(0, n, config.batch_size):
            batch = x_train[perm[start : start + config.batch_size]]
            if batch.shape[0] < 8:
                continue
            v1 = augment_signal_view(batch)
            v2 = augment_signal_view(batch)
            if objective == "naive_mse_collapse":
                # Naive positive-only MSE without negatives or stop-gradient -> collapses to constant!
                h1, z1 = encoder(v1, normalize=False)
                h2, z2 = encoder(v2, normalize=False)
                loss = F.mse_loss(h1, h2) + F.mse_loss(z1, z2)
            elif objective == "infonce":
                _, z1 = encoder(v1, normalize=True)
                _, z2 = encoder(v2, normalize=True)
                loss = symmetric_infonce_loss(z1, z2, tau=config.tau)
            elif objective == "siglip":
                _, z1 = encoder(v1, normalize=True)
                _, z2 = encoder(v2, normalize=True)
                t_scale = log_t.exp().clamp(max=30.0)
                loss = siglip_pairwise_loss(z1, z2, t_scale, bias)
            else:
                raise ValueError(f"Unknown objective: {objective}")

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            running += float(loss.item())
            n_batches += 1
        epoch_losses.append(running / max(1, n_batches))

    return encoder, epoch_losses


def evaluate_linear_probe(
    encoder: ContrastiveEncoder,
    x_scarce: torch.Tensor,
    y_scarce: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    config: ContrastiveLabConfig,
    *,
    freeze_backbone: bool = True,
    device: torch.device,
) -> float:
    """Train a linear head on scarce labels with frozen (or unfrozen) backbone and return test accuracy."""
    set_deterministic_seed(config.seed + 99)
    # Deep-copy weights so evaluating never mutates the SSL encoder
    enc_copy = ContrastiveEncoder(
        input_dim=config.input_dim,
        hidden_dim=config.hidden_dim,
        rep_dim=config.rep_dim,
        proj_dim=config.proj_dim,
    ).to(device)
    enc_copy.load_state_dict(encoder.state_dict())

    for p in enc_copy.parameters():
        p.requires_grad = not freeze_backbone

    head = nn.Linear(config.rep_dim, config.n_classes).to(device)
    if freeze_backbone:
        enc_copy.eval()
        train_params = list(head.parameters())
        lr = config.probe_lr
    else:
        enc_copy.train()
        train_params = list(enc_copy.backbone.parameters()) + list(head.parameters())
        lr = 8e-3

    opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=1e-3)
    for _ in range(config.probe_epochs):
        if freeze_backbone:
            with torch.no_grad():
                feats = enc_copy.encode_representation(x_scarce)
        else:
            feats = enc_copy.encode_representation(x_scarce)
        logits = head(feats)
        loss = F.cross_entropy(logits, y_scarce)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    enc_copy.eval()
    head.eval()
    with torch.no_grad():
        preds = head(enc_copy.encode_representation(x_test)).argmax(dim=-1)
        acc = float((preds == y_test).float().mean().item())
    return acc


def run_contrastive_learning_lab(
    config: ContrastiveLabConfig | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run complete Station 12 lab: Symmetric InfoNCE, SigLIP, Collapse Audit, Linear Probe."""
    cfg = config or ContrastiveLabConfig()
    dev = device or torch.device("cpu")
    set_deterministic_seed(cfg.seed)

    sym_check = verify_infonce_symmetry(seed=cfg.seed, tau=cfg.tau)
    ds = make_multicluster_signal_dataset(cfg, device=dev)

    # Untrained random baseline encoder
    set_deterministic_seed(cfg.seed + 1)
    random_encoder = ContrastiveEncoder(cfg.input_dim, cfg.hidden_dim, cfg.rep_dim, cfg.proj_dim).to(dev)

    infonce_enc, infonce_losses = train_ssl_encoder(ds["x_train"], cfg, objective="infonce", device=dev)
    siglip_enc, siglip_losses = train_ssl_encoder(ds["x_train"], cfg, objective="siglip", device=dev)
    collapsed_enc, collapsed_losses = train_ssl_encoder(ds["x_train"], cfg, objective="naive_mse_collapse", device=dev)

    with torch.no_grad():
        infonce_enc.eval()
        siglip_enc.eval()
        collapsed_enc.eval()
        _, z_infonce = infonce_enc(ds["x_test"], normalize=True)
        _, z_siglip = siglip_enc(ds["x_test"], normalize=True)
        _, z_collapsed = collapsed_enc(ds["x_test"], normalize=False)

    diag_infonce = compute_collapse_diagnostics(z_infonce)
    diag_siglip = compute_collapse_diagnostics(z_siglip)
    diag_collapsed = compute_collapse_diagnostics(z_collapsed)

    acc_random = evaluate_linear_probe(
        random_encoder, ds["x_scarce"], ds["y_scarce"], ds["x_test"], ds["y_test"], cfg, freeze_backbone=True, device=dev
    )
    acc_collapsed = evaluate_linear_probe(
        collapsed_enc, ds["x_scarce"], ds["y_scarce"], ds["x_test"], ds["y_test"], cfg, freeze_backbone=True, device=dev
    )
    acc_infonce = evaluate_linear_probe(
        infonce_enc, ds["x_scarce"], ds["y_scarce"], ds["x_test"], ds["y_test"], cfg, freeze_backbone=True, device=dev
    )
    acc_siglip = evaluate_linear_probe(
        siglip_enc, ds["x_scarce"], ds["y_scarce"], ds["x_test"], ds["y_test"], cfg, freeze_backbone=True, device=dev
    )
    acc_finetune = evaluate_linear_probe(
        infonce_enc, ds["x_scarce"], ds["y_scarce"], ds["x_test"], ds["y_test"], cfg, freeze_backbone=False, device=dev
    )

    summary = ContrastiveLabReport(
        infonce_symmetry_max_diff=sym_check["symmetry_max_diff"],
        infonce_oneway_asymmetry_diff=sym_check["oneway_asymmetry_diff"],
        infonce_initial_loss=infonce_losses[0],
        infonce_final_loss=infonce_losses[-1],
        siglip_initial_loss=siglip_losses[0],
        siglip_final_loss=siglip_losses[-1],
        collapsed_effective_rank=diag_collapsed["effective_rank"],
        collapsed_mean_dim_std=diag_collapsed["mean_dim_std"],
        infonce_effective_rank=diag_infonce["effective_rank"],
        infonce_mean_dim_std=diag_infonce["mean_dim_std"],
        siglip_effective_rank=diag_siglip["effective_rank"],
        siglip_mean_dim_std=diag_siglip["mean_dim_std"],
        random_frozen_probe_acc=acc_random,
        collapsed_frozen_probe_acc=acc_collapsed,
        infonce_frozen_probe_acc=acc_infonce,
        siglip_frozen_probe_acc=acc_siglip,
        full_finetune_scarce_acc=acc_finetune,
    )

    return {
        "summary": summary.model_dump(),
        "losses": {
            "infonce": infonce_losses,
            "siglip": siglip_losses,
            "collapsed": collapsed_losses,
        },
        "diagnostics": {
            "infonce": diag_infonce,
            "siglip": diag_siglip,
            "collapsed": diag_collapsed,
        },
    }


def plot_contrastive_diagnostics(
    report: dict[str, Any],
    out_path: str | Path | None = None,
) -> Any:
    """Create 3-panel plot: InfoNCE vs SigLIP Loss, SVD Collapse Spectrum, and Linear-Probe Accuracy."""
    import matplotlib

    if out_path is not None:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=130)

    # Panel 1: InfoNCE vs SigLIP training loss curves
    ax1 = axes[0]
    l_info = report["losses"]["infonce"]
    l_sig = report["losses"]["siglip"]
    epochs = np.arange(1, len(l_info) + 1)
    ax1.plot(epochs, l_info, color="#1f77b4", lw=2.2, label="Symmetric InfoNCE / NT-Xent")
    ax1_r = ax1.twinx()
    ax1_r.plot(epochs, l_sig, color="#ff7f0e", lw=2.2, ls="--", label="SigLIP Pairwise Sigmoid")
    ax1.set_title("Self-Supervised Contrastive Loss Curves")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("InfoNCE Loss", color="#1f77b4")
    ax1_r.set_ylabel("SigLIP Loss", color="#ff7f0e")
    ax1.grid(alpha=0.25)
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, fontsize=8, loc="upper right")

    # Panel 2: SVD Singular-Value Spectrum (Collapse Audit)
    ax2 = axes[1]
    s = report["summary"]
    sv_info = report["diagnostics"]["infonce"]["normalized_svals"]
    sv_sig = report["diagnostics"]["siglip"]["normalized_svals"]
    sv_col = report["diagnostics"]["collapsed"]["normalized_svals"]
    dims = np.arange(1, len(sv_info) + 1)
    ax2.plot(dims, sv_info, "o-", color="#1f77b4", lw=2.0, label=f"InfoNCE (erank={s['infonce_effective_rank']:.1f})")
    ax2.plot(dims, sv_sig, "s--", color="#2ca02c", lw=2.0, label=f"SigLIP (erank={s['siglip_effective_rank']:.1f})")
    ax2.plot(dims, sv_col, "x:", color="#d62728", lw=2.2, label=f"Naive-MSE Collapse (erank={s['collapsed_effective_rank']:.1f})")
    ax2.set_title("Normalized SVD Spectrum (Collapse Audit)")
    ax2.set_xlabel("Singular Value Index k")
    ax2.set_ylabel("Normalized Singular Share")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8, loc="upper right")

    # Panel 3: Scarce-Label Downstream Accuracy (Frozen Probe vs Random vs Fine-Tune)
    ax3 = axes[2]
    labels = ["Random\nFrozen", "Collapsed\nFrozen", "InfoNCE\nProbe", "SigLIP\nProbe", "InfoNCE\nFine-Tune"]
    vals = [
        s["random_frozen_probe_acc"] * 100.0,
        s["collapsed_frozen_probe_acc"] * 100.0,
        s["infonce_frozen_probe_acc"] * 100.0,
        s["siglip_frozen_probe_acc"] * 100.0,
        s["full_finetune_scarce_acc"] * 100.0,
    ]
    colors = ["#7f7f7f", "#d62728", "#1f77b4", "#2ca02c", "#9467bd"]
    bars = ax3.bar(labels, vals, color=colors, width=0.62)
    for bar, val in zip(bars, vals, strict=True):
        ax3.text(bar.get_x() + bar.get_width() / 2.0, val + 1.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax3.set_ylim(0.0, 112.0)
    ax3.set_title("Scarce-Label Downstream Test Accuracy (4 labels/class)")
    ax3.set_ylabel("Test Accuracy (%)")
    ax3.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=130)
        plt.close(fig)
    return fig


def main() -> int:
    parser = argparse.ArgumentParser(description="Station 12: Contrastive InfoNCE, SigLIP, Collapse & Linear Probe")
    parser.add_argument("--out", type=str, default="", help="Optional path to save diagnostic PNG.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report = run_contrastive_learning_lab(device=device)
    s = report["summary"]

    print(
        f"[Symmetry Audit] sym_diff={s['infonce_symmetry_max_diff']:.2e} | "
        f"oneway_asym_diff={s['infonce_oneway_asymmetry_diff']:.4f}"
    )
    print(
        f"[SSL Losses] InfoNCE {s['infonce_initial_loss']:.3f} -> {s['infonce_final_loss']:.3f} | "
        f"SigLIP {s['siglip_initial_loss']:.3f} -> {s['siglip_final_loss']:.3f}"
    )
    print(
        f"[Collapse Audit] Collapsed(erank={s['collapsed_effective_rank']:.2f}, std={s['collapsed_mean_dim_std']:.4f}) | "
        f"InfoNCE(erank={s['infonce_effective_rank']:.2f}, std={s['infonce_mean_dim_std']:.4f}) | "
        f"SigLIP(erank={s['siglip_effective_rank']:.2f}, std={s['siglip_mean_dim_std']:.4f})"
    )
    print(
        f"[Scarce Linear Probe] Random={s['random_frozen_probe_acc']:.1%} | "
        f"Collapsed={s['collapsed_frozen_probe_acc']:.1%} | "
        f"InfoNCE={s['infonce_frozen_probe_acc']:.1%} | "
        f"SigLIP={s['siglip_frozen_probe_acc']:.1%} | "
        f"FineTune={s['full_finetune_scarce_acc']:.1%}"
    )

    if args.out:
        plot_contrastive_diagnostics(report, out_path=args.out)
        print(f"Saved diagnostic plot to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
