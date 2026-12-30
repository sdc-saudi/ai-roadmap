#!/usr/bin/env python3
"""Station 08 Lab: Variable-Length Masked DataLoader & ignore_index=-100 Corruption Proof,
pack_padded_sequence Exact Padding Invariance, Real PyTorch BPTT Vanishing-Gradient &
Long-Horizon Delayed-Cue Benchmark (nn.RNN vs nn.GRU vs nn.LSTM), and Selective SSM Bridge."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, Dataset

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

torch.set_num_threads(1)


class SequenceLabConfig(BaseModel):
    """Validated configuration for Station 08 sequence models & SSM bridge lab."""

    model_config = ConfigDict(frozen=True)

    vocab_size: int = Field(default=12, ge=6, le=64)
    pad_id: int = Field(default=0, ge=0)
    ignore_index: int = Field(default=-100)
    d_embed: int = Field(default=16, ge=8, le=64)
    d_hidden: int = Field(default=32, ge=16, le=128)
    horizon: int = Field(default=32, ge=16, le=64)
    n_train: int = Field(default=150, ge=60, le=600)
    n_val: int = Field(default=60, ge=30, le=300)
    batch_size: int = Field(default=30, ge=10, le=128)
    epochs: int = Field(default=18, ge=10, le=80)
    lr: float = Field(default=6.0e-3, gt=0.0, le=0.1)
    seed: int = Field(default=42, ge=0)


class VariableLengthSeqDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Variable-length discrete sequence dataset yielding unpadded (tokens, targets) pairs."""

    def __init__(self, sequences: list[tuple[list[int], list[int]]]) -> None:
        self.sequences = sequences

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        toks, tgts = self.sequences[idx]
        return torch.tensor(toks, dtype=torch.long), torch.tensor(tgts, dtype=torch.long)


def dynamic_pad_collate(
    batch: list[tuple[torch.Tensor, torch.Tensor]],
    pad_id: int = 0,
    ignore_index: int = -100,
    extra_pad: int = 0,
) -> dict[str, torch.Tensor]:
    """Custom DataLoader collate_fn performing dynamic batch padding with explicit lengths,
    boolean pad_mask, and target masking via ignore_index=-100."""
    lengths = torch.tensor([int(toks.shape[0]) for toks, _ in batch], dtype=torch.long)
    max_len = int(lengths.max().item()) + int(extra_pad)
    bsz = len(batch)

    tokens = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    targets = torch.full((bsz, max_len), ignore_index, dtype=torch.long)
    unmasked_targets = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    pad_mask = torch.zeros((bsz, max_len), dtype=torch.bool)

    for i, (tok, tgt) in enumerate(batch):
        seq_len = int(tok.shape[0])
        tokens[i, :seq_len] = tok
        targets[i, :seq_len] = tgt
        unmasked_targets[i, :seq_len] = tgt
        pad_mask[i, :seq_len] = True

    return {
        "tokens": tokens,
        "lengths": lengths,
        "pad_mask": pad_mask,
        "targets": targets,
        "unmasked_targets": unmasked_targets,
    }


def prove_masked_loss_and_gradient_integrity(
    vocab_size: int = 12,
    d_embed: int = 16,
    pad_id: int = 0,
    ignore_index: int = -100,
    seed: int = 42,
    device: torch.device | None = None,
) -> dict[str, float | bool]:
    """Quantitatively prove that:
    1) Omitting ignore_index=-100 corrupts cross-entropy loss & parameter gradients via <PAD> tokens.
    2) Using ignore_index=-100 makes loss & gradients exactly invariant (< 1e-6) to extra trailing padding."""
    dev = device or torch.device("cpu")
    samples = [
        ([2, 5, 7], [5, 7, 3]),
        ([4, 9, 1, 6, 8, 2, 10, 3], [9, 1, 6, 8, 2, 10, 3, 4]),
        ([3, 8], [8, 6]),
        ([6, 2, 9, 4], [2, 9, 4, 7]),
    ]
    ds = VariableLengthSeqDataset(samples)
    loader_base = DataLoader(
        ds,
        batch_size=len(ds),
        shuffle=False,
        collate_fn=lambda b: dynamic_pad_collate(b, pad_id=pad_id, ignore_index=ignore_index, extra_pad=0),
    )
    loader_extra = DataLoader(
        ds,
        batch_size=len(ds),
        shuffle=False,
        collate_fn=lambda b: dynamic_pad_collate(b, pad_id=pad_id, ignore_index=ignore_index, extra_pad=8),
    )
    batch_base = next(iter(loader_base))
    batch_extra = next(iter(loader_extra))

    def _make_tagger() -> nn.Sequential:
        torch.manual_seed(seed)
        return nn.Sequential(
            nn.Embedding(vocab_size, d_embed, padding_idx=pad_id),
            nn.Linear(d_embed, vocab_size),
        ).to(dev)

    # Masked loss & grad on base batch
    m_masked = _make_tagger()
    logits_m = m_masked(batch_base["tokens"].to(dev))
    loss_masked = F.cross_entropy(
        logits_m.reshape(-1, vocab_size),
        batch_base["targets"].to(dev).reshape(-1),
        ignore_index=ignore_index,
    )
    loss_masked.backward()
    grad_masked = torch.cat([p.grad.detach().reshape(-1) for p in m_masked.parameters() if p.grad is not None])

    # Masked loss & grad with +8 extra trailing <PAD> columns
    m_extra = _make_tagger()
    logits_e = m_extra(batch_extra["tokens"].to(dev))
    loss_extra = F.cross_entropy(
        logits_e.reshape(-1, vocab_size),
        batch_extra["targets"].to(dev).reshape(-1),
        ignore_index=ignore_index,
    )
    loss_extra.backward()
    grad_extra = torch.cat([p.grad.detach().reshape(-1) for p in m_extra.parameters() if p.grad is not None])

    # Unmasked (BROKEN!) loss & grad counting <PAD> positions
    m_unmasked = _make_tagger()
    logits_u = m_unmasked(batch_base["tokens"].to(dev))
    loss_unmasked = F.cross_entropy(
        logits_u.reshape(-1, vocab_size),
        batch_base["unmasked_targets"].to(dev).reshape(-1),
    )
    loss_unmasked.backward()
    grad_unmasked = torch.cat([p.grad.detach().reshape(-1) for p in m_unmasked.parameters() if p.grad is not None])

    pad_invariance_loss_diff = abs(float(loss_masked.item()) - float(loss_extra.item()))
    pad_invariance_grad_diff = float((grad_masked - grad_extra).abs().max().item())
    unmasked_loss_corruption = abs(float(loss_masked.item()) - float(loss_unmasked.item()))
    unmasked_grad_l2_corruption = float((grad_masked - grad_unmasked).norm().item())
    grad_cos_sim = float(F.cosine_similarity(grad_masked.unsqueeze(0), grad_unmasked.unsqueeze(0)).item())

    return {
        "masked_loss": float(loss_masked.item()),
        "unmasked_loss": float(loss_unmasked.item()),
        "unmasked_loss_corruption": unmasked_loss_corruption,
        "unmasked_grad_l2_corruption": unmasked_grad_l2_corruption,
        "masked_vs_unmasked_grad_cosine": grad_cos_sim,
        "extra_pad_loss_diff": pad_invariance_loss_diff,
        "extra_pad_grad_max_diff": pad_invariance_grad_diff,
        "masked_pad_invariant": pad_invariance_loss_diff < 1e-6 and pad_invariance_grad_diff < 1e-6,
    }


def prove_pack_padded_invariance(
    vocab_size: int = 12,
    d_embed: int = 16,
    d_hidden: int = 32,
    pad_id: int = 0,
    seed: int = 42,
    device: torch.device | None = None,
) -> dict[str, float | bool]:
    """Prove exact numerical invariance (< 1e-6) of pack_padded_sequence / pad_packed_sequence
    when appending extra <PAD> columns vs corruption in naive unpacked nn.GRU."""
    dev = device or torch.device("cpu")
    torch.manual_seed(seed)

    embed = nn.Embedding(vocab_size, d_embed, padding_idx=pad_id).to(dev)
    gru = nn.GRU(d_embed, d_hidden, batch_first=True).to(dev)

    samples = [
        ([2, 5, 7], [5, 7, 3]),
        ([4, 9, 1, 6, 8, 2], [9, 1, 6, 8, 2, 4]),
        ([3, 8], [8, 6]),
        ([6, 2, 9, 4], [2, 9, 4, 7]),
    ]
    ds = VariableLengthSeqDataset(samples)
    b_short = dynamic_pad_collate([ds[i] for i in range(len(ds))], pad_id=pad_id, extra_pad=0)
    b_long = dynamic_pad_collate([ds[i] for i in range(len(ds))], pad_id=pad_id, extra_pad=6)

    with torch.inference_mode():
        emb_s = embed(b_short["tokens"].to(dev))
        emb_l = embed(b_long["tokens"].to(dev))
        lengths = b_short["lengths"]

        # Packed execution (exact invariance!)
        packed_s = pack_padded_sequence(emb_s, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out_ps, hn_ps = gru(packed_s)
        unpacked_s, _ = pad_packed_sequence(out_ps, batch_first=True)

        packed_l = pack_padded_sequence(emb_l, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out_pl, hn_pl = gru(packed_l)
        unpacked_l, _ = pad_packed_sequence(out_pl, batch_first=True)

        packed_hn_diff = float((hn_ps - hn_pl).abs().max().item())
        valid_out_diffs = [
            float((unpacked_s[i, : int(lengths[i])] - unpacked_l[i, : int(lengths[i])]).abs().max().item())
            for i in range(len(ds))
        ]
        packed_out_diff = max(valid_out_diffs)

        # Naive unpacked execution (corrupted by trailing <PAD>!)
        _, hn_us = gru(emb_s)
        _, hn_ul = gru(emb_l)
        unpacked_hn_diff = float((hn_us - hn_ul).abs().max().item())

    return {
        "packed_hn_max_diff": packed_hn_diff,
        "packed_valid_out_max_diff": packed_out_diff,
        "unpacked_hn_max_diff": unpacked_hn_diff,
        "exact_packed_invariance": packed_hn_diff < 1e-6 and packed_out_diff < 1e-6,
    }


class SelectiveSSMBlock(nn.Module):
    """Compact Mamba-style Selective State-Space gated linear recurrence:
    Delta_t = softplus(W_dt x_t + b_dt)
    a_bar_t = exp(-Delta_t * exp(log_A))  in (0, 1)  [input-dependent selective decay]
    b_bar_t = Delta_t * (W_B x_t)
    h_t = a_bar_t * h_{t-1} + b_bar_t * x_t           [O(T) linear-time state update]
    y_t = W_out(h_t * SiLU(W_gate x_t))
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.dt_proj = nn.Linear(d_model, d_model)
        self.b_proj = nn.Linear(d_model, d_model)
        self.gate_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        # Initialize log_A negative so initial decay is slow (long memory horizon)
        self.log_a = nn.Parameter(torch.full((d_model,), -2.5))
        nn.init.constant_(self.dt_proj.bias, -1.5)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, dim = x.shape
        dt = F.softplus(self.dt_proj(x))  # (B, T, D) > 0
        a_pos = torch.exp(self.log_a).clamp(max=5.0)
        a_bar = torch.exp(-dt * a_pos)  # Strictly in (0, 1) -> guaranteed stability!
        b_bar = dt * self.b_proj(x)
        gate = F.silu(self.gate_proj(x))

        h = torch.zeros(bsz, dim, device=x.device, dtype=x.dtype)
        outputs: list[torch.Tensor] = []
        for t in range(seq_len):
            h = a_bar[:, t, :] * h + b_bar[:, t, :] * x[:, t, :]
            outputs.append(h * gate[:, t, :])

        y = self.out_proj(torch.stack(outputs, dim=1))
        return y, h


class SequenceClassifier(nn.Module):
    """Unified sequence classifier supporting 'rnn', 'gru', 'lstm', and 'selective_ssm'."""

    def __init__(self, arch: str, input_dim: int, d_hidden: int, num_classes: int = 2) -> None:
        super().__init__()
        if arch not in {"rnn", "gru", "lstm", "selective_ssm"}:
            raise ValueError(f"Unsupported architecture: {arch!r}")
        self.arch = arch
        if arch == "rnn":
            self.core: nn.Module = nn.RNN(input_dim, d_hidden, batch_first=True, nonlinearity="tanh")
            # Sub-unit recurrent spectral radius exposes textbook tanh BPTT vanishing gradient
            with torch.no_grad():
                self.core.weight_hh_l0.mul_(0.50)
        elif arch == "gru":
            self.core = nn.GRU(input_dim, d_hidden, batch_first=True)
            # In PyTorch nn.GRU, gate order is (r, z, n) and h_t = (1 - z_t)*n_t + z_t*h_{t-1}:
            # positive bias on z_t (slice d_hidden:2*d_hidden) opens the long-horizon memory highway!
            with torch.no_grad():
                self.core.bias_hh_l0[d_hidden : 2 * d_hidden].fill_(2.0)
        elif arch == "lstm":
            self.core = nn.LSTM(input_dim, d_hidden, batch_first=True)
            with torch.no_grad():
                # Forget gate bias initialized to +2.0 (Jozefowicz et al. 2015)
                self.core.bias_hh_l0[d_hidden : 2 * d_hidden].fill_(2.0)
        else:
            self.in_proj = nn.Linear(input_dim, d_hidden)
            self.core = SelectiveSSMBlock(d_hidden)
        self.head = nn.Linear(d_hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.arch == "rnn" or self.arch == "gru":
            _, h_n = self.core(x)
            last_h = h_n[-1]
        elif self.arch == "lstm":
            _, (h_n, _) = self.core(x)
            last_h = h_n[-1]
        else:
            _, last_h = self.core(self.in_proj(x))
        return self.head(last_h)


def measure_bptt_gradient_flow(
    horizon: int = 32,
    input_dim: int = 8,
    d_hidden: int = 32,
    seed: int = 42,
    device: torch.device | None = None,
) -> dict[str, dict[str, Any]]:
    """Measure real PyTorch autograd BPTT gradient norm ||dL / dx_t|| from final step T-1
    back to every step t=0..T-1 for nn.RNN, nn.GRU, nn.LSTM, and SelectiveSSM."""
    dev = device or torch.device("cpu")
    torch.manual_seed(seed)
    x_base = torch.randn(16, horizon, input_dim, device=dev) * 0.6
    y_target = torch.randint(0, 2, (16,), device=dev)

    results: dict[str, dict[str, Any]] = {}
    for arch in ("rnn", "gru", "lstm", "selective_ssm"):
        torch.manual_seed(seed + 13)
        model = SequenceClassifier(arch=arch, input_dim=input_dim, d_hidden=d_hidden, num_classes=2).to(dev)
        x = x_base.clone().detach().requires_grad_(True)
        logits = model(x)
        loss = F.cross_entropy(logits, y_target)
        loss.backward()

        assert x.grad is not None
        step_norms = [float(x.grad[:, t, :].norm(dim=-1).mean().item()) for t in range(horizon)]
        ratio_t0_to_tlast = step_norms[0] / max(step_norms[-1], 1e-12)
        results[arch] = {
            "step_grad_norms": step_norms,
            "grad_t0": step_norms[0],
            "grad_tlast": step_norms[-1],
            "t0_to_tlast_ratio": float(ratio_t0_to_tlast),
        }
    return results


def make_delayed_cue_dataset(
    n_samples: int,
    horizon: int = 32,
    input_dim: int = 8,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Delayed-cue sequence classification task: binary class cue is injected ONLY at t=0..1,
    followed by (horizon - 2) steps of zero-mean Gaussian distractors."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(n_samples, horizon, input_dim)).astype(np.float32)
    y = rng.integers(0, 2, size=(n_samples,), dtype=np.int64)
    for i in range(n_samples):
        sign = 1.0 if y[i] == 1 else -1.0
        x[i, 0, :3] += sign * 2.4
    return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


def verify_selective_ssm_causality(d_model: int = 16, seq_len: int = 12, seed: int = 42, device: torch.device | None = None) -> dict[str, float | bool]:
    """Verify SelectiveSSMBlock strict causality: perturbing future tokens t > k produces 0.0 change in y_k."""
    dev = device or torch.device("cpu")
    torch.manual_seed(seed)
    ssm = SelectiveSSMBlock(d_model).to(dev)
    x1 = torch.randn(2, seq_len, d_model, device=dev)
    x2 = x1.clone()
    split_t = seq_len // 2
    x2[:, split_t:, :] += 5.0  # Perturb strictly future steps

    with torch.inference_mode():
        y1, _ = ssm(x1)
        y2, _ = ssm(x2)
    prefix_diff = float((y1[:, :split_t, :] - y2[:, :split_t, :]).abs().max().item())
    suffix_diff = float((y1[:, split_t:, :] - y2[:, split_t:, :]).abs().max().item())
    return {
        "prefix_max_abs_diff": prefix_diff,
        "suffix_max_abs_diff": suffix_diff,
        "strictly_causal": prefix_diff < 1e-6 and suffix_diff > 1e-3,
    }


def benchmark_delayed_cue_models(
    config: SequenceLabConfig,
    input_dim: int = 8,
    device: torch.device | None = None,
) -> dict[str, dict[str, Any]]:
    """Train nn.RNN, nn.GRU, nn.LSTM, and SelectiveSSM on the T=32 delayed-cue classification task."""
    dev = device or torch.device("cpu")
    x_tr, y_tr = make_delayed_cue_dataset(config.n_train, horizon=config.horizon, input_dim=input_dim, seed=config.seed)
    x_va, y_va = make_delayed_cue_dataset(config.n_val, horizon=config.horizon, input_dim=input_dim, seed=config.seed + 99)
    x_tr, y_tr = x_tr.to(dev), y_tr.to(dev)
    x_va, y_va = x_va.to(dev), y_va.to(dev)

    results: dict[str, dict[str, Any]] = {}
    for arch in ("rnn", "gru", "lstm", "selective_ssm"):
        torch.manual_seed(config.seed + 21)
        model = SequenceClassifier(arch=arch, input_dim=input_dim, d_hidden=config.d_hidden, num_classes=2).to(dev)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=1e-3)
        perm_gen = torch.Generator().manual_seed(config.seed + 44)

        val_accs: list[float] = []
        val_losses: list[float] = []
        for _ in range(config.epochs):
            model.train()
            perm = torch.randperm(x_tr.shape[0], generator=perm_gen)
            for start in range(0, x_tr.shape[0], config.batch_size):
                idx = perm[start : start + config.batch_size].to(dev)
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(x_tr[idx]), y_tr[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()

            model.eval()
            with torch.inference_mode():
                va_logits = model(x_va)
                va_loss = float(F.cross_entropy(va_logits, y_va).item())
                va_acc = float((va_logits.argmax(dim=-1) == y_va).float().mean().item())
            val_losses.append(va_loss)
            val_accs.append(va_acc)

        results[arch] = {
            "val_losses": val_losses,
            "val_accs": val_accs,
            "best_val_acc": max(val_accs),
            "final_val_acc": val_accs[-1],
            "final_val_loss": val_losses[-1],
        }
    return results


def run_sequence_models_lab(
    config: SequenceLabConfig | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run complete Station 08 sequence modeling, masking, packing, BPTT, and SSM lab."""
    cfg = config or SequenceLabConfig()
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mask_proof = prove_masked_loss_and_gradient_integrity(
        vocab_size=cfg.vocab_size,
        d_embed=cfg.d_embed,
        pad_id=cfg.pad_id,
        ignore_index=cfg.ignore_index,
        seed=cfg.seed,
        device=dev,
    )
    pack_proof = prove_pack_padded_invariance(
        vocab_size=cfg.vocab_size,
        d_embed=cfg.d_embed,
        d_hidden=cfg.d_hidden,
        pad_id=cfg.pad_id,
        seed=cfg.seed,
        device=dev,
    )
    bptt = measure_bptt_gradient_flow(horizon=cfg.horizon, input_dim=8, d_hidden=cfg.d_hidden, seed=cfg.seed, device=dev)
    delayed_cue = benchmark_delayed_cue_models(cfg, input_dim=8, device=dev)
    ssm_causality = verify_selective_ssm_causality(d_model=cfg.d_embed, seq_len=12, seed=cfg.seed, device=dev)

    return {
        "config": cfg.model_dump(),
        "device": str(dev),
        "masked_loss_proof": mask_proof,
        "pack_padded_proof": pack_proof,
        "bptt_gradient_flow": bptt,
        "delayed_cue_benchmark": delayed_cue,
        "ssm_causality": ssm_causality,
    }


def plot_sequence_diagnostics(report: dict[str, Any], out_path: str | Path | None = None) -> plt.Figure:
    """Create a 3-panel diagnostic figure:
    1) BPTT log-gradient norm ||dL/dx_t|| across time steps t=0..T-1 for RNN, GRU, LSTM, SelectiveSSM
    2) Delayed-cue validation accuracy curves at horizon T=32
    3) Masked vs unmasked pad corruption & pack_padded_sequence vs unpacked h_n error."""
    bptt = report["bptt_gradient_flow"]
    cue = report["delayed_cue_benchmark"]
    mask_p = report["masked_loss_proof"]
    pack_p = report["pack_padded_proof"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), dpi=130)

    # Panel 1: BPTT gradient norm profile
    ax0 = axes[0]
    horizon = len(bptt["rnn"]["step_grad_norms"])
    steps = list(range(horizon))
    styles = [
        ("rnn", "nn.RNN (Vanishing)", "#d62728", "--"),
        ("gru", "nn.GRU (Gated)", "#1f77b4", "-"),
        ("lstm", "nn.LSTM (Cell Highway)", "#2ca02c", "-"),
        ("selective_ssm", "Selective SSM (Mamba-style)", "#9467bd", "-."),
    ]
    for arch, label, color, ls in styles:
        vals = [max(v, 1e-10) for v in bptt[arch]["step_grad_norms"]]
        ax0.semilogy(steps, vals, linewidth=2.0, linestyle=ls, color=color, label=label)
    ax0.set_title(f"1. BPTT Grad Norm ||dL/dx_t|| (T={horizon})")
    ax0.set_xlabel("Time Step t (0 = Earliest Cue, T-1 = Loss)")
    ax0.set_ylabel("Mean Input Grad Norm (log)")
    ax0.grid(True, alpha=0.3, which="both")
    ax0.legend(fontsize=7.5)

    # Panel 2: Delayed-cue validation accuracy
    ax1 = axes[1]
    epochs = list(range(1, len(cue["gru"]["val_accs"]) + 1))
    for arch, label, color, ls in styles:
        ax1.plot(epochs, cue[arch]["val_accs"], linewidth=2.0, linestyle=ls, color=color, label=f"{label} ({cue[arch]['best_val_acc']:.0%})")
    ax1.axhline(0.50, color="#666666", linestyle=":", linewidth=1.1, label="Random Chance (50%)")
    ax1.set_title(f"2. Delayed-Cue Val Accuracy (T={horizon})")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Validation Accuracy")
    ax1.set_ylim(0.35, 1.05)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7.5, loc="lower right")

    # Panel 3: Pad corruption & pack_padded_sequence invariance
    ax2 = axes[2]
    bar_labels = [
        "Unmasked\nGrad Error",
        "Masked +8 PAD\nGrad Error",
        "Unpacked GRU\nh_n Error",
        "Packed GRU\nh_n Error",
    ]
    bar_vals = [
        mask_p["unmasked_grad_l2_corruption"],
        mask_p["extra_pad_grad_max_diff"],
        pack_p["unpacked_hn_max_diff"],
        pack_p["packed_hn_max_diff"],
    ]
    colors = ["#d62728", "#2ca02c", "#ff7f0e", "#1f77b4"]
    x_pos = np.arange(len(bar_labels))
    ax2.bar(x_pos, bar_vals, color=colors, width=0.58)
    for idx, val in enumerate(bar_vals):
        ax2.text(idx, val + max(bar_vals) * 0.03, f"{val:.2e}", ha="center", fontsize=8)
    ax2.set_title("3. Pad Masking & Packed-RNN Error (Lower = Better)")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(bar_labels, fontsize=8)
    ax2.set_ylabel("Error Magnitude (L2 / Max Abs)")
    ax2.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    if out_path is not None:
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_file, dpi=130, bbox_inches="tight")
    return fig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Station 08: Masked DataLoader, pack_padded_sequence, BPTT RNN/GRU/LSTM & Selective SSM")
    parser.add_argument("--out", type=str, default=None, help="Optional PNG path for diagnostic plots.")
    args = parser.parse_args(argv)

    report = run_sequence_models_lab()
    mp = report["masked_loss_proof"]
    pp = report["pack_padded_proof"]
    bptt = report["bptt_gradient_flow"]
    cue = report["delayed_cue_benchmark"]
    ssm = report["ssm_causality"]

    print("=== 1. Dynamic Padding + ignore_index=-100 Gradient Integrity ===")
    print(
        f"  unmasked_loss_err={mp['unmasked_loss_corruption']:.4f} | unmasked_grad_l2_err={mp['unmasked_grad_l2_corruption']:.4f} | "
        f"masked_extra_pad_err={mp['extra_pad_grad_max_diff']:.2e} | invariant={mp['masked_pad_invariant']}"
    )

    print("\n=== 2. pack_padded_sequence vs Unpacked GRU Invariance ===")
    print(
        f"  packed_hn_diff={pp['packed_hn_max_diff']:.2e} | packed_out_diff={pp['packed_valid_out_max_diff']:.2e} | "
        f"unpacked_hn_diff={pp['unpacked_hn_max_diff']:.4f} | exact={pp['exact_packed_invariance']}"
    )

    print("\n=== 3. BPTT Gradient Flow & Delayed-Cue Benchmark (T=32) ===")
    for arch in ("rnn", "gru", "lstm", "selective_ssm"):
        g = bptt[arch]
        c = cue[arch]
        print(
            f"  {arch:14s} | grad(t=0)={g['grad_t0']:.3e} | t0/t_last={g['t0_to_tlast_ratio']:.3e} | "
            f"best_val_acc={c['best_val_acc']:.2%} | final_val_acc={c['final_val_acc']:.2%}"
        )

    print("\n=== 4. Selective SSM Causality Check ===")
    print(
        f"  prefix_diff={ssm['prefix_max_abs_diff']:.2e} | suffix_diff={ssm['suffix_max_abs_diff']:.4f} | "
        f"strictly_causal={ssm['strictly_causal']}"
    )

    if args.out is not None:
        fig = plot_sequence_diagnostics(report, out_path=args.out)
        plt.close(fig)
        print(f"Saved diagnostic plot to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
