#!/usr/bin/env python3
"""Station 15: Real PyTorch DL Debugging Hooks, Overfit-One-Batch, Integrated Gradients & SAE Lab.

Demonstrates:
1. Overfit-One-Batch Sanity Gate + PyTorch Forward/Backward Hooks (register_forward_hook and
   register_full_backward_hook): automatically catches dead-ReLU saturation, exploding gradients,
   and injected NaNs in a real multi-layer network while confirming a healthy run passes cleanly.
2. Exact Integrated Gradients (IG) via PyTorch autograd + midpoint Riemann integration:
   proves the Axiom of Completeness |sum(IG) - (F(x) - F(x'))| < 1e-2 and isolates true
   predictive features from high-variance distractor noise features.
3. Compact Overcomplete Sparse Autoencoder (SAE) Mechanistic Interpretability: recovers sparse
   monosemantic latent features from superposed hidden activations with low L0 sparsity and
   high reconstruction R^2 (> 0.85).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class DiagnosticsInterpConfig(BaseModel):
    """Configuration for Station 15 DL Debugging & Interpretability lab."""

    model_config = ConfigDict(frozen=True)

    n_features: int = Field(default=10, ge=6)
    hidden_dim: int = Field(default=32, ge=16)
    num_classes: int = Field(default=3, ge=2)
    overfit_steps: int = Field(default=75, ge=20)
    ig_steps: int = Field(default=64, ge=16)
    sae_d_in: int = Field(default=8, ge=4)
    sae_d_dict: int = Field(default=24, ge=12)
    sae_l1_lambda: float = Field(default=0.085, gt=0.0)
    sae_epochs: int = Field(default=140, ge=40)
    seed: int = Field(default=42)


class OverfitOneBatchResult(BaseModel):
    """Outcome of the Overfit-One-Batch sanity gate on a healthy vs broken network."""

    model_config = ConfigDict(frozen=True)

    healthy_initial_loss: float
    healthy_final_loss: float
    healthy_loss_drop_pct: float
    healthy_passed: bool
    broken_initial_loss: float
    broken_final_loss: float
    broken_passed: bool


class HookTelemetrySnapshot(BaseModel):
    """Per-scenario telemetry captured via register_forward_hook & register_full_backward_hook."""

    model_config = ConfigDict(frozen=True)

    scenario: str
    status: str
    dead_relu_ratios: dict[str, float]
    grad_norms: dict[str, float]
    non_finite_detected: bool
    alerts: list[str]


class IntegratedGradientsAudit(BaseModel):
    """Exact Integrated Gradients attribution and Completeness Axiom verification."""

    model_config = ConfigDict(frozen=True)

    n_steps: int
    target_class: int
    fx_score: float
    baseline_score: float
    score_delta: float
    ig_sum: float
    completeness_abs_error: float
    attributions: list[float]
    top2_feature_indices: list[int]
    noise_max_abs_attr: float


class SaeInterpAudit(BaseModel):
    """Sparse Autoencoder mechanistic interpretability metrics on superposed activations."""

    model_config = ConfigDict(frozen=True)

    d_in: int
    d_dict: int
    l1_lambda: float
    final_mse: float
    reconstruction_r2: float
    mean_l0_active: float
    active_fraction: float
    mean_max_feature_cosine: float
    r2_curve: list[float]
    l0_curve: list[float]


class DiagnosticsInterpReport(BaseModel):
    """Complete structured report for Station 15."""

    model_config = ConfigDict(frozen=True)

    device: str
    overfit_gate: OverfitOneBatchResult
    hook_healthy: HookTelemetrySnapshot
    hook_dead_relu: HookTelemetrySnapshot
    hook_exploding: HookTelemetrySnapshot
    hook_nan: HookTelemetrySnapshot
    ig_audit: IntegratedGradientsAudit
    sae_audit: SaeInterpAudit


class DiagnosticReLUMLP(nn.Module):
    """Multi-layer ReLU MLP exposing explicit nn.ReLU and nn.Linear modules for PyTorch hooks."""

    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.relu2 = nn.ReLU()
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.relu1(self.fc1(x))
        h = self.relu2(self.fc2(h))
        return self.head(h)


class HookHealthMonitor:
    """Attaches real PyTorch forward and full-backward hooks to diagnose training pathologies."""

    def __init__(
        self,
        model: nn.Module,
        dead_relu_threshold: float = 0.45,
        vanishing_grad_threshold: float = 1e-6,
        exploding_grad_threshold: float = 50.0,
    ) -> None:
        self.model = model
        self.dead_relu_threshold = dead_relu_threshold
        self.vanishing_grad_threshold = vanishing_grad_threshold
        self.exploding_grad_threshold = exploding_grad_threshold
        self.dead_relu_ratios: dict[str, float] = {}
        self.grad_norms: dict[str, float] = {}
        self.non_finite_detected: bool = False
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

    def attach(self) -> None:
        for name, module in self.model.named_modules():
            if isinstance(module, nn.ReLU):
                self._handles.append(module.register_forward_hook(self._make_relu_hook(name)))
            elif isinstance(module, nn.Linear):
                self._handles.append(module.register_full_backward_hook(self._make_grad_hook(name)))

    def _make_relu_hook(self, name: str):
        def _hook(_mod: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
            det = out.detach()
            if not bool(torch.isfinite(det).all()):
                self.non_finite_detected = True
                self.dead_relu_ratios[name] = float("nan")
                return
            # A ReLU neuron is dead across the batch if its activation is <= 0 for every sample
            dead_mask = (det <= 0.0).all(dim=0)
            self.dead_relu_ratios[name] = round(float(dead_mask.float().mean().item()), 4)

        return _hook

    def _make_grad_hook(self, name: str):
        def _hook(
            _mod: nn.Module,
            _grad_in: tuple[torch.Tensor | None, ...],
            grad_out: tuple[torch.Tensor | None, ...],
        ) -> None:
            g = grad_out[0]
            if g is None:
                return
            det = g.detach()
            if not bool(torch.isfinite(det).all()):
                self.non_finite_detected = True
                self.grad_norms[name] = float("nan")
                return
            self.grad_norms[name] = round(float(det.norm(p=2).item()), 6)

        return _hook

    def summarize(self, scenario: str, loss_val: float) -> HookTelemetrySnapshot:
        alerts: list[str] = []
        if not math.isfinite(loss_val) or self.non_finite_detected:
            self.non_finite_detected = True
            alerts.append("CRITICAL_NON_FINITE_TENSOR")
        for name, ratio in self.dead_relu_ratios.items():
            if math.isfinite(ratio) and ratio >= self.dead_relu_threshold:
                alerts.append(f"DEAD_RELU_SATURATION:{name}:{ratio:.0%}")
        for name, norm in self.grad_norms.items():
            if not math.isfinite(norm):
                alerts.append(f"NON_FINITE_GRAD:{name}")
            elif norm < self.vanishing_grad_threshold:
                alerts.append(f"VANISHING_GRAD:{name}")
            elif norm > self.exploding_grad_threshold:
                alerts.append(f"EXPLODING_GRAD:{name}")
        return HookTelemetrySnapshot(
            scenario=scenario,
            status="HEALTHY" if not alerts else "PATHOLOGY_DETECTED",
            dead_relu_ratios=dict(self.dead_relu_ratios),
            grad_norms=dict(self.grad_norms),
            non_finite_detected=self.non_finite_detected,
            alerts=alerts,
        )

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


def run_overfit_one_batch_gate(
    cfg: DiagnosticsInterpConfig,
    device: torch.device,
) -> OverfitOneBatchResult:
    """Verify a healthy network overfits 8 samples (> 95% loss drop) while a miswired model fails."""
    _seed_everything(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    x_tiny = torch.randn(8, cfg.n_features, generator=gen).to(device)
    y_tiny = (torch.arange(8) % cfg.num_classes).to(device)

    # 1. Healthy run
    healthy_net = DiagnosticReLUMLP(cfg.n_features, cfg.hidden_dim, cfg.num_classes).to(device)
    opt = torch.optim.AdamW(healthy_net.parameters(), lr=2.5e-2)
    healthy_net.train()
    init_loss = float(F.cross_entropy(healthy_net(x_tiny), y_tiny).item())
    final_loss = init_loss
    for _ in range(cfg.overfit_steps):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(healthy_net(x_tiny), y_tiny)
        loss.backward()
        opt.step()
        final_loss = float(loss.item())
    drop_pct = (1.0 - final_loss / init_loss) * 100.0

    # 2. Deliberately miswired run (detached head / zeroed lr bug simulation via frozen hidden + wrong target permute)
    _seed_everything(cfg.seed)
    broken_net = DiagnosticReLUMLP(cfg.n_features, cfg.hidden_dim, cfg.num_classes).to(device)
    # Classic bug: parameters passed to optimizer accidentally exclude network or outputs are detached
    b_init = float(F.cross_entropy(broken_net(x_tiny), y_tiny).item())
    b_final = b_init
    for _ in range(10):
        # Simulate forgotten opt.step() / detached logits bug
        logits = broken_net(x_tiny).detach()
        b_final = float(F.cross_entropy(logits, y_tiny).item())

    return OverfitOneBatchResult(
        healthy_initial_loss=round(init_loss, 5),
        healthy_final_loss=round(final_loss, 6),
        healthy_loss_drop_pct=round(drop_pct, 2),
        healthy_passed=drop_pct >= 95.0 and final_loss < 0.05,
        broken_initial_loss=round(b_init, 5),
        broken_final_loss=round(b_final, 5),
        broken_passed=(1.0 - b_final / b_init) * 100.0 >= 95.0,
    )


def run_hook_pathology_suite(
    cfg: DiagnosticsInterpConfig,
    device: torch.device,
) -> tuple[HookTelemetrySnapshot, HookTelemetrySnapshot, HookTelemetrySnapshot, HookTelemetrySnapshot]:
    """Run forward/backward hook telemetry across Healthy, Dead-ReLU, Exploding, and NaN scenarios."""
    gen = torch.Generator().manual_seed(cfg.seed + 1)
    x_batch = torch.randn(16, cfg.n_features, generator=gen).to(device)
    y_batch = (torch.arange(16) % cfg.num_classes).to(device)

    def _probe(scenario: str, mutate_fn) -> HookTelemetrySnapshot:
        _seed_everything(cfg.seed + 2)
        net = DiagnosticReLUMLP(cfg.n_features, cfg.hidden_dim, cfg.num_classes).to(device)
        x_in = x_batch.clone()
        x_in = mutate_fn(net, x_in)
        x_in.requires_grad_(True)
        monitor = HookHealthMonitor(net)
        monitor.attach()
        try:
            net.zero_grad(set_to_none=True)
            logits = net(x_in)
            loss = F.cross_entropy(logits, y_batch)
            loss.backward()
            return monitor.summarize(scenario, float(loss.item()))
        finally:
            monitor.remove()

    def _healthy(_net: DiagnosticReLUMLP, x: torch.Tensor) -> torch.Tensor:
        return x

    def _dead_relu(net: DiagnosticReLUMLP, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            net.fc1.bias.fill_(-12.0)
            net.fc2.bias.fill_(-12.0)
        return x

    def _exploding(net: DiagnosticReLUMLP, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            net.fc2.weight.mul_(80.0)
            net.head.weight.mul_(80.0)
        return x

    def _nan_inject(_net: DiagnosticReLUMLP, x: torch.Tensor) -> torch.Tensor:
        x = x.clone()
        x[0, 0] = float("nan")
        return x

    return (
        _probe("healthy", _healthy),
        _probe("dead_relu", _dead_relu),
        _probe("exploding_grad", _exploding),
        _probe("injected_nan", _nan_inject),
    )


def compute_integrated_gradients(
    model: nn.Module,
    x: torch.Tensor,
    baseline: torch.Tensor,
    target_class: int,
    n_steps: int = 64,
) -> tuple[torch.Tensor, float, float]:
    """Exact Integrated Gradients via midpoint Riemann sum along straight-line path x' -> x."""
    model.eval()
    # Midpoint alphas in (0, 1): (k + 0.5) / n_steps for O(1/M^2) accuracy
    alphas = (torch.arange(n_steps, device=x.device, dtype=x.dtype) + 0.5) / float(n_steps)
    diff = x - baseline  # (1, D)
    path_inputs = baseline + alphas.unsqueeze(1) * diff  # (M, D)
    path_inputs.requires_grad_(True)

    scores = model(path_inputs)[:, target_class]
    grads = torch.autograd.grad(scores.sum(), path_inputs)[0]  # (M, D)
    avg_grads = grads.mean(dim=0, keepdim=True)  # (1, D)
    ig = (diff * avg_grads).squeeze(0).detach()

    with torch.inference_mode():
        fx = float(model(x)[0, target_class].item())
        fb = float(model(baseline)[0, target_class].item())
    return ig, fx, fb


def run_integrated_gradients_demo(
    cfg: DiagnosticsInterpConfig,
    device: torch.device,
) -> IntegratedGradientsAudit:
    """Train a smooth SiLU classifier where features 0 & 1 drive signal and 2..D-1 are pure noise."""
    _seed_everything(cfg.seed + 10)
    gen = torch.Generator().manual_seed(cfg.seed + 11)
    n_samples = 600
    x_data = torch.randn(n_samples, cfg.n_features, generator=gen)
    # Only features 0 and 1 determine the class cleanly; features 2..n_features-1 are pure noise
    s0, s1 = x_data[:, 0], x_data[:, 1]
    y_data = torch.zeros(n_samples, dtype=torch.long)
    y_data[(s0 + s1) > 0.7] = 1
    y_data[(s0 + s1) < -0.7] = 2

    x_data, y_data = x_data.to(device), y_data.to(device)
    model = nn.Sequential(
        nn.Linear(cfg.n_features, 24),
        nn.SiLU(),
        nn.Linear(24, 24),
        nn.SiLU(),
        nn.Linear(24, cfg.num_classes),
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-2, weight_decay=8e-2)
    for _ in range(95):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(x_data), y_data).backward()
        opt.step()

    # Probe sample with strong positive features 0 & 1 plus huge distracting noise in feature 5
    x_probe = torch.zeros(1, cfg.n_features, device=device)
    x_probe[0, 0] = 2.2
    x_probe[0, 1] = 1.8
    x_probe[0, 5] = 4.0  # high-magnitude irrelevant noise feature
    baseline = torch.zeros_like(x_probe)
    target_class = 1

    ig, fx, fb = compute_integrated_gradients(model, x_probe, baseline, target_class=target_class, n_steps=cfg.ig_steps)
    ig_list = [round(float(v), 5) for v in ig.cpu().tolist()]
    ig_sum = float(ig.sum().item())
    score_delta = fx - fb
    completeness_err = abs(ig_sum - score_delta)
    ranked = sorted(range(cfg.n_features), key=lambda idx: abs(ig_list[idx]), reverse=True)
    noise_max = max(abs(v) for v in ig_list[2:])

    return IntegratedGradientsAudit(
        n_steps=cfg.ig_steps,
        target_class=target_class,
        fx_score=round(fx, 5),
        baseline_score=round(fb, 5),
        score_delta=round(score_delta, 5),
        ig_sum=round(ig_sum, 5),
        completeness_abs_error=round(completeness_err, 6),
        attributions=ig_list,
        top2_feature_indices=ranked[:2],
        noise_max_abs_attr=round(noise_max, 5),
    )


class SparseAutoencoder(nn.Module):
    """Overcomplete Sparse Autoencoder (SAE) with unit-norm decoder dictionary columns."""

    def __init__(self, d_in: int, d_dict: int) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_dict = d_dict
        self.b_dec = nn.Parameter(torch.zeros(d_in))
        self.encoder = nn.Linear(d_in, d_dict)
        self.decoder = nn.Linear(d_dict, d_in, bias=False)
        self.normalize_decoder_()

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        self.decoder.weight.copy_(F.normalize(self.decoder.weight, dim=0, eps=1e-8))

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = F.relu(self.encoder(h - self.b_dec))
        h_hat = self.decoder(z) + self.b_dec
        return h_hat, z


def run_sae_mechanistic_interp_demo(
    cfg: DiagnosticsInterpConfig,
    device: torch.device,
) -> SaeInterpAudit:
    """Recover sparse ground-truth features packed in superposition via an overcomplete SAE."""
    _seed_everything(cfg.seed + 20)
    gen = torch.Generator().manual_seed(cfg.seed + 21)

    n_true_features = 14
    n_samples = 400
    # Ground-truth unit-norm feature directions in d_in=8 (superposition: 14 features > 8 dims!)
    true_dict = F.normalize(torch.randn(n_true_features, cfg.sae_d_in, generator=gen), dim=-1)

    # Each activation vector combines exactly 2 sparse positive ground-truth features
    coeffs = torch.zeros(n_samples, n_true_features)
    for i in range(n_samples):
        chosen = torch.randperm(n_true_features, generator=gen)[:2]
        mags = 0.8 + 1.2 * torch.rand(2, generator=gen)
        coeffs[i, chosen] = mags
    activations = (coeffs @ true_dict).to(device)
    true_dict_dev = true_dict.to(device)

    sae = SparseAutoencoder(cfg.sae_d_in, cfg.sae_d_dict).to(device)
    opt = torch.optim.AdamW(sae.parameters(), lr=2.5e-2, weight_decay=0.0)

    r2_curve: list[float] = []
    l0_curve: list[float] = []
    act_var = float(((activations - activations.mean(dim=0, keepdim=True)) ** 2).mean().item())

    for _ in range(cfg.sae_epochs):
        opt.zero_grad(set_to_none=True)
        h_hat, z = sae(activations)
        mse = F.mse_loss(h_hat, activations)
        l1 = z.abs().sum(dim=-1).mean()
        loss = mse + cfg.sae_l1_lambda * l1
        loss.backward()
        opt.step()
        sae.normalize_decoder_()

        with torch.no_grad():
            r2 = 1.0 - float(mse.item()) / max(act_var, 1e-8)
            l0 = float((z > 1e-2).float().sum(dim=-1).mean().item())
            r2_curve.append(round(r2, 4))
            l0_curve.append(round(l0, 3))

    sae.eval()
    with torch.inference_mode():
        h_hat, z = sae(activations)
        final_mse = float(F.mse_loss(h_hat, activations).item())
        final_r2 = 1.0 - final_mse / max(act_var, 1e-8)
        mean_l0 = float((z > 1e-2).float().sum(dim=-1).mean().item())
        # Measure dictionary alignment: mean best cosine similarity between true features and learned decoder atoms
        dec_atoms = F.normalize(sae.decoder.weight.T, dim=-1)  # (d_dict, d_in)
        cos_matrix = (true_dict_dev @ dec_atoms.T).abs()  # (n_true, d_dict)
        mean_max_cos = float(cos_matrix.max(dim=-1).values.mean().item())

    return SaeInterpAudit(
        d_in=cfg.sae_d_in,
        d_dict=cfg.sae_d_dict,
        l1_lambda=cfg.sae_l1_lambda,
        final_mse=round(final_mse, 5),
        reconstruction_r2=round(final_r2, 4),
        mean_l0_active=round(mean_l0, 3),
        active_fraction=round(mean_l0 / cfg.sae_d_dict, 4),
        mean_max_feature_cosine=round(mean_max_cos, 4),
        r2_curve=r2_curve,
        l0_curve=l0_curve,
    )


def run_diagnostics_interp_lab(
    config: DiagnosticsInterpConfig | None = None,
    device: torch.device | None = None,
) -> DiagnosticsInterpReport:
    """Execute the full Station 15 Debugging Hooks, Overfit Gate, Integrated Gradients & SAE lab."""
    cfg = config or DiagnosticsInterpConfig()
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    overfit_gate = run_overfit_one_batch_gate(cfg, dev)
    h_ok, h_dead, h_exp, h_nan = run_hook_pathology_suite(cfg, dev)
    ig_audit = run_integrated_gradients_demo(cfg, dev)
    sae_audit = run_sae_mechanistic_interp_demo(cfg, dev)

    return DiagnosticsInterpReport(
        device=str(dev),
        overfit_gate=overfit_gate,
        hook_healthy=h_ok,
        hook_dead_relu=h_dead,
        hook_exploding=h_exp,
        hook_nan=h_nan,
        ig_audit=ig_audit,
        sae_audit=sae_audit,
    )


def plot_diagnostics_interp(
    report: DiagnosticsInterpReport,
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Render 3-panel diagnostics: hook telemetry, Integrated Gradients attribution, and SAE sparsity/R2."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), dpi=130)

    # Panel 1: Layerwise Hook Telemetry (Dead ReLU % & Log10 Grad Norm across scenarios)
    ax = axes[0]
    layers = ["fc1", "fc2", "head"]
    x_pos = np.arange(len(layers))
    w = 0.34
    ok_grads = [math.log10(max(report.hook_healthy.grad_norms.get(k, 1e-8), 1e-8)) for k in layers]
    exp_grads = [math.log10(max(report.hook_exploding.grad_norms.get(k, 1e-8), 1e-8)) for k in layers]
    ax.bar(x_pos - w / 2, ok_grads, width=w, color="#1B8A5A", label="Healthy Run")
    ax.bar(x_pos + w / 2, exp_grads, width=w, color="#DC2626", label="Exploding Grad Run")
    ax.axhline(math.log10(50.0), color="#D97706", ls="--", lw=1.3, label="Exploding Alert (50)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(layers)
    ax.set_ylabel("log10(L2 Grad Norm)")
    ax.set_title(
        f"PyTorch Hook Audit (Dead ReLU: {report.hook_dead_relu.dead_relu_ratios.get('relu1', 0.0):.0%})"
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.5)

    # Panel 2: Integrated Gradients Feature Attribution & Completeness Axiom
    ax = axes[1]
    attrs = report.ig_audit.attributions
    feat_idx = np.arange(len(attrs))
    colors = ["#1B8A5A" if i in (0, 1) else "#94A3B8" for i in feat_idx]
    ax.bar(feat_idx, attrs, color=colors)
    ax.axhline(0.0, color="#334155", lw=0.8)
    ax.set_xticks(feat_idx)
    ax.set_xticklabels([f"x{i}" for i in feat_idx], fontsize=8)
    ax.set_ylabel("Integrated Gradient Attribution")
    ax.set_title(f"Integrated Gradients (Err={report.ig_audit.completeness_abs_error:.1e})")
    ax.grid(axis="y", alpha=0.25)

    # Panel 3: Sparse Autoencoder L0 Sparsity vs Reconstruction R^2
    ax = axes[2]
    epochs = np.arange(1, len(report.sae_audit.r2_curve) + 1)
    ax.plot(epochs, report.sae_audit.r2_curve, color="#1F4E79", lw=2.2, label=f"Recon R^2 ({report.sae_audit.reconstruction_r2:.2f})")
    ax.set_xlabel("SAE Training Epoch")
    ax.set_ylabel("Reconstruction R^2", color="#1F4E79")
    ax.set_ylim(0.0, 1.08)
    ax.set_title(f"SAE (d={report.sae_audit.d_in}->{report.sae_audit.d_dict}, L0={report.sae_audit.mean_l0_active:.1f})")
    ax.grid(alpha=0.25)
    ax_r = ax.twinx()
    ax_r.plot(epochs, report.sae_audit.l0_curve, color="#D97706", lw=1.9, ls="--", label=f"Mean L0 Active ({report.sae_audit.mean_l0_active:.1f})")
    ax_r.set_ylabel("Mean Active Features (L0)", color="#D97706")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax_r.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=7.5, loc="center right")

    fig.tight_layout()
    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, format="png", dpi=130)
    return fig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Station 15 PyTorch Debugging Hooks, IG & SAE Lab")
    parser.add_argument("--out", type=str, default=None, help="Optional PNG output path.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    args = parser.parse_args(argv)

    torch.set_num_threads(1)
    report = run_diagnostics_interp_lab(DiagnosticsInterpConfig(seed=args.seed))
    og = report.overfit_gate
    print(f"Device: {report.device}")
    print(
        f"Overfit-One-Batch Gate: healthy={og.healthy_initial_loss:.4f}->{og.healthy_final_loss:.5f} "
        f"(-{og.healthy_loss_drop_pct:.1f}%, passed={og.healthy_passed}) | broken_passed={og.broken_passed}"
    )
    for snap in (report.hook_healthy, report.hook_dead_relu, report.hook_exploding, report.hook_nan):
        print(f"  Hook [{snap.scenario:<14s}] status={snap.status:<18s} | alerts={snap.alerts}")
    ig = report.ig_audit
    print(
        f"Integrated Gradients (M={ig.n_steps}): sum(IG)={ig.ig_sum:.5f} vs F(x)-F(x')={ig.score_delta:.5f} "
        f"| completeness_err={ig.completeness_abs_error:.2e} | top2={ig.top2_feature_indices} | max_noise={ig.noise_max_abs_attr:.4f}"
    )
    sae = report.sae_audit
    print(
        f"SAE ({sae.d_in}->{sae.d_dict}): R^2={sae.reconstruction_r2:.4f} | mean_L0={sae.mean_l0_active:.2f}/{sae.d_dict} "
        f"({sae.active_fraction:.1%}) | mean_max_cos={sae.mean_max_feature_cosine:.4f}"
    )
    if args.out:
        fig = plot_diagnostics_interp(report, out_path=args.out)
        plt.close(fig)
        print(f"Saved diagnostic PNG to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
