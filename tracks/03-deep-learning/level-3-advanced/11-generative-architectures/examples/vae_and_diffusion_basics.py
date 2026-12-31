#!/usr/bin/env python3
"""Station 11 Lab: PyTorch Variational Autoencoder (ELBO, Posterior Collapse vs KL-Warmup/Free-Bits),
Rectified Flow (Flow Matching) Euler ODE Sampler, and DDPM Linear vs Cosine Noise Schedules.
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

MODE_CENTERS = np.array(
    [[2.0, 2.0], [-2.0, 2.0], [-2.0, -2.0], [2.0, -2.0]],
    dtype=np.float32,
)


class GenerativeLabConfig(BaseModel):
    """Deterministic configuration for Station 11 Generative Architectures Lab."""

    model_config = ConfigDict(frozen=True)

    n_samples: int = Field(default=320, ge=64)
    mode_std: float = Field(default=0.25, gt=0.05)
    latent_dim: int = Field(default=4, ge=2)
    vae_hidden_dim: int = Field(default=48, ge=16)
    vae_epochs: int = Field(default=80, ge=20)
    vae_batch_size: int = Field(default=64, ge=16)
    vae_lr: float = Field(default=1.5e-2, gt=0.0)
    collapse_beta: float = Field(default=8.0, gt=1.0)
    warmup_max_beta: float = Field(default=0.25, gt=0.0)
    free_bits_nats: float = Field(default=0.20, ge=0.0)
    flow_hidden_dim: int = Field(default=64, ge=16)
    flow_steps: int = Field(default=260, ge=40)
    flow_batch_size: int = Field(default=128, ge=32)
    flow_lr: float = Field(default=1.0e-2, gt=0.0)
    euler_steps_few: int = Field(default=16, ge=4)
    ddpm_timesteps: int = Field(default=100, ge=20)
    seed: int = 42


class GenerativeLabReport(BaseModel):
    """Structured Pydantic v2 verification summary for Station 11."""

    model_config = ConfigDict(frozen=True)

    kl_standard_normal_exact: float
    reparam_mu_grad_max: float
    reparam_logvar_grad_max: float
    vae_collapse_recon_mse: float
    vae_collapse_kl: float
    vae_collapse_active_units: int
    vae_warmup_recon_mse: float
    vae_warmup_kl: float
    vae_warmup_active_units: int
    ddpm_linear_mid_alpha_bar: float
    ddpm_cosine_mid_alpha_bar: float
    ddpm_variance_preservation_err: float
    flow_initial_loss: float
    flow_final_loss: float
    flow_fewstep_mean_err: float
    flow_fewstep_std_err: float
    flow_fewstep_mode_hit_rate: float
    flow_fewstep_modes_covered: int
    flow_1step_mode_hit_rate: float


def set_deterministic_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def make_multimodal_2d_data(
    n_samples: int = 320,
    mode_std: float = 0.25,
    seed: int = 42,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a balanced 2D 4-mode Gaussian mixture (centers at (+-2, +-2))."""
    rng = np.random.default_rng(seed)
    n_modes = len(MODE_CENTERS)
    per_mode = n_samples // n_modes
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for idx, center in enumerate(MODE_CENTERS):
        pts = center + rng.normal(0.0, mode_std, size=(per_mode, 2)).astype(np.float32)
        xs.append(pts)
        ys.append(np.full(per_mode, idx, dtype=np.int64))
    x_arr = np.concatenate(xs, axis=0)
    y_arr = np.concatenate(ys, axis=0)
    perm = rng.permutation(len(x_arr))
    x_t = torch.from_numpy(x_arr[perm])
    y_t = torch.from_numpy(y_arr[perm])
    if device is not None:
        x_t = x_t.to(device)
        y_t = y_t.to(device)
    return x_t, y_t


def kl_divergence_gaussian_per_dim(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """Closed-form KL(N(mu, diag(exp(logvar))) || N(0, I)) per latent dimension: shape (B, Z)."""
    return -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())


class VariationalAutoencoder(nn.Module):
    """Compact PyTorch VAE for 2D continuous distributions with reparameterization trick."""

    def __init__(self, input_dim: int = 2, hidden_dim: int = 48, latent_dim: int = 4) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Sample z = mu + sigma * eps keeping gradients flowing into mu and logvar."""
        clamped = logvar.clamp(min=-8.0, max=4.0)
        std = torch.exp(0.5 * clamped)
        eps = torch.randn_like(std)
        return mu + std * eps

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h).clamp(min=-8.0, max=4.0)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decoder(z)
        return x_recon, mu, logvar


def verify_reparameterization_gradients(seed: int = 42) -> dict[str, float]:
    """Verify exact zero KL at N(0, I) and non-zero autograd into both mu and logvar."""
    set_deterministic_seed(seed)
    zeros = torch.zeros(4, 3)
    kl_prior = float(kl_divergence_gaussian_per_dim(zeros, zeros).sum(dim=-1).mean().item())

    mu = torch.tensor([[0.6, -0.4, 0.2]], requires_grad=True)
    logvar = torch.tensor([[-0.5, 0.3, -1.0]], requires_grad=True)
    z = VariationalAutoencoder.reparameterize(mu, logvar)
    loss = (z.pow(2)).sum()
    loss.backward()
    assert mu.grad is not None and logvar.grad is not None
    return {
        "kl_standard_normal_exact": kl_prior,
        "mu_grad_max": float(mu.grad.abs().max().item()),
        "logvar_grad_max": float(logvar.grad.abs().max().item()),
    }


def train_vae_regime(
    data: torch.Tensor,
    config: GenerativeLabConfig,
    *,
    regime: str,
    device: torch.device,
) -> dict[str, Any]:
    """Train VAE under either 'posterior_collapse' (high beta) or 'kl_warmup_free_bits'."""
    set_deterministic_seed(config.seed + (0 if regime == "posterior_collapse" else 100))
    model = VariationalAutoencoder(
        input_dim=2,
        hidden_dim=config.vae_hidden_dim,
        latent_dim=config.latent_dim,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=config.vae_lr, weight_decay=1e-4)

    n = data.shape[0]
    history: dict[str, list[float]] = {"recon_mse": [], "kl_total": [], "active_units": []}

    for epoch in range(config.vae_epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        if regime == "posterior_collapse":
            beta = config.collapse_beta
            free_bits = 0.0
        else:
            warmup_frac = min(1.0, (epoch + 1) / max(1, int(0.45 * config.vae_epochs)))
            beta = config.warmup_max_beta * warmup_frac
            free_bits = config.free_bits_nats

        for start in range(0, n, config.vae_batch_size):
            batch = data[perm[start : start + config.vae_batch_size]]
            x_recon, mu, logvar = model(batch)
            recon_loss = F.mse_loss(x_recon, batch, reduction="none").sum(dim=-1).mean()
            kl_per_dim = kl_divergence_gaussian_per_dim(mu, logvar).mean(dim=0)
            kl_reg = torch.clamp(kl_per_dim, min=free_bits).sum() if free_bits > 0.0 else kl_per_dim.sum()
            loss = recon_loss + beta * kl_reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            h = model.encoder(data)
            mu_all = model.fc_mu(h)
            logvar_all = model.fc_logvar(h).clamp(min=-8.0, max=4.0)
            x_rec_mean = model.decoder(mu_all)
            recon_mse = float(F.mse_loss(x_rec_mean, data).item())
            kl_dim_mean = kl_divergence_gaussian_per_dim(mu_all, logvar_all).mean(dim=0)
            kl_total = float(kl_dim_mean.sum().item())
            mu_std = mu_all.std(dim=0)
            active_units = int(((kl_dim_mean > 0.10) & (mu_std > 0.20)).sum().item())

        history["recon_mse"].append(recon_mse)
        history["kl_total"].append(kl_total)
        history["active_units"].append(float(active_units))

    return {
        "regime": regime,
        "final_recon_mse": history["recon_mse"][-1],
        "final_kl": history["kl_total"][-1],
        "final_active_units": int(history["active_units"][-1]),
        "history": history,
        "reconstructions": x_rec_mean.detach().cpu().numpy(),
    }


def linear_beta_schedule(
    timesteps: int = 100,
    beta_start: float = 1e-4,
    beta_end: float = 0.02,
) -> np.ndarray:
    betas = np.linspace(beta_start, beta_end, timesteps, dtype=np.float64)
    return np.cumprod(1.0 - betas)


def cosine_alpha_bar_schedule(timesteps: int = 100, s: float = 0.008) -> np.ndarray:
    """Nichol & Dhariwal cosine cumulative signal schedule alpha_bar_t."""
    steps = np.arange(timesteps, dtype=np.float64)
    f_t = np.cos(((steps / max(1, timesteps - 1) + s) / (1.0 + s)) * (math.pi / 2.0)) ** 2
    alpha_bars = f_t / f_t[0]
    return np.clip(alpha_bars, 1e-5, 1.0)


def ddpm_forward_sample(
    x0: torch.Tensor,
    t_idx: int,
    alpha_bars: np.ndarray,
    noise: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float, float]:
    """Compute x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps."""
    ab = float(alpha_bars[t_idx])
    signal_coeff = math.sqrt(ab)
    noise_coeff = math.sqrt(1.0 - ab)
    eps = torch.randn_like(x0) if noise is None else noise
    xt = signal_coeff * x0 + noise_coeff * eps
    return xt, signal_coeff, noise_coeff


class TimeConditionedVelocityMLP(nn.Module):
    """Compact PyTorch velocity network v_theta(x_t, t) for 2D Rectified Flow."""

    def __init__(self, data_dim: int = 2, time_freqs: int = 8, hidden_dim: int = 64) -> None:
        super().__init__()
        self.register_buffer(
            "freqs",
            torch.linspace(1.0, float(time_freqs), time_freqs, dtype=torch.float32) * math.pi,
        )
        in_dim = data_dim + 2 * time_freqs + 1
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, data_dim),
        )

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # t shape: (B, 1) in [0, 1]
        angles = t * self.freqs.unsqueeze(0)
        t_emb = torch.cat([t, torch.sin(angles), torch.cos(angles)], dim=-1)
        return self.net(torch.cat([x_t, t_emb], dim=-1))


@torch.no_grad()
def sample_rectified_flow_euler(
    model: TimeConditionedVelocityMLP,
    n_samples: int,
    n_steps: int,
    *,
    seed: int = 123,
    device: torch.device,
    record_trajectory: bool = False,
) -> tuple[torch.Tensor, list[np.ndarray]]:
    """Integrate dx/dt = v_theta(x_t, t) from t=0 (Gaussian noise) to t=1 (data) via Euler ODE."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((n_samples, 2), generator=gen).to(device)
    dt = 1.0 / float(n_steps)
    traj: list[np.ndarray] = [x.detach().cpu().numpy()] if record_trajectory else []
    model.eval()
    for step in range(n_steps):
        t_val = step * dt
        t_tensor = torch.full((n_samples, 1), t_val, device=device, dtype=x.dtype)
        v = model(x, t_tensor)
        x = x + dt * v
        if record_trajectory:
            traj.append(x.detach().cpu().numpy())
    return x, traj


def evaluate_2d_generation_quality(
    real_np: np.ndarray,
    gen_np: np.ndarray,
    mode_radius: float = 0.85,
) -> dict[str, Any]:
    """Compare generated 2D samples against real moments and 4-mode separation."""
    mean_err = float(np.linalg.norm(gen_np.mean(axis=0) - real_np.mean(axis=0)))
    std_err = float(np.linalg.norm(gen_np.std(axis=0) - real_np.std(axis=0)))
    # Distance from each generated sample to nearest true mode center
    dists = np.linalg.norm(gen_np[:, None, :] - MODE_CENTERS[None, :, :], axis=-1)
    min_dists = dists.min(axis=-1)
    nearest_mode = dists.argmin(axis=-1)
    in_mode = min_dists <= mode_radius
    hit_rate = float(in_mode.mean())
    covered = int(len(set(nearest_mode[in_mode].tolist())))
    return {
        "mean_err": mean_err,
        "std_err": std_err,
        "mean_nearest_mode_dist": float(min_dists.mean()),
        "mode_hit_rate": hit_rate,
        "modes_covered": covered,
    }


def train_and_evaluate_rectified_flow(
    data: torch.Tensor,
    config: GenerativeLabConfig,
    device: torch.device,
) -> dict[str, Any]:
    """Train straight-path Rectified Flow v_theta(x_t, t) ~ (x_1 - x_0) and sample via Euler ODE."""
    set_deterministic_seed(config.seed + 7)
    model = TimeConditionedVelocityMLP(
        data_dim=2,
        time_freqs=8,
        hidden_dim=config.flow_hidden_dim,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=config.flow_lr, weight_decay=1e-4)

    n = data.shape[0]
    losses: list[float] = []
    for _ in range(config.flow_steps):
        idx = torch.randint(0, n, (config.flow_batch_size,), device=device)
        x1 = data[idx]
        x0 = torch.randn_like(x1)
        t = torch.rand((config.flow_batch_size, 1), device=device)
        x_t = (1.0 - t) * x0 + t * x1
        v_target = x1 - x0
        v_pred = model(x_t, t)
        loss = F.mse_loss(v_pred, v_target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    real_np = data.detach().cpu().numpy()
    gen_12, traj_12 = sample_rectified_flow_euler(
        model,
        n_samples=240,
        n_steps=config.euler_steps_few,
        seed=config.seed + 19,
        device=device,
        record_trajectory=True,
    )
    gen_1, _ = sample_rectified_flow_euler(
        model,
        n_samples=240,
        n_steps=1,
        seed=config.seed + 19,
        device=device,
        record_trajectory=False,
    )
    gen_12_np = gen_12.detach().cpu().numpy()
    gen_1_np = gen_1.detach().cpu().numpy()
    q12 = evaluate_2d_generation_quality(real_np, gen_12_np)
    q1 = evaluate_2d_generation_quality(real_np, gen_1_np)

    return {
        "losses": losses,
        "initial_loss": float(np.mean(losses[:10])),
        "final_loss": float(np.mean(losses[-15:])),
        "euler_steps_few": config.euler_steps_few,
        "gen_few_samples": gen_12_np,
        "gen_1_samples": gen_1_np,
        "trajectory_few": np.stack(traj_12, axis=0),  # (steps+1, N, 2)
        "quality_fewstep": q12,
        "quality_1step": q1,
    }


def run_generative_architectures_lab(
    config: GenerativeLabConfig | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Execute full Station 11 lab: VAE collapse vs warmup, DDPM schedules, and Rectified Flow."""
    cfg = config or GenerativeLabConfig()
    dev = device or torch.device("cpu")
    set_deterministic_seed(cfg.seed)

    data, labels = make_multimodal_2d_data(
        n_samples=cfg.n_samples,
        mode_std=cfg.mode_std,
        seed=cfg.seed,
        device=dev,
    )

    reparam_check = verify_reparameterization_gradients(seed=cfg.seed)
    vae_collapse = train_vae_regime(data, cfg, regime="posterior_collapse", device=dev)
    vae_warmup = train_vae_regime(data, cfg, regime="kl_warmup_free_bits", device=dev)

    ab_linear = linear_beta_schedule(timesteps=cfg.ddpm_timesteps)
    ab_cosine = cosine_alpha_bar_schedule(timesteps=cfg.ddpm_timesteps)
    mid = cfg.ddpm_timesteps // 2
    _, sig_c, noi_c = ddpm_forward_sample(data[:8], mid, ab_cosine)
    var_err = abs((sig_c**2 + noi_c**2) - 1.0)

    flow_res = train_and_evaluate_rectified_flow(data, cfg, device=dev)

    summary = GenerativeLabReport(
        kl_standard_normal_exact=reparam_check["kl_standard_normal_exact"],
        reparam_mu_grad_max=reparam_check["mu_grad_max"],
        reparam_logvar_grad_max=reparam_check["logvar_grad_max"],
        vae_collapse_recon_mse=vae_collapse["final_recon_mse"],
        vae_collapse_kl=vae_collapse["final_kl"],
        vae_collapse_active_units=vae_collapse["final_active_units"],
        vae_warmup_recon_mse=vae_warmup["final_recon_mse"],
        vae_warmup_kl=vae_warmup["final_kl"],
        vae_warmup_active_units=vae_warmup["final_active_units"],
        ddpm_linear_mid_alpha_bar=float(ab_linear[mid]),
        ddpm_cosine_mid_alpha_bar=float(ab_cosine[mid]),
        ddpm_variance_preservation_err=float(var_err),
        flow_initial_loss=flow_res["initial_loss"],
        flow_final_loss=flow_res["final_loss"],
        flow_fewstep_mean_err=flow_res["quality_fewstep"]["mean_err"],
        flow_fewstep_std_err=flow_res["quality_fewstep"]["std_err"],
        flow_fewstep_mode_hit_rate=flow_res["quality_fewstep"]["mode_hit_rate"],
        flow_fewstep_modes_covered=flow_res["quality_fewstep"]["modes_covered"],
        flow_1step_mode_hit_rate=flow_res["quality_1step"]["mode_hit_rate"],
    )

    return {
        "summary": summary.model_dump(),
        "real_data": data.detach().cpu().numpy(),
        "real_labels": labels.detach().cpu().numpy(),
        "vae_collapse": vae_collapse,
        "vae_warmup": vae_warmup,
        "ddpm_schedules": {"linear": ab_linear, "cosine": ab_cosine},
        "rectified_flow": flow_res,
    }


def plot_generative_diagnostics(
    report: dict[str, Any],
    out_path: str | Path | None = None,
) -> Any:
    """Create 3-panel diagnostic plot: VAE KL-Warmup vs Collapse, DDPM Schedules, Rectified Flow ODE."""
    import matplotlib

    if out_path is not None:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=130)

    # Panel 1: VAE Posterior Collapse vs KL-Warmup + Free-Bits
    ax1 = axes[0]
    h_col = report["vae_collapse"]["history"]
    h_wrm = report["vae_warmup"]["history"]
    epochs = np.arange(1, len(h_col["recon_mse"]) + 1)
    ax1.plot(epochs, h_col["recon_mse"], color="#d62728", lw=2.0, label="High-beta Recon MSE (Collapse)")
    ax1.plot(epochs, h_wrm["recon_mse"], color="#1f77b4", lw=2.0, label="KL-Warmup+FB Recon MSE")
    ax1_r = ax1.twinx()
    ax1_r.plot(epochs, h_col["kl_total"], color="#d62728", ls="--", lw=1.6, label="High-beta KL")
    ax1_r.plot(epochs, h_wrm["kl_total"], color="#2ca02c", ls="--", lw=1.8, label="KL-Warmup+FB KL")
    ax1.set_title(
        f"VAE: Collapse ({report['summary']['vae_collapse_active_units']} active) vs "
        f"Warmup ({report['summary']['vae_warmup_active_units']} active)"
    )
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Reconstruction MSE")
    ax1_r.set_ylabel("KL Divergence (nats)")
    ax1.grid(alpha=0.25)
    lines_l, labels_l = ax1.get_legend_handles_labels()
    lines_r, labels_r = ax1_r.get_legend_handles_labels()
    ax1.legend(lines_l + lines_r, labels_l + labels_r, fontsize=7.5, loc="upper right")

    # Panel 2: DDPM Linear vs Cosine alpha_bar_t + Rectified Flow Loss
    ax2 = axes[1]
    ab_lin = report["ddpm_schedules"]["linear"]
    ab_cos = report["ddpm_schedules"]["cosine"]
    ts = np.arange(len(ab_lin))
    ax2.plot(ts, ab_lin, color="#ff7f0e", lw=2.2, label="DDPM Linear alpha_bar_t")
    ax2.plot(ts, ab_cos, color="#1f77b4", lw=2.2, label="DDPM Cosine alpha_bar_t")
    ax2.set_title("DDPM Signal Retention vs Rectified Flow Loss")
    ax2.set_xlabel("Diffusion Step t (top) / Flow Step (inset)")
    ax2.set_ylabel("Signal Factor alpha_bar_t")
    ax2.set_ylim(-0.02, 1.05)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8, loc="lower left")

    inset = ax2.inset_axes([0.48, 0.50, 0.48, 0.42])
    floss = report["rectified_flow"]["losses"]
    inset.plot(floss, color="#9467bd", lw=1.4)
    inset.set_title("Flow Velocity MSE", fontsize=8)
    inset.tick_params(labelsize=7)
    inset.grid(alpha=0.25)

    # Panel 3: Rectified Flow ODE Trajectories & Generated vs Real 2D Modes
    ax3 = axes[2]
    real_np = report["real_data"]
    n_euler = report["rectified_flow"]["euler_steps_few"]
    gen_np = report["rectified_flow"]["gen_few_samples"]
    traj = report["rectified_flow"]["trajectory_few"]
    ax3.scatter(real_np[:, 0], real_np[:, 1], s=14, alpha=0.35, color="#7f7f7f", label="Real 4-Mode Data")
    ax3.scatter(gen_np[:, 0], gen_np[:, 1], s=16, alpha=0.70, color="#1f77b4", label=f"Rectified Flow ({n_euler} Euler steps)")
    # Plot 24 sample ODE trajectories from noise (t=0) to data (t=1)
    for k in range(min(24, traj.shape[1])):
        ax3.plot(traj[:, k, 0], traj[:, k, 1], color="#ff7f0e", alpha=0.35, lw=0.9)
    ax3.scatter(MODE_CENTERS[:, 0], MODE_CENTERS[:, 1], marker="x", s=70, color="#d62728", lw=2.0, label="True Mode Centers")
    hit_pct = report["summary"]["flow_fewstep_mode_hit_rate"] * 100.0
    ax3.set_title(f"Rectified Flow ODE Trajectories (Mode Hit: {hit_pct:.1f}%)")
    ax3.set_xlabel("x1")
    ax3.set_ylabel("x2")
    ax3.set_xlim(-3.4, 3.4)
    ax3.set_ylim(-3.4, 3.4)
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
    parser = argparse.ArgumentParser(description="Station 11: VAE + Rectified Flow + DDPM Lab")
    parser.add_argument("--out", type=str, default="", help="Optional path to save diagnostic PNG.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report = run_generative_architectures_lab(device=device)
    s = report["summary"]

    print(
        f"[VAE Reparam] KL(N(0,I))={s['kl_standard_normal_exact']:.2e} | "
        f"mu_grad_max={s['reparam_mu_grad_max']:.3f} | logvar_grad_max={s['reparam_logvar_grad_max']:.3f}"
    )
    print(
        f"[VAE Collapse (high beta)] recon_mse={s['vae_collapse_recon_mse']:.4f} | "
        f"kl={s['vae_collapse_kl']:.4f} | active_units={s['vae_collapse_active_units']}"
    )
    print(
        f"[VAE Warmup + Free-Bits]   recon_mse={s['vae_warmup_recon_mse']:.4f} | "
        f"kl={s['vae_warmup_kl']:.4f} | active_units={s['vae_warmup_active_units']}"
    )
    print(
        f"[DDPM Schedule] mid linear={s['ddpm_linear_mid_alpha_bar']:.4f} | "
        f"mid cosine={s['ddpm_cosine_mid_alpha_bar']:.4f} | var_err={s['ddpm_variance_preservation_err']:.2e}"
    )
    print(
        f"[Rectified Flow] loss {s['flow_initial_loss']:.3f} -> {s['flow_final_loss']:.3f} | "
        f"{report['rectified_flow']['euler_steps_few']}-step mode_hit={s['flow_fewstep_mode_hit_rate']:.1%} "
        f"(modes={s['flow_fewstep_modes_covered']}/4) | "
        f"1-step mode_hit={s['flow_1step_mode_hit_rate']:.1%} | mean_err={s['flow_fewstep_mean_err']:.3f}"
    )

    if args.out:
        plot_generative_diagnostics(report, out_path=args.out)
        print(f"Saved diagnostic plot to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
