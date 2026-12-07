#!/usr/bin/env python3
"""Station 11 Example: VAE reparameterization & KL divergence + DDPM forward diffusion schedule."""

from __future__ import annotations

import math
import random


def reparameterize(mu: list[float], logvar: list[float], rng: random.Random) -> list[float]:
    """Sample latent z = mu + eps * exp(0.5 * logvar) keeping gradients flowing through mu & logvar."""
    return [m + rng.gauss(0.0, 1.0) * math.exp(0.5 * lv) for m, lv in zip(mu, logvar)]


def kl_divergence_gaussian(mu: list[float], logvar: list[float]) -> float:
    """Closed-form KL(N(mu, sigma^2) || N(0, I)) = -0.5 * sum(1 + logvar - mu^2 - exp(logvar))."""
    return -0.5 * sum(1.0 + lv - m * m - math.exp(lv) for m, lv in zip(mu, logvar))


def vae_elbo_loss(x: list[float], x_recon: list[float], mu: list[float], logvar: list[float], beta: float = 1.0) -> dict[str, float]:
    recon_mse = sum((xi - ri) ** 2 for xi, ri in zip(x, x_recon)) / len(x)
    kl = kl_divergence_gaussian(mu, logvar)
    return {"recon_mse": recon_mse, "kl": kl, "total_loss": recon_mse + beta * kl}


def linear_beta_schedule(timesteps: int = 100, beta_start: float = 1e-4, beta_end: float = 0.02) -> list[float]:
    if timesteps == 1:
        return [beta_start]
    step = (beta_end - beta_start) / (timesteps - 1)
    return [beta_start + i * step for i in range(timesteps)]


def forward_diffusion_sample(x0: list[float], t: int, alpha_bars: list[float], rng: random.Random) -> tuple[list[float], float, float]:
    """Compute x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps."""
    ab = alpha_bars[t]
    signal_coeff = math.sqrt(ab)
    noise_coeff = math.sqrt(1.0 - ab)
    xt = [signal_coeff * v + noise_coeff * rng.gauss(0.0, 1.0) for v in x0]
    return xt, signal_coeff, noise_coeff


def main() -> int:
    rng = random.Random(42)

    # 1. VAE KL Divergence & Reparameterization
    kl_prior = kl_divergence_gaussian([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    mu, logvar = [1.2, -0.8, 0.4], [-0.5, 0.2, -1.0]
    z = reparameterize(mu, logvar, rng)
    elbo = vae_elbo_loss([0.8, -0.5, 0.2], [0.75, -0.45, 0.25], mu, logvar)
    print(f"VAE KL at N(0,I)={kl_prior:.6f} | Sampled z={[round(v, 3) for v in z]} | ELBO={elbo}")
    assert abs(kl_prior) < 1e-12
    assert elbo["kl"] > 0.0

    # 2. DDPM Forward Diffusion Schedule (T=100)
    betas = linear_beta_schedule(timesteps=100)
    alpha_bars = []
    prod = 1.0
    for b in betas:
        prod *= (1.0 - b)
        alpha_bars.append(prod)

    x0 = [1.0, -1.0, 0.5, -0.5]
    print("\nForward Diffusion Noise Schedule:")
    for t in [0, 24, 49, 99]:
        xt, s_c, n_c = forward_diffusion_sample(x0, t, alpha_bars, rng)
        print(f"  t={t:2d} | alpha_bar={alpha_bars[t]:.4f} | signal={s_c:.3f} | noise={n_c:.3f} | xt[0]={xt[0]:+.3f}")

    assert alpha_bars[0] > 0.99 and alpha_bars[-1] < alpha_bars[0]
    print("All Station 11 generative architectures checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
