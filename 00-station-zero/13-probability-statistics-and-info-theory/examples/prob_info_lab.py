#!/usr/bin/env python3
"""Module 13 Example: Probability, Statistics, Tail-Latency Gamma, Student-t/Bootstrap CIs & Info Theory."""

from __future__ import annotations

import argparse
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy import special, stats

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

# Colorblind-safe Okabe-Ito palette
OKABE_BLUE = "#0072B2"
OKABE_ORANGE = "#D55E00"
OKABE_GREEN = "#009E73"
OKABE_SKY = "#56B4E9"
OKABE_GOLD = "#E69F00"
DARK_SLATE = "#1B2A2F"


def _ensure_headless_backend() -> None:
    """Switch Matplotlib to headless Agg backend when running outside an inline notebook backend."""
    import matplotlib

    backend = matplotlib.get_backend().lower()
    if "inline" not in backend and backend != "agg":
        matplotlib.use("Agg", force=True)


def _validate_probability_vector(probs: Sequence[float] | np.ndarray, name: str = "p") -> np.ndarray:
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a non-empty 1D array of finite numbers.")
    if np.any(arr < 0.0):
        raise ValueError(f"{name} must contain non-negative probabilities.")
    total = float(np.sum(arr))
    if not np.isclose(total, 1.0, atol=1e-6):
        raise ValueError(f"{name} probabilities must sum to 1.0 (got {total:.6f}).")
    return arr / total


def bayes_posterior_update(
    prior: float,
    sensitivity: float,
    false_positive_rate: float,
) -> float:
    """Compute exact Bayesian posterior P(H | E) via Bayes' theorem."""
    for label, val in (
        ("prior", prior),
        ("sensitivity", sensitivity),
        ("false_positive_rate", false_positive_rate),
    ):
        if not (0.0 <= val <= 1.0):
            raise ValueError(f"{label} must lie in [0.0, 1.0] (got {val}).")
    numerator = sensitivity * prior
    evidence = numerator + false_positive_rate * (1.0 - prior)
    if evidence <= 0.0:
        raise ValueError("Total evidence probability P(E) must be strictly positive.")
    return float(numerator / evidence)


def beta_binomial_mle_map(
    successes: int,
    trials: int,
    alpha_prior: float = 2.0,
    beta_prior: float = 2.0,
) -> dict[str, float]:
    """Compare Bernoulli MLE against Beta-Binomial MAP and posterior mean shrinkage."""
    if trials <= 0 or successes < 0 or successes > trials:
        raise ValueError(f"Expected 0 <= successes <= trials and trials > 0 (got {successes}/{trials}).")
    if alpha_prior < 1.0 or beta_prior < 1.0:
        raise ValueError("alpha_prior and beta_prior must be >= 1.0 for a well-defined interior MAP mode.")

    mle = successes / float(trials)
    map_denom = trials + alpha_prior + beta_prior - 2.0
    map_est = (successes + alpha_prior - 1.0) / map_denom if map_denom > 0.0 else mle
    post_mean = (successes + alpha_prior) / float(trials + alpha_prior + beta_prior)
    return {
        "mle": float(mle),
        "map": float(map_est),
        "posterior_mean": float(post_mean),
        "posterior_alpha": float(successes + alpha_prior),
        "posterior_beta": float((trials - successes) + beta_prior),
    }


def fit_gamma_latency_profile(samples_ms: Sequence[float] | np.ndarray) -> dict[str, float]:
    """Fit Gamma (floc=0) vs Normal models to right-skewed positive latency samples and compare p50/p95/p99."""
    arr = np.asarray(samples_ms, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 10 or not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError("samples_ms must be a 1D array of at least 10 strictly positive finite latencies.")

    emp_p50, emp_p95, emp_p99 = np.percentile(arr, [50.0, 95.0, 99.0])
    shape_k, loc_g, scale_theta = stats.gamma.fit(arr, floc=0.0)
    gamma_dist = stats.gamma(a=shape_k, loc=loc_g, scale=scale_theta)
    mu_norm = float(np.mean(arr))
    sd_norm = float(np.std(arr, ddof=1))
    norm_dist = stats.norm(loc=mu_norm, scale=sd_norm)

    return {
        "empirical_p50": float(emp_p50),
        "empirical_p95": float(emp_p95),
        "empirical_p99": float(emp_p99),
        "gamma_shape": float(shape_k),
        "gamma_scale": float(scale_theta),
        "gamma_p50": float(gamma_dist.ppf(0.50)),
        "gamma_p95": float(gamma_dist.ppf(0.95)),
        "gamma_p99": float(gamma_dist.ppf(0.99)),
        "normal_mean": mu_norm,
        "normal_std": sd_norm,
        "normal_p95": float(norm_dist.ppf(0.95)),
        "normal_p99": float(norm_dist.ppf(0.99)),
        "normal_neg_mass": float(norm_dist.cdf(0.0)),
    }


def compare_confidence_intervals(
    samples: Sequence[float] | np.ndarray,
    confidence: float = 0.95,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float | tuple[float, float]]:
    """Compare Normal z-CI, exact Student-t CI, and non-parametric percentile Bootstrap CI for the mean."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 3 or not np.all(np.isfinite(arr)):
        raise ValueError("samples must be a 1D array of at least 3 finite observations.")
    if not (0.5 <= confidence < 1.0):
        raise ValueError("confidence must lie in [0.5, 1.0).")

    n = arr.size
    mean_val = float(np.mean(arr))
    se = float(stats.sem(arr))
    alpha = 1.0 - confidence

    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    normal_ci = (mean_val - z_crit * se, mean_val + z_crit * se)

    t_low, t_high = stats.t.interval(confidence, df=n - 1, loc=mean_val, scale=se)
    student_t_ci = (float(t_low), float(t_high))

    rng = np.random.default_rng(seed)
    boot_res = stats.bootstrap(
        (arr,),
        np.mean,
        confidence_level=confidence,
        n_resamples=n_resamples,
        method="percentile",
        rng=rng,
    )
    bootstrap_ci = (float(boot_res.confidence_interval.low), float(boot_res.confidence_interval.high))

    return {
        "n": int(n),
        "mean": mean_val,
        "se": se,
        "normal_ci": normal_ci,
        "student_t_ci": student_t_ci,
        "bootstrap_ci": bootstrap_ci,
    }


def shannon_entropy(p: Sequence[float] | np.ndarray, base: float = 2.0) -> float:
    """Compute Shannon entropy H(P) = -sum p_i log_b(p_i) using exact 0 log 0 = 0 convention."""
    p_arr = _validate_probability_vector(p, name="p")
    if base <= 1.0:
        raise ValueError("Logarithm base must be > 1.0.")
    nonzero = p_arr[p_arr > 0.0]
    nats = -float(np.sum(nonzero * np.log(nonzero)))
    return float(nats / np.log(base))


def kl_divergence(
    p: Sequence[float] | np.ndarray,
    q: Sequence[float] | np.ndarray,
    base: float = 2.0,
) -> float:
    """Compute KL divergence D_KL(P || Q) using scipy.special.rel_entr."""
    p_arr = _validate_probability_vector(p, name="p")
    q_arr = _validate_probability_vector(q, name="q")
    if p_arr.shape != q_arr.shape:
        raise ValueError("p and q must have the same support length.")
    if base <= 1.0:
        raise ValueError("Logarithm base must be > 1.0.")
    if np.any((p_arr > 0.0) & (q_arr == 0.0)):
        return float("inf")
    nats = float(np.sum(special.rel_entr(p_arr, q_arr)))
    return float(max(0.0, nats) / np.log(base))


def cross_entropy(
    p: Sequence[float] | np.ndarray,
    q: Sequence[float] | np.ndarray,
    base: float = 2.0,
) -> float:
    """Compute Cross-Entropy H(P, Q) = H(P) + D_KL(P || Q)."""
    return float(shannon_entropy(p, base=base) + kl_divergence(p, q, base=base))


def llm_next_token_loss_and_perplexity(
    logits: Sequence[float] | np.ndarray,
    target_idx: int,
) -> dict[str, float]:
    """Compute numerically stable log-softmax next-token cross-entropy loss (nats) and perplexity."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2 or not np.all(np.isfinite(arr)):
        raise ValueError("logits must be a 1D array of at least 2 finite scores.")
    if not (0 <= target_idx < arr.size):
        raise ValueError(f"target_idx must satisfy 0 <= target_idx < {arr.size} (got {target_idx}).")

    log_probs = arr - float(special.logsumexp(arr))
    probs = np.exp(log_probs)
    loss_nats = float(-log_probs[target_idx])
    perplexity = float(np.exp(loss_nats))
    entropy_bits = shannon_entropy(probs, base=2.0)
    return {
        "target_prob": float(probs[target_idx]),
        "cross_entropy_nats": loss_nats,
        "perplexity": perplexity,
        "predictive_entropy_bits": entropy_bits,
    }


def build_distributions_and_ci_figure(
    seed: int = 42,
    dpi: int = 120,
) -> tuple[Figure, tuple[Axes, Axes], dict[str, float]]:
    """Build a 1x2 figure: Gamma vs Normal tail-latency fit + Normal/Student-t/Bootstrap CI comparison."""
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)
    latencies_ms = rng.gamma(shape=2.6, scale=42.0, size=600)
    lat_profile = fit_gamma_latency_profile(latencies_ms)

    # Small skewed LLM evaluation latency slice (n = 12) where Student-t & Bootstrap differ visibly from z-CI
    small_sample = rng.gamma(shape=2.2, scale=55.0, size=12)
    ci_cmp = compare_confidence_intervals(small_sample, confidence=0.95, n_resamples=2000, seed=seed)

    fig, (ax_lat, ax_ci) = plt.subplots(1, 2, figsize=(12.2, 4.9), dpi=dpi)

    # Panel 1: Empirical right-skewed latency + Gamma PDF vs Normal PDF
    x_grid = np.linspace(-60.0, float(np.max(latencies_ms)) * 1.05, 400)
    gamma_pdf = stats.gamma.pdf(np.maximum(x_grid, 0.0), a=lat_profile["gamma_shape"], loc=0.0, scale=lat_profile["gamma_scale"])
    gamma_pdf = np.where(x_grid >= 0.0, gamma_pdf, 0.0)
    norm_pdf = stats.norm.pdf(x_grid, loc=lat_profile["normal_mean"], scale=lat_profile["normal_std"])

    ax_lat.hist(latencies_ms, bins=34, density=True, color=OKABE_SKY, alpha=0.62, edgecolor="white", label="Observed Latency (n=600)")
    ax_lat.plot(x_grid, gamma_pdf, color=OKABE_BLUE, linewidth=2.3, label=f"Gamma Fit (p99={lat_profile['gamma_p99']:.0f} ms)")
    ax_lat.plot(
        x_grid,
        norm_pdf,
        color=OKABE_ORANGE,
        linestyle="--",
        linewidth=2.0,
        label=f"Normal Fit (p99={lat_profile['normal_p99']:.0f} ms, <0 mass={lat_profile['normal_neg_mass']*100:.1f}%)",
    )
    ax_lat.axvline(lat_profile["empirical_p50"], color=DARK_SLATE, linestyle=":", linewidth=1.6, label=f"Empirical p50={lat_profile['empirical_p50']:.0f} ms")
    ax_lat.axvline(lat_profile["empirical_p95"], color=OKABE_GREEN, linestyle="-.", linewidth=1.8, label=f"Empirical p95={lat_profile['empirical_p95']:.0f} ms")
    ax_lat.axvline(lat_profile["empirical_p99"], color=OKABE_GOLD, linestyle="-", linewidth=1.8, label=f"Empirical p99={lat_profile['empirical_p99']:.0f} ms")
    ax_lat.set_title("1. LLM API Tail Latency: Gamma Fit vs Misleading Normal")
    ax_lat.set_xlabel("Response Latency (ms)")
    ax_lat.set_ylabel("Probability Density")
    ax_lat.legend(frameon=False, fontsize=7.8, loc="upper right")

    # Panel 2: 95% Confidence Intervals on small skewed sample (n=12)
    methods = ["Normal z-CI\n(Assumes Large n)", "Student-t CI\n(df = 11)", "Bootstrap CI\n(2000 Resamples)"]
    intervals = [
        ci_cmp["normal_ci"],
        ci_cmp["student_t_ci"],
        ci_cmp["bootstrap_ci"],
    ]
    colors = [OKABE_ORANGE, OKABE_BLUE, OKABE_GREEN]
    y_pos = np.arange(len(methods))
    mean_pt = float(ci_cmp["mean"])

    for idx, (ci_bounds, color) in enumerate(zip(intervals, colors, strict=True)):
        low, high = ci_bounds  # type: ignore[misc]
        width = high - low
        ax_ci.plot([low, high], [y_pos[idx], y_pos[idx]], color=color, linewidth=4.2, solid_capstyle="round")
        ax_ci.scatter([low, high], [y_pos[idx], y_pos[idx]], color=color, s=48, zorder=5)
        ax_ci.scatter([mean_pt], [y_pos[idx]], color=DARK_SLATE, s=55, marker="D", zorder=6)
        ax_ci.text(high + 4.0, y_pos[idx], f"[{low:.1f}, {high:.1f}] (w={width:.1f})", va="center", fontsize=8.3, color=DARK_SLATE)

    ax_ci.axvline(mean_pt, color=DARK_SLATE, linestyle=":", linewidth=1.4, alpha=0.8, label=f"Sample Mean = {mean_pt:.1f} ms")
    ax_ci.set_yticks(y_pos)
    ax_ci.set_yticklabels(methods, fontsize=8.8)
    ax_ci.set_xlim(min(b[0] for b in intervals) - 18.0, max(b[1] for b in intervals) + 95.0)  # type: ignore[index]
    ax_ci.set_ylim(-0.6, 2.6)
    ax_ci.set_title("2. 95% Mean Confidence Intervals on Small Sample (n = 12)")
    ax_ci.set_xlabel("Estimated Mean Latency (ms)")
    ax_ci.legend(frameon=False, fontsize=8.5, loc="lower right")

    for ax in (ax_lat, ax_ci):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.25, linestyle="--")

    fig.tight_layout()
    summary = {
        "empirical_p99": round(lat_profile["empirical_p99"], 2),
        "gamma_p99": round(lat_profile["gamma_p99"], 2),
        "normal_p99": round(lat_profile["normal_p99"], 2),
        "normal_neg_mass": round(lat_profile["normal_neg_mass"], 4),
        "student_t_width": round(ci_cmp["student_t_ci"][1] - ci_cmp["student_t_ci"][0], 2),  # type: ignore[index]
        "normal_ci_width": round(ci_cmp["normal_ci"][1] - ci_cmp["normal_ci"][0], 2),  # type: ignore[index]
    }
    return fig, (ax_lat, ax_ci), summary


def build_info_theory_and_bayes_figure(dpi: int = 120) -> tuple[Figure, tuple[Axes, Axes], dict[str, float]]:
    """Build a 1x2 figure: Bernoulli MLE vs Beta-Binomial MAP shrinkage + LLM Cross-Entropy & KL Asymmetry."""
    import matplotlib.pyplot as plt

    # Panel 1 data: true success probability = 0.72, observing small-to-large sample sizes
    sample_sizes = np.array([2, 4, 8, 16, 32, 64, 128, 256])
    observed_k = np.array([2, 3, 6, 12, 23, 46, 92, 184])
    mle_curve = []
    map_curve = []
    for k, n in zip(observed_k, sample_sizes, strict=True):
        res = beta_binomial_mle_map(int(k), int(n), alpha_prior=3.0, beta_prior=3.0)
        mle_curve.append(res["mle"])
        map_curve.append(res["map"])

    # Panel 2 data: LLM next-token true distribution P vs shifted model Q
    tokens = ["الرياض", "جدة", "الدمام", "مكة", "أبها"]
    p_true = np.array([0.55, 0.25, 0.12, 0.05, 0.03], dtype=np.float64)
    q_model = np.array([0.30, 0.30, 0.20, 0.12, 0.08], dtype=np.float64)
    h_p = shannon_entropy(p_true, base=2.0)
    h_pq = cross_entropy(p_true, q_model, base=2.0)
    kl_pq = kl_divergence(p_true, q_model, base=2.0)
    kl_qp = kl_divergence(q_model, p_true, base=2.0)

    fig, (ax_map, ax_kl) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=dpi)

    # Panel 1: MLE vs MAP shrinkage
    ax_map.plot(sample_sizes, mle_curve, marker="o", color=OKABE_ORANGE, linewidth=2.0, label="Bernoulli MLE (k / n)")
    ax_map.plot(sample_sizes, map_curve, marker="s", color=OKABE_BLUE, linewidth=2.2, label="Beta(3, 3) MAP Shrinkage")
    ax_map.axhline(0.72, color=OKABE_GREEN, linestyle="--", linewidth=1.7, label="True Rate theta = 0.72")
    ax_map.set_xscale("log", base=2)
    ax_map.set_ylim(0.45, 1.06)
    ax_map.set_title("1. Small-Sample MLE Overfitting vs MAP Regularization")
    ax_map.set_xlabel("Number of Trials n (Log2 Scale)")
    ax_map.set_ylabel("Estimated Success Rate")
    ax_map.legend(frameon=False, fontsize=8.5, loc="upper right")

    # Panel 2: Entropy, Cross-Entropy, and KL Asymmetry bar summary
    metric_labels = ["H(P)\nEntropy", "H(P, Q)\nCross-Ent.", "D_KL(P || Q)\nForward KL", "D_KL(Q || P)\nReverse KL"]
    metric_vals = [h_p, h_pq, kl_pq, kl_qp]
    bar_colors = [OKABE_BLUE, OKABE_GOLD, OKABE_GREEN, OKABE_ORANGE]
    bars = ax_kl.bar(metric_labels, metric_vals, color=bar_colors, width=0.58)
    ax_kl.set_ylim(0.0, max(metric_vals) * 1.28)
    for bar, val in zip(bars, metric_vals, strict=True):
        ax_kl.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.04,
            f"{val:.3f} bits",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=DARK_SLATE,
        )
    ax_kl.set_title(f"2. Info Theory on {len(tokens)} Candidate Tokens: H(P,Q) = H(P) + D_KL")
    ax_kl.set_ylabel("Information (Bits)")

    for ax in (ax_map, ax_kl):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.25, linestyle="--")

    fig.tight_layout()
    summary = {
        "entropy_bits": round(h_p, 4),
        "cross_entropy_bits": round(h_pq, 4),
        "kl_pq_bits": round(kl_pq, 4),
        "kl_qp_bits": round(kl_qp, 4),
    }
    return fig, (ax_map, ax_kl), summary


def save_prob_info_figure(output_path: Path, dpi: int = 120) -> Path:
    """Render and save the tail-latency + confidence intervals figure using headless Agg backend."""
    _ensure_headless_backend()
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, _axes, _summary = build_distributions_and_ci_figure(seed=42, dpi=dpi)
    try:
        fig.savefig(output_path, format="png", dpi=dpi)
    finally:
        plt.close(fig)

    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError(f"Failed to write PNG chart to {output_path}")
    return output_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Probability, Statistics & Information Theory diagnostics and optionally export PNG via --out."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional PNG output path (writes to an ephemeral temp directory if omitted).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=120,
        help="PNG resolution in dots per inch (default: 120).",
    )
    return parser.parse_args(argv)


def run_prob_info_cli(output_path: Path | None = None, dpi: int = 120) -> int:
    """CLI runner leaving zero stray PNG files when --out is omitted."""
    post = bayes_posterior_update(prior=0.01, sensitivity=0.95, false_positive_rate=0.05)
    llm_stats = llm_next_token_loss_and_perplexity([3.2, 1.4, 0.5, -0.8], target_idx=0)
    if output_path is None:
        with tempfile.TemporaryDirectory(prefix="sdc-prob-") as tmp_dir:
            temp_target = Path(tmp_dir) / "prob_tail_ci.png"
            save_prob_info_figure(temp_target, dpi=dpi)
            size_bytes = temp_target.stat().st_size
            print(
                f"Bayes posterior={post:.4f} | Next-token CE={llm_stats['cross_entropy_nats']:.4f} nats "
                f"(PPL={llm_stats['perplexity']:.2f})"
            )
            print(f"Rendered headless Probability & CI chart ({size_bytes} bytes, cleaned up temp dir).")
    else:
        saved = save_prob_info_figure(output_path, dpi=dpi)
        print(
            f"Bayes posterior={post:.4f} | Next-token CE={llm_stats['cross_entropy_nats']:.4f} nats "
            f"(PPL={llm_stats['perplexity']:.2f})"
        )
        print(f"Saved Probability & CI PNG ({saved.stat().st_size} bytes) to: {saved.name}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    return run_prob_info_cli(output_path=args.out, dpi=args.dpi)


if __name__ == "__main__":
    sys.exit(main())
