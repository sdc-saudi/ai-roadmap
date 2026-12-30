#!/usr/bin/env python3
"""Station 20: Deterministic Multi-Seed PyTorch Ablation Harness & Exact Student-t Inference.

Demonstrates genuine, reproducible deep learning research methodology:
1. Strict PyTorch Determinism (`torch.manual_seed`, `torch.use_deterministic_algorithms(True)`)
   verified by bitwise-identical repeated runs (`max_abs_diff == 0.0`).
2. Controlled 5-Seed PyTorch Ablation (`d=32`, 8-layer deep network) on a nonlinear multi-class
   classification task isolating two real design axes:
   - Architecture: Plain unnormalized deep MLP vs. Pre-Norm Residual + `nn.RMSNorm`.
   - Optimization Schedule: Constant LR vs. Linear Warmup + Cosine Annealing LR.
3. Exact Small-Sample Statistical Inference (`scipy.stats`):
   - Exact Student-t 95% CI using `scipy.stats.t.ppf(0.975, df=n-1)` (`t=2.7764` for `n=5`)
     quantitatively proving naive `z=1.96` understates CI width by 29.41%.
   - Paired two-sided Student-t test (`scipy.stats.ttest_rel`) + paired 95% CI + Cohen's d_z.
4. Structured Pydantic v2 JSON experiment manifest + 3-panel diagnostic Matplotlib figure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import matplotlib
import numpy as np
import scipy
import scipy.stats as stats
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

torch.set_num_threads(1)


class AblationRunConfig(BaseModel):
    """Immutable experiment configuration with deterministic SHA-256 hash."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    use_prenorm_residual: bool
    use_cosine_warmup: bool
    d_in: int = 8
    hidden_dim: int = 32
    depth: int = 12
    num_classes: int = 4
    n_train: int = 384
    n_val: int = 192
    epochs: int = 20
    lr: float = 0.025
    warmup_epochs: int = 4
    seeds: tuple[int, ...] = (11, 22, 33, 44, 55)

    def config_hash(self) -> str:
        canonical = json.dumps(self.model_dump(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class VariantSummary(BaseModel):
    """Aggregated multi-seed metrics with exact Student-t 95% CI vs naive normal z=1.96 CI."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    config_hash: str
    use_prenorm_residual: bool
    use_cosine_warmup: bool
    seeds: list[int]
    final_val_accuracies: list[float]
    epoch_val_curves: list[list[float]]
    mean_acc: float
    std_acc: float
    t_critical_95: float
    ci95_student_t: float
    ci95_wrong_z196: float
    z_ci_understatement_pct: float


class PairedComparisonResult(BaseModel):
    """Exact paired two-sided Student-t test and Cohen's d_z across matched random seeds."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    baseline_name: str
    candidate_name: str
    n_seeds: int
    df: int
    paired_diffs: list[float]
    mean_lift: float
    std_diff: float
    t_statistic: float
    p_value_two_sided: float
    t_critical_95: float
    paired_ci95_halfwidth: float
    paired_ci95_low: float
    paired_ci95_high: float
    cohens_dz: float
    significant_at_005: bool


class ReproducibleAblationReport(BaseModel):
    """Full Pydantic v2 reproducible experiment manifest for Station 20."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    torch_version: str
    scipy_version: str
    numpy_version: str
    deterministic_algorithms_enabled: bool
    bitwise_repeat_acc_diff: float
    bitwise_repeat_logit_max_diff: float
    variants: list[VariantSummary]
    arch_comparison: PairedComparisonResult
    schedule_comparison: PairedComparisonResult
    full_vs_baseline_comparison: PairedComparisonResult


class DeepAblationBlock(nn.Module):
    """Configurable deep block toggling Pre-Norm RMSNorm + Residual vs plain linear-SiLU."""

    def __init__(self, hidden_dim: int, use_prenorm_residual: bool) -> None:
        super().__init__()
        self.use_prenorm_residual = use_prenorm_residual
        self.norm = nn.RMSNorm(hidden_dim) if use_prenorm_residual else nn.Identity()
        self.fc = nn.Linear(hidden_dim, hidden_dim)
        if not use_prenorm_residual:
            nn.init.xavier_uniform_(self.fc.weight, gain=0.8)
            nn.init.zeros_(self.fc.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc(self.norm(x)))
        if self.use_prenorm_residual:
            return x + 0.35 * h
        return h


class DeepAblationNet(nn.Module):
    """Compact deep classifier (d=32, depth=8) for fast CPU/GPU controlled ablations."""

    def __init__(
        self,
        d_in: int,
        hidden_dim: int,
        depth: int,
        num_classes: int,
        use_prenorm_residual: bool,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(d_in, hidden_dim)
        self.blocks = nn.ModuleList(
            [DeepAblationBlock(hidden_dim, use_prenorm_residual) for _ in range(depth)]
        )
        self.final_norm = nn.RMSNorm(hidden_dim) if use_prenorm_residual else nn.Identity()
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.in_proj(x))
        for block in self.blocks:
            h = block(h)
        return self.head(self.final_norm(h))


def set_deterministic_seed(seed: int) -> None:
    """Lock Python, NumPy, and PyTorch RNGs and enable deterministic PyTorch algorithms."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)


def make_nonlinear_dataset(
    cfg: AblationRunConfig,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate a deterministic nonlinear 4-class spiral-cluster dataset for a given split seed."""
    rng = np.random.default_rng(seed + 1000)
    n_total = cfg.n_train + cfg.n_val
    y = rng.integers(0, cfg.num_classes, size=n_total, dtype=np.int64)
    x = rng.normal(0.0, 0.35, size=(n_total, cfg.d_in)).astype(np.float32)

    # Nonlinear curved class manifolds in the first 4 dimensions + mild noise in remaining dims
    t = rng.uniform(0.25, 1.45, size=n_total).astype(np.float32)
    base_angle = y.astype(np.float32) * (0.5 * np.pi) + 1.15 * t
    x[:, 0] = t * np.cos(base_angle) + rng.normal(0.0, 0.18, size=n_total).astype(np.float32)
    x[:, 1] = t * np.sin(base_angle) + rng.normal(0.0, 0.18, size=n_total).astype(np.float32)
    x[:, 2] = np.sin(2.0 * base_angle) * 0.7 + rng.normal(0.0, 0.25, size=n_total).astype(np.float32)
    x[:, 3] = np.cos(2.0 * base_angle) * 0.7 + rng.normal(0.0, 0.25, size=n_total).astype(np.float32)

    x_tr = torch.from_numpy(x[: cfg.n_train]).to(device)
    y_tr = torch.from_numpy(y[: cfg.n_train]).to(device)
    x_va = torch.from_numpy(x[cfg.n_train :]).to(device)
    y_va = torch.from_numpy(y[cfg.n_train :]).to(device)
    return x_tr, y_tr, x_va, y_va


def _lr_multiplier(epoch: int, total_epochs: int, warmup_epochs: int, use_cosine: bool) -> float:
    if not use_cosine:
        return 1.0
    if epoch < warmup_epochs:
        return float(epoch + 1) / float(max(1, warmup_epochs))
    progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
    return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * progress))


def train_single_seed(
    cfg: AblationRunConfig,
    seed: int,
    device: torch.device,
) -> tuple[float, list[float], torch.Tensor]:
    """Train one deterministic PyTorch run and return (final_val_acc, val_curve, val_logits)."""
    set_deterministic_seed(seed)
    x_tr, y_tr, x_va, y_va = make_nonlinear_dataset(cfg, seed=seed, device=device)

    model = DeepAblationNet(
        d_in=cfg.d_in,
        hidden_dim=cfg.hidden_dim,
        depth=cfg.depth,
        num_classes=cfg.num_classes,
        use_prenorm_residual=cfg.use_prenorm_residual,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-2)

    val_curve: list[float] = []
    for epoch in range(cfg.epochs):
        mult = _lr_multiplier(epoch, cfg.epochs, cfg.warmup_epochs, cfg.use_cosine_warmup)
        for group in optimizer.param_groups:
            group["lr"] = cfg.lr * mult

        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x_tr), y_tr)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(x_va)
            val_acc = float((val_logits.argmax(dim=-1) == y_va).float().mean().item())
            val_curve.append(round(val_acc, 5))

    return val_curve[-1], val_curve, val_logits.detach().cpu()


def summarize_variant(
    cfg: AblationRunConfig,
    device: torch.device,
) -> VariantSummary:
    """Execute all seeds for a single ablation variant and compute exact Student-t 95% CI."""
    final_accs: list[float] = []
    curves: list[list[float]] = []
    for seed in cfg.seeds:
        acc, curve, _ = train_single_seed(cfg, seed=seed, device=device)
        final_accs.append(acc)
        curves.append(curve)

    arr = np.asarray(final_accs, dtype=np.float64)
    n = len(arr)
    mean_acc = float(np.mean(arr))
    std_acc = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = std_acc / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    ci_t = t_crit * se
    ci_z = 1.96 * se
    understatement_pct = (1.0 - 1.96 / t_crit) * 100.0

    return VariantSummary(
        name=cfg.name,
        config_hash=cfg.config_hash(),
        use_prenorm_residual=cfg.use_prenorm_residual,
        use_cosine_warmup=cfg.use_cosine_warmup,
        seeds=list(cfg.seeds),
        final_val_accuracies=[round(v, 5) for v in final_accs],
        epoch_val_curves=curves,
        mean_acc=round(mean_acc, 5),
        std_acc=round(std_acc, 5),
        t_critical_95=round(t_crit, 4),
        ci95_student_t=round(ci_t, 5),
        ci95_wrong_z196=round(ci_z, 5),
        z_ci_understatement_pct=round(understatement_pct, 2),
    )


def compute_paired_student_t(
    baseline: VariantSummary,
    candidate: VariantSummary,
) -> PairedComparisonResult:
    """Run exact paired two-sided Student-t test and Cohen's d_z across matched seeds."""
    a = np.asarray(baseline.final_val_accuracies, dtype=np.float64)
    b = np.asarray(candidate.final_val_accuracies, dtype=np.float64)
    if len(a) != len(b) or len(a) < 2:
        raise ValueError("Paired comparison requires equal-length seed arrays with n >= 2")

    diffs = b - a
    n = len(diffs)
    df = n - 1
    mean_lift = float(np.mean(diffs))
    std_diff = float(np.std(diffs, ddof=1))
    t_crit = float(stats.t.ppf(0.975, df=df))
    halfwidth = t_crit * (std_diff / math.sqrt(n))

    ttest = stats.ttest_rel(b, a, alternative="two-sided")
    t_stat = float(ttest.statistic)
    p_val = float(ttest.pvalue)
    cohens_dz = mean_lift / std_diff if std_diff > 1e-12 else 0.0

    return PairedComparisonResult(
        baseline_name=baseline.name,
        candidate_name=candidate.name,
        n_seeds=n,
        df=df,
        paired_diffs=[round(float(d), 5) for d in diffs],
        mean_lift=round(mean_lift, 5),
        std_diff=round(std_diff, 5),
        t_statistic=round(t_stat, 4),
        p_value_two_sided=round(p_val, 6),
        t_critical_95=round(t_crit, 4),
        paired_ci95_halfwidth=round(halfwidth, 5),
        paired_ci95_low=round(mean_lift - halfwidth, 5),
        paired_ci95_high=round(mean_lift + halfwidth, 5),
        cohens_dz=round(cohens_dz, 4),
        significant_at_005=bool(p_val < 0.05),
    )


def run_reproducible_ablation_lab(
    seeds: tuple[int, ...] = (11, 22, 33, 44, 55),
    device: torch.device | None = None,
) -> ReproducibleAblationReport:
    """Run full 5-seed controlled PyTorch ablation + bitwise determinism verification."""
    dev = device or torch.device("cpu")

    baseline_cfg = AblationRunConfig(
        name="baseline_plain_mlp_const_lr",
        use_prenorm_residual=False,
        use_cosine_warmup=False,
        seeds=seeds,
    )
    arch_cfg = AblationRunConfig(
        name="prenorm_res_rmsnorm_const_lr",
        use_prenorm_residual=True,
        use_cosine_warmup=False,
        seeds=seeds,
    )
    full_cfg = AblationRunConfig(
        name="prenorm_res_rmsnorm_cosine_warmup",
        use_prenorm_residual=True,
        use_cosine_warmup=True,
        seeds=seeds,
    )

    # 1. Bitwise Determinism Verification: two independent runs with identical config + seed
    acc_1, _, logits_1 = train_single_seed(full_cfg, seed=seeds[0], device=dev)
    acc_2, _, logits_2 = train_single_seed(full_cfg, seed=seeds[0], device=dev)
    repeat_acc_diff = abs(acc_1 - acc_2)
    repeat_logit_diff = float((logits_1 - logits_2).abs().max().item())

    # 2. Controlled 5-Seed Ablation Sweep
    v_base = summarize_variant(baseline_cfg, device=dev)
    v_arch = summarize_variant(arch_cfg, device=dev)
    v_full = summarize_variant(full_cfg, device=dev)

    # 3. Exact Paired Student-t Comparisons
    cmp_arch = compute_paired_student_t(v_base, v_arch)
    cmp_sched = compute_paired_student_t(v_arch, v_full)
    cmp_full = compute_paired_student_t(v_base, v_full)

    return ReproducibleAblationReport(
        torch_version=torch.__version__,
        scipy_version=scipy.__version__,
        numpy_version=np.__version__,
        deterministic_algorithms_enabled=torch.are_deterministic_algorithms_enabled(),
        bitwise_repeat_acc_diff=repeat_acc_diff,
        bitwise_repeat_logit_max_diff=repeat_logit_diff,
        variants=[v_base, v_arch, v_full],
        arch_comparison=cmp_arch,
        schedule_comparison=cmp_sched,
        full_vs_baseline_comparison=cmp_full,
    )


def plot_reproducible_ablation(
    report: ReproducibleAblationReport,
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Render 3-panel diagnostic figure: 5-seed strip, Student-t vs z=1.96 CI, and seed-band curves."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=130)
    labels = ["Plain MLP\n(Const LR)", "+PreNorm Res\n(Const LR)", "+PreNorm Res\n+Cosine Warmup"]
    colors = ["#c0392b", "#2980b9", "#1e8449"]

    # Panel 1: 5-Seed Ablation Strip Plot + Exact Student-t 95% CI
    ax0 = axes[0]
    x_pos = np.arange(len(report.variants))
    for i, var in enumerate(report.variants):
        jitter = np.linspace(-0.10, 0.10, len(var.final_val_accuracies))
        ax0.scatter(
            np.full(len(var.final_val_accuracies), i) + jitter,
            var.final_val_accuracies,
            color=colors[i],
            alpha=0.85,
            s=42,
            zorder=3,
        )
        ax0.errorbar(
            i,
            var.mean_acc,
            yerr=var.ci95_student_t,
            fmt="D",
            color="#111111",
            ecolor=colors[i],
            elinewidth=2.2,
            capsize=6,
            markersize=6,
            zorder=4,
        )
    ax0.set_xticks(x_pos)
    ax0.set_xticklabels(labels, fontsize=9)
    ax0.set_ylabel("Validation Accuracy")
    ax0.set_title("1. 5-Seed PyTorch Ablation\n(Exact Student-t 95% CI)")
    ax0.set_ylim(0.20, 1.02)
    ax0.grid(axis="y", alpha=0.3)

    # Panel 2: Exact Student-t (t=2.776) vs Wrong Normal z=1.96 CI Width Comparison
    ax1 = axes[1]
    t_widths = [v.ci95_student_t for v in report.variants]
    z_widths = [v.ci95_wrong_z196 for v in report.variants]
    width = 0.34
    ax1.bar(x_pos - width / 2, t_widths, width, label="Exact Student-t (df=4, t=2.776)", color="#1f618d")
    ax1.bar(x_pos + width / 2, z_widths, width, label="Wrong Normal z=1.96 (-29.4%)", color="#d35400", alpha=0.85)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(["Baseline", "+PreNorm", "+Cosine"], fontsize=9)
    ax1.set_ylabel("95% CI Half-Width (Accuracy)")
    ax1.set_title("2. Student-t vs Naive z=1.96\n(29.4% CI Understatement)")
    ax1.legend(fontsize=8, loc="upper right")
    ax1.grid(axis="y", alpha=0.3)

    # Panel 3: Multi-Seed Training Curves (Mean ± Std Band across 5 Seeds)
    ax2 = axes[2]
    for i, var in enumerate(report.variants):
        mat = np.asarray(var.epoch_val_curves, dtype=np.float64)
        epochs = np.arange(1, mat.shape[1] + 1)
        mean_curve = mat.mean(axis=0)
        std_curve = mat.std(axis=0, ddof=1)
        short_label = labels[i].replace("\n", " ")
        ax2.plot(epochs, mean_curve, color=colors[i], linewidth=2.0, label=short_label)
        ax2.fill_between(
            epochs,
            np.clip(mean_curve - std_curve, 0.0, 1.0),
            np.clip(mean_curve + std_curve, 0.0, 1.0),
            color=colors[i],
            alpha=0.16,
        )
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation Accuracy")
    ax2.set_title("3. 5-Seed Learning Curves\n(Mean ± 1 Std Band)")
    ax2.set_ylim(0.20, 1.02)
    ax2.legend(fontsize=8, loc="lower right")
    ax2.grid(alpha=0.3)

    fig.suptitle(
        f"Station 20 Reproducible Research Harness | Bitwise Repeat Diff = {report.bitwise_repeat_logit_max_diff:.1e} | "
        f"Paired Lift = +{report.full_vs_baseline_comparison.mean_lift:.3f} "
        f"(p={report.full_vs_baseline_comparison.p_value_two_sided:.4g}, d_z={report.full_vs_baseline_comparison.cohens_dz:.2f})",
        fontsize=10.5,
        fontweight="bold",
    )
    fig.tight_layout()
    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, format="png", dpi=130)
    return fig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Station 20: Deterministic 5-Seed PyTorch Ablation & Exact Student-t Inference"
    )
    parser.add_argument("--out", type=str, default="", help="Optional PNG path for diagnostic figure.")
    parser.add_argument(
        "--manifest-json",
        type=str,
        default="",
        help="Optional path to export the structured Pydantic v2 experiment manifest JSON.",
    )
    args = parser.parse_args(argv)

    report = run_reproducible_ablation_lab(device=torch.device("cpu"))
    print(
        f"Bitwise Determinism Check: acc_diff={report.bitwise_repeat_acc_diff:.1e} | "
        f"logit_max_diff={report.bitwise_repeat_logit_max_diff:.1e} | "
        f"deterministic_ops={report.deterministic_algorithms_enabled}"
    )
    for var in report.variants:
        print(
            f"- {var.name:<35} [{var.config_hash}]: "
            f"mean={var.mean_acc:.4f} ± {var.std_acc:.4f} | "
            f"t-CI95=±{var.ci95_student_t:.4f} (z1.96=±{var.ci95_wrong_z196:.4f}, -{var.z_ci_understatement_pct:.2f}%)"
        )
    cmp_full = report.full_vs_baseline_comparison
    print(
        f"Paired Student-t (Full vs Baseline, df={cmp_full.df}): "
        f"lift=+{cmp_full.mean_lift:.4f}, 95% CI=[{cmp_full.paired_ci95_low:.4f}, {cmp_full.paired_ci95_high:.4f}], "
        f"t={cmp_full.t_statistic:.3f}, p={cmp_full.p_value_two_sided:.6f}, Cohen's d_z={cmp_full.cohens_dz:.2f}"
    )

    if args.manifest_json:
        mpath = Path(args.manifest_json)
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        print(f"Exported manifest JSON -> {mpath}")

    if args.out:
        fig = plot_reproducible_ablation(report, out_path=args.out)
        plt.close(fig)
        print(f"Saved diagnostic plot -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
