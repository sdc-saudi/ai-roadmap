#!/usr/bin/env python3
"""Station 14b: Real PyTorch Post-Training Alignment (SFT Masking, DPO, GRPO) & Knowledge Distillation Lab.

Demonstrates:
1. SFT Prompt-Token Loss Masking (ignore_index=-100): proves prompt-token gradient contribution
   is strictly 0.0 while training exclusively on completion tokens.
2. Direct Preference Optimization (DPO): exact loss on compact PyTorch policy vs frozen reference
   model, verifying step-0 loss == ln(2), zero reference drift, and clean implicit reward margin lift.
3. Group Relative Policy Optimization (GRPO): critic-free group-relative advantage (zero-mean /
   unit-std), clipped importance ratio, and non-negative Schulman k3 KL penalty to pi_ref, proving
   verifiable reward lift without any critic/value network.
4. Temperature-Scaled Logit + Intermediate Feature Knowledge Distillation: compact Student + KD
   outperforms identical Student trained from scratch while using far fewer parameters than Teacher.
"""

from __future__ import annotations

import argparse
import copy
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


class PostTrainingKDConfig(BaseModel):
    """Configuration for Station 14b Post-Training & Distillation lab."""

    model_config = ConfigDict(frozen=True)

    vocab_size: int = Field(default=24, ge=12)
    d_model: int = Field(default=32, ge=16)
    prompt_len: int = Field(default=4, ge=2)
    completion_len: int = Field(default=4, ge=2)
    dpo_beta: float = Field(default=0.25, gt=0.0)
    dpo_steps: int = Field(default=40, ge=10)
    grpo_group_size: int = Field(default=8, ge=4)
    grpo_clip_eps: float = Field(default=0.2, gt=0.0, lt=1.0)
    grpo_kl_beta: float = Field(default=0.04, ge=0.0)
    grpo_steps: int = Field(default=35, ge=10)
    kd_temperature: float = Field(default=3.0, gt=0.0)
    kd_alpha: float = Field(default=0.7, gt=0.0, lt=1.0)
    kd_feature_gamma: float = Field(default=0.35, ge=0.0)
    seed: int = Field(default=42)


class SftMaskingMetrics(BaseModel):
    """Quantitative proof of SFT prompt-token masking with ignore_index=-100."""

    model_config = ConfigDict(frozen=True)

    prompt_max_grad_abs: float
    completion_max_grad_abs: float
    initial_completion_nll: float
    final_completion_nll: float
    nll_reduction_pct: float


class DpoMetrics(BaseModel):
    """Direct Preference Optimization training and implicit reward margin telemetry."""

    model_config = ConfigDict(frozen=True)

    beta: float
    step0_loss: float
    final_loss: float
    step0_reward_margin: float
    final_reward_margin: float
    preference_accuracy: float
    ref_weight_drift: float
    loss_curve: list[float]
    margin_curve: list[float]


class GrpoMetrics(BaseModel):
    """Critic-free Group Relative Policy Optimization telemetry."""

    model_config = ConfigDict(frozen=True)

    group_size: int
    clip_eps: float
    kl_beta: float
    max_abs_adv_mean: float
    mean_adv_std: float
    initial_mean_reward: float
    final_mean_reward: float
    final_kl_to_ref: float
    reward_curve: list[float]


class KnowledgeDistillationMetrics(BaseModel):
    """Teacher vs Scratch Student vs Distilled Student (logit + feature KD) metrics."""

    model_config = ConfigDict(frozen=True)

    temperature: float
    alpha: float
    feature_gamma: float
    teacher_params: int
    student_params: int
    compression_ratio: float
    teacher_val_acc: float
    scratch_student_val_acc: float
    distilled_student_val_acc: float
    kd_acc_gain_pp: float


class PostTrainingKDReport(BaseModel):
    """Complete structured report for Station 14b."""

    model_config = ConfigDict(frozen=True)

    device: str
    sft: SftMaskingMetrics
    dpo: DpoMetrics
    grpo: GrpoMetrics
    kd: KnowledgeDistillationMetrics


class CompactCausalPolicy(nn.Module):
    """Compact autoregressive GRU sequence policy for SFT, DPO, and GRPO mechanics."""

    def __init__(self, vocab_size: int, d_model: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.emb = nn.Embedding(vocab_size, d_model)
        self.gru = nn.GRU(d_model, d_model, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(self.emb(input_ids))
        return self.lm_head(self.norm(h))


def sequence_completion_logprobs(
    model: CompactCausalPolicy,
    seq_ids: torch.Tensor,
    prompt_len: int,
) -> torch.Tensor:
    """Compute exact sum of log p(y_t | x, y_{<t}) strictly over completion tokens."""
    # Next-token shift: logits[:, :-1] predict seq_ids[:, 1:]
    logits = model(seq_ids[:, :-1])
    targets = seq_ids[:, 1:]
    log_probs = F.log_softmax(logits, dim=-1)
    token_lp = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    # Completion tokens start at index prompt_len in seq_ids -> index prompt_len - 1 in targets
    completion_lp = token_lp[:, prompt_len - 1 :]
    return completion_lp.sum(dim=-1)


def dpo_loss_and_margins(
    policy_chosen_lp: torch.Tensor,
    policy_rejected_lp: torch.Tensor,
    ref_chosen_lp: torch.Tensor,
    ref_rejected_lp: torch.Tensor,
    beta: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact DPO loss: -E[log sigmoid(beta * ((pi_w - ref_w) - (pi_l - ref_l)))]."""
    chosen_rewards = beta * (policy_chosen_lp - ref_chosen_lp)
    rejected_rewards = beta * (policy_rejected_lp - ref_rejected_lp)
    margin = chosen_rewards - rejected_rewards
    loss = -F.logsigmoid(margin).mean()
    return loss, margin, (margin > 0.0).float().mean()


def compute_group_relative_advantages(rewards: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """GRPO critic-free group normalization: A_i = (r_i - mean(r)) / (std(r) + eps) per prompt group."""
    mean = rewards.mean(dim=-1, keepdim=True)
    std = rewards.std(dim=-1, unbiased=False, keepdim=True)
    return (rewards - mean) / (std + eps)


def _make_alignment_sequences(
    cfg: PostTrainingKDConfig,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create deterministic (prompt, chosen_completion, rejected_completion) token sequences.

    Rule: prompt tokens live in [0, 11]; preferred completion tokens equal (prompt_token + 12)
    which maps cleanly into [12, 23]; rejected completion shifts by +3 mod 12 in [12, 23].
    """
    gen = torch.Generator().manual_seed(cfg.seed)
    n_pairs = 48
    half_v = cfg.vocab_size // 2
    prompts = torch.randint(0, half_v, (n_pairs, cfg.prompt_len), generator=gen)
    # Build completion of length completion_len cycling over prompt tokens
    idx = torch.arange(cfg.completion_len) % cfg.prompt_len
    chosen_comp = (prompts[:, idx] + half_v) % cfg.vocab_size
    rejected_comp = (((prompts[:, idx] + 3) % half_v) + half_v) % cfg.vocab_size
    chosen_seq = torch.cat([prompts, chosen_comp], dim=1).to(device)
    rejected_seq = torch.cat([prompts, rejected_comp], dim=1).to(device)
    return prompts.to(device), chosen_seq, rejected_seq


def run_sft_prompt_masking_demo(
    cfg: PostTrainingKDConfig,
    chosen_seq: torch.Tensor,
    device: torch.device,
) -> tuple[CompactCausalPolicy, SftMaskingMetrics]:
    """Train SFT policy with ignore_index=-100 on prompt tokens and verify zero prompt gradient."""
    _seed_everything(cfg.seed)
    model = CompactCausalPolicy(cfg.vocab_size, cfg.d_model).to(device)

    inputs = chosen_seq[:, :-1]
    targets = chosen_seq[:, 1:].clone()
    # Mask all prompt prediction positions (targets indices < prompt_len - 1) with -100
    mask_cutoff = cfg.prompt_len - 1
    targets[:, :mask_cutoff] = -100

    # Exact gradient check on logits wrt masked prompt vs unmasked completion
    logits_probe = model(inputs)
    logits_probe.retain_grad()
    loss_probe = F.cross_entropy(logits_probe.reshape(-1, cfg.vocab_size), targets.reshape(-1), ignore_index=-100)
    loss_probe.backward()
    assert logits_probe.grad is not None
    prompt_grad_max = float(logits_probe.grad[:, :mask_cutoff, :].abs().max().item())
    comp_grad_max = float(logits_probe.grad[:, mask_cutoff:, :].abs().max().item())
    initial_nll = float(loss_probe.item())

    # Light SFT warm-start (keep some entropy so DPO & GRPO have room to optimize)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-2, weight_decay=1e-3)
    final_nll = initial_nll
    for _ in range(18):
        opt.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), targets.reshape(-1), ignore_index=-100)
        loss.backward()
        opt.step()
        final_nll = float(loss.item())

    reduction = (1.0 - final_nll / initial_nll) * 100.0
    metrics = SftMaskingMetrics(
        prompt_max_grad_abs=prompt_grad_max,
        completion_max_grad_abs=round(comp_grad_max, 6),
        initial_completion_nll=round(initial_nll, 5),
        final_completion_nll=round(final_nll, 5),
        nll_reduction_pct=round(reduction, 2),
    )
    return model, metrics


def run_dpo_alignment_demo(
    cfg: PostTrainingKDConfig,
    base_policy: CompactCausalPolicy,
    chosen_seq: torch.Tensor,
    rejected_seq: torch.Tensor,
) -> DpoMetrics:
    """Optimize policy via exact DPO against frozen reference policy."""
    _seed_everything(cfg.seed + 10)
    policy = copy.deepcopy(base_policy)
    ref_policy = copy.deepcopy(base_policy)
    for p in ref_policy.parameters():
        p.requires_grad = False
    ref_snap = [p.detach().clone() for p in ref_policy.parameters()]

    with torch.inference_mode():
        ref_w_lp = sequence_completion_logprobs(ref_policy, chosen_seq, cfg.prompt_len)
        ref_l_lp = sequence_completion_logprobs(ref_policy, rejected_seq, cfg.prompt_len)

    # Step 0 check before any gradient update
    with torch.inference_mode():
        pi0_w = sequence_completion_logprobs(policy, chosen_seq, cfg.prompt_len)
        pi0_l = sequence_completion_logprobs(policy, rejected_seq, cfg.prompt_len)
        loss0, margin0, _ = dpo_loss_and_margins(pi0_w, pi0_l, ref_w_lp, ref_l_lp, cfg.dpo_beta)
        step0_loss = float(loss0.item())
        step0_margin = float(margin0.mean().item())

    opt = torch.optim.AdamW(policy.parameters(), lr=8e-3, weight_decay=1e-3)
    loss_curve: list[float] = []
    margin_curve: list[float] = []
    pref_acc = 0.0
    for _ in range(cfg.dpo_steps):
        opt.zero_grad(set_to_none=True)
        pi_w = sequence_completion_logprobs(policy, chosen_seq, cfg.prompt_len)
        pi_l = sequence_completion_logprobs(policy, rejected_seq, cfg.prompt_len)
        loss, margin, acc = dpo_loss_and_margins(pi_w, pi_l, ref_w_lp, ref_l_lp, cfg.dpo_beta)
        loss.backward()
        opt.step()
        loss_curve.append(round(float(loss.item()), 5))
        margin_curve.append(round(float(margin.mean().item()), 4))
        pref_acc = float(acc.item())

    ref_drift = max(
        float((p.detach() - s).abs().max().item())
        for p, s in zip(ref_policy.parameters(), ref_snap, strict=True)
    )
    return DpoMetrics(
        beta=cfg.dpo_beta,
        step0_loss=round(step0_loss, 6),
        final_loss=loss_curve[-1],
        step0_reward_margin=round(step0_margin, 6),
        final_reward_margin=margin_curve[-1],
        preference_accuracy=round(pref_acc, 4),
        ref_weight_drift=ref_drift,
        loss_curve=loss_curve,
        margin_curve=margin_curve,
    )


def run_grpo_alignment_demo(
    cfg: PostTrainingKDConfig,
    prompts: torch.Tensor,
    device: torch.device,
) -> GrpoMetrics:
    """Critic-free GRPO with verifiable token-match reward, clipped ratio, and Schulman k3 KL."""
    _seed_everything(cfg.seed + 20)
    # Start from a fresh policy so verifiable reward climbs clearly from random baseline
    policy = CompactCausalPolicy(cfg.vocab_size, cfg.d_model).to(device)
    ref_policy = copy.deepcopy(policy)
    for p in ref_policy.parameters():
        p.requires_grad = False

    half_v = cfg.vocab_size // 2
    batch_prompts = prompts[:16]  # compact batch of 16 prompts x G=8 completions = 128 rollouts/step
    G = cfg.grpo_group_size
    target_first_tokens = (batch_prompts[:, 0] + half_v) % cfg.vocab_size  # verifiable ground-truth answer token

    opt = torch.optim.AdamW(policy.parameters(), lr=2.5e-2, weight_decay=1e-4)
    reward_curve: list[float] = []
    max_abs_adv_mean = 0.0
    adv_stds: list[float] = []
    last_kl = 0.0

    for _ in range(cfg.grpo_steps):
        # Sample G single-token verifiable answers per prompt from current policy (pi_old)
        with torch.no_grad():
            old_logits = policy(batch_prompts)[:, -1, :]  # (B, V)
            old_log_probs = F.log_softmax(old_logits, dim=-1)
            probs = old_log_probs.exp()
            sampled_actions = torch.multinomial(probs, num_samples=G, replacement=True)  # (B, G)
            old_action_lp = old_log_probs.gather(dim=-1, index=sampled_actions)

            ref_logits = ref_policy(batch_prompts)[:, -1, :]
            ref_action_lp = F.log_softmax(ref_logits, dim=-1).gather(dim=-1, index=sampled_actions)

            # Verifiable rule-based reward: 1.0 for exact answer match, 0.25 for correct upper-half token, 0.0 else
            exact = (sampled_actions == target_first_tokens.unsqueeze(1)).float()
            in_domain = (sampled_actions >= half_v).float()
            rewards = 0.75 * exact + 0.25 * in_domain  # (B, G)

            advantages = compute_group_relative_advantages(rewards, eps=1e-6)
            non_deg = rewards.std(dim=-1, unbiased=False) > 1e-4
            if bool(non_deg.any()):
                max_abs_adv_mean = max(max_abs_adv_mean, float(advantages[non_deg].mean(dim=-1).abs().max().item()))
                adv_stds.append(float(advantages[non_deg].std(dim=-1, unbiased=False).mean().item()))

        reward_curve.append(round(float(rewards.mean().item()), 4))

        # 2 mini-updates per rollout group to exercise ratio clipping cleanly
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            cur_logits = policy(batch_prompts)[:, -1, :]
            cur_action_lp = F.log_softmax(cur_logits, dim=-1).gather(dim=-1, index=sampled_actions)

            ratio = torch.exp(cur_action_lp - old_action_lp)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1.0 - cfg.grpo_clip_eps, 1.0 + cfg.grpo_clip_eps) * advantages
            pg_obj = torch.minimum(surr1, surr2)

            # Schulman k3 unbiased non-negative KL estimator: exp(ref - cur) - (ref - cur) - 1 >= 0
            log_r = ref_action_lp - cur_action_lp
            kl_est = torch.exp(log_r) - log_r - 1.0

            loss = -(pg_obj - cfg.grpo_kl_beta * kl_est).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            last_kl = float(kl_est.mean().item())

    return GrpoMetrics(
        group_size=G,
        clip_eps=cfg.grpo_clip_eps,
        kl_beta=cfg.grpo_kl_beta,
        max_abs_adv_mean=max_abs_adv_mean,
        mean_adv_std=round(float(np.mean(adv_stds)) if adv_stds else 0.0, 4),
        initial_mean_reward=reward_curve[0],
        final_mean_reward=reward_curve[-1],
        final_kl_to_ref=round(last_kl, 5),
        reward_curve=reward_curve,
    )


class TeacherClassifier(nn.Module):
    """High-capacity 3-layer Teacher network returning (logits, hidden_features)."""

    def __init__(self, in_dim: int = 20, hidden_dim: int = 96, num_classes: int = 6) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        return self.head(h), h


class StudentClassifier(nn.Module):
    """Compact 2-layer Student network returning (logits, hidden_features)."""

    def __init__(self, in_dim: int = 20, hidden_dim: int = 12, num_classes: int = 6) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.silu(self.fc1(x))
        return self.head(h), h


def run_knowledge_distillation_demo(
    cfg: PostTrainingKDConfig,
    device: torch.device,
) -> KnowledgeDistillationMetrics:
    """Distill a rich Teacher into a compact Student via soft-logit KL + feature projection loss."""
    _seed_everything(cfg.seed + 30)
    in_dim, num_classes = 20, 6
    gen = torch.Generator().manual_seed(cfg.seed + 31)

    # Multi-modal class distribution (2 clusters per class) so soft dark-knowledge probabilities help
    c1 = F.normalize(torch.randn(num_classes, in_dim, generator=gen), dim=-1) * 2.4
    c2 = F.normalize(torch.randn(num_classes, in_dim, generator=gen), dim=-1) * 2.4

    def _gen_split(n: int, noise_std: float, label_noise: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
        y = torch.arange(n) % num_classes
        y = y[torch.randperm(n, generator=gen)]
        pick = torch.randint(0, 2, (n,), generator=gen).bool()
        centers = torch.where(pick.unsqueeze(1), c1[y], c2[y])
        x = centers + torch.randn(n, in_dim, generator=gen) * noise_std
        if label_noise > 0.0:
            flip = torch.rand(n, generator=gen) < label_noise
            rand_y = torch.randint(0, num_classes, (n,), generator=gen)
            y = torch.where(flip, rand_y, y)
        return x.to(device), y.to(device)

    # Teacher trains on a large clean corpus; student only gets a compact, slightly noisy subset!
    x_t_tr, y_t_tr = _gen_split(600, noise_std=0.65, label_noise=0.0)
    x_s_tr, y_s_tr = _gen_split(120, noise_std=0.65, label_noise=0.18)
    x_val, y_val = _gen_split(240, noise_std=0.65, label_noise=0.0)

    teacher = TeacherClassifier(in_dim=in_dim, hidden_dim=96, num_classes=num_classes).to(device)
    t_opt = torch.optim.AdamW(teacher.parameters(), lr=8e-3, weight_decay=1e-3)
    for _ in range(70):
        t_opt.zero_grad(set_to_none=True)
        logits, _ = teacher(x_t_tr)
        F.cross_entropy(logits, y_t_tr).backward()
        t_opt.step()

    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    with torch.inference_mode():
        t_val_logits, _ = teacher(x_val)
        teacher_acc = float((t_val_logits.argmax(dim=-1) == y_val).float().mean().item())
        t_s_logits, t_s_hidden = teacher(x_s_tr)

    # Shared Student initialization for fair Scratch vs KD comparison
    _seed_everything(cfg.seed + 99)
    student_scratch = StudentClassifier(in_dim=in_dim, hidden_dim=12, num_classes=num_classes).to(device)
    student_kd = copy.deepcopy(student_scratch)
    feat_proj = nn.Linear(12, 96).to(device)

    # Train Scratch Student strictly on hard labels
    s_opt = torch.optim.AdamW(student_scratch.parameters(), lr=1.5e-2, weight_decay=1e-3)
    for _ in range(90):
        s_opt.zero_grad(set_to_none=True)
        s_logits, _ = student_scratch(x_s_tr)
        F.cross_entropy(s_logits, y_s_tr).backward()
        s_opt.step()

    # Train Distilled Student: (1-alpha)*CE + alpha*T^2*KL(p_T || p_S) + gamma*||h_T - W_proj h_S||^2
    kd_opt = torch.optim.AdamW(
        list(student_kd.parameters()) + list(feat_proj.parameters()),
        lr=1.5e-2,
        weight_decay=1e-3,
    )
    tau = cfg.kd_temperature
    soft_teacher = F.softmax(t_s_logits / tau, dim=-1)
    t_hidden_norm = F.normalize(t_s_hidden, dim=-1)

    for _ in range(90):
        kd_opt.zero_grad(set_to_none=True)
        s_logits, s_hidden = student_kd(x_s_tr)
        loss_ce = F.cross_entropy(s_logits, y_s_tr)
        loss_kl = F.kl_div(F.log_softmax(s_logits / tau, dim=-1), soft_teacher, reduction="batchmean") * (tau**2)
        s_hidden_proj = F.normalize(feat_proj(s_hidden), dim=-1)
        loss_feat = F.mse_loss(s_hidden_proj, t_hidden_norm)
        total_loss = (1.0 - cfg.kd_alpha) * loss_ce + cfg.kd_alpha * loss_kl + cfg.kd_feature_gamma * loss_feat
        total_loss.backward()
        kd_opt.step()

    student_scratch.eval()
    student_kd.eval()
    with torch.inference_mode():
        scratch_acc = float((student_scratch(x_val)[0].argmax(dim=-1) == y_val).float().mean().item())
        kd_acc = float((student_kd(x_val)[0].argmax(dim=-1) == y_val).float().mean().item())

    t_params = sum(p.numel() for p in teacher.parameters())
    s_params = sum(p.numel() for p in student_kd.parameters())

    return KnowledgeDistillationMetrics(
        temperature=tau,
        alpha=cfg.kd_alpha,
        feature_gamma=cfg.kd_feature_gamma,
        teacher_params=t_params,
        student_params=s_params,
        compression_ratio=round(t_params / s_params, 2),
        teacher_val_acc=round(teacher_acc, 4),
        scratch_student_val_acc=round(scratch_acc, 4),
        distilled_student_val_acc=round(kd_acc, 4),
        kd_acc_gain_pp=round((kd_acc - scratch_acc) * 100.0, 2),
    )


def run_post_training_kd_lab(
    config: PostTrainingKDConfig | None = None,
    device: torch.device | None = None,
) -> PostTrainingKDReport:
    """Execute the full Station 14b Post-Training Alignment & Knowledge Distillation lab."""
    cfg = config or PostTrainingKDConfig()
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    prompts, chosen_seq, rejected_seq = _make_alignment_sequences(cfg, dev)
    sft_model, sft_metrics = run_sft_prompt_masking_demo(cfg, chosen_seq, dev)
    dpo_metrics = run_dpo_alignment_demo(cfg, sft_model, chosen_seq, rejected_seq)
    grpo_metrics = run_grpo_alignment_demo(cfg, prompts, dev)
    kd_metrics = run_knowledge_distillation_demo(cfg, dev)

    return PostTrainingKDReport(
        device=str(dev),
        sft=sft_metrics,
        dpo=dpo_metrics,
        grpo=grpo_metrics,
        kd=kd_metrics,
    )


def plot_post_training_kd_diagnostics(
    report: PostTrainingKDReport,
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Render 3-panel diagnostics: DPO reward margin, GRPO reward curve, and KD accuracy comparison."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), dpi=130)

    # Panel 1: DPO Implicit Reward Margin & Loss
    ax = axes[0]
    steps_dpo = np.arange(1, len(report.dpo.margin_curve) + 1)
    ax.plot(steps_dpo, report.dpo.margin_curve, color="#1B8A5A", lw=2.2, label="Implicit Margin r(y_w) - r(y_l)")
    ax.axhline(0.0, color="#64748B", ls=":", lw=1.2)
    ax.set_xlabel("DPO Step")
    ax.set_ylabel("Reward Margin", color="#1B8A5A")
    ax.set_title("DPO Implicit Reward Margin & Loss")
    ax.grid(alpha=0.25)
    ax_r = ax.twinx()
    ax_r.plot(steps_dpo, report.dpo.loss_curve, color="#DC2626", lw=1.8, ls="--", label="DPO Loss")
    ax_r.set_ylabel("DPO Loss", color="#DC2626")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax_r.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7.5, loc="center right")

    # Panel 2: GRPO Critic-Free Group Reward Lift
    ax = axes[1]
    steps_grpo = np.arange(1, len(report.grpo.reward_curve) + 1)
    ax.plot(steps_grpo, report.grpo.reward_curve, color="#1F4E79", lw=2.2, marker="o", ms=3, label="Mean Group Reward")
    ax.axhline(report.grpo.initial_mean_reward, color="#94A3B8", ls="--", lw=1.2, label=f"Init ({report.grpo.initial_mean_reward:.2f})")
    ax.set_ylim(0.0, 1.08)
    ax.set_xlabel("GRPO Rollout Step")
    ax.set_ylabel("Verifiable Mean Reward")
    ax.set_title(f"GRPO Critic-Free Reward (G={report.grpo.group_size})")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")

    # Panel 3: Teacher vs Scratch Student vs Distilled Student
    ax = axes[2]
    kd = report.kd
    labels = [
        f"Teacher\n({kd.teacher_params:,}p)",
        f"Student Scratch\n({kd.student_params:,}p)",
        f"Student + KD\n({kd.compression_ratio:.1f}x smaller)",
    ]
    accs = [
        kd.teacher_val_acc * 100.0,
        kd.scratch_student_val_acc * 100.0,
        kd.distilled_student_val_acc * 100.0,
    ]
    colors = ["#334155", "#94A3B8", "#1B8A5A"]
    bars = ax.bar(labels, accs, color=colors, width=0.56)
    for b, val in zip(bars, accs, strict=True):
        ax.text(b.get_x() + b.get_width() / 2.0, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, 112)
    ax.set_ylabel("Validation Accuracy (%)")
    ax.set_title(f"Logit + Feature KD (+{kd.kd_acc_gain_pp:.1f} pp vs Scratch)")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, format="png", dpi=130)
    return fig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Station 14b Post-Training Alignment & KD Lab")
    parser.add_argument("--out", type=str, default=None, help="Optional PNG output path.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    args = parser.parse_args(argv)

    torch.set_num_threads(1)
    report = run_post_training_kd_lab(PostTrainingKDConfig(seed=args.seed))
    print(f"Device: {report.device}")
    print(
        f"SFT Masking (-100): prompt_grad={report.sft.prompt_max_grad_abs:.2e} | "
        f"comp_grad={report.sft.completion_max_grad_abs:.2e} | "
        f"NLL {report.sft.initial_completion_nll:.4f} -> {report.sft.final_completion_nll:.4f}"
    )
    print(
        f"DPO (beta={report.dpo.beta}): step0_loss={report.dpo.step0_loss:.4f} (ln2={math.log(2):.4f}) -> "
        f"final_loss={report.dpo.final_loss:.4f} | margin {report.dpo.step0_reward_margin:.3f} -> {report.dpo.final_reward_margin:.3f} | "
        f"pref_acc={report.dpo.preference_accuracy:.2%} | ref_drift={report.dpo.ref_weight_drift:.2e}"
    )
    print(
        f"GRPO (G={report.grpo.group_size}): adv_mean_err={report.grpo.max_abs_adv_mean:.2e} | "
        f"adv_std={report.grpo.mean_adv_std:.3f} | reward {report.grpo.initial_mean_reward:.3f} -> "
        f"{report.grpo.final_mean_reward:.3f} | KL={report.grpo.final_kl_to_ref:.4f}"
    )
    print(
        f"KD (T={report.kd.temperature}, {report.kd.compression_ratio:.1f}x smaller): "
        f"Teacher={report.kd.teacher_val_acc:.2%} | Scratch={report.kd.scratch_student_val_acc:.2%} | "
        f"Distilled={report.kd.distilled_student_val_acc:.2%} (+{report.kd.kd_acc_gain_pp:.1f} pp)"
    )
    if args.out:
        fig = plot_post_training_kd_diagnostics(report, out_path=args.out)
        plt.close(fig)
        print(f"Saved diagnostic PNG to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
