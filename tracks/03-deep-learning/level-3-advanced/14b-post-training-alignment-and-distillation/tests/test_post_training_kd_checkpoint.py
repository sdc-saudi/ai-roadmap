"""Proof-of-Build acceptance tests for Track 03 / Station 14b (SFT Masking, DPO, GRPO & KD)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import torch


def test_sft_prompt_token_masking_zeroes_prompt_gradient(sdc_t03_s14b_report: Any) -> None:
    """Setting prompt target labels to -100 produces strictly zero gradient on prompt positions."""
    sft = sdc_t03_s14b_report.sft
    assert sft.prompt_max_grad_abs == 0.0
    assert sft.completion_max_grad_abs > 1e-4
    assert sft.final_completion_nll < sft.initial_completion_nll * 0.65


def test_dpo_exact_loss_and_implicit_reward_margin(sdc_t03_s14b_report: Any) -> None:
    """DPO begins at ln(2) with zero margin, keeps ref frozen, and drives clean reward margin lift."""
    dpo = sdc_t03_s14b_report.dpo
    assert abs(dpo.step0_loss - math.log(2.0)) < 1e-4
    assert abs(dpo.step0_reward_margin) < 1e-5
    assert dpo.ref_weight_drift == 0.0
    assert dpo.final_loss < 0.25
    assert dpo.final_reward_margin > 1.5
    assert dpo.preference_accuracy >= 0.90


def test_grpo_group_relative_advantage_and_reward_lift(sdc_t03_s14b_mod: Any, sdc_t03_s14b_report: Any) -> None:
    """GRPO normalizes group advantages to zero-mean/unit-std and lifts verifiable reward cleanly."""
    grpo = sdc_t03_s14b_report.grpo
    assert grpo.max_abs_adv_mean < 1e-5
    assert 0.95 <= grpo.mean_adv_std <= 1.05
    assert grpo.final_mean_reward >= grpo.initial_mean_reward + 0.35
    assert grpo.final_kl_to_ref >= 0.0

    # Unit check on advantage normalization
    r = torch.tensor([[0.0, 0.25, 1.0, 1.0], [0.25, 0.25, 0.75, 1.0]])
    adv = sdc_t03_s14b_mod.compute_group_relative_advantages(r, eps=1e-6)
    assert float(adv.mean(dim=-1).abs().max().item()) < 1e-5
    assert float((adv.std(dim=-1, unbiased=False) - 1.0).abs().max().item()) < 1e-4


def test_knowledge_distillation_beats_scratch_student(sdc_t03_s14b_report: Any) -> None:
    """Compact Student trained with soft-logit + feature KD outperforms identical Student from scratch."""
    kd = sdc_t03_s14b_report.kd
    assert kd.compression_ratio >= 15.0
    assert kd.teacher_val_acc >= 0.85
    assert kd.distilled_student_val_acc > kd.scratch_student_val_acc + 0.05


def test_post_training_kd_png_export(sdc_t03_s14b_mod: Any, sdc_t03_s14b_report: Any, tmp_path: Path) -> None:
    """Diagnostic 3-panel plot exports a valid PNG artifact."""
    out_png = tmp_path / "post_training_kd.png"
    fig = sdc_t03_s14b_mod.plot_post_training_kd_diagnostics(sdc_t03_s14b_report, out_path=out_png)
    plt.close(fig)
    assert out_png.is_file()
    assert out_png.read_bytes()[:4] == b"\x89PNG"
