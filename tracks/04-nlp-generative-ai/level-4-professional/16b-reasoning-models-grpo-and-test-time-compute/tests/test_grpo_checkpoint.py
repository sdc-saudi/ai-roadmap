"""Proof-of-Build pytest checkpoint for Track 04 / Station 16b (GRPO RLVR & Test-Time Compute)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import torch


def test_deterministic_verifiers_cover_arithmetic_json_and_safe_ast(sdc_t04_s16b_mod: Any) -> None:
    tasks = {t.task_id: t for t in sdc_t04_s16b_mod.build_bilingual_reasoning_tasks()}

    # 1. Arithmetic verifier (Arabic)
    ar_ok = sdc_t04_s16b_mod.verify_rollout(tasks["ar_arith_1"], tasks["ar_arith_1"].correct_completion)
    ar_bad = sdc_t04_s16b_mod.verify_rollout(tasks["ar_arith_1"], tasks["ar_arith_1"].partial_completion)
    assert ar_ok.format_valid and ar_ok.answer_correct and ar_ok.reward == 1.0
    assert ar_bad.format_valid and not ar_bad.answer_correct and ar_bad.reward < ar_ok.reward

    # 2. Strict JSON schema verifier (Arabic)
    js_ok = sdc_t04_s16b_mod.verify_rollout(tasks["ar_json_1"], tasks["ar_json_1"].correct_completion)
    js_malformed = sdc_t04_s16b_mod.verify_rollout(tasks["ar_json_1"], "<think> step: 12 + 9 = 21 </think> <ans> not-json </ans>")
    assert js_ok.format_valid and js_ok.answer_correct and js_ok.parsed_value == 21
    assert not js_malformed.format_valid and not js_malformed.answer_correct

    # 3. Safe AST verifier rejects arbitrary code / function calls
    assert sdc_t04_s16b_mod.safe_eval_ast_int("(5 + 3) * 4") == 32
    assert sdc_t04_s16b_mod.safe_eval_ast_int("__import__('os').system('echo hi')") is None
    ast_ok = sdc_t04_s16b_mod.verify_rollout(tasks["ar_ast_1"], tasks["ar_ast_1"].correct_completion)
    assert ast_ok.answer_correct and ast_ok.parsed_value == 32


def test_group_advantages_and_schulman_k3_kl_math(sdc_t04_s16b_mod: Any) -> None:
    rewards = torch.tensor([1.0, 1.0, 0.25, 0.25, 0.0, 0.25], dtype=torch.float32)
    adv = sdc_t04_s16b_mod.compute_group_advantages(rewards)
    assert abs(float(adv.mean().item())) < 1e-5
    assert float(adv[0].item()) > 0.0
    assert float(adv[4].item()) < 0.0

    # Schulman k3 KL is strictly >= 0 pointwise and 0 iff logp_policy == logp_ref
    lp = torch.tensor([-1.2, -0.4, -2.5, -0.8])
    kl_zero = sdc_t04_s16b_mod.schulman_k3_kl(lp, lp)
    assert torch.allclose(kl_zero, torch.zeros_like(lp), atol=1e-6)
    lp_ref = torch.tensor([-1.5, -0.2, -2.1, -1.0])
    kl_pos = sdc_t04_s16b_mod.schulman_k3_kl(lp, lp_ref)
    assert bool((kl_pos >= -1e-7).all()) and float(kl_pos.mean().item()) > 0.0


def test_unbiased_pass_at_k_exact_combinatorics(sdc_t04_s16b_mod: Any) -> None:
    # With n=16 rollouts and c=4 correct, Pass@1 = 0.25, Pass@2 = 1 - C(12,2)/C(16,2) = 1 - 66/120 = 0.45
    assert math.isclose(sdc_t04_s16b_mod.unbiased_pass_at_k(16, 4, 1), 0.25, abs_tol=1e-9)
    assert math.isclose(sdc_t04_s16b_mod.unbiased_pass_at_k(16, 4, 2), 0.45, abs_tol=1e-9)
    assert sdc_t04_s16b_mod.unbiased_pass_at_k(16, 4, 13) == 1.0
    assert sdc_t04_s16b_mod.unbiased_pass_at_k(16, 0, 8) == 0.0


def test_real_grpo_rlvr_lift_without_kl_collapse(sdc_t04_s16b_bundle: tuple[Any, dict[str, Any]]) -> None:
    report, artifacts = sdc_t04_s16b_bundle
    assert report.trainable_params > 0
    assert report.trainable_params < report.total_params
    assert len(report.grpo_history) == 6
    assert report.final_mean_reward > report.initial_mean_reward
    assert report.final_pass_rate > report.initial_pass_rate
    assert 0.0 < report.max_kl_k3 < 2.0
    assert 0.0 <= report.final_kl_k3 < 2.0
    assert len(artifacts["advantages"]) > 0


def test_test_time_compute_scaling_and_diagnostic_plot(
    sdc_t04_s16b_mod: Any,
    sdc_t04_s16b_bundle: tuple[Any, dict[str, Any]],
    tmp_path: Path,
) -> None:
    report, artifacts = sdc_t04_s16b_bundle
    budgets = [p.budget_n for p in report.ttc_scaling]
    assert budgets == [1, 2, 4, 8, 16]
    # Unbiased Pass@N must be monotonically non-decreasing in N
    pass_curve = [p.pass_at_k for p in report.ttc_scaling]
    assert all(pass_curve[i] <= pass_curve[i + 1] + 1e-9 for i in range(len(pass_curve) - 1))
    assert report.pass_at_16_oracle >= report.pass_at_1_baseline
    assert report.best_of_16_prm >= report.pass_at_1_baseline

    out_png = tmp_path / "station_16b_diag.png"
    fig = sdc_t04_s16b_mod.plot_grpo_and_ttc_diagnostics(report, artifacts, out_path=out_png)
    plt.close(fig)
    assert out_png.is_file() and out_png.stat().st_size > 15_000
