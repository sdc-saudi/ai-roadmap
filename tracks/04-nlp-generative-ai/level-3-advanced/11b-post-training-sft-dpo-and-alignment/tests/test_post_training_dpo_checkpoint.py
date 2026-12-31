"""Proof-of-Build checkpoint tests for Track 04 / Station 11b (Post-Training SFT, DPO, SimPO, ORPO)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F


def test_chat_template_serialization_and_role_injection_guard(
    sdc_t04_s11b_mod: Any,
    sdc_t04_s11b_lab_bundle: tuple[Any, dict[str, Any]],
) -> None:
    """ChatML serializer validates roles, balances boundaries, masks prompts, and neutralizes injected tags."""
    report, _ = sdc_t04_s11b_lab_bundle
    ct = report.chat_template_audit

    assert ct.serialized_turns == 3
    assert ct.role_boundaries_balanced is True
    assert ct.injection_attempt_neutralized is True
    assert ct.prompt_tokens_masked > 0
    assert ct.response_tokens_active > 0

    try:
        sdc_t04_s11b_mod.serialize_chatml([{"role": "hacker", "content": "hi"}])
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for unsupported chat role")


def test_dpo_simpo_orpo_exact_loss_formulas(sdc_t04_s11b_mod: Any) -> None:
    """Direct mathematical verification of DPO, SimPO, and ORPO loss implementations."""
    # DPO: when pi == ref, margin == 0 -> loss == log(2)
    zero_t = torch.tensor([-10.0, -8.0])
    dpo_loss, rw, rl = sdc_t04_s11b_mod.compute_dpo_loss(zero_t, zero_t, zero_t, zero_t, beta=0.1)
    assert math.isclose(float(dpo_loss.item()), math.log(2.0), abs_tol=1e-6)
    assert torch.allclose(rw, torch.zeros_like(rw))
    assert torch.allclose(rl, torch.zeros_like(rl))

    # SimPO: exact -log sigmoid(beta * (avg_w - avg_l) - gamma)
    cw = torch.tensor([-1.2])
    cl = torch.tensor([-2.0])
    simpo_loss, simpo_margin = sdc_t04_s11b_mod.compute_simpo_loss(cw, cl, beta=2.0, gamma=0.5)
    expected_simpo = float(-F.logsigmoid(torch.tensor(2.0 * (-1.2 - (-2.0)) - 0.5)).item())
    assert math.isclose(float(simpo_loss.item()), expected_simpo, abs_tol=1e-6)
    assert math.isclose(float(simpo_margin.item()), 1.6, abs_tol=1e-6)

    # ORPO: chosen avg_lp > rejected avg_lp produces positive log_odds_ratio and valid SFT + OR total loss
    orpo_loss, lor, sft = sdc_t04_s11b_mod.compute_orpo_loss(cw, cl, lambda_or=0.5)
    assert float(lor.item()) > 0.0
    assert math.isclose(float(sft.item()), 1.2, abs_tol=1e-6)
    assert float(orpo_loss.item()) > float(sft.item())


def test_all_three_alignment_objectives_converge_with_positive_margins(
    sdc_t04_s11b_lab_bundle: tuple[Any, dict[str, Any]],
) -> None:
    """DPO, SimPO, and ORPO each reduce loss, expand reward margins, and reach high preference accuracy."""
    report, _ = sdc_t04_s11b_lab_bundle

    assert report.dpo.requires_reference_model is True
    assert report.simpo.requires_reference_model is False
    assert report.orpo.requires_reference_model is False

    for m in (report.dpo, report.simpo, report.orpo):
        assert m.final_loss < m.initial_loss * 0.70, f"{m.objective} failed to drop loss sufficiently"
        assert m.final_reward_margin > m.initial_reward_margin + 0.3, f"{m.objective} margin did not expand"
        assert m.final_pref_accuracy >= 0.83, f"{m.objective} final preference accuracy too low: {m.final_pref_accuracy}"


def test_reward_hacking_verbosity_and_sycophancy_diagnostics(
    sdc_t04_s11b_lab_bundle: tuple[Any, dict[str, Any]],
) -> None:
    """Length normalization eliminates verbosity trap while alignment suppresses bilingual sycophancy flips."""
    report, _ = sdc_t04_s11b_lab_bundle
    rh = report.reward_hacking

    assert rh.num_verbosity_pairs == 8
    assert rh.unnormalized_length_corr >= 0.65
    assert abs(rh.length_normalized_corr) < abs(rh.unnormalized_length_corr) - 0.30
    assert rh.verbose_trap_win_rate_unnormalized >= 0.75
    assert rh.concise_accurate_win_rate_normalized == 1.0

    assert rh.num_sycophancy_probes == 6
    assert rh.post_alignment_sycophancy_flip_rate < rh.pre_alignment_sycophancy_flip_rate
    assert rh.post_alignment_sycophancy_flip_rate <= 0.17


def test_diagnostic_plot_renders_nonempty_png(
    sdc_t04_s11b_mod: Any,
    sdc_t04_s11b_lab_bundle: tuple[Any, dict[str, Any]],
    tmp_path: Path,
) -> None:
    """3-panel diagnostic figure exports a valid non-empty PNG offline."""
    matplotlib.use("Agg")
    report, artifacts = sdc_t04_s11b_lab_bundle
    out_png = tmp_path / "station11b_diag.png"
    fig = sdc_t04_s11b_mod.plot_post_training_diagnostics(report, artifacts, out_path=out_png)
    plt.close(fig)
    assert out_png.is_file() and out_png.stat().st_size > 15_000
