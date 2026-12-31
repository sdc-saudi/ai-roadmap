"""Proof-of-Build checkpoint tests for Track 04 / Station 10 (Generation Evaluation)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np


def test_arabic_chrf_pp_and_degeneration_audit(sdc_t04_s10_lab_bundle: tuple[Any, dict[str, Any]]) -> None:
    """chrF++ captures Arabic morphological fidelity far better than BLEU, while distinct-2 catches repetition loops."""
    report, _ = sdc_t04_s10_lab_bundle
    morph = report.morph_paraphrase_metrics
    degen = report.degenerate_loop_metrics

    assert morph.chrf_pp > morph.bleu + 18.0
    assert report.chrf_minus_bleu_gap_arabic >= 18.0
    assert morph.chrf_pp >= 65.0
    assert morph.distinct_2 >= 0.85
    assert morph.degeneration_flagged_cases == 0

    assert degen.distinct_2 < 0.45
    assert degen.repeat_3gram_ratio >= 0.45
    assert degen.degeneration_flagged_cases == 5
    assert morph.rouge_l_f1 > degen.rouge_l_f1


def test_judge_position_and_verbosity_bias_calibration(sdc_t04_s10_lab_bundle: tuple[Any, dict[str, Any]]) -> None:
    """Swap-symmetrized rubric judge fixes position & verbosity bias and achieves strong Cohen's kappa."""
    report, _ = sdc_t04_s10_lab_bundle
    audit = report.judge_audit

    assert audit.num_pairs >= 16
    assert audit.raw_swap_consistency < 0.65
    assert audit.calibrated_swap_consistency == 1.0
    assert abs(audit.raw_verbosity_spearman_r) >= 0.55
    assert abs(audit.calibrated_verbosity_spearman_r) < abs(audit.raw_verbosity_spearman_r) - 0.35
    assert audit.raw_cohen_kappa < 0.45
    assert audit.calibrated_cohen_kappa >= 0.85
    assert audit.calibrated_human_accuracy >= 0.90


def test_cohen_kappa_exact_formula(sdc_t04_s10_mod: Any) -> None:
    """Cohen's kappa handles perfect agreement and chance-level agreement accurately."""
    y_true = ["A", "B", "A", "B", "tie", "A"]
    assert math.isclose(sdc_t04_s10_mod.compute_cohen_kappa(y_true, y_true), 1.0, abs_tol=1e-9)
    # Constant predictor has p_e == p_o -> kappa == 0.0
    assert math.isclose(sdc_t04_s10_mod.compute_cohen_kappa(["A", "B", "A", "B"], ["A", "A", "A", "A"]), 0.0, abs_tol=1e-9)


def test_bradley_terry_mle_elo_and_bootstrap_cis(
    sdc_t04_s10_mod: Any,
    sdc_t04_s10_lab_bundle: tuple[Any, dict[str, Any]],
) -> None:
    """Bradley-Terry MLE converges tightly, recovers model order, and produces valid 95% bootstrap Elo CIs."""
    report, _ = sdc_t04_s10_lab_bundle
    lb = report.arena_leaderboard

    assert report.arena_total_battles == 240
    assert report.bt_grad_norm < 1e-5
    assert report.bt_max_prob_calibration_error < 0.12
    assert len(lb) == 4

    # Leaderboard sorted descending and matches planted strength ordering
    elos = [row.elo_rating for row in lb]
    assert elos == sorted(elos, reverse=True)
    assert lb[0].model_name == "ALLaM-2-7B-Instruct"
    assert lb[-1].model_name == "Verbose-Base-7B"

    # Zero-sum theta anchor implies mean Elo == 1000.0
    assert math.isclose(float(np.mean(elos)), 1000.0, abs_tol=0.1)

    # Every model has well-ordered bootstrap 95% CI, and top vs bottom CIs are strictly separated
    for row in lb:
        assert row.elo_ci_low < row.elo_rating < row.elo_ci_high
        expected_elo = 1000.0 + (400.0 / math.log(10.0)) * row.theta_mle
        assert math.isclose(row.elo_rating, expected_elo, abs_tol=0.05)
    assert lb[0].elo_ci_low > lb[-1].elo_ci_high


def test_diagnostic_plot_renders_nonempty_png(
    sdc_t04_s10_mod: Any,
    sdc_t04_s10_lab_bundle: tuple[Any, dict[str, Any]],
    tmp_path: Path,
) -> None:
    """3-panel matplotlib diagnostic figure exports a valid non-empty PNG offline."""
    matplotlib.use("Agg")
    report, artifacts = sdc_t04_s10_lab_bundle
    out_png = tmp_path / "station10_diag.png"
    fig = sdc_t04_s10_mod.plot_generation_eval_diagnostics(report, artifacts, out_path=out_png)
    plt.close(fig)
    assert out_png.is_file() and out_png.stat().st_size > 15_000
