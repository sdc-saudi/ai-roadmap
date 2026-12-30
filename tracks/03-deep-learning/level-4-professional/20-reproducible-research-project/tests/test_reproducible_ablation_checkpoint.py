"""Proof-of-Build acceptance tests for Track 03 / Station 20 (Reproducible Research Project)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import scipy.stats as stats


def test_bitwise_determinism_verified(sdc_t03_s20_report: Any) -> None:
    """Repeated PyTorch runs with identical config and seed must be bitwise identical (diff == 0.0)."""
    assert sdc_t03_s20_report.deterministic_algorithms_enabled is True
    assert sdc_t03_s20_report.bitwise_repeat_acc_diff == 0.0
    assert sdc_t03_s20_report.bitwise_repeat_logit_max_diff == 0.0


def test_exact_student_t_ci_and_z196_understatement(sdc_t03_s20_report: Any) -> None:
    """Student-t critical value for n=5 (df=4) must equal 2.7764, proving z=1.96 understates CI by 29.4%."""
    expected_t = float(stats.t.ppf(0.975, df=4))
    assert math.isclose(expected_t, 2.7764451051977987, rel_tol=1e-6)

    for var in sdc_t03_s20_report.variants:
        assert len(var.final_val_accuracies) == 5
        assert len(var.config_hash) == 16
        assert math.isclose(var.t_critical_95, round(expected_t, 4), abs_tol=1e-4)
        assert var.ci95_student_t > var.ci95_wrong_z196
        assert math.isclose(var.z_ci_understatement_pct, 29.41, abs_tol=0.05)

    # Distinct configs must produce distinct SHA-256 config hashes
    hashes = {v.config_hash for v in sdc_t03_s20_report.variants}
    assert len(hashes) == 3


def test_controlled_ablation_lift_and_paired_student_t(sdc_t03_s20_report: Any) -> None:
    """Pre-Norm Residual + RMSNorm (+ Cosine Warmup) must deliver statistically significant paired lift."""
    v_base, v_arch, v_full = sdc_t03_s20_report.variants
    assert v_arch.mean_acc > v_base.mean_acc + 0.08
    assert v_full.mean_acc > v_base.mean_acc + 0.08

    cmp_arch = sdc_t03_s20_report.arch_comparison
    assert cmp_arch.df == 4
    assert cmp_arch.mean_lift > 0.08
    assert cmp_arch.p_value_two_sided < 0.05
    assert cmp_arch.significant_at_005 is True
    assert cmp_arch.paired_ci95_low > 0.0
    assert cmp_arch.cohens_dz > 1.0

    # Cross-check exact scipy.stats.ttest_rel calculation
    expected_ttest = stats.ttest_rel(
        v_full.final_val_accuracies,
        v_base.final_val_accuracies,
        alternative="two-sided",
    )
    cmp_full = sdc_t03_s20_report.full_vs_baseline_comparison
    assert math.isclose(cmp_full.t_statistic, float(expected_ttest.statistic), abs_tol=1e-3)
    assert math.isclose(cmp_full.p_value_two_sided, float(expected_ttest.pvalue), abs_tol=1e-5)


def test_manifest_json_and_png_plot_export(
    sdc_t03_s20_mod: Any,
    sdc_t03_s20_report: Any,
    tmp_path: Path,
) -> None:
    """Verify Pydantic v2 JSON manifest export and valid PNG diagnostic figure generation."""
    manifest_path = tmp_path / "ablation_manifest.json"
    manifest_path.write_text(sdc_t03_s20_report.model_dump_json(indent=2), encoding="utf-8")
    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert loaded["deterministic_algorithms_enabled"] is True
    assert len(loaded["variants"]) == 3

    png_path = tmp_path / "ablation_diag.png"
    fig = sdc_t03_s20_mod.plot_reproducible_ablation(sdc_t03_s20_report, out_path=png_path)
    plt.close(fig)
    assert png_path.is_file()
    raw = png_path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(raw) > 10_000
