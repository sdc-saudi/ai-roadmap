"""Proof-of-Build checkpoint tests for Track 08 / Station 12 (Monitoring & Drift Detection)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest


def test_sdc_t08_s12_psi_identical_and_constant_tied_arrays(sdc_t08_s12_mod: Any) -> None:
    assert sdc_t08_s12_mod.compute_psi([5.0] * 120, [5.0] * 120) == 0.0
    rng = np.random.default_rng(7)
    base = rng.normal(10.0, 2.0, 500)
    assert sdc_t08_s12_mod.compute_psi(base, base) == 0.0
    shifted = rng.normal(18.0, 3.0, 500)
    assert sdc_t08_s12_mod.compute_psi(base, shifted) >= 0.25


def test_sdc_t08_s12_ks_2samp_tie_safe_exact_behavior(sdc_t08_s12_mod: Any) -> None:
    stat, pval = sdc_t08_s12_mod.compute_ks_test([1.0] * 80, [1.0] * 80)
    assert stat == 0.0
    assert pval == 1.0

    stat_b, pval_b = sdc_t08_s12_mod.compute_ks_test(
        [0.0] * 50 + [1.0] * 50, [0.0] * 50 + [1.0] * 50
    )
    assert stat_b == 0.0
    assert pval_b == 1.0

    stat_d, pval_d = sdc_t08_s12_mod.compute_ks_test([0.0] * 100, [10.0] * 100)
    assert stat_d == 1.0
    assert pval_d < 1e-6


def test_sdc_t08_s12_jensen_shannon_and_wasserstein_bounds(sdc_t08_s12_mod: Any) -> None:
    rng = np.random.default_rng(11)
    a = rng.normal(50.0, 5.0, 400)
    b = rng.normal(65.0, 5.0, 400)
    js_same, w_same = sdc_t08_s12_mod.compute_js_and_wasserstein(a, a)
    assert js_same == 0.0
    assert w_same == 0.0

    js_diff, w_diff = sdc_t08_s12_mod.compute_js_and_wasserstein(a, b)
    assert 0.30 < js_diff <= 1.0
    assert 12.0 < w_diff < 18.0  # Wasserstein reflects ~15-unit mean shift in original units


def test_sdc_t08_s12_categorical_chi2_detects_shift_and_unseen_categories(
    sdc_t08_s12_mod: Any,
) -> None:
    ref = ["mada"] * 150 + ["card"] * 100 + ["apple_pay"] * 50
    prod_stable = ["mada"] * 148 + ["card"] * 102 + ["apple_pay"] * 50
    rep_ok = sdc_t08_s12_mod.compute_categorical_chi2(ref, prod_stable, feature_name="payment_channel")
    assert rep_ok.status == "OK"
    assert rep_ok.unseen_categories == []

    prod_shifted = ["mada"] * 60 + ["card"] * 80 + ["bnpl_new"] * 100 + ["crypto_new"] * 60
    rep_crit = sdc_t08_s12_mod.compute_categorical_chi2(ref, prod_shifted, feature_name="payment_channel")
    assert rep_crit.status == "CRITICAL"
    assert rep_crit.p_value < 0.001
    assert rep_crit.unseen_categories == ["bnpl_new", "crypto_new"]


def test_sdc_t08_s12_embedding_cosine_centroid_shift(sdc_t08_s12_mod: Any) -> None:
    rng = np.random.default_rng(19)
    ref_e = rng.normal([1.0, 0.0, 0.0, 0.0], 0.05, size=(120, 4))
    same_e = rng.normal([1.0, 0.01, 0.0, 0.0], 0.05, size=(120, 4))
    orth_e = rng.normal([0.0, 1.0, 0.0, 0.0], 0.05, size=(120, 4))

    rep_ok = sdc_t08_s12_mod.compute_embedding_centroid_shift(ref_e, same_e)
    assert rep_ok.status == "OK"
    assert rep_ok.cosine_centroid_shift < 0.02

    rep_crit = sdc_t08_s12_mod.compute_embedding_centroid_shift(ref_e, orth_e)
    assert rep_crit.status == "CRITICAL"
    assert rep_crit.cosine_centroid_shift > 0.90


def test_sdc_t08_s12_healthy_scenario_no_false_alarm(sdc_t08_s12_scenarios: dict[str, Any]) -> None:
    rep = sdc_t08_s12_scenarios["reports"]["healthy"]
    assert rep.severity == "HEALTHY"
    assert rep.diagnosis == "HEALTHY"
    assert rep.recommended_action == "NONE"
    assert rep.causal_breached_features == []


def test_sdc_t08_s12_harmless_covariate_noise_suppressed(
    sdc_t08_s12_scenarios: dict[str, Any],
) -> None:
    rep = sdc_t08_s12_scenarios["reports"]["harmless_noise"]
    assert rep.severity == "HEALTHY"
    assert rep.diagnosis == "HARMLESS_COVARIATE_NOISE"
    assert rep.recommended_action == "LOG_NOISE_SUPPRESS_RETRAIN"
    assert "ui_banner_jitter" in rep.non_causal_shifted_features
    assert rep.numeric_features["ui_banner_jitter"].psi >= 0.25
    assert rep.causal_breached_features == []
    assert rep.concept_report is not None and rep.concept_report.concept_drift_confirmed is False


def test_sdc_t08_s12_proxy_drift_triggers_critical_under_delayed_labels(
    sdc_t08_s12_scenarios: dict[str, Any],
) -> None:
    rep = sdc_t08_s12_scenarios["reports"]["proxy_drift"]
    assert rep.severity == "CRITICAL"
    assert rep.diagnosis == "PROXY_DRIFT_PENDING_LABELS"
    assert "order_amount" in rep.causal_breached_features
    assert "payment_channel" in rep.causal_breached_features
    assert rep.prediction_drift is not None and rep.prediction_drift.psi >= 0.25
    assert rep.embedding_drift is not None and rep.embedding_drift.status == "CRITICAL"
    assert rep.concept_report is not None and rep.concept_report.labels_available is False


def test_sdc_t08_s12_concept_drift_confirmed_even_with_stable_inputs(
    sdc_t08_s12_scenarios: dict[str, Any],
) -> None:
    rep = sdc_t08_s12_scenarios["reports"]["concept_drift"]
    assert rep.severity == "CRITICAL"
    assert rep.diagnosis == "CONCEPT_DRIFT_CONFIRMED"
    assert rep.recommended_action == "PAGE_ONCALL_AND_TRIGGER_RETRAINING"
    # Inputs stayed stable while conditional P(Y|X) degraded under delayed ground-truth labels
    assert rep.causal_breached_features == []
    assert rep.concept_report is not None
    assert rep.concept_report.concept_drift_confirmed is True
    assert rep.concept_report.f1_drop is not None and rep.concept_report.f1_drop > 0.20


def test_sdc_t08_s12_minimum_sample_size_guard_returns_insufficient_data(
    sdc_t08_s12_mod: Any,
) -> None:
    monitor = sdc_t08_s12_mod.MultiSignalDriftMonitor()
    ref_df = pd.DataFrame({"x": np.linspace(0, 10, 100)})
    tiny_prod = pd.DataFrame({"x": np.linspace(0, 10, 20)})
    rep = monitor.evaluate(
        model_version="v-tiny",
        ref_df=ref_df,
        prod_df=tiny_prod,
        numeric_features=["x"],
        ref_scores=np.full(100, 0.4),
        prod_scores=np.full(20, 0.4),
    )
    assert rep.severity == "INSUFFICIENT_DATA"
    assert rep.diagnosis == "INSUFFICIENT_DATA"
    assert rep.sample_size == 20


def test_sdc_t08_s12_sustained_drift_gate_suppresses_single_spikes(sdc_t08_s12_mod: Any) -> None:
    assert sdc_t08_s12_mod.sustained_drift_gate(["HEALTHY", "CRITICAL", "HEALTHY"]) == "SUPPRESS_NOISE"
    assert sdc_t08_s12_mod.sustained_drift_gate(["HEALTHY", "CRITICAL", "CRITICAL"]) == "PAGE_ONCALL"
    assert (
        sdc_t08_s12_mod.sustained_drift_gate(["CRITICAL", "CRITICAL", "HEALTHY"], required_consecutive=3)
        == "SUPPRESS_NOISE"
    )


def test_sdc_t08_s12_prometheus_isolated_collector_registry_exports_all_gauges(
    sdc_t08_s12_scenarios: dict[str, Any],
) -> None:
    metrics = sdc_t08_s12_scenarios["prometheus_metrics"]
    for metric_name in (
        "ml_feature_psi",
        "ml_feature_ks_statistic",
        "ml_feature_wasserstein_distance",
        "ml_feature_js_distance",
        "ml_categorical_chi2_pvalue",
        "ml_prediction_psi",
        "ml_embedding_cosine_shift",
        "ml_concept_drift_f1_drop",
    ):
        assert metric_name in metrics
    assert 'model_version="v3.1-concept"' in metrics
    assert 'model_version="v3.1-proxy"' in metrics


def test_sdc_t08_s12_empty_arrays_raise_value_error(sdc_t08_s12_mod: Any) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        sdc_t08_s12_mod.compute_psi([], [1.0, 2.0])
    with pytest.raises(ValueError, match="non-empty"):
        sdc_t08_s12_mod.compute_ks_test([1.0], [])


def test_sdc_t08_s12_cli_main_exits_zero(sdc_t08_s12_mod: Any) -> None:
    assert sdc_t08_s12_mod.main() == 0
