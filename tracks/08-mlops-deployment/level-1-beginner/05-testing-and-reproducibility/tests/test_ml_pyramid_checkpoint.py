"""Proof-of-Build test suite for Track 08 / Station 05 (ML Test Pyramid & Reproducibility)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandera.pandas as pa
import pytest


def test_pandera_accepts_valid_training_and_feature_batches(
    sdc_t08_s05_mod: Any, sdc_t08_s05_datasets: tuple[Any, Any]
) -> None:
    train_df, eval_df = sdc_t08_s05_datasets
    validated_train = sdc_t08_s05_mod.validate_training_batch(train_df)
    validated_feat = sdc_t08_s05_mod.validate_feature_batch(
        eval_df[list(sdc_t08_s05_mod.ALL_FEATURE_COLUMNS)]
    )
    assert len(validated_train) == 600
    assert len(validated_feat) == 300


def test_pandera_rejects_missing_and_extra_columns_schema_drift(
    sdc_t08_s05_mod: Any, sdc_t08_s05_datasets: tuple[Any, Any]
) -> None:
    _, eval_df = sdc_t08_s05_datasets
    base = eval_df[list(sdc_t08_s05_mod.ALL_FEATURE_COLUMNS)].iloc[:5].copy()

    missing_col_df = base.drop(columns=["credit_utilization"])
    with pytest.raises(pa.errors.SchemaErrors):
        sdc_t08_s05_mod.validate_feature_batch(missing_col_df)

    extra_col_df = base.copy()
    extra_col_df["unexpected_drift_col"] = 1.0
    with pytest.raises(pa.errors.SchemaErrors):
        sdc_t08_s05_mod.validate_feature_batch(extra_col_df)


def test_pandera_rejects_nulls_and_non_finite_numeric_values(
    sdc_t08_s05_mod: Any, sdc_t08_s05_datasets: tuple[Any, Any]
) -> None:
    _, eval_df = sdc_t08_s05_datasets
    null_df = eval_df[list(sdc_t08_s05_mod.ALL_FEATURE_COLUMNS)].iloc[:5].copy()
    null_df.loc[null_df.index[0], "debt_ratio"] = np.nan
    with pytest.raises(pa.errors.SchemaErrors):
        sdc_t08_s05_mod.validate_feature_batch(null_df)

    inf_df = eval_df[list(sdc_t08_s05_mod.ALL_FEATURE_COLUMNS)].iloc[:5].copy()
    inf_df.loc[inf_df.index[1], "income_norm"] = np.inf
    with pytest.raises(pa.errors.SchemaErrors):
        sdc_t08_s05_mod.validate_feature_batch(inf_df)


def test_pandera_rejects_invalid_region_and_out_of_range_features(
    sdc_t08_s05_mod: Any, sdc_t08_s05_datasets: tuple[Any, Any]
) -> None:
    _, eval_df = sdc_t08_s05_datasets
    bad_region = eval_df[list(sdc_t08_s05_mod.ALL_FEATURE_COLUMNS)].iloc[:5].copy()
    bad_region.loc[bad_region.index[0], "region"] = "mars-colony-1"
    with pytest.raises(pa.errors.SchemaErrors):
        sdc_t08_s05_mod.validate_feature_batch(bad_region)

    bad_range = eval_df[list(sdc_t08_s05_mod.ALL_FEATURE_COLUMNS)].iloc[:5].copy()
    bad_range.loc[bad_range.index[0], "credit_utilization"] = 1.45
    with pytest.raises(pa.errors.SchemaErrors):
        sdc_t08_s05_mod.validate_feature_batch(bad_range)


def test_deterministic_seed_reproducibility_produces_identical_onnx_sha256(
    sdc_t08_s05_mod: Any, sdc_t08_s05_datasets: tuple[Any, Any], tmp_path: Path
) -> None:
    train_df, _ = sdc_t08_s05_datasets
    pipe_a = sdc_t08_s05_mod.train_pipeline(train_df, include_region=False, seed=42)
    pipe_b = sdc_t08_s05_mod.train_pipeline(train_df, include_region=False, seed=42)
    pipe_other = sdc_t08_s05_mod.train_pipeline(train_df, include_region=False, seed=99)

    sha_a = sdc_t08_s05_mod.export_pipeline_to_onnx(pipe_a, tmp_path / "m_a.onnx", include_region=False)
    sha_b = sdc_t08_s05_mod.export_pipeline_to_onnx(pipe_b, tmp_path / "m_b.onnx", include_region=False)
    sha_other = sdc_t08_s05_mod.export_pipeline_to_onnx(pipe_other, tmp_path / "m_99.onnx", include_region=False)

    assert len(sha_a) == 64
    assert sha_a == sha_b
    assert sha_a != sha_other


def test_sklearn_and_onnxruntime_parity_for_fixed_invariant_pipeline(
    sdc_t08_s05_mod: Any, sdc_t08_s05_datasets: tuple[Any, Any], tmp_path: Path
) -> None:
    train_df, eval_df = sdc_t08_s05_datasets
    pipe = sdc_t08_s05_mod.train_pipeline(train_df, include_region=False, seed=42)
    onnx_path = tmp_path / "fixed_model.onnx"
    sdc_t08_s05_mod.export_pipeline_to_onnx(pipe, onnx_path, include_region=False)

    parity = sdc_t08_s05_mod.verify_onnx_parity(
        pipe,
        onnx_path,
        eval_df[list(sdc_t08_s05_mod.ALL_FEATURE_COLUMNS)],
        include_region=False,
        atol=1e-5,
    )
    assert parity.allclose is True
    assert parity.max_abs_diff <= 1e-5
    assert parity.label_agreement == 1.0


def test_sklearn_and_onnxruntime_parity_for_leaky_onehot_pipeline(
    sdc_t08_s05_mod: Any, sdc_t08_s05_datasets: tuple[Any, Any], tmp_path: Path
) -> None:
    train_df, eval_df = sdc_t08_s05_datasets
    pipe = sdc_t08_s05_mod.train_pipeline(train_df, include_region=True, seed=42)
    onnx_path = tmp_path / "leaky_model.onnx"
    sdc_t08_s05_mod.export_pipeline_to_onnx(pipe, onnx_path, include_region=True)

    parity = sdc_t08_s05_mod.verify_onnx_parity(
        pipe,
        onnx_path,
        eval_df[list(sdc_t08_s05_mod.ALL_FEATURE_COLUMNS)],
        include_region=True,
        atol=1e-5,
    )
    assert parity.allclose is True
    assert parity.max_abs_diff <= 1e-5
    assert parity.label_agreement == 1.0


def test_leaky_model_genuinely_fails_region_invariance_test(
    sdc_t08_s05_mod: Any, sdc_t08_s05_datasets: tuple[Any, Any]
) -> None:
    train_df, _ = sdc_t08_s05_datasets
    leaky_pipe = sdc_t08_s05_mod.train_pipeline(train_df, include_region=True, seed=42)
    report = sdc_t08_s05_mod.run_region_invariance_test(leaky_pipe, include_region=True)

    assert report.passed is False
    assert report.max_region_delta > 0.05
    assert report.sample_region_probs["riyadh-1"] > report.sample_region_probs["dammam-1"]


def test_fixed_fairness_invariant_model_passes_region_invariance_test(
    sdc_t08_s05_mod: Any, sdc_t08_s05_datasets: tuple[Any, Any]
) -> None:
    train_df, _ = sdc_t08_s05_datasets
    fixed_pipe = sdc_t08_s05_mod.train_pipeline(train_df, include_region=False, seed=42)
    report = sdc_t08_s05_mod.run_region_invariance_test(fixed_pipe, include_region=False)

    assert report.passed is True
    assert report.max_region_delta <= 1e-6


def test_directional_monotonicity_on_debt_ratio_and_late_payments(
    sdc_t08_s05_mod: Any, sdc_t08_s05_datasets: tuple[Any, Any]
) -> None:
    train_df, _ = sdc_t08_s05_datasets
    fixed_pipe = sdc_t08_s05_mod.train_pipeline(train_df, include_region=False, seed=42)
    report = sdc_t08_s05_mod.run_directional_monotonicity_test(fixed_pipe)

    assert report.debt_ratio_strictly_increasing is True
    assert report.late_payments_strictly_increasing is True
    assert report.passed is True
    assert report.debt_ratio_probs[-1] - report.debt_ratio_probs[0] > 0.30
    assert report.late_payments_probs[-1] - report.late_payments_probs[0] > 0.30


def test_regional_slice_performance_gate_passes_on_clean_eval(
    sdc_t08_s05_mod: Any, sdc_t08_s05_datasets: tuple[Any, Any]
) -> None:
    train_df, eval_df = sdc_t08_s05_datasets
    fixed_pipe = sdc_t08_s05_mod.train_pipeline(train_df, include_region=False, seed=42)
    slices = sdc_t08_s05_mod.evaluate_region_slices(fixed_pipe, eval_df)

    assert slices.passed is True
    assert set(slices.per_region_accuracy.keys()) == set(sdc_t08_s05_mod.ALLOWED_REGIONS)
    assert slices.min_region_accuracy >= 0.75


def test_cpu_vs_cuda_determinism_boundary_policies(sdc_t08_s05_mod: Any) -> None:
    cpu = sdc_t08_s05_mod.get_determinism_boundary_policy("cpu")
    cuda = sdc_t08_s05_mod.get_determinism_boundary_policy("cuda")

    assert cpu.exact_bitwise_expected is True
    assert cpu.probability_atol <= 1e-5
    assert "OMP_NUM_THREADS" in cpu.required_env_vars

    assert cuda.exact_bitwise_expected is False
    assert cuda.probability_atol > cpu.probability_atol
    assert cuda.required_env_vars["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    assert any("torch.use_deterministic_algorithms" in f for f in cuda.required_runtime_flags)


def test_full_pyramid_demo_in_isolated_tmp_path(sdc_t08_s05_mod: Any, tmp_path: Path) -> None:
    summary = sdc_t08_s05_mod.run_full_pyramid_demo(tmp_path)
    assert summary["contract_rejected_invalid_region"] is True
    assert summary["reproducible_sha_match"] is True
    assert summary["different_seed_changes_sha"] is True
    assert summary["invariance_leaky"]["passed"] is False
    assert summary["invariance_fixed"]["passed"] is True
    assert summary["directional_fixed"]["passed"] is True


def test_station05_main_entrypoint_succeeds(sdc_t08_s05_mod: Any) -> None:
    assert sdc_t08_s05_mod.main() == 0
