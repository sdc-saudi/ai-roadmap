"""Level 2 Capstone Package: Leak-Free 3-Model Tabular Benchmark, Optuna HPO, Calibration, TreeSHAP & Error Slicing."""

from __future__ import annotations

from .calibration_and_threshold import (
    CalibrationThresholdResult,
    expected_business_cost,
    expected_calibration_error,
    run_calibration_and_threshold_pipeline,
)
from .dataset import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    BenchmarkDatasetSplit,
    DatasetConfig,
    generate_imbalanced_grouped_dataset,
)
from .explain_and_slice import (
    BenchmarkReport,
    CohortSliceReport,
    ModelLeaderboardEntry,
    run_treeshap_and_error_slicing,
)
from .models_and_hpo import (
    BenchmarkModelSuiteResult,
    HPOConfig,
    run_three_model_benchmark_with_optuna,
)
from .run_benchmark import run_full_benchmark

__all__ = [
    "BenchmarkDatasetSplit",
    "BenchmarkModelSuiteResult",
    "BenchmarkReport",
    "CATEGORICAL_FEATURES",
    "CalibrationThresholdResult",
    "CohortSliceReport",
    "DatasetConfig",
    "HPOConfig",
    "ModelLeaderboardEntry",
    "NUMERIC_FEATURES",
    "expected_business_cost",
    "expected_calibration_error",
    "generate_imbalanced_grouped_dataset",
    "run_calibration_and_threshold_pipeline",
    "run_full_benchmark",
    "run_three_model_benchmark_with_optuna",
    "run_treeshap_and_error_slicing",
]
