"""Track 02 Level 1 Capstone Package: Leakage-Safe Tabular Churn Prediction."""

from .contracts import CostMatrixConfig, PredictionPointContract
from .dataset import (
    CYCLICAL_HOUR_COL,
    ENTITY_COL,
    HIGH_CARD_CAT_FEATURES,
    LOW_CARD_CAT_FEATURES,
    NUMERIC_FEATURES,
    POST_EVENT_LEAKY_COLUMNS,
    SAFE_FEATURES,
    TARGET_COL,
    TIME_COL,
    generate_temporal_entity_dataset,
)
from .pipeline import (
    build_leakage_free_preprocessor,
    build_model_pipelines,
    evaluate_predictions,
    run_capstone_benchmark,
    tune_threshold_on_validation,
    verify_zero_target_encoding_leakage,
)
from .splitter import (
    LockedThreeWaySplit,
    PurgedEmbargoedTimeSeriesSplit,
    SplitAuditReport,
    assert_leakage_free_split,
    build_locked_entity_temporal_split,
    build_stratified_group_cv,
)

__all__ = [
    "CYCLICAL_HOUR_COL",
    "CostMatrixConfig",
    "ENTITY_COL",
    "HIGH_CARD_CAT_FEATURES",
    "LOW_CARD_CAT_FEATURES",
    "LockedThreeWaySplit",
    "NUMERIC_FEATURES",
    "POST_EVENT_LEAKY_COLUMNS",
    "PredictionPointContract",
    "PurgedEmbargoedTimeSeriesSplit",
    "SAFE_FEATURES",
    "SplitAuditReport",
    "TARGET_COL",
    "TIME_COL",
    "assert_leakage_free_split",
    "build_leakage_free_preprocessor",
    "build_locked_entity_temporal_split",
    "build_model_pipelines",
    "build_stratified_group_cv",
    "evaluate_predictions",
    "generate_temporal_entity_dataset",
    "run_capstone_benchmark",
    "tune_threshold_on_validation",
    "verify_zero_target_encoding_leakage",
]
