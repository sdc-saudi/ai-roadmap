"""Track 02 Level 4 Graduation Capstone: Reproducible Model Validation & Release Gate Package."""

from .gates import (
    SignedValidationReport,
    ValidationPolicyConfig,
    compute_ece,
    compute_psi_10_quantile,
    evaluate_calibration_gate,
    evaluate_drift_gate,
    evaluate_fairness_gate,
    run_validation_pipeline,
    sign_validation_report,
    verify_report_signature,
)
from .integrity import (
    FEATURE_COLS,
    PROTECTED_COL,
    REQUIRED_SCHEMA,
    DatasetIntegrityResult,
    compute_streaming_sha256,
    generate_validation_datasets,
    verify_dataset_integrity,
)
from .onnx_parity import (
    OnnxParityResult,
    build_corrupted_onnx_artifact,
    export_sklearn_pipeline_to_onnx,
    train_and_export_onnx,
    verify_onnx_parity,
)

__all__ = [
    "DatasetIntegrityResult",
    "FEATURE_COLS",
    "OnnxParityResult",
    "PROTECTED_COL",
    "REQUIRED_SCHEMA",
    "SignedValidationReport",
    "ValidationPolicyConfig",
    "build_corrupted_onnx_artifact",
    "compute_ece",
    "compute_psi_10_quantile",
    "compute_streaming_sha256",
    "evaluate_calibration_gate",
    "evaluate_drift_gate",
    "evaluate_fairness_gate",
    "export_sklearn_pipeline_to_onnx",
    "generate_validation_datasets",
    "run_validation_pipeline",
    "sign_validation_report",
    "train_and_export_onnx",
    "verify_dataset_integrity",
    "verify_onnx_parity",
    "verify_report_signature",
]
