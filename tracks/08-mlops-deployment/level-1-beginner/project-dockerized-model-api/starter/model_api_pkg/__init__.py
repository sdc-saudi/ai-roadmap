"""Track 08 Level 1 Capstone: Production Dockerized FastAPI + ONNX Model API package."""

from __future__ import annotations

from .app import (
    audit_compose_yaml,
    audit_container_bundle,
    audit_dockerfile,
    audit_dockerignore,
    create_model_api_app,
)
from .contracts import (
    ALLOWED_REGIONS,
    ALL_FEATURE_COLUMNS,
    FEATURE_CONTRACT,
    NUMERIC_FEATURES,
    TRAINING_CONTRACT,
    validate_inference_dataframe,
    validate_training_dataframe,
)
from .schemas import (
    ArtifactManifest,
    ContainerAuditReport,
    HealthResponse,
    ParityReport,
    PredictionItem,
    PredictRequest,
    PredictResponse,
    ReadinessResponse,
    RiskFeatureRow,
)
from .training import (
    compute_sha256,
    generate_credit_risk_dataset,
    train_and_export_onnx,
    verify_sklearn_onnx_parity,
)

__all__ = [
    "ALLOWED_REGIONS",
    "ALL_FEATURE_COLUMNS",
    "ArtifactManifest",
    "ContainerAuditReport",
    "FEATURE_CONTRACT",
    "HealthResponse",
    "NUMERIC_FEATURES",
    "ParityReport",
    "PredictRequest",
    "PredictResponse",
    "PredictionItem",
    "ReadinessResponse",
    "RiskFeatureRow",
    "TRAINING_CONTRACT",
    "audit_compose_yaml",
    "audit_container_bundle",
    "audit_dockerfile",
    "audit_dockerignore",
    "compute_sha256",
    "create_model_api_app",
    "generate_credit_risk_dataset",
    "train_and_export_onnx",
    "validate_inference_dataframe",
    "validate_training_dataframe",
    "verify_sklearn_onnx_parity",
]
