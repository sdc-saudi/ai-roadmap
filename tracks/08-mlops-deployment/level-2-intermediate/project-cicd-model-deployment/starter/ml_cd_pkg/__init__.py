"""Level 2 Capstone package: ML CI/CD, MLflow 3.x Aliases, ONNX Runtime & Progressive Canary Router."""

from .contracts import (
    FEATURE_NAMES,
    INFERENCE_SCHEMA,
    TRAINING_SCHEMA,
    build_credit_risk_datasets,
    validate_inference_frame,
    validate_training_frame,
)
from .promotion_gate import (
    evaluate_and_promote_challenger,
    instant_rollback_to_previous,
)
from .router_app import (
    audit_capstone_infra,
    create_canary_router_app,
    run_progressive_canary_rollout,
)
from .schemas import (
    ArtifactProvenance,
    CanaryStageSummary,
    InfraAuditSummary,
    PredictRequest,
    PredictResponse,
    PromotionGateDecision,
    RouterDeploymentReport,
)
from .train_and_register import (
    create_isolated_mlflow_client,
    inspect_mlflow_sqlite_backend,
    train_export_and_register_challenger,
)

__all__ = [
    "FEATURE_NAMES",
    "INFERENCE_SCHEMA",
    "TRAINING_SCHEMA",
    "ArtifactProvenance",
    "CanaryStageSummary",
    "InfraAuditSummary",
    "PredictRequest",
    "PredictResponse",
    "PromotionGateDecision",
    "RouterDeploymentReport",
    "audit_capstone_infra",
    "build_credit_risk_datasets",
    "create_canary_router_app",
    "create_isolated_mlflow_client",
    "evaluate_and_promote_challenger",
    "inspect_mlflow_sqlite_backend",
    "instant_rollback_to_previous",
    "run_progressive_canary_rollout",
    "train_export_and_register_challenger",
    "validate_inference_frame",
    "validate_training_frame",
]
