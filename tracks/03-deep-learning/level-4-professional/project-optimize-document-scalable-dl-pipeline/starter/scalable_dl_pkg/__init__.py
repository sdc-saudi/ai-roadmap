"""Track 03 Level 4 Capstone Package: Scalable, Compressed, ONNX-Verified & Audited DL Pipeline."""

from __future__ import annotations

from .audit_and_cli import (
    DEFAULT_MODEL_CARD_YAML,
    PipelineReleaseConfig,
    ReleaseAuditReport,
    compute_calibration_ece,
    compute_fgsm_accuracy,
    compute_multiseed_student_t,
    evaluate_subgroup_accuracy,
    main,
    run_release_pipeline,
    validate_model_card_pdpl,
)
from .compress_and_export import (
    CompressionExportAudit,
    LoRALinear,
    audit_per_channel_int8,
    export_safetensors_with_manifest,
    export_to_onnx,
    inject_lora_adapters,
    merge_lora_weights,
    verify_onnx_parity,
)
from .data_and_model import (
    DatasetBundle,
    ScalableSwiGLUNet,
    SwiGLUBlock,
    compute_streaming_sha256,
    load_dataset_from_csv,
    save_multicohort_dataset_csv,
    train_with_bf16_and_grad_accum,
    verify_grad_accum_parity,
)

__all__ = [
    "CompressionExportAudit",
    "DEFAULT_MODEL_CARD_YAML",
    "DatasetBundle",
    "LoRALinear",
    "PipelineReleaseConfig",
    "ReleaseAuditReport",
    "ScalableSwiGLUNet",
    "SwiGLUBlock",
    "audit_per_channel_int8",
    "compute_calibration_ece",
    "compute_fgsm_accuracy",
    "compute_multiseed_student_t",
    "compute_streaming_sha256",
    "evaluate_subgroup_accuracy",
    "export_safetensors_with_manifest",
    "export_to_onnx",
    "inject_lora_adapters",
    "load_dataset_from_csv",
    "main",
    "merge_lora_weights",
    "run_release_pipeline",
    "save_multicohort_dataset_csv",
    "train_with_bf16_and_grad_accum",
    "validate_model_card_pdpl",
    "verify_grad_accum_parity",
    "verify_onnx_parity",
]
