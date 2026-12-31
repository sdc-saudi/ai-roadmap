"""Pydantic v2 structured schemas for the Track 06 Level 1 Vision QC Capstone."""

from __future__ import annotations

from pydantic import BaseModel, Field


class VisionQCConfig(BaseModel):
    """Deterministic configuration for the Vision QC ingestion, training, and evaluation pipeline."""

    seed: int = Field(default=42, ge=0)
    image_size: int = Field(default=48, ge=32, le=256)
    n_train_per_class: int = Field(default=40, ge=16)
    n_val_per_class: int = Field(default=16, ge=8)
    n_test_per_class: int = Field(default=20, ge=8)
    epochs: int = Field(default=15, ge=2)
    batch_size: int = Field(default=32, ge=4)
    lr: float = Field(default=6e-3, gt=0.0)
    phash_threshold: int = Field(default=10, ge=1, le=32)
    min_clean_macro_f1: float = Field(default=0.82, ge=0.0, le=1.0)
    min_gradcam_fg_ratio: float = Field(default=0.45, ge=0.0, le=1.0)
    max_clean_ece: float = Field(default=0.25, ge=0.0, le=1.0)
    max_color_probe_acc: float = Field(default=0.42, ge=0.0, le=1.0)


class ExifAuditResult(BaseModel):
    """Result of the in-memory EXIF Tag-6 orientation round-trip self-check."""

    raw_shape: tuple[int, int]
    transposed_shape: tuple[int, int]
    exif_tag6_fixed: bool


class LeakageAuditReport(BaseModel):
    """Combined anti-shortcut and DCT pHash burst-leakage audit report."""

    class_mean_luminance: dict[str, float]
    luminance_spread: float
    color_luminance_probe_acc: float
    color_shortcut_free: bool
    train_test_phash_leaks: int
    burst_detector_caught_injected: int
    burst_detector_recall: float
    phash_leakage_free: bool


class CheckpointManifest(BaseModel):
    """SafeTensors weight artifact manifest with SHA-256 integrity and numerical reload parity."""

    artifact_path: str
    sha256: str
    num_tensors: int
    total_params: int
    reload_max_abs_diff: float
    reload_parity_passed: bool


class SliceMetrics(BaseModel):
    """Per-corruption-slice accuracy, Macro-F1, and Expected Calibration Error."""

    accuracy: float
    macro_f1: float
    ece: float


class ModelComparisonEntry(BaseModel):
    """Comparison metrics for classical HOG+LogReg baseline vs PyTorch CNN."""

    model_name: str
    clean_accuracy: float
    clean_macro_f1: float
    clean_ece: float
    train_seconds: float
    params_or_features: int


class ReleaseGateDecision(BaseModel):
    """Automated production release gate checks."""

    exif_safe: bool
    color_shortcut_free: bool
    phash_leakage_free: bool
    reload_parity_ok: bool
    clean_f1_ok: bool
    gradcam_fg_ok: bool
    calibration_ece_ok: bool
    passed: bool
    failed_checks: list[str]


class VisionQCReport(BaseModel):
    """Top-level structured JSON release report for Track 06 Level 1 Capstone."""

    config: VisionQCConfig
    exif_audit: ExifAuditResult
    leakage_audit: LeakageAuditReport
    models: list[ModelComparisonEntry]
    checkpoint: CheckpointManifest
    gradcam_fg_attribution_ratio: float
    corruption_slices: dict[str, SliceMetrics]
    torchvision_backbone_verified: dict[str, object]
    release_gate: ReleaseGateDecision
