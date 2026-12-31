"""Strict Pydantic v2 schemas for Track 06 Level 2 Detection, Segmentation & ByteTrack Capstone."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class CapstoneP2Config(BaseModel):
    """Deterministic configuration for the multi-scale FPN + U-Net + ByteTrack video benchmark."""

    model_config = ConfigDict(extra="forbid")

    seed: int = 42
    frame_size: int = Field(default=64, ge=64, le=96)
    num_classes: int = 3
    train_clips: int = Field(default=2, ge=1)
    val_clips: int = Field(default=1, ge=1)
    frames_per_clip: int = Field(default=8, ge=6)
    det_epochs: int = Field(default=12, ge=1)
    seg_epochs: int = Field(default=12, ge=1)
    lr: float = Field(default=1.3e-2, gt=0.0)
    nms_iou_thresh: float = Field(default=0.25, gt=0.0, lt=1.0)
    bytetrack_high_thresh: float = Field(default=0.38, gt=0.0, lt=1.0)
    bytetrack_low_thresh: float = Field(default=0.16, gt=0.0, lt=1.0)
    verify_onnx: bool = True
    min_map_50_95: float = Field(default=0.45, ge=0.0, le=1.0)
    min_miou: float = Field(default=0.70, ge=0.0, le=1.0)
    min_idf1: float = Field(default=0.82, ge=0.0, le=1.0)
    max_id_switches: int = Field(default=1, ge=0)


class AugmentationSyncAudit(BaseModel):
    """Verification report for synchronized `torchvision.transforms.v2` image+box+mask transforms."""

    model_config = ConfigDict(extra="forbid")

    box_flip_exact: bool
    mask_image_pixel_diff: float
    synchronized_passed: bool


class ScaleDetectionMetrics(BaseModel):
    """COCO multi-threshold `mAP@[0.50:0.95]` with small / medium / large scale breakdown."""

    model_config = ConfigDict(extra="forbid")

    map_50_95: float
    map_50: float
    map_75: float
    map_small: float
    map_medium: float
    map_large: float


class DenseSegmentationMetrics(BaseModel):
    """NaN-safe semantic `mIoU` and morphological `Boundary F1` metrics."""

    model_config = ConfigDict(extra="forbid")

    miou: float
    boundary_f1: float
    per_class_iou: dict[str, float]
    nan_safe_empty_class_verified: bool


class TrackingBenchmarkMetrics(BaseModel):
    """Trajectory-verified multi-object tracking metrics comparing ByteTrack vs single-stage SORT."""

    model_config = ConfigDict(extra="forbid")

    bytetrack_mota: float
    bytetrack_idf1: float
    bytetrack_id_switches: int
    bytetrack_stage2_rescues: int
    sort_high_mota: float
    sort_high_idf1: float
    sort_high_id_switches: int


class SafeTensorsManifest(BaseModel):
    """Cryptographic SHA-256 and numerical reload parity report for `.safetensors` checkpoints."""

    model_config = ConfigDict(extra="forbid")

    detector_sha256: str
    segmenter_sha256: str
    detector_reload_max_diff: float
    segmenter_reload_max_diff: float
    reload_parity_passed: bool


class ONNXParityManifest(BaseModel):
    """ONNX Runtime CPU execution provider numerical parity report (`max_abs_diff < 1e-4`)."""

    model_config = ConfigDict(extra="forbid")

    opset_version: int
    detector_onnx_max_diff: float
    segmenter_onnx_max_diff: float
    onnx_parity_passed: bool


class CorruptionSliceMetrics(BaseModel):
    """Detection and segmentation performance on a `cv2` visual corruption slice."""

    model_config = ConfigDict(extra="forbid")

    slice_name: str
    map_50: float
    miou: float


class ReleaseGateDecision(BaseModel):
    """Multi-criteria production release gate verdict."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    checks: dict[str, bool]
    failed_checks: list[str]


class CapstoneP2Report(BaseModel):
    """Top-level Pydantic v2 report emitted by `sdc_t06_p2_det_seg_track`."""

    model_config = ConfigDict(extra="forbid")

    config: CapstoneP2Config
    augmentation_audit: AugmentationSyncAudit
    detection: ScaleDetectionMetrics
    segmentation: DenseSegmentationMetrics
    tracking: TrackingBenchmarkMetrics
    safetensors: SafeTensorsManifest
    onnx_runtime: ONNXParityManifest
    corruption_slices: dict[str, CorruptionSliceMetrics]
    release_gate: ReleaseGateDecision
