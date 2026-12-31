"""Track 06 Level 2 Capstone: Multi-Scale FPN Detection, U-Net Segmentation & ByteTrack Video Package."""

from __future__ import annotations

from .cli import main
from .dataset import (
    apply_corruption_slice,
    apply_synchronized_v2_flip,
    generate_multiscale_video_dataset,
    verify_transforms_v2_sync_contract,
)
from .evaluator import (
    compute_coco_map_metrics,
    compute_nan_safe_miou_and_boundary_f1,
    evaluate_capstone_pipeline,
)
from .models import (
    CompactFPNDetector,
    CompactUNetSegmenter,
    decode_fpn_detections,
    export_and_verify_onnx_models,
    save_and_verify_safetensors_models,
    train_detector_and_segmenter,
)
from .schemas import (
    AugmentationSyncAudit,
    CapstoneP2Config,
    CapstoneP2Report,
    CorruptionSliceMetrics,
    DenseSegmentationMetrics,
    ONNXParityManifest,
    ReleaseGateDecision,
    SafeTensorsManifest,
    ScaleDetectionMetrics,
    TrackingBenchmarkMetrics,
)
from .tracker import (
    BoxKalmanFilter7D,
    ByteTrackVideoTracker,
    evaluate_video_tracking_clips,
    hungarian_iou_match,
)

__all__ = [
    "AugmentationSyncAudit",
    "BoxKalmanFilter7D",
    "ByteTrackVideoTracker",
    "CapstoneP2Config",
    "CapstoneP2Report",
    "CompactFPNDetector",
    "CompactUNetSegmenter",
    "CorruptionSliceMetrics",
    "DenseSegmentationMetrics",
    "ONNXParityManifest",
    "ReleaseGateDecision",
    "SafeTensorsManifest",
    "ScaleDetectionMetrics",
    "TrackingBenchmarkMetrics",
    "apply_corruption_slice",
    "apply_synchronized_v2_flip",
    "compute_coco_map_metrics",
    "compute_nan_safe_miou_and_boundary_f1",
    "decode_fpn_detections",
    "evaluate_capstone_pipeline",
    "evaluate_video_tracking_clips",
    "export_and_verify_onnx_models",
    "generate_multiscale_video_dataset",
    "hungarian_iou_match",
    "main",
    "save_and_verify_safetensors_models",
    "train_detector_and_segmenter",
    "verify_transforms_v2_sync_contract",
]
