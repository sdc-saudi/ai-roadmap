"""Track 06 Level 1 Capstone: Modular Computer Vision Quality Inspection & Classification Package."""

from .cli import main
from .evaluator import compute_ece, compute_gradcam_fg_ratio, evaluate_vision_qc_pipeline
from .ingestion import (
    CLASS_NAMES,
    compute_phash_64,
    detect_cross_split_phash_leaks,
    generate_debiased_inspection_dataset,
    load_exif_safe_rgb,
    verify_exif_tag6_roundtrip,
    verify_no_color_luminance_shortcut,
)
from .models import (
    CompactVisionQCCNN,
    build_torchvision_backbone,
    save_and_verify_safetensors,
    train_classical_hog_baseline,
    train_pytorch_cnn_v2,
)
from .schemas import VisionQCConfig, VisionQCReport

__all__ = [
    "CLASS_NAMES",
    "CompactVisionQCCNN",
    "VisionQCConfig",
    "VisionQCReport",
    "build_torchvision_backbone",
    "compute_ece",
    "compute_gradcam_fg_ratio",
    "compute_phash_64",
    "detect_cross_split_phash_leaks",
    "evaluate_vision_qc_pipeline",
    "generate_debiased_inspection_dataset",
    "load_exif_safe_rgb",
    "main",
    "save_and_verify_safetensors",
    "train_classical_hog_baseline",
    "train_pytorch_cnn_v2",
    "verify_exif_tag6_roundtrip",
    "verify_no_color_luminance_shortcut",
]
