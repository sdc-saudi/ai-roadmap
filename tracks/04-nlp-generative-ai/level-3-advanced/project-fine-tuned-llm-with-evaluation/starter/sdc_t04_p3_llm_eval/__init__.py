"""Track 04 Level 3 Capstone: Modular Bilingual LoRA SFT & Evaluation Release-Gate Package."""

from __future__ import annotations

import os
import warnings

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
warnings.filterwarnings("ignore", category=FutureWarning, module="peft")

from .curation import CuratedSample, CurationReport, curate_bilingual_corpus  # noqa: E402
from .evaluator import (  # noqa: E402
    DialectEvalSlice,
    L3ReleaseGateReport,
    ModelEvalMetrics,
    SafetyAuditSummary,
    evaluate_base_vs_tuned_release_gate,
)
from .trainer import (  # noqa: E402
    LoRATrainingArtifacts,
    LoRATrainingConfig,
    LoRATrainingSummary,
    train_and_verify_lora_sft,
)

__all__ = [
    "CuratedSample",
    "CurationReport",
    "DialectEvalSlice",
    "L3ReleaseGateReport",
    "LoRATrainingArtifacts",
    "LoRATrainingConfig",
    "LoRATrainingSummary",
    "ModelEvalMetrics",
    "SafetyAuditSummary",
    "curate_bilingual_corpus",
    "evaluate_base_vs_tuned_release_gate",
    "train_and_verify_lora_sft",
]
