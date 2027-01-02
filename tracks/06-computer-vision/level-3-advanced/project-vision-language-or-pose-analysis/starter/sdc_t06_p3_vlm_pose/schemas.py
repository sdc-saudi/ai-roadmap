"""Strict Pydantic v2 schemas for Track 06 Level 3 Capstone."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class CapstoneConfig(BaseModel):
    """Execution and release-gate threshold configuration."""

    model_config = ConfigDict(extra="forbid")

    seed: int = Field(default=42, ge=0)
    pose_epochs: int = Field(default=24, ge=1, le=200)
    action_epochs: int = Field(default=16, ge=1, le=200)
    robust_epochs: int = Field(default=6, ge=1, le=200)
    pgd_steps: int = Field(default=7, ge=2, le=60)
    min_pck: float = Field(default=0.80, ge=0.0, le=1.0)
    min_oks: float = Field(default=0.65, ge=0.0, le=1.0)
    min_action_grouped_acc: float = Field(default=0.85, ge=0.0, le=1.0)
    min_grounding_iou: float = Field(default=0.85, ge=0.0, le=1.0)
    max_pope_hallucination: float = Field(default=0.20, ge=0.0, le=1.0)
    min_patchcore_auroc: float = Field(default=0.90, ge=0.0, le=1.0)
    min_worst_group_acc: float = Field(default=0.82, ge=0.0, le=1.0)
    max_disparity_gap: float = Field(default=0.14, ge=0.0, le=1.0)


class PoseVideoMetrics(BaseModel):
    """Optical flow, GroupNorm 2D heatmap pose (PCK/OKS), and (2+1)D action leakage audit."""

    model_config = ConfigDict(extra="forbid")

    farneback_mean_flow_mag: float = Field(ge=0.0)
    pose_pck_015: float = Field(ge=0.0, le=1.0)
    pose_coco_oks: float = Field(ge=0.0, le=1.0)
    action_grouped_acc: float = Field(ge=0.0, le=1.0)
    action_leaked_acc: float = Field(ge=0.0, le=1.0)
    leakage_inflation_gap: float
    leakage_audit_detected: bool


class VLMGroundingMetrics(BaseModel):
    """Dynamic tiling vs squash, PixelShuffle 4x compression, offline Qwen2 & POPE audit."""

    model_config = ConfigDict(extra="forbid")

    squash_psnr_db: float
    tiled_psnr_db: float
    psnr_gain_db: float
    raw_visual_tokens: int = Field(ge=1)
    compressed_visual_tokens: int = Field(ge=1)
    pixelshuffle_compression_ratio: float = Field(ge=1.0)
    qwen2_logits_shape: list[int]
    mean_grounding_iou: float = Field(ge=0.0, le=1.0)
    wrong_aspect_iou: float = Field(ge=0.0, le=1.0)
    pope_yes_biased_hallucination: float = Field(ge=0.0, le=1.0)
    pope_grounded_hallucination: float = Field(ge=0.0, le=1.0)
    pope_grounded_f1: float = Field(ge=0.0, le=1.0)


class RobustnessMetrics(BaseModel):
    """PatchCore anomaly AUROC, visual drift alerts, PGD physical patch & subgroup bias."""

    model_config = ConfigDict(extra="forbid")

    patchcore_image_auroc: float = Field(ge=0.0, le=1.0)
    drift_clean_alert: bool
    drift_defocus_alert: bool
    drift_low_light_psi: float = Field(ge=0.0)
    drift_hsv_wasserstein: float = Field(ge=0.0)
    adv_std_clean_acc: float = Field(ge=0.0, le=1.0)
    adv_std_patched_acc: float = Field(ge=0.0, le=1.0)
    adv_defended_patched_acc: float = Field(ge=0.0, le=1.0)
    subgroup_std_worst_acc: float = Field(ge=0.0, le=1.0)
    subgroup_hardened_worst_acc: float = Field(ge=0.0, le=1.0)
    subgroup_hardened_acc_gap: float = Field(ge=0.0, le=1.0)
    subgroup_hardened_fpr_gap: float = Field(ge=0.0, le=1.0)


class SafeTensorsAudit(BaseModel):
    """SafeTensors SHA-256 integrity and strict <1e-6 reload parity audit."""

    model_config = ConfigDict(extra="forbid")

    pose_sha256: str = Field(min_length=64, max_length=64)
    action_sha256: str = Field(min_length=64, max_length=64)
    pose_reload_max_diff: float = Field(ge=0.0)
    action_reload_max_diff: float = Field(ge=0.0)
    reload_parity_passed: bool


class ReleaseGateDecision(BaseModel):
    """Aggregated go/no-go release gate decision."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    failed_checks: list[str]


class CapstoneReport(BaseModel):
    """Complete Pydantic v2 JSON report emitted by the L3 Capstone CLI."""

    model_config = ConfigDict(extra="forbid")

    seed: int
    pose_video: PoseVideoMetrics
    vlm_grounding: VLMGroundingMetrics
    robustness: RobustnessMetrics
    safetensors: SafeTensorsAudit
    release_gate: ReleaseGateDecision
