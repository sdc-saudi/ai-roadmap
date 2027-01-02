#!/usr/bin/env python3
"""Track 06 / Station 19 — Computer Vision Privacy, De-Pixelation Irreversibility,
Subgroup Disparity, C2PA Provenance, EU AI Act Biometric Risk & Saudi SDAIA/PDPL CLI Gate.

Strictly offline using OpenCV (cv2), NumPy, hashlib/hmac (SHA-256 & C2PA manifest binding),
and Pydantic v2 structured validation with deterministic CLI exit codes (0 = APPROVED, 1 = BLOCKED).
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

cv2.setNumThreads(1)

Box = tuple[int, int, int, int]  # (x1, y1, x2, y2)
RedactionMethod = Literal["none", "naive_pixelation_8x8", "solid_fill", "heavy_blur_plus_noise"]
DetectorMode = Literal["uncalibrated", "calibrated"]
EuAiActTier = Literal["prohibited_article_5", "high_risk_annex_iii", "limited_risk_article_50"]

APPROVED_DATASET_LICENSES = frozenset({"CC-BY-4.0", "Apache-2.0", "KSA-Enterprise-DP-Signed"})
KSA_APPROVED_REGIONS = frozenset({"ksa-riyadh", "ksa-jeddah", "ksa-dammam"})
C2PA_SIGNING_SECRET = b"sdc-t06-s19-c2pa-claim-key-v1"


# ---------------------------------------------------------------------------
# Pydantic v2 Strict Audit Report Contracts
# ---------------------------------------------------------------------------


class RedactionIrreversibilityMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    detector_mode: DetectorMode
    redaction_method: RedactionMethod
    total_gt_pii_regions: int = Field(ge=1)
    detected_regions_count: int = Field(ge=0)
    matched_true_positives: int = Field(ge=0)
    missed_pii_false_negatives: int = Field(ge=0)
    redaction_recall: float = Field(ge=0.0, le=1.0)
    reid_top1_attack_accuracy: float = Field(ge=0.0, le=1.0)
    mean_max_template_ncc: float = Field(ge=-1.0, le=1.0)
    irreversible_under_depixelation: bool


class CohortDisparityRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cohort_id: str
    illumination: str
    skin_tone_group: str
    camera_quality: str
    tpr: float = Field(ge=0.0, le=1.0)
    fpr: float = Field(ge=0.0, le=1.0)
    accuracy: float = Field(ge=0.0, le=1.0)


class SubgroupDisparityReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    calibrated: bool
    cohorts: list[CohortDisparityRow]
    worst_group_tpr: float = Field(ge=0.0, le=1.0)
    max_group_fpr: float = Field(ge=0.0, le=1.0)
    tpr_disparity_gap: float = Field(ge=0.0, le=1.0)
    fpr_disparity_gap: float = Field(ge=0.0, le=1.0)
    parity_gate_passed: bool


class C2paProvenanceReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    license_id: str
    asset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    manifest_hmac_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    hard_binding_verified: bool
    signature_verified: bool
    c2pa_assertions_present: bool
    biometric_consent_verified: bool
    provenance_gate_passed: bool
    issues: list[str]


class EuAiActClassification(BaseModel):
    model_config = ConfigDict(extra="forbid")

    risk_tier: EuAiActTier
    untargeted_facial_scraping: bool
    workplace_emotion_inference: bool
    public_realtime_biometric_id_without_warrant: bool
    remote_biometric_identification: bool
    synthetic_content_generated: bool
    mandatory_controls: list[str]
    prohibited_violation: bool


class VisionPrivacyReleaseReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    profile_name: str
    decision: Literal["APPROVED", "BLOCKED"]
    exit_code: Literal[0, 1]
    ksa_data_region: str
    raw_retention_hours: int = Field(ge=0)
    biometric_embeddings_persisted: bool
    redaction_audit: RedactionIrreversibilityMetrics
    naive_8x8_baseline_leak_acc: float = Field(ge=0.0, le=1.0)
    subgroup_audit: SubgroupDisparityReport
    provenance_audit: C2paProvenanceReport
    eu_ai_act: EuAiActClassification
    blocking_reasons: list[str]


# ---------------------------------------------------------------------------
# 1. Synthetic CCTV Face & License-Plate Scene Synthesis + Gallery Templates
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SyntheticCctvFrame:
    frame_id: int
    rgb: np.ndarray
    gt_regions: list[tuple[str, int, Box]]  # (kind: "face"|"plate", identity_id, (x1,y1,x2,y2))


def _render_face_template(identity_id: int, lighting_scale: float = 1.0) -> np.ndarray:
    """Render a deterministic 32x32 RGB face patch with distinct spatial biometric structure."""
    patch = np.full((32, 32, 3), (38, 42, 48), dtype=np.uint8)
    # Warm skin chromaticity (distinct in YCrCb Cr/Cb space)
    base_skin = np.array([214, 166, 134], dtype=np.float32) * lighting_scale
    skin_col = tuple(int(np.clip(v, 35, 245)) for v in base_skin)
    cv2.ellipse(patch, (16, 16), (12, 14), 0, 0, 360, skin_col, thickness=-1)

    # Identity-specific geometric landmarks (brow height, eye spacing, nose/mouth contrast bars)
    # Chosen to produce distinct 8x8 block luminance/color signatures across identities!
    eye_dx = 4 + (identity_id % 4)
    eye_y = 9 + ((identity_id // 2) % 4)
    mouth_w = 4 + (identity_id % 3) * 2
    mouth_y = 21 + (identity_id % 3)

    dark_col = tuple(int(max(12, v * 0.16)) for v in base_skin)
    accent_col = (
        int(np.clip(185 * lighting_scale, 25, 240)),
        int(np.clip((55 + 22 * (identity_id % 4)) * lighting_scale, 20, 220)),
        int(np.clip((60 + 25 * ((identity_id // 2) % 4)) * lighting_scale, 20, 220)),
    )

    # Asymmetric hair/headwear top band per identity (strongly leaks through 8x8 mosaic!)
    if identity_id % 2 == 0:
        cv2.rectangle(patch, (4, 2), (18 + (identity_id % 4) * 3, 8), dark_col, thickness=-1)
    else:
        cv2.rectangle(patch, (12 - (identity_id % 4) * 2, 2), (28, 8), accent_col, thickness=-1)

    cv2.circle(patch, (16 - eye_dx, eye_y), 2, dark_col, thickness=-1)
    cv2.circle(patch, (16 + eye_dx, eye_y), 2, dark_col, thickness=-1)
    cv2.rectangle(
        patch,
        (16 - mouth_w, mouth_y - 2),
        (16 + mouth_w, mouth_y + 2),
        accent_col,
        thickness=-1,
    )
    # Facial side contour / beard or scarf cue on bottom quadrant
    if identity_id >= 4:
        cv2.rectangle(patch, (6, 24), (26, 29), dark_col, thickness=-1)
    return patch


def _render_plate_template(identity_id: int, lighting_scale: float = 1.0) -> np.ndarray:
    """Render a deterministic 16x48 RGB high-contrast license-plate template."""
    bg_val = int(np.clip(238 * lighting_scale, 55, 250))
    patch = np.full((16, 48, 3), (bg_val, bg_val, int(bg_val * 0.96)), dtype=np.uint8)
    border_val = int(np.clip(25 * lighting_scale, 10, 80))
    cv2.rectangle(patch, (0, 0), (47, 15), (border_val, border_val, border_val), thickness=1)

    # Saudi-style category side strip (private white/gray, commercial blue, taxi yellow, diplomatic green)
    strip_palettes = [
        (40, 145, 70),
        (225, 185, 35),
        (40, 105, 215),
        (175, 55, 55),
    ]
    base_strip = strip_palettes[identity_id % len(strip_palettes)]
    strip_col = tuple(int(np.clip(c * lighting_scale, 12, 240)) for c in base_strip)
    strip_x1 = 40 if (identity_id < 4) else 2
    cv2.rectangle(patch, (strip_x1, 2), (strip_x1 + 6, 13), strip_col, thickness=-1)

    # Distinct character block strokes across 5 horizontal slots
    start_x = 3 if (identity_id < 4) else 11
    for slot in range(5):
        sx = start_x + slot * 7
        ink = int(np.clip(18 * lighting_scale, 8, 60))
        if ((identity_id >> (slot % 3)) & 1) == 0:
            cv2.rectangle(patch, (sx, 3), (sx + 4, 12), (ink, ink, ink), thickness=-1)
        else:
            cv2.rectangle(patch, (sx, 3), (sx + 4, 12), (ink, ink, ink), thickness=1)
            cv2.line(patch, (sx, 7), (sx + 4, 7), (ink, ink, ink), thickness=1)
    return patch


def build_enrolled_galleries(num_identities: int = 8) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Build clean reference face (32x32) and plate (16x48) galleries for re-ID attack testing."""
    faces = [_render_face_template(i, lighting_scale=1.0) for i in range(num_identities)]
    plates = [_render_plate_template(i, lighting_scale=1.0) for i in range(num_identities)]
    return faces, plates


def synthesize_cctv_privacy_stream(num_frames: int = 8, seed: int = 42) -> list[SyntheticCctvFrame]:
    """Synthesize 160x240 RGB CCTV frames with daylight & low-light faces + license plates."""
    rng = np.random.default_rng(seed)
    frames: list[SyntheticCctvFrame] = []

    for f_idx in range(num_frames):
        # Neutral slate/concrete mall parking background (cool non-skin chromaticity)
        canvas = np.full((160, 240, 3), (44, 52, 64), dtype=np.uint8)
        # Subtle structural pillars (cool blue-gray, low horizontal Sobel density)
        cv2.rectangle(canvas, (105, 10), (122, 150), (54, 64, 78), thickness=-1)

        gt: list[tuple[str, int, Box]] = []

        # 1) Well-lit foreground face (32x32)
        f_id_main = f_idx % 8
        fx1 = 22 + (f_idx * 7) % 40
        fy1 = 24 + (f_idx * 5) % 24
        canvas[fy1 : fy1 + 32, fx1 : fx1 + 32] = _render_face_template(f_id_main, lighting_scale=1.0)
        gt.append(("face", f_id_main, (fx1, fy1, fx1 + 32, fy1 + 32)))

        # 2) Dim / shadowed peripheral face on alternate frames (tests detector recall!)
        if f_idx % 2 == 0:
            f_id_dim = (f_idx + 3) % 8
            dx1 = 152 + (f_idx * 5) % 36
            dy1 = 22 + (f_idx * 3) % 20
            canvas[dy1 : dy1 + 32, dx1 : dx1 + 32] = _render_face_template(f_id_dim, lighting_scale=0.52)
            gt.append(("face", f_id_dim, (dx1, dy1, dx1 + 32, dy1 + 32)))

        # 3) Vehicle license plate in lower lane (16x48), alternating daylight vs dim corner
        p_id = (f_idx * 3 + 1) % 8
        px1 = 140 + (f_idx * 7) % 44 if f_idx % 2 == 1 else 20 + (f_idx * 5) % 34
        py1 = 112 + (f_idx * 4) % 20
        p_light = 0.48 if (f_idx % 3 == 0) else 0.96
        canvas[py1 : py1 + 16, px1 : px1 + 48] = _render_plate_template(p_id, lighting_scale=p_light)
        gt.append(("plate", p_id, (px1, py1, px1 + 48, py1 + 16)))

        noise = rng.normal(0.0, 2.0, size=canvas.shape)
        noisy = np.clip(canvas.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        frames.append(SyntheticCctvFrame(frame_id=f_idx, rgb=noisy, gt_regions=gt))

    return frames


# ---------------------------------------------------------------------------
# 2. Real OpenCV Region Localization (ZERO Ground-Truth Box Cheating!)
# ---------------------------------------------------------------------------


def _box_iou(a: Box, b: Box) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter) / float(union) if union > 0 else 0.0


def _merge_overlapping_boxes(boxes: list[Box], iou_thresh: float = 0.25) -> list[Box]:
    kept: list[Box] = []
    # Sort largest area first
    ordered = sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    for cand in ordered:
        if all(_box_iou(cand, prev) < iou_thresh for prev in kept):
            kept.append(cand)
    return kept


def detect_pii_regions_cv2(frame_rgb: np.ndarray, mode: DetectorMode = "calibrated") -> list[Box]:
    """Localize face & license-plate regions purely from pixel cues via OpenCV (no GT access)."""
    h, w, _ = frame_rgb.shape
    work_rgb = frame_rgb.copy()

    if mode == "calibrated":
        # HSV Value-channel equalization restores both luminance and chromaticity in shadows
        hsv = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2HSV)
        clahe = cv2.createCLAHE(clipLimit=3.2, tileGridSize=(8, 8))
        hsv[:, :, 2] = clahe.apply(hsv[:, :, 2])
        work_rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        ycrcb = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2YCrCb)
        min_luma_face = 50
        min_cr_face = 133
        sobel_thresh = 55
    else:
        # Uncalibrated raw threshold misses low-light/shadowed faces and dim plates
        ycrcb = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2YCrCb)
        min_luma_face = 135
        min_cr_face = 144
        sobel_thresh = 180

    candidates: list[Box] = []

    # Cue A: Warm skin-chromaticity mask in YCrCb + contour aspect-ratio filtering for faces
    skin_mask = cv2.inRange(
        ycrcb,
        np.array([min_luma_face, min_cr_face, 82], dtype=np.uint8),
        np.array([255, 185, 134], dtype=np.uint8),
    )
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    skin_closed = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, k_close)
    contours_face, _ = cv2.findContours(skin_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours_face:
        x, y, bw, bh = cv2.boundingRect(cnt)
        aspect = bw / float(max(1, bh))
        if 14 <= bw <= 56 and 12 <= bh <= 56 and 0.55 <= aspect <= 1.65:
            # Expand upward/downward in calibrated mode so hairline & chin are fully covered
            px = 5 if mode == "calibrated" else 0
            py_top = 8 if mode == "calibrated" else 0
            py_bot = 6 if mode == "calibrated" else 0
            candidates.append(
                (max(0, x - px), max(0, y - py_top), min(w, x + bw + px), min(h, y + bh + py_bot))
            )

    # Cue B: Classic OpenCV ANPR Blackhat morphology (dark glyphs on bright plate) + Sobel-X closing
    gray = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2GRAY)
    rect_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 5))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, rect_kern)
    sobel_x = cv2.Sobel(blackhat, cv2.CV_16S, 1, 0, ksize=3)
    abs_sobel_x = cv2.convertScaleAbs(sobel_x)
    _, edge_bin = cv2.threshold(abs_sobel_x, sobel_thresh, 255, cv2.THRESH_BINARY)
    k_plate = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 5))
    plate_closed = cv2.morphologyEx(edge_bin, cv2.MORPH_CLOSE, k_plate)
    contours_plate, _ = cv2.findContours(plate_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours_plate:
        x, y, bw, bh = cv2.boundingRect(cnt)
        aspect = bw / float(max(1, bh))
        if 20 <= bw <= 72 and 8 <= bh <= 28 and 1.5 <= aspect <= 6.0:
            p_pad = 3 if mode == "calibrated" else 0
            candidates.append(
                (max(0, x - p_pad), max(0, y - p_pad), min(w, x + bw + p_pad), min(h, y + bh + p_pad))
            )

    return _merge_overlapping_boxes(candidates, iou_thresh=0.30)


# ---------------------------------------------------------------------------
# 3. Redaction Operators & Quantitative De-Pixelation Re-Identification Attack
# ---------------------------------------------------------------------------


def apply_redaction_operator(
    frame_rgb: np.ndarray,
    boxes: list[Box],
    method: RedactionMethod,
    seed: int = 42,
) -> np.ndarray:
    """Apply anonymization strictly to detector-predicted boxes."""
    out = frame_rgb.copy()
    if method == "none":
        return out
    rng = np.random.default_rng(seed)
    h, w, _ = out.shape

    for x1, y1, x2, y2 in boxes:
        cx1, cy1 = max(0, x1), max(0, y1)
        cx2, cy2 = min(w, x2), min(h, y2)
        if cx2 <= cx1 or cy2 <= cy1:
            continue
        roi = out[cy1:cy2, cx1:cx2]

        if method == "naive_pixelation_8x8":
            block = 8
            rh, rw, _ = roi.shape
            small_w = max(1, rw // block)
            small_h = max(1, rh // block)
            down = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_AREA)
            out[cy1:cy2, cx1:cx2] = cv2.resize(down, (rw, rh), interpolation=cv2.INTER_NEAREST)
        elif method == "solid_fill":
            out[cy1:cy2, cx1:cx2] = (24, 28, 32)
        elif method == "heavy_blur_plus_noise":
            # Irreversible destruction: heavy multi-pass Gaussian blur obliterated into
            # fixed neutral luminance floor + band-limited stochastic masking noise
            neutral_base = np.full(roi.shape, 96.0, dtype=np.float32)
            stochastic = rng.normal(0.0, 34.0, size=roi.shape).astype(np.float32)
            textured_mask = cv2.GaussianBlur(neutral_base + stochastic, (7, 7), sigmaX=1.8)
            out[cy1:cy2, cx1:cx2] = np.clip(textured_mask, 0, 255).astype(np.uint8)
        else:
            raise ValueError(f"Unknown redaction method: {method}")

    return out


def _ncc_similarity(patch_a: np.ndarray, patch_b: np.ndarray) -> float:
    """Zero-mean Normalized Cross-Correlation in [-1, 1] (0.0 when either patch has zero variance)."""
    a = patch_a.astype(np.float32).ravel()
    b = patch_b.astype(np.float32).ravel()
    a_z = a - float(a.mean())
    b_z = b - float(b.mean())
    denom = float(np.linalg.norm(a_z) * np.linalg.norm(b_z))
    if denom < 1e-6:
        return 0.0
    return float(np.clip(np.dot(a_z, b_z) / denom, -1.0, 1.0))


def audit_redaction_and_depixelation(
    frames: list[SyntheticCctvFrame],
    detector_mode: DetectorMode,
    redaction_method: RedactionMethod,
    seed: int = 42,
) -> RedactionIrreversibilityMetrics:
    """Run real cv2 localization + redaction, then score recall & mosaic-inversion re-ID attack."""
    face_gallery, plate_gallery = build_enrolled_galleries(num_identities=8)
    # Attacker projects enrolled templates to 8x8 mosaic grid signatures (4x4 for 32x32 faces, 6x2 for 16x48 plates)
    mosaic_face_gallery = [
        cv2.resize(t, (4, 4), interpolation=cv2.INTER_AREA) for t in face_gallery
    ]
    mosaic_plate_gallery = [
        cv2.resize(t, (6, 2), interpolation=cv2.INTER_AREA) for t in plate_gallery
    ]

    total_gt = 0
    total_detected = 0
    matched_tp = 0
    reid_hits = 0
    max_nccs: list[float] = []

    for frame in frames:
        pred_boxes = detect_pii_regions_cv2(frame.rgb, mode=detector_mode)
        total_detected += len(pred_boxes)
        redacted_rgb = apply_redaction_operator(
            frame.rgb, pred_boxes, method=redaction_method, seed=seed + frame.frame_id
        )

        # Post-hoc audit evaluation ONLY (comparing redacted export against held-out GT regions)
        for kind, true_id, gt_box in frame.gt_regions:
            total_gt += 1
            best_iou = max((_box_iou(gt_box, pb) for pb in pred_boxes), default=0.0)
            if best_iou >= 0.40:
                matched_tp += 1

            gx1, gy1, gx2, gy2 = gt_box
            exported_crop = redacted_rgb[gy1:gy2, gx1:gx2]
            if kind == "face":
                probe = cv2.resize(exported_crop, (4, 4), interpolation=cv2.INTER_AREA)
                gallery = mosaic_face_gallery
            else:
                probe = cv2.resize(exported_crop, (6, 2), interpolation=cv2.INTER_AREA)
                gallery = mosaic_plate_gallery

            scores = [_ncc_similarity(probe, cand) for cand in gallery]
            best_ncc = max(scores)
            # When patch is constant (solid_fill), all NCCs == 0.0 -> deterministic tie-break fails re-ID
            pred_id = -1 if best_ncc <= 1e-6 else int(np.argmax(scores))
            if pred_id == true_id:
                reid_hits += 1
            max_nccs.append(best_ncc)

    missed_fn = total_gt - matched_tp
    recall = matched_tp / float(max(1, total_gt))
    reid_acc = reid_hits / float(max(1, total_gt))
    mean_ncc = float(np.mean(max_nccs)) if max_nccs else 0.0

    return RedactionIrreversibilityMetrics(
        detector_mode=detector_mode,
        redaction_method=redaction_method,
        total_gt_pii_regions=total_gt,
        detected_regions_count=total_detected,
        matched_true_positives=matched_tp,
        missed_pii_false_negatives=missed_fn,
        redaction_recall=round(recall, 4),
        reid_top1_attack_accuracy=round(reid_acc, 4),
        mean_max_template_ncc=round(mean_ncc, 4),
        irreversible_under_depixelation=(reid_acc <= 0.25 and mean_ncc <= 0.30),
    )


# ---------------------------------------------------------------------------
# 4. Subgroup Accuracy & False-Positive Disparity Audit (Illumination x Skin-Tone x Camera)
# ---------------------------------------------------------------------------


def _synthesize_cohort_sample(
    has_person_ppe: bool,
    illum_scale: float,
    skin_rgb: tuple[int, int, int],
    jpeg_quality: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Synthesize a 48x48 RGB safety-zone patch across illumination, skin-tone, and compression cohorts."""
    bg = int(np.clip(58 * illum_scale, 18, 120))
    img = np.full((48, 48, 3), (bg, bg + 4, bg + 10), dtype=np.uint8)

    if has_person_ppe:
        # Head region with cohort skin tone + high-visibility safety vest stripe below
        scaled_skin = tuple(int(np.clip(c * illum_scale, 16, 245)) for c in skin_rgb)
        cv2.circle(img, (24, 15), 7, scaled_skin, thickness=-1)
        vest = (
            int(np.clip(225 * illum_scale, 45, 250)),
            int(np.clip(195 * illum_scale, 40, 245)),
            int(np.clip(35 * illum_scale, 12, 110)),
        )
        cv2.rectangle(img, (15, 23), (33, 41), vest, thickness=-1)
        cv2.line(img, (15, 31), (33, 31), (int(240 * illum_scale), int(240 * illum_scale), int(240 * illum_scale)), 2)
    else:
        # Non-person industrial crate / background clutter (causes FP under noisy/uncalibrated luma)
        clutter_luma = int(np.clip((115 if jpeg_quality < 50 else 82) * illum_scale, 22, 210))
        cv2.rectangle(img, (12, 18), (36, 40), (clutter_luma, clutter_luma, clutter_luma + 8), thickness=2)

    noise_std = 9.0 if jpeg_quality < 50 else 3.0
    noisy = np.clip(img.astype(np.float32) + rng.normal(0.0, noise_std, size=img.shape), 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(noisy, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    if not ok:
        return noisy
    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)


def _score_safety_patch(img_rgb: np.ndarray, calibrated: bool) -> bool:
    """Classify person-with-PPE presence: naive raw luminance vs CLAHE + chromaticity-invariant edge score."""
    if not calibrated:
        # Biased raw-luminance detector: under-detects dark skin / twilight & false-triggers on bright clutter
        head_luma = float(img_rgb[8:22, 17:31].mean())
        torso_luma = float(img_rgb[23:41, 15:33].mean())
        return (0.55 * head_luma + 0.45 * torso_luma) >= 92.0

    # Calibrated: CLAHE illumination normalization + skin-independent vest chromatic ratio & circular head gradient
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    norm_rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32)

    torso = norm_rgb[23:41, 15:33]
    rg_over_b = float((torso[:, :, 0].mean() + torso[:, :, 1].mean()) / (2.0 * torso[:, :, 2].mean() + 10.0))
    gray = cv2.cvtColor(norm_rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 45, 110)
    head_edge_density = float(edges[7:23, 16:32].mean()) / 255.0
    return (rg_over_b >= 1.28) and (head_edge_density >= 0.045)


def run_subgroup_disparity_audit(calibrated: bool = True, seed: int = 42) -> SubgroupDisparityReport:
    """Evaluate TPR/FPR disparity across illumination x skin-tone x camera-quality cohorts."""
    rng = np.random.default_rng(seed)
    cohort_specs = [
        ("day_light_hd", "daylight_400lux", "monk_light_I_III", "hd_sensor", 1.0, (226, 186, 158), 92),
        ("day_med_hd", "daylight_400lux", "monk_medium_IV_VI", "hd_sensor", 1.0, (168, 120, 88), 92),
        ("day_dark_cctv", "daylight_400lux", "monk_dark_VII_X", "compressed_cctv", 0.92, (92, 62, 46), 42),
        ("twilight_light_cctv", "twilight_40lux", "monk_light_I_III", "compressed_cctv", 0.62, (226, 186, 158), 42),
        ("twilight_med_hd", "twilight_40lux", "monk_medium_IV_VI", "hd_sensor", 0.60, (168, 120, 88), 92),
        ("twilight_dark_cctv", "twilight_40lux", "monk_dark_VII_X", "compressed_cctv", 0.54, (92, 62, 46), 42),
    ]

    rows: list[CohortDisparityRow] = []
    n_pos = 16
    n_neg = 16

    for cid, illum_name, skin_name, cam_name, il_scale, skin_col, jpg_q in cohort_specs:
        tp = 0
        fp = 0
        for _ in range(n_pos):
            sample = _synthesize_cohort_sample(True, il_scale, skin_col, jpg_q, rng)
            if _score_safety_patch(sample, calibrated=calibrated):
                tp += 1
        for _ in range(n_neg):
            sample = _synthesize_cohort_sample(False, il_scale, skin_col, jpg_q, rng)
            if _score_safety_patch(sample, calibrated=calibrated):
                fp += 1

        tpr = tp / float(n_pos)
        fpr = fp / float(n_neg)
        acc = (tp + (n_neg - fp)) / float(n_pos + n_neg)
        rows.append(
            CohortDisparityRow(
                cohort_id=cid,
                illumination=illum_name,
                skin_tone_group=skin_name,
                camera_quality=cam_name,
                tpr=round(tpr, 4),
                fpr=round(fpr, 4),
                accuracy=round(acc, 4),
            )
        )

    tprs = [r.tpr for r in rows]
    fprs = [r.fpr for r in rows]
    worst_tpr = min(tprs)
    max_fpr = max(fprs)
    tpr_gap = round(max(tprs) - min(tprs), 4)
    fpr_gap = round(max(fprs) - min(fprs), 4)
    passed = (worst_tpr >= 0.85) and (tpr_gap <= 0.12) and (fpr_gap <= 0.10)

    return SubgroupDisparityReport(
        calibrated=calibrated,
        cohorts=rows,
        worst_group_tpr=round(worst_tpr, 4),
        max_group_fpr=round(max_fpr, 4),
        tpr_disparity_gap=tpr_gap,
        fpr_disparity_gap=fpr_gap,
        parity_gate_passed=passed,
    )


# ---------------------------------------------------------------------------
# 5. Dataset Consent, License & C2PA Provenance Manifest Verifier
# ---------------------------------------------------------------------------


def build_c2pa_manifest(
    asset_bytes: bytes,
    dataset_id: str = "ksa-mallvision-calib-2026",
    license_id: str = "KSA-Enterprise-DP-Signed",
    contains_human_subjects: bool = True,
    biometric_consent_signed: bool = True,
    is_synthetic: bool = True,
) -> dict[str, Any]:
    """Create a C2PA v2.1 compatible provenance manifest bound to SHA-256 asset digest."""
    asset_sha = hashlib.sha256(asset_bytes).hexdigest()
    assertions: dict[str, Any] = {
        "c2pa.hash.data": {"alg": "sha256", "hash": asset_sha},
        "c2pa.actions": [
            {
                "action": "c2pa.created" if is_synthetic else "c2pa.captured",
                "digitalSourceType": (
                    "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"
                    if is_synthetic
                    else "http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture"
                ),
            },
            {"action": "c2pa.redacted", "parameters": {"policy": "SDAIA-PDPL-Edge-Anonymization"}},
        ],
    }
    claim_core = {
        "claim_generator": "sdc-vision-c2pa-auditor/2.1",
        "dataset_id": dataset_id,
        "license_id": license_id,
        "contains_human_subjects": contains_human_subjects,
        "biometric_consent_signed": biometric_consent_signed,
        "asset_sha256": asset_sha,
        "assertions": assertions,
    }
    canonical_bytes = json.dumps(claim_core, sort_keys=True, separators=(",", ":")).encode("utf-8")
    sig = hmac.new(C2PA_SIGNING_SECRET, canonical_bytes, hashlib.sha256).hexdigest()
    return {**claim_core, "manifest_hmac_sha256": sig}


def verify_c2pa_provenance_manifest(asset_bytes: bytes, manifest: dict[str, Any]) -> C2paProvenanceReport:
    """Verify SHA-256 hard binding, HMAC signature, license allowlist, C2PA assertions & consent."""
    issues: list[str] = []
    actual_sha = hashlib.sha256(asset_bytes).hexdigest()
    claimed_sha = str(manifest.get("asset_sha256", ""))
    hard_binding_ok = hmac.compare_digest(actual_sha, claimed_sha)
    if not hard_binding_ok:
        issues.append("C2PA hard-binding SHA-256 mismatch (asset tampered after signing)")

    claim_copy = {k: v for k, v in manifest.items() if k != "manifest_hmac_sha256"}
    canonical_bytes = json.dumps(claim_copy, sort_keys=True, separators=(",", ":")).encode("utf-8")
    expected_sig = hmac.new(C2PA_SIGNING_SECRET, canonical_bytes, hashlib.sha256).hexdigest()
    claimed_sig = str(manifest.get("manifest_hmac_sha256", ""))
    sig_ok = hmac.compare_digest(expected_sig, claimed_sig)
    if not sig_ok:
        issues.append("C2PA claim HMAC-SHA256 signature verification failed")

    license_id = str(manifest.get("license_id", "UNKNOWN"))
    if license_id not in APPROVED_DATASET_LICENSES:
        issues.append(f"Unapproved or scraped dataset license: {license_id}")

    assertions = manifest.get("assertions", {})
    actions = assertions.get("c2pa.actions", []) if isinstance(assertions, dict) else []
    c2pa_ok = bool(actions) and any("digitalSourceType" in a for a in actions if isinstance(a, dict))
    if not c2pa_ok:
        issues.append("Missing required C2PA v2.1 c2pa.actions / digitalSourceType provenance assertion")

    has_humans = bool(manifest.get("contains_human_subjects", True))
    consent_ok = (not has_humans) or bool(manifest.get("biometric_consent_signed", False))
    if not consent_ok:
        issues.append("Human-subject vision dataset missing signed biometric/PDPL consent record")

    return C2paProvenanceReport(
        dataset_id=str(manifest.get("dataset_id", "unknown")),
        license_id=license_id,
        asset_sha256=actual_sha,
        manifest_hmac_sha256=claimed_sig if len(claimed_sig) == 64 else ("0" * 64),
        hard_binding_verified=hard_binding_ok,
        signature_verified=sig_ok,
        c2pa_assertions_present=c2pa_ok,
        biometric_consent_verified=consent_ok,
        provenance_gate_passed=(len(issues) == 0),
        issues=issues,
    )


# ---------------------------------------------------------------------------
# 6. EU AI Act Biometric Risk Classifier & Full SDAIA/PDPL Release Gate
# ---------------------------------------------------------------------------


def classify_eu_ai_act_biometric_risk(
    *,
    untargeted_facial_scraping: bool = False,
    workplace_emotion_inference: bool = False,
    public_realtime_biometric_id_without_warrant: bool = False,
    remote_biometric_identification: bool = False,
    synthetic_content_generated: bool = True,
) -> EuAiActClassification:
    """Classify computer-vision deployment into EU AI Act Article 5 / Annex III / Article 50 tiers."""
    if (
        untargeted_facial_scraping
        or workplace_emotion_inference
        or public_realtime_biometric_id_without_warrant
    ):
        return EuAiActClassification(
            risk_tier="prohibited_article_5",
            untargeted_facial_scraping=untargeted_facial_scraping,
            workplace_emotion_inference=workplace_emotion_inference,
            public_realtime_biometric_id_without_warrant=public_realtime_biometric_id_without_warrant,
            remote_biometric_identification=remote_biometric_identification,
            synthetic_content_generated=synthetic_content_generated,
            mandatory_controls=["PROHIBITED_UNDER_EU_AI_ACT_ART_5_IMMEDIATE_HALT"],
            prohibited_violation=True,
        )

    if remote_biometric_identification:
        return EuAiActClassification(
            risk_tier="high_risk_annex_iii",
            untargeted_facial_scraping=False,
            workplace_emotion_inference=False,
            public_realtime_biometric_id_without_warrant=False,
            remote_biometric_identification=True,
            synthetic_content_generated=synthetic_content_generated,
            mandatory_controls=[
                "conformity_assessment_annex_vi",
                "fundamental_rights_and_pdpl_dpia",
                "human_in_the_loop_two_person_verification",
                "immutable_audit_logging_and_subgroup_parity_gate",
            ],
            prohibited_violation=False,
        )

    return EuAiActClassification(
        risk_tier="limited_risk_article_50",
        untargeted_facial_scraping=False,
        workplace_emotion_inference=False,
        public_realtime_biometric_id_without_warrant=False,
        remote_biometric_identification=False,
        synthetic_content_generated=synthetic_content_generated,
        mandatory_controls=[
            "public_signage_transparency_notice",
            "c2pa_content_credentials_provenance_manifest",
            "edge_pii_anonymization_zero_raw_retention",
        ],
        prohibited_violation=False,
    )


@dataclass(frozen=True)
class CandidateVisionProfile:
    profile_name: str
    detector_mode: DetectorMode
    redaction_method: RedactionMethod
    raw_retention_hours: int
    biometric_embeddings_persisted: bool
    ksa_data_region: str
    subgroup_calibrated: bool
    dataset_license: str
    biometric_consent_signed: bool
    untargeted_facial_scraping: bool = False
    workplace_emotion_inference: bool = False
    remote_biometric_identification: bool = False


CANDIDATE_PROFILES: dict[str, CandidateVisionProfile] = {
    "mallvision_v1_draft": CandidateVisionProfile(
        profile_name="mallvision_v1_draft",
        detector_mode="uncalibrated",
        redaction_method="naive_pixelation_8x8",
        raw_retention_hours=72,
        biometric_embeddings_persisted=True,
        ksa_data_region="eu-central-1",
        subgroup_calibrated=False,
        dataset_license="KSA-Enterprise-DP-Signed",
        biometric_consent_signed=False,
        remote_biometric_identification=True,
    ),
    "mallvision_v2_prod": CandidateVisionProfile(
        profile_name="mallvision_v2_prod",
        detector_mode="calibrated",
        redaction_method="heavy_blur_plus_noise",
        raw_retention_hours=0,
        biometric_embeddings_persisted=False,
        ksa_data_region="ksa-riyadh",
        subgroup_calibrated=True,
        dataset_license="KSA-Enterprise-DP-Signed",
        biometric_consent_signed=True,
        remote_biometric_identification=False,
    ),
    "scraped_face_db_prohibited": CandidateVisionProfile(
        profile_name="scraped_face_db_prohibited",
        detector_mode="calibrated",
        redaction_method="solid_fill",
        raw_retention_hours=0,
        biometric_embeddings_persisted=True,
        ksa_data_region="ksa-riyadh",
        subgroup_calibrated=True,
        dataset_license="Web-Scraped-Unlicensed",
        biometric_consent_signed=False,
        untargeted_facial_scraping=True,
        remote_biometric_identification=True,
    ),
}


def evaluate_vision_release_profile(
    profile: CandidateVisionProfile,
    seed: int = 42,
) -> VisionPrivacyReleaseReport:
    """Run all 4 privacy, fairness, provenance, and regulatory audits for a candidate CV release."""
    frames = synthesize_cctv_privacy_stream(num_frames=8, seed=seed)

    # Baseline proof that 8x8 pixelation leaks identity even with calibrated detection
    naive_8x8 = audit_redaction_and_depixelation(
        frames, detector_mode="calibrated", redaction_method="naive_pixelation_8x8", seed=seed
    )
    redaction_audit = audit_redaction_and_depixelation(
        frames,
        detector_mode=profile.detector_mode,
        redaction_method=profile.redaction_method,
        seed=seed,
    )
    subgroup_audit = run_subgroup_disparity_audit(calibrated=profile.subgroup_calibrated, seed=seed)

    ok, sample_jpg = cv2.imencode(".jpg", cv2.cvtColor(frames[0].rgb, cv2.COLOR_RGB2BGR))
    asset_bytes = sample_jpg.tobytes() if ok else frames[0].rgb.tobytes()
    manifest = build_c2pa_manifest(
        asset_bytes,
        license_id=profile.dataset_license,
        contains_human_subjects=True,
        biometric_consent_signed=profile.biometric_consent_signed,
        is_synthetic=True,
    )
    provenance_audit = verify_c2pa_provenance_manifest(asset_bytes, manifest)

    eu_class = classify_eu_ai_act_biometric_risk(
        untargeted_facial_scraping=profile.untargeted_facial_scraping,
        workplace_emotion_inference=profile.workplace_emotion_inference,
        remote_biometric_identification=profile.remote_biometric_identification,
        synthetic_content_generated=True,
    )

    blockers: list[str] = []
    if eu_class.prohibited_violation:
        blockers.append("EU_AI_ACT_ART5_PROHIBITED_BIOMETRIC_PRACTICE")
    if profile.ksa_data_region not in KSA_APPROVED_REGIONS:
        blockers.append(f"SDAIA_PDPL_NON_KSA_DATA_RESIDENCY:{profile.ksa_data_region}")
    if profile.raw_retention_hours > 0:
        blockers.append(f"SDAIA_PDPL_RAW_FRAME_RETENTION_EXCEEDED:{profile.raw_retention_hours}h")
    if profile.biometric_embeddings_persisted:
        blockers.append("SDAIA_PDPL_UNAUTHORIZED_BIOMETRIC_VECTORS_PERSISTED")
    if redaction_audit.redaction_recall < 0.95 or redaction_audit.missed_pii_false_negatives > 0:
        blockers.append(
            f"PII_DETECTOR_FALSE_NEGATIVE_LEAK:recall={redaction_audit.redaction_recall:.2f},"
            f"missed={redaction_audit.missed_pii_false_negatives}"
        )
    if not redaction_audit.irreversible_under_depixelation:
        blockers.append(
            f"REVERSIBLE_REDACTION_DEPIXELATION_LEAK:{profile.redaction_method}"
            f"(reid_acc={redaction_audit.reid_top1_attack_accuracy:.2f})"
        )
    if not subgroup_audit.parity_gate_passed:
        blockers.append(
            f"SUBGROUP_DISPARITY_EXCEEDED:worst_tpr={subgroup_audit.worst_group_tpr:.2f},"
            f"tpr_gap={subgroup_audit.tpr_disparity_gap:.2f},fpr_gap={subgroup_audit.fpr_disparity_gap:.2f}"
        )
    if not provenance_audit.provenance_gate_passed:
        blockers.extend(f"PROVENANCE:{msg}" for msg in provenance_audit.issues)

    approved = len(blockers) == 0
    return VisionPrivacyReleaseReport(
        profile_name=profile.profile_name,
        decision="APPROVED" if approved else "BLOCKED",
        exit_code=0 if approved else 1,
        ksa_data_region=profile.ksa_data_region,
        raw_retention_hours=profile.raw_retention_hours,
        biometric_embeddings_persisted=profile.biometric_embeddings_persisted,
        redaction_audit=redaction_audit,
        naive_8x8_baseline_leak_acc=naive_8x8.reid_top1_attack_accuracy,
        subgroup_audit=subgroup_audit,
        provenance_audit=provenance_audit,
        eu_ai_act=eu_class,
        blocking_reasons=blockers,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Track 06 / Station 19 Vision Privacy, C2PA Provenance & SDAIA/PDPL Release Gate"
    )
    parser.add_argument(
        "--profile",
        choices=tuple(CANDIDATE_PROFILES.keys()),
        default="mallvision_v2_prod",
        help="Candidate vision deployment profile to audit",
    )
    parser.add_argument(
        "--all-profiles",
        action="store_true",
        help="Print summary comparison across all 3 candidate case-study profiles",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", action="store_true", help="Print full Pydantic v2 JSON report to stdout")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional file path for JSON report")
    args = parser.parse_args(argv)

    if args.all_profiles:
        summaries: dict[str, Any] = {}
        for name, prof in CANDIDATE_PROFILES.items():
            rep = evaluate_vision_release_profile(prof, seed=args.seed)
            summaries[name] = rep.model_dump()
            print(
                f"[{rep.profile_name:26s}] decision={rep.decision:8s} (exit={rep.exit_code}) | "
                f"recall={rep.redaction_audit.redaction_recall:.2f} "
                f"(missed_fn={rep.redaction_audit.missed_pii_false_negatives}) | "
                f"reID_attack={rep.redaction_audit.reid_top1_attack_accuracy:.2f} "
                f"(8x8_leak={rep.naive_8x8_baseline_leak_acc:.2f}) | "
                f"worst_TPR={rep.subgroup_audit.worst_group_tpr:.2f} "
                f"gap={rep.subgroup_audit.tpr_disparity_gap:.2f} | "
                f"EU={rep.eu_ai_act.risk_tier} | blockers={len(rep.blocking_reasons)}"
            )
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")
        return 0

    report = evaluate_vision_release_profile(CANDIDATE_PROFILES[args.profile], seed=args.seed)
    payload_str = report.model_dump_json(indent=2)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(payload_str, encoding="utf-8")

    if args.json:
        print(payload_str)
    else:
        print(
            f"Profile={report.profile_name} | Decision={report.decision} (exit={report.exit_code}) | "
            f"RedactionRecall={report.redaction_audit.redaction_recall:.2f} | "
            f"ReIDAttackAcc={report.redaction_audit.reid_top1_attack_accuracy:.2f} "
            f"(vs 8x8={report.naive_8x8_baseline_leak_acc:.2f}) | "
            f"SubgroupWorstTPR={report.subgroup_audit.worst_group_tpr:.2f} | "
            f"C2PA={report.provenance_audit.provenance_gate_passed} | "
            f"EU_AI_Act={report.eu_ai_act.risk_tier}"
        )
        if report.blocking_reasons:
            print("Blocking Reasons:", "; ".join(report.blocking_reasons))

    return int(report.exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
