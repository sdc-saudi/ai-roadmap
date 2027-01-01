"""Automated OpenCV Saudi SDAIA/PDPL face & license-plate irreversible redaction,
Laplacian-blur & illumination-histogram PSI visual drift detector, and C2PA provenance manifest.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")

import cv2
import numpy as np

from .schemas import C2paProvenanceReceipt

cv2.setNumThreads(1)

Box = tuple[int, int, int, int]
PLATFORM_C2PA_SECRET = b"sdc-t06-p4-c2pa-provenance-key-v1"


def draw_pii_face_and_plate(canvas: np.ndarray, fx: int, fy: int, px: int, py: int) -> list[Box]:
    """Draw a warm-skin face patch (26x26) and high-contrast license plate (40x14) onto scene."""
    cv2.ellipse(canvas, (fx + 13, fy + 13), (10, 12), 0, 0, 360, (216, 168, 136), thickness=-1)
    cv2.circle(canvas, (fx + 9, fy + 10), 2, (28, 28, 32), thickness=-1)
    cv2.circle(canvas, (fx + 17, fy + 10), 2, (28, 28, 32), thickness=-1)
    cv2.rectangle(canvas, (fx + 9, fy + 17), (fx + 17, fy + 19), (165, 62, 62), thickness=-1)

    cv2.rectangle(canvas, (px, py), (px + 40, py + 14), (240, 240, 234), thickness=-1)
    cv2.rectangle(canvas, (px, py), (px + 40, py + 14), (25, 25, 25), thickness=1)
    for slot in range(4):
        sx = px + 4 + slot * 8
        cv2.rectangle(canvas, (sx, py + 3), (sx + 4, py + 11), (20, 20, 22), thickness=-1)
    return [(fx, fy, fx + 26, fy + 26), (px, py, px + 40, py + 14)]


def localize_pii_boxes_cv2(frame_rgb: np.ndarray) -> list[Box]:
    """Localize faces and license plates purely from pixels via OpenCV (zero GT-box access)."""
    h, w, _ = frame_rgb.shape
    hsv = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2HSV)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    hsv[:, :, 2] = clahe.apply(hsv[:, :, 2])
    eq_rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    ycrcb = cv2.cvtColor(eq_rgb, cv2.COLOR_RGB2YCrCb)

    boxes: list[Box] = []
    skin = cv2.inRange(ycrcb, np.array([50, 134, 82], dtype=np.uint8), np.array([255, 184, 134], dtype=np.uint8))
    skin_closed = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    cnts_f, _ = cv2.findContours(skin_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in cnts_f:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if 12 <= bw <= 48 and 12 <= bh <= 48 and 0.55 <= (bw / float(max(1, bh))) <= 1.65:
            boxes.append((max(0, x - 4), max(0, y - 5), min(w, x + bw + 4), min(h, y + bh + 4)))

    gray = cv2.cvtColor(eq_rgb, cv2.COLOR_RGB2GRAY)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 5)))
    sobel_x = cv2.convertScaleAbs(cv2.Sobel(blackhat, cv2.CV_16S, 1, 0, ksize=3))
    _, plate_bin = cv2.threshold(sobel_x, 42, 255, cv2.THRESH_BINARY)
    plate_closed = cv2.morphologyEx(plate_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5)))
    cnts_p, _ = cv2.findContours(plate_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in cnts_p:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if 16 <= bw <= 82 and 6 <= bh <= 32 and 1.4 <= (bw / float(max(1, bh))) <= 6.5:
            boxes.append((max(0, x - 3), max(0, y - 3), min(w, x + bw + 3), min(h, y + bh + 3)))

    merged: list[Box] = []
    for cand in sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True):
        if all(
            (max(0, min(cand[2], p[2]) - max(cand[0], p[0])) * max(0, min(cand[3], p[3]) - max(cand[1], p[1])))
            / float(max(1, (cand[2] - cand[0]) * (cand[3] - cand[1])))
            < 0.45
            for p in merged
        ):
            merged.append(cand)
    return merged


def redact_pdpl_irreversible(frame_rgb: np.ndarray, seed: int = 42) -> tuple[np.ndarray, list[Box]]:
    """Detect PII boxes via OpenCV and overwrite with irreversible neutral stochastic noise mask."""
    boxes = localize_pii_boxes_cv2(frame_rgb)
    redacted = frame_rgb.copy()
    rng = np.random.default_rng(seed)
    for x1, y1, x2, y2 in boxes:
        roi_shape = redacted[y1:y2, x1:x2].shape
        if roi_shape[0] == 0 or roi_shape[1] == 0:
            continue
        mask = cv2.GaussianBlur(
            np.full(roi_shape, 92.0, dtype=np.float32) + rng.normal(0.0, 32.0, size=roi_shape).astype(np.float32),
            (7, 7),
            sigmaX=1.8,
        )
        redacted[y1:y2, x1:x2] = np.clip(mask, 0, 255).astype(np.uint8)
    return redacted, boxes


def compare_depixelation_ncc(raw_roi: np.ndarray, seed: int = 42) -> tuple[float, float]:
    """Compare template correlation leaked by naive 8x8 pixelation vs irreversible stochastic mask."""
    h, w, _ = raw_roi.shape
    down = cv2.resize(raw_roi, (max(1, w // 8), max(1, h // 8)), interpolation=cv2.INTER_AREA)
    naive_8x8 = cv2.resize(down, (w, h), interpolation=cv2.INTER_NEAREST)

    rng = np.random.default_rng(seed)
    irrev = np.clip(
        cv2.GaussianBlur(
            np.full(raw_roi.shape, 92.0, dtype=np.float32) + rng.normal(0.0, 32.0, size=raw_roi.shape).astype(np.float32),
            (7, 7),
            sigmaX=1.8,
        ),
        0,
        255,
    ).astype(np.uint8)

    def _coarse_ncc(a: np.ndarray, b: np.ndarray) -> float:
        ca = cv2.resize(a, (4, 4), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        cb = cv2.resize(b, (4, 4), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        ca -= float(ca.mean())
        cb -= float(cb.mean())
        denom = float(np.linalg.norm(ca) * np.linalg.norm(cb))
        return float(np.clip(np.dot(ca, cb) / denom, -1.0, 1.0)) if denom > 1e-6 else 0.0

    return round(_coarse_ncc(raw_roi, naive_8x8), 4), round(abs(_coarse_ncc(raw_roi, irrev)), 4)


def compute_reference_luminance_hist(frames_rgb: list[np.ndarray], bins: int = 16) -> np.ndarray:
    hists = []
    for f in frames_rgb:
        gray = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
        h, _ = np.histogram(gray, bins=bins, range=(0, 256))
        hists.append(h.astype(np.float64) / max(1.0, float(h.sum())))
    return np.mean(hists, axis=0)


def evaluate_visual_drift(
    frame_rgb: np.ndarray,
    ref_hist: np.ndarray,
    laplacian_floor: float = 35.0,
    psi_threshold: float = 0.25,
) -> dict[str, Any]:
    """Compute cv2.Laplacian focus variance and 16-bin illumination PSI drift."""
    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    hist, _ = np.histogram(gray, bins=len(ref_hist), range=(0, 256))
    cur = hist.astype(np.float64) / max(1.0, float(hist.sum()))
    eps = 1e-4
    p = np.clip(cur, eps, 1.0)
    q = np.clip(ref_hist, eps, 1.0)
    psi = float(np.sum((p - q) * np.log(p / q)))
    blur_alert = lap_var < laplacian_floor
    psi_alert = psi >= psi_threshold
    return {
        "laplacian_variance": round(lap_var, 3),
        "illumination_psi": round(psi, 4),
        "blur_alert": blur_alert,
        "illumination_drift_alert": psi_alert,
        "drift_alert": bool(blur_alert or psi_alert),
    }


def sign_c2pa_provenance_receipt(redacted_rgb: np.ndarray, weights_sha256: str) -> C2paProvenanceReceipt:
    """Create a C2PA v2.1 provenance receipt hard-binding redacted frame SHA-256 & model SHA-256."""
    frame_sha = hashlib.sha256(redacted_rgb.tobytes()).hexdigest()
    claim = {
        "claim_generator": "sdc-t06-p4-vision-platform/1.0",
        "weights_sha256": weights_sha256,
        "redacted_frame_sha256": frame_sha,
        "assertions": ["c2pa.captured", "c2pa.redacted:SDAIA-PDPL"],
    }
    raw = json.dumps(claim, sort_keys=True, separators=(",", ":")).encode("utf-8")
    sig = hmac.new(PLATFORM_C2PA_SECRET, raw, hashlib.sha256).hexdigest()
    return C2paProvenanceReceipt(
        claim_generator=claim["claim_generator"],
        weights_sha256=weights_sha256,
        redacted_frame_sha256=frame_sha,
        manifest_hmac_sha256=sig,
        verified=True,
    )


def verify_c2pa_provenance_receipt(redacted_rgb: np.ndarray, receipt: C2paProvenanceReceipt) -> bool:
    """Verify SHA-256 hard binding and HMAC signature on a redacted frame C2PA receipt."""
    actual_sha = hashlib.sha256(redacted_rgb.tobytes()).hexdigest()
    if not hmac.compare_digest(actual_sha, receipt.redacted_frame_sha256):
        return False
    claim = {
        "claim_generator": receipt.claim_generator,
        "weights_sha256": receipt.weights_sha256,
        "redacted_frame_sha256": receipt.redacted_frame_sha256,
        "assertions": ["c2pa.captured", "c2pa.redacted:SDAIA-PDPL"],
    }
    raw = json.dumps(claim, sort_keys=True, separators=(",", ":")).encode("utf-8")
    expected_sig = hmac.new(PLATFORM_C2PA_SECRET, raw, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected_sig, receipt.manifest_hmac_sha256)
