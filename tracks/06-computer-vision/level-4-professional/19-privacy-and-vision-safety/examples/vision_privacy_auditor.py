#!/usr/bin/env python3
"""Station 19 Example: Privacy and vision safety."""

from __future__ import annotations

from dataclasses import dataclass

Box = tuple[int, int, int, int]  # (x1, y1, x2, y2)
RGBImage = list[list[tuple[int, int, int]]]


@dataclass(frozen=True)
class PrivacyPolicy:
    require_face_redaction: bool = True
    require_plate_redaction: bool = True
    max_raw_retention_hours: int = 0
    store_biometric_vectors: bool = False


def make_street_frame_with_pii(width: int = 24, height: int = 16) -> tuple[RGBImage, list[tuple[str, Box]]]:
    """Create 16x24 scene containing a distinct face pattern and license-plate pattern."""
    img: RGBImage = [[(40, 60, 80) for _ in range(width)] for _ in range(height)]
    # Face PII region (x: 3..9, y: 2..8) with contrasting eyes/mouth features
    face_box: Box = (3, 2, 9, 8)
    for y in range(2, 8):
        for x in range(3, 9):
            img[y][x] = (210, 175, 145)
    img[4][4] = (25, 25, 30)   # left eye
    img[4][7] = (25, 25, 30)   # right eye
    img[6][5] = (160, 50, 50)  # mouth
    img[6][6] = (160, 50, 50)

    # License-plate PII region (x: 13..21, y: 10..14) with high-contrast digits
    plate_box: Box = (13, 10, 21, 14)
    for y in range(10, 14):
        for x in range(13, 21):
            img[y][x] = (240, 240, 240) if (x + y) % 2 == 0 else (25, 25, 25)

    return img, [("face", face_box), ("plate", plate_box)]


def pixelate_box(img: RGBImage, box: Box, block_size: int = 4) -> RGBImage:
    """Redact sensitive bounding-box region via irreversible block pixelation."""
    out = [row[:] for row in img]
    x1, y1, x2, y2 = box
    h, w = len(out), len(out[0])
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    for by in range(y1, y2, block_size):
        for bx in range(x1, x2, block_size):
            by_end = min(y2, by + block_size)
            bx_end = min(x2, bx + block_size)
            pixels = [out[y][x] for y in range(by, by_end) for x in range(bx, bx_end)]
            n = len(pixels)
            avg_rgb = (
                sum(p[0] for p in pixels) // n,
                sum(p[1] for p in pixels) // n,
                sum(p[2] for p in pixels) // n,
            )
            for y in range(by, by_end):
                for x in range(bx, bx_end):
                    out[y][x] = avg_rgb
    return out


def box_pixel_contrast_range(img: RGBImage, box: Box) -> int:
    """Measure max-min luminance range inside a region (high = legible PII, low = smoothed/redacted)."""
    x1, y1, x2, y2 = box
    lums = [
        int(round(0.299 * img[y][x][0] + 0.587 * img[y][x][1] + 0.114 * img[y][x][2]))
        for y in range(y1, y2)
        for x in range(x1, x2)
    ]
    return max(lums) - min(lums) if lums else 0


def audit_vision_release(
    redacted_img: RGBImage,
    pii_regions: list[tuple[str, Box]],
    raw_retention_hours: int,
    biometric_vectors_saved: bool,
    policy: PrivacyPolicy,
) -> dict:
    """Enforce PDPL privacy & vision safety release gate before frame export."""
    violations: list[str] = []
    region_ranges: dict[str, int] = {}
    for label, box in pii_regions:
        rng_val = box_pixel_contrast_range(redacted_img, box)
        region_ranges[label] = rng_val
        if label == "face" and policy.require_face_redaction and rng_val > 35:
            violations.append(f"Unredacted face detail (contrast_range={rng_val})")
        if label == "plate" and policy.require_plate_redaction and rng_val > 35:
            violations.append(f"Unredacted plate detail (contrast_range={rng_val})")

    if raw_retention_hours > policy.max_raw_retention_hours:
        violations.append(f"Raw frame retention={raw_retention_hours}h exceeds max={policy.max_raw_retention_hours}h")
    if biometric_vectors_saved and not policy.store_biometric_vectors:
        violations.append("Unauthorized biometric face embeddings persisted")

    return {
        "decision": "APPROVED" if not violations else "BLOCKED",
        "region_contrast_ranges": region_ranges,
        "violations": violations,
    }


def main() -> int:
    frame, pii_regions = make_street_frame_with_pii(24, 16)
    policy = PrivacyPolicy()

    # Case A: Unredacted raw camera frame stored for 72h with face vectors (PDPL non-compliant)
    raw_audit = audit_vision_release(
        frame, pii_regions, raw_retention_hours=72, biometric_vectors_saved=True, policy=policy
    )

    # Case B: Edge-redacted frame (block_size=8 pixelation on PII boxes) + 0h raw retention + no vectors
    safe_frame = frame
    for _, box in pii_regions:
        safe_frame = pixelate_box(safe_frame, box, block_size=8)

    safe_audit = audit_vision_release(
        safe_frame, pii_regions, raw_retention_hours=0, biometric_vectors_saved=False, policy=policy
    )

    print("Case A (Unredacted Raw Export) :", raw_audit)
    print("Case B (PDPL Edge-Redacted)    :", safe_audit)

    assert raw_audit["decision"] == "BLOCKED"
    assert len(raw_audit["violations"]) == 4
    assert safe_audit["decision"] == "APPROVED"
    assert safe_audit["violations"] == []
    assert safe_audit["region_contrast_ranges"]["face"] <= 35
    assert safe_audit["region_contrast_ranges"]["plate"] <= 35
    print("Station 19 Privacy & Safety Auditor: All checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
