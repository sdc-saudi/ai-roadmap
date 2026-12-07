#!/usr/bin/env python3
"""Station 09 Example: OCR and document vision."""

from __future__ import annotations

import random

FONT_5X3: dict[str, list[str]] = {
    "0": ["111", "101", "101", "101", "111"],
    "1": ["010", "110", "010", "010", "111"],
    "2": ["111", "001", "111", "100", "111"],
    "3": ["111", "001", "111", "001", "111"],
    "4": ["101", "101", "111", "001", "001"],
    "5": ["111", "100", "111", "001", "111"],
    "6": ["111", "100", "111", "101", "111"],
    "7": ["111", "001", "001", "010", "010"],
    "8": ["111", "101", "111", "101", "111"],
    "9": ["111", "101", "111", "001", "111"],
    ":": ["000", "010", "000", "010", "000"],
    ".": ["000", "000", "000", "000", "010"],
    "S": ["111", "100", "010", "001", "111"],
    "U": ["101", "101", "101", "101", "111"],
    "B": ["110", "101", "110", "101", "110"],
    "T": ["111", "010", "010", "010", "010"],
    "A": ["010", "101", "111", "101", "101"],
    "X": ["101", "101", "010", "101", "101"],
    "O": ["010", "101", "101", "101", "010"],
}


def render_receipt_image(lines: list[str], seed: int = 42) -> list[list[int]]:
    """Render synthetic grayscale document image (dark ink on paper) with mild scan noise."""
    rng = random.Random(seed)
    max_chars = max(len(ln) for ln in lines)
    w = 4 + max_chars * 4
    h = 3 + len(lines) * 7
    img = [[240 + rng.randint(-10, 10) for _ in range(w)] for _ in range(h)]
    for li, line in enumerate(lines):
        y0 = 2 + li * 7
        for ci, ch in enumerate(line):
            glyph = FONT_5X3[ch]
            x0 = 2 + ci * 4
            for gy in range(5):
                for gx in range(3):
                    if glyph[gy][gx] == "1":
                        img[y0 + gy][x0 + gx] = max(0, 25 + rng.randint(-15, 15))
    return [[max(0, min(255, px)) for px in row] for row in img]


def binarize_document(img: list[list[int]], thresh: int = 140) -> list[list[int]]:
    """Convert paper grayscale image into binary ink mask (1=ink, 0=background)."""
    return [[1 if px < thresh else 0 for px in row] for row in img]


def _active_spans(proj: list[int]) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start: int | None = None
    for idx, val in enumerate(proj):
        if val > 0 and start is None:
            start = idx
        elif val == 0 and start is not None:
            spans.append((start, idx))
            start = None
    if start is not None:
        spans.append((start, len(proj)))
    return spans


def segment_and_read_lines(mask: list[list[int]]) -> list[str]:
    """Segment lines via horizontal projection, characters via vertical projection, and match glyphs."""
    h_proj = [sum(row) for row in mask]
    line_spans = _active_spans(h_proj)
    decoded_lines: list[str] = []

    for y1, y2 in line_spans:
        sub = mask[y1:y2]
        v_proj = [sum(sub[r][c] for r in range(len(sub))) for c in range(len(sub[0]))]
        char_spans = _active_spans(v_proj)
        chars: list[str] = []
        for x1, x2 in char_spans:
            gw = x2 - x1
            left_pad = max(0, (3 - gw) // 2)
            patch = [[0, 0, 0] for _ in range(5)]
            for r in range(min(5, len(sub))):
                for c in range(min(3 - left_pad, gw)):
                    patch[r][left_pad + c] = sub[r][x1 + c]
            best_ch, best_score = "?", -1
            for ch, tmpl in FONT_5X3.items():
                score = sum(
                    1
                    for gy in range(5)
                    for gx in range(3)
                    if patch[gy][gx] == int(tmpl[gy][gx])
                )
                if score > best_score:
                    best_ch, best_score = ch, score
            chars.append(best_ch)
        decoded_lines.append("".join(chars))
    return decoded_lines


def parse_receipt_fields(lines: list[str]) -> dict[str, float]:
    """Parse OCR lines into structured numeric receipt fields and verify total."""
    fields: dict[str, float] = {}
    for ln in lines:
        if ":" in ln:
            k, v = ln.split(":", 1)
            fields[k] = float(v)
    return fields


def main() -> int:
    receipt_lines = ["SUB:45.00", "TAX:6.75", "TOT:51.75"]
    doc_img = render_receipt_image(receipt_lines, seed=42)
    ink_mask = binarize_document(doc_img, thresh=140)
    ocr_lines = segment_and_read_lines(ink_mask)
    parsed = parse_receipt_fields(ocr_lines)
    math_consistent = abs((parsed["SUB"] + parsed["TAX"]) - parsed["TOT"]) < 1e-6

    print(f"Document Image Size: {len(doc_img[0])}x{len(doc_img)} px")
    print(f"OCR Recognized Lines: {ocr_lines}")
    print(f"Structured Fields   : {parsed} | Arithmetic Check={math_consistent}")

    assert ocr_lines == receipt_lines
    assert parsed == {"SUB": 45.0, "TAX": 6.75, "TOT": 51.75}
    assert math_consistent is True
    print("Station 09 Notebook: All self-checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
