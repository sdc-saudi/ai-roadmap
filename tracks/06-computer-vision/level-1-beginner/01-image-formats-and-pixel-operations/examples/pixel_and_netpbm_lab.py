#!/usr/bin/env python3
"""Station 01 Example: Image formats and pixel operations."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

PixelRGB = tuple[int, int, int]
ImageRGB = list[list[PixelRGB]]
ImageGray = list[list[int]]


def clamp_u8(val: float) -> int:
    """Clamp numeric intensity into standard 8-bit unsigned range [0, 255]."""
    return max(0, min(255, int(round(val))))


def make_synthetic_rgb(width: int = 16, height: int = 16) -> ImageRGB:
    """Create a deterministic RGB scene: blue sky gradient, red square, green bar."""
    img: ImageRGB = []
    for y in range(height):
        row: list[PixelRGB] = []
        for x in range(width):
            bg_b = clamp_u8(90 + (y / max(1, height - 1)) * 120)
            r, g, b = 30, 50, bg_b
            if 3 <= x <= 8 and 3 <= y <= 8:
                r, g, b = 220, 40, 40  # Red square
            elif 11 <= x <= 13 and 2 <= y <= 13:
                r, g, b = 35, 200, 75  # Green vertical bar
            row.append((r, g, b))
        img.append(row)
    return img


def rgb_to_gray(img: ImageRGB) -> ImageGray:
    """Convert RGB image to 8-bit luminance grayscale using ITU-R BT.601 weights."""
    return [
        [clamp_u8(0.299 * r + 0.587 * g + 0.114 * b) for (r, g, b) in row]
        for row in img
    ]


def rgb_to_hsv(r: int, g: int, b: int) -> tuple[float, float, float]:
    """Convert 8-bit RGB pixel to HSV (H in [0, 360), S and V in [0, 1])."""
    rf, gf, bf = r / 255.0, g / 255.0, b / 255.0
    cmax = max(rf, gf, bf)
    cmin = min(rf, gf, bf)
    delta = cmax - cmin
    if delta == 0.0:
        h = 0.0
    elif cmax == rf:
        h = (60.0 * ((gf - bf) / delta)) % 360.0
    elif cmax == gf:
        h = 60.0 * (((bf - rf) / delta) + 2.0)
    else:
        h = 60.0 * (((rf - gf) / delta) + 4.0)
    s = 0.0 if cmax == 0.0 else delta / cmax
    return round(h, 2), round(s, 4), round(cmax, 4)


def adjust_contrast_brightness(gray: ImageGray, alpha: float = 1.2, beta: float = 10.0) -> ImageGray:
    """Apply linear point operation: g(x,y) = clamp(alpha * f(x,y) + beta)."""
    return [[clamp_u8(alpha * px + beta) for px in row] for row in gray]


def compute_histogram(values: list[int], bins: int = 4) -> list[int]:
    """Compute binned intensity histogram over [0, 255]."""
    hist = [0] * bins
    step = 256 / bins
    for v in values:
        idx = min(bins - 1, max(0, int(v // step)))
        hist[idx] += 1
    return hist


def encode_ppm_p6(img: ImageRGB) -> bytes:
    """Encode RGB image grid into binary Netpbm PPM (P6) bytes."""
    h, w = len(img), len(img[0])
    header = f"P6\n{w} {h}\n255\n".encode("ascii")
    payload = bytearray()
    for row in img:
        for r, g, b in row:
            payload.extend((r, g, b))
    return header + bytes(payload)


def decode_ppm_p6(blob: bytes) -> ImageRGB:
    """Decode binary Netpbm PPM (P6) bytes back into an RGB grid."""
    m = re.match(rb"^P6\s+(\d+)\s+(\d+)\s+(\d+)\s", blob)
    if not m:
        raise ValueError("Invalid PPM P6 header.")
    w, h, maxval = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if maxval != 255:
        raise ValueError("Only 8-bit maxval=255 is supported.")
    raw = blob[m.end():]
    if len(raw) != w * h * 3:
        raise ValueError("Pixel payload size mismatch.")
    out: ImageRGB = []
    idx = 0
    for _ in range(h):
        row: list[PixelRGB] = []
        for _ in range(w):
            row.append((raw[idx], raw[idx + 1], raw[idx + 2]))
            idx += 3
        out.append(row)
    return out


def encode_pgm_p5(gray: ImageGray) -> bytes:
    """Encode 8-bit grayscale grid into binary Netpbm PGM (P5) bytes."""
    h, w = len(gray), len(gray[0])
    header = f"P5\n{w} {h}\n255\n".encode("ascii")
    payload = bytes(px for row in gray for px in row)
    return header + payload


def decode_pgm_p5(blob: bytes) -> ImageGray:
    """Decode binary Netpbm PGM (P5) bytes back into a grayscale grid."""
    m = re.match(rb"^P5\s+(\d+)\s+(\d+)\s+(\d+)\s", blob)
    if not m:
        raise ValueError("Invalid PGM P5 header.")
    w, h, maxval = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if maxval != 255:
        raise ValueError("Only 8-bit maxval=255 is supported.")
    raw = blob[m.end():]
    if len(raw) != w * h:
        raise ValueError("Pixel payload size mismatch.")
    return [[raw[r * w + c] for c in range(w)] for r in range(h)]


def main() -> int:
    rgb_img = make_synthetic_rgb(16, 16)
    gray_img = rgb_to_gray(rgb_img)
    boosted_gray = adjust_contrast_brightness(gray_img, alpha=1.25, beta=8.0)

    ppm_bytes = encode_ppm_p6(rgb_img)
    decoded_rgb = decode_ppm_p6(ppm_bytes)
    pgm_bytes = encode_pgm_p5(gray_img)
    decoded_gray = decode_pgm_p5(pgm_bytes)

    red_px = rgb_img[5][5]
    green_px = rgb_img[5][12]
    sky_px = rgb_img[1][1]

    print(f"Image Size     : {len(rgb_img[0])}x{len(rgb_img)} | PPM P6 bytes={len(ppm_bytes)} | PGM P5 bytes={len(pgm_bytes)}")
    print(f"Red Square HSV : RGB={red_px} -> HSV={rgb_to_hsv(*red_px)}")
    print(f"Green Bar HSV  : RGB={green_px} -> HSV={rgb_to_hsv(*green_px)}")
    print(f"Sky Pixel HSV  : RGB={sky_px} -> HSV={rgb_to_hsv(*sky_px)}")

    r_hist = compute_histogram([px[0] for row in rgb_img for px in row], bins=4)
    g_hist = compute_histogram([px[1] for row in rgb_img for px in row], bins=4)
    gray_hist = compute_histogram([px for row in gray_img for px in row], bins=4)
    print(f"Histograms (4 bins [0-63, 64-127, 128-191, 192-255]):")
    print(f"  Red channel : {r_hist}")
    print(f"  Green chan  : {g_hist}")
    print(f"  Luminance   : {gray_hist}")

    assert decoded_rgb == rgb_img, "PPM P6 round-trip failed"
    assert decoded_gray == gray_img, "PGM P5 round-trip failed"
    assert sum(r_hist) == 16 * 16 and sum(gray_hist) == 16 * 16
    assert rgb_to_hsv(*red_px)[0] < 15.0 or rgb_to_hsv(*red_px)[0] > 345.0
    assert 100.0 <= rgb_to_hsv(*green_px)[0] <= 150.0
    assert boosted_gray[5][5] >= gray_img[5][5]
    print("Station 01 Notebook: All self-checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
