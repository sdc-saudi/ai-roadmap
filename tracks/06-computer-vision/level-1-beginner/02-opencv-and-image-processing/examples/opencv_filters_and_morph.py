#!/usr/bin/env python3
"""Station 02 Example: OpenCV and image processing."""

from __future__ import annotations

import math
import random

Grid = list[list[float]]
BinGrid = list[list[int]]


def make_noisy_rect_image(size: int = 20, seed: int = 42) -> BinGrid:
    """Create a 20x20 grayscale test image with a bright rectangle and impulse noise."""
    rng = random.Random(seed)
    img: BinGrid = [[20 for _ in range(size)] for _ in range(size)]
    for y in range(5, 15):
        for x in range(5, 15):
            img[y][x] = 220
    # Add mild random sensor fluctuation + 3 isolated foreground specks
    for y in range(size):
        for x in range(size):
            img[y][x] = max(0, min(255, img[y][x] + rng.randint(-8, 8)))
    for sy, sx in [(1, 2), (2, 17), (18, 16)]:
        img[sy][sx] = 245
    return img


def gaussian_kernel(size: int = 3, sigma: float = 1.0) -> Grid:
    """Build normalized 2D Gaussian convolution kernel."""
    radius = size // 2
    kernel: Grid = []
    total = 0.0
    for dy in range(-radius, radius + 1):
        row: list[float] = []
        for dx in range(-radius, radius + 1):
            val = math.exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma))
            row.append(val)
            total += val
        kernel.append(row)
    return [[v / total for v in row] for row in kernel]


def convolve2d(img: list[list[int | float]], kernel: Grid) -> Grid:
    """2D convolution with replicate border padding."""
    h, w = len(img), len(img[0])
    kh, kw = len(kernel), len(kernel[0])
    ry, rx = kh // 2, kw // 2
    out: Grid = [[0.0] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            acc = 0.0
            for ky in range(kh):
                ny = max(0, min(h - 1, y + ky - ry))
                for kx in range(kw):
                    nx = max(0, min(w - 1, x + kx - rx))
                    acc += img[ny][nx] * kernel[ky][kx]
            out[y][x] = acc
    return out


def sobel_edges(img: list[list[int | float]]) -> Grid:
    """Compute Sobel gradient magnitude sqrt(Gx^2 + Gy^2)."""
    kx = [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
    ky = [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]
    gx = convolve2d(img, kx)
    gy = convolve2d(img, ky)
    return [
        [math.hypot(gx[y][x], gy[y][x]) for x in range(len(img[0]))]
        for y in range(len(img))
    ]


def otsu_threshold(img: BinGrid) -> tuple[int, BinGrid]:
    """Find optimal global threshold maximizing between-class variance."""
    hist = [0] * 256
    total = 0
    for row in img:
        for px in row:
            hist[max(0, min(255, int(round(px))))] += 1
            total += 1
    sum_all = sum(i * hist[i] for i in range(256))
    sum_b = 0.0
    w_b = 0
    best_var = -1.0
    best_ts: list[int] = []
    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_all - sum_b) / w_f
        var_between = w_b * w_f * (m_b - m_f) ** 2
        if var_between > best_var + 1e-6:
            best_var = var_between
            best_ts = [t]
        elif abs(var_between - best_var) <= 1e-6:
            best_ts.append(t)
    best_t = int(round(sum(best_ts) / len(best_ts))) if best_ts else 127
    binary = [[1 if px > best_t else 0 for px in row] for row in img]
    return best_t, binary


def morph_erode(mask: BinGrid, radius: int = 1) -> BinGrid:
    """Binary erosion with square structuring element."""
    h, w = len(mask), len(mask[0])
    out: BinGrid = [[0] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            ok = 1
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    ny, nx = y + dy, x + dx
                    if not (0 <= ny < h and 0 <= nx < w) or mask[ny][nx] == 0:
                        ok = 0
                        break
                if ok == 0:
                    break
            out[y][x] = ok
    return out


def morph_dilate(mask: BinGrid, radius: int = 1) -> BinGrid:
    """Binary dilation with square structuring element."""
    h, w = len(mask), len(mask[0])
    out: BinGrid = [[0] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            hit = 0
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and mask[ny][nx] == 1:
                        hit = 1
                        break
                if hit == 1:
                    break
            out[y][x] = hit
    return out


def morph_open(mask: BinGrid, radius: int = 1) -> BinGrid:
    """Morphological opening (erode then dilate) to remove isolated foreground specks."""
    return morph_dilate(morph_erode(mask, radius), radius)


def main() -> int:
    raw = make_noisy_rect_image(20, seed=42)
    kernel = gaussian_kernel(size=3, sigma=1.0)
    blurred = [[int(round(v)) for v in row] for row in convolve2d(raw, kernel)]
    edges = sobel_edges(blurred)
    thresh_raw, mask_raw = otsu_threshold(raw)
    thresh_blur, mask_blur = otsu_threshold(blurred)
    opened = morph_open(mask_raw, radius=1)

    raw_fg = sum(px for row in mask_raw for px in row)
    opened_fg = sum(px for row in opened for px in row)
    max_edge = max(v for row in edges for v in row)

    print(f"Otsu Threshold (raw vs blurred): {thresh_raw} vs {thresh_blur}")
    print(f"Foreground pixels (raw mask)   : {raw_fg} (includes 3 noise specks)")
    print(f"Foreground pixels (after open) : {opened_fg} (10x10 clean rectangle = 100)")
    print(f"Max Sobel edge magnitude       : {max_edge:.2f}")

    assert 80 <= thresh_blur <= 160
    assert raw_fg == 103
    assert opened_fg == 100
    assert opened[1][2] == 0 and opened[10][10] == 1
    assert max_edge > 200.0
    print("Station 02 Notebook: All self-checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
