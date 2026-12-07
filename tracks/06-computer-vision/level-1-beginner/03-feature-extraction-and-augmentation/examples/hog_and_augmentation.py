#!/usr/bin/env python3
"""Station 03 Example: Feature extraction and augmentation."""

from __future__ import annotations

import math
import random

Grid = list[list[int]]


def make_pattern_image(kind: str, size: int = 24) -> Grid:
    """Create 24x24 grayscale geometric pattern for HOG feature comparison."""
    img: Grid = [[15 for _ in range(size)] for _ in range(size)]
    for y in range(size):
        for x in range(size):
            if kind == "vertical_bars" and (x in (6, 7, 16, 17)) and 3 <= y <= 20:
                img[y][x] = 225
            elif kind == "horizontal_bars" and (y in (6, 7, 16, 17)) and 3 <= x <= 20:
                img[y][x] = 225
            elif kind == "diagonal_slash" and abs(x - y) <= 1 and 3 <= x <= 20:
                img[y][x] = 225
    return img


def flip_horizontal(img: Grid) -> Grid:
    """Flip image left-to-right."""
    return [list(reversed(row)) for row in img]


def adjust_photometric(img: Grid, scale: float, shift: float) -> Grid:
    """Scale contrast and shift brightness with [0, 255] clamping."""
    return [[max(0, min(255, int(round(px * scale + shift)))) for px in row] for row in img]


def crop_and_resize_nn(img: Grid, top: int, left: int, crop_h: int, crop_w: int, out_size: int = 24) -> Grid:
    """Crop region and resize back via nearest-neighbor interpolation."""
    out: Grid = [[0] * out_size for _ in range(out_size)]
    for y in range(out_size):
        sy = min(len(img) - 1, top + int((y / out_size) * crop_h))
        for x in range(out_size):
            sx = min(len(img[0]) - 1, left + int((x / out_size) * crop_w))
            out[y][x] = img[sy][sx]
    return out


def apply_cutout(img: Grid, box_size: int = 6, seed: int = 42) -> Grid:
    """Randomly mask a square patch with mean image intensity (Cutout augmentation)."""
    rng = random.Random(seed)
    h, w = len(img), len(img[0])
    mean_val = int(round(sum(px for row in img for px in row) / (h * w)))
    y0 = rng.randint(0, max(0, h - box_size))
    x0 = rng.randint(0, max(0, w - box_size))
    out = [row[:] for row in img]
    for y in range(y0, min(h, y0 + box_size)):
        for x in range(x0, min(w, x0 + box_size)):
            out[y][x] = mean_val
    return out


def extract_hog_features(img: Grid, cell_size: int = 8, num_bins: int = 9) -> list[float]:
    """Compute unsigned HOG descriptor (9 bins over [0, 180) deg) with L2 block normalization."""
    h, w = len(img), len(img[0])
    gy = [[0.0] * w for _ in range(h)]
    gx = [[0.0] * w for _ in range(h)]
    for y in range(h):
        ym, yp = max(0, y - 1), min(h - 1, y + 1)
        for x in range(w):
            xm, xp = max(0, x - 1), min(w - 1, x + 1)
            gx[y][x] = float(img[y][xp] - img[y][xm])
            gy[y][x] = float(img[yp][x] - img[ym][x])

    cells_y, cells_x = h // cell_size, w // cell_size
    bin_width = 180.0 / num_bins
    descriptor: list[float] = []
    for cy in range(cells_y):
        for cx in range(cells_x):
            hist = [0.0] * num_bins
            for dy in range(cell_size):
                for dx in range(cell_size):
                    y, x = cy * cell_size + dy, cx * cell_size + dx
                    mag = math.hypot(gx[y][x], gy[y][x])
                    angle = math.degrees(math.atan2(gy[y][x], gx[y][x])) % 180.0
                    b = min(num_bins - 1, int(angle // bin_width))
                    hist[b] += mag
            norm = math.sqrt(sum(v * v for v in hist) + 1e-6)
            descriptor.extend(v / norm for v in hist)
    return descriptor


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two feature vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / max(1e-9, na * nb)


def main() -> int:
    v_img = make_pattern_image("vertical_bars")
    h_img = make_pattern_image("horizontal_bars")
    d_img = make_pattern_image("diagonal_slash")

    v_bright = adjust_photometric(v_img, scale=0.65, shift=25.0)
    v_cutout = apply_cutout(v_img, box_size=6, seed=42)
    v_crop = crop_and_resize_nn(v_img, top=2, left=2, crop_h=20, crop_w=20)

    hog_v = extract_hog_features(v_img)
    hog_vb = extract_hog_features(v_bright)
    hog_vc = extract_hog_features(v_cutout)
    hog_h = extract_hog_features(h_img)
    hog_d = extract_hog_features(d_img)

    sim_bright = cosine_similarity(hog_v, hog_vb)
    sim_cutout = cosine_similarity(hog_v, hog_vc)
    sim_horiz = cosine_similarity(hog_v, hog_h)
    sim_diag = cosine_similarity(hog_v, hog_d)

    print(f"HOG Descriptor Dim (3x3 cells x 9 bins): {len(hog_v)}")
    print(f"Cosine Sim (Vertical vs Brightness-Jittered): {sim_bright:.4f}")
    print(f"Cosine Sim (Vertical vs Cutout-Augmented)   : {sim_cutout:.4f}")
    print(f"Cosine Sim (Vertical vs Horizontal Bars)    : {sim_horiz:.4f}")
    print(f"Cosine Sim (Vertical vs Diagonal Slash)     : {sim_diag:.4f}")

    assert len(hog_v) == 81
    assert sim_bright > 0.99, "HOG must be nearly invariant to linear brightness scaling"
    assert sim_cutout > 0.80
    assert sim_bright > sim_horiz and sim_bright > sim_diag
    assert len(v_crop) == 24 and len(v_crop[0]) == 24
    print("Station 03 Notebook: All self-checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
