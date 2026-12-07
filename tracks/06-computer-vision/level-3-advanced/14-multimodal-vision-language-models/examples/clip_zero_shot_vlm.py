#!/usr/bin/env python3
"""Station 14 Example: Multimodal vision-language models."""

from __future__ import annotations

import math

# Shared 6-dim multimodal embedding axes: [bright, warm_red, nature_green, sky_blue, urban_edge, night_dark]
CONCEPT_LEXICON: dict[str, list[float]] = {
    "sunny": [0.9, 0.2, 0.0, 0.6, 0.0, -0.7],
    "beach": [0.7, 0.3, 0.0, 0.8, 0.0, -0.5],
    "شاطئ": [0.7, 0.3, 0.0, 0.8, 0.0, -0.5],
    "green": [0.2, -0.3, 0.95, 0.1, 0.0, -0.2],
    "forest": [0.1, -0.3, 0.95, 0.1, 0.1, -0.1],
    "غابة": [0.1, -0.3, 0.95, 0.1, 0.1, -0.1],
    "night": [-0.7, 0.0, -0.2, 0.1, 0.5, 0.95],
    "city": [-0.3, 0.1, -0.2, 0.0, 0.95, 0.6],
    "مدينة": [-0.3, 0.1, -0.2, 0.0, 0.95, 0.6],
}


def l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / max(1e-9, norm) for v in vec]


def make_scene_rgb(scene_type: str, size: int = 12) -> list[list[tuple[int, int, int]]]:
    """Generate small synthetic RGB scene for CLIP-style zero-shot labeling."""
    if scene_type == "sunny_beach":
        return [[(190, 210, 240) if y < 6 else (225, 195, 130) for x in range(size)] for y in range(size)]
    if scene_type == "green_forest":
        return [[(35, 165, 55) if (x + y) % 2 == 0 else (25, 130, 45) for x in range(size)] for y in range(size)]
    # night_city with bright vertical building windows on dark sky
    img = [[(15, 18, 35) for _ in range(size)] for _ in range(size)]
    for y in range(4, size):
        for x in (2, 3, 7, 8):
            img[y][x] = (230, 200, 90) if (y % 2 == 0) else (45, 50, 75)
    return img


def encode_image_clip(img: list[list[tuple[int, int, int]]]) -> list[float]:
    """Dual-encoder vision tower mapping visual statistics into shared 6-dim unit embedding."""
    h, w = len(img), len(img[0])
    n = h * w
    r_m = sum(px[0] for row in img for px in row) / (n * 255.0)
    g_m = sum(px[1] for row in img for px in row) / (n * 255.0)
    b_m = sum(px[2] for row in img for px in row) / (n * 255.0)
    lum = 0.299 * r_m + 0.587 * g_m + 0.114 * b_m
    edge_sum = sum(
        abs(img[y][x][0] - img[y][x - 1][0])
        for y in range(h)
        for x in range(1, w)
    ) / (n * 255.0)
    vec = [
        (lum - 0.45) * 2.0,
        (r_m - g_m) * 1.5,
        (g_m - max(r_m, b_m) * 0.7) * 2.5,
        (b_m - 0.3) * 1.8,
        edge_sum * 3.0,
        (0.45 - lum) * 2.2,
    ]
    return l2_normalize(vec)


def encode_text_clip(prompt: str) -> list[float]:
    """Dual-encoder text tower projecting English/Arabic prompt tokens into shared space."""
    acc = [0.0] * 6
    tokens = prompt.lower().replace(",", " ").split()
    hits = 0
    for tok in tokens:
        if tok in CONCEPT_LEXICON:
            hits += 1
            for i, v in enumerate(CONCEPT_LEXICON[tok]):
                acc[i] += v
    if hits == 0:
        acc = [0.1] * 6
    return l2_normalize(acc)


def zero_shot_classify(
    img: list[list[tuple[int, int, int]]], prompts: list[str], temperature: float = 0.08
) -> list[tuple[str, float]]:
    """Compute CLIP cosine similarities scaled by 1/temperature and return sorted probabilities."""
    v_emb = encode_image_clip(img)
    logits = []
    for p in prompts:
        t_emb = encode_text_clip(p)
        cos = sum(a * b for a, b in zip(v_emb, t_emb))
        logits.append(cos / temperature)
    m = max(logits)
    exps = [math.exp(z - m) for z in logits]
    s = sum(exps)
    probs = [round(e / s, 4) for e in exps]
    return sorted(zip(prompts, probs), key=lambda item: item[1], reverse=True)


def main() -> int:
    prompts = [
        "a sunny beach scene",
        "a green forest nature photo",
        "a night city skyline",
    ]
    scenes = ["sunny_beach", "green_forest", "night_city"]
    predictions: dict[str, str] = {}

    for sc in scenes:
        img = make_scene_rgb(sc)
        ranked = zero_shot_classify(img, prompts, temperature=0.10)
        predictions[sc] = ranked[0][0]
        print(f"Image={sc:<13} -> Top-1='{ranked[0][0]}' ({ranked[0][1]:.2%}) | all={ranked}")

    ar_ranked = zero_shot_classify(make_scene_rgb("green_forest"), ["شاطئ مشمس", "غابة خضراء", "مدينة ليلية"], temperature=0.10)
    print(f"Arabic Zero-Shot ('green_forest'): Top-1='{ar_ranked[0][0]}' ({ar_ranked[0][1]:.2%})")

    assert "beach" in predictions["sunny_beach"]
    assert "forest" in predictions["green_forest"]
    assert "city" in predictions["night_city"]
    assert ar_ranked[0][0] == "غابة خضراء"
    print("Station 14 Notebook: All self-checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
