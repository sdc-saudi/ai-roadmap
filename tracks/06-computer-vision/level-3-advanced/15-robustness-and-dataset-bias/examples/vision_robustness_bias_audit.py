#!/usr/bin/env python3
"""Station 15 Example: Robustness and dataset bias."""

from __future__ import annotations

import math
import random

CLASSES = ("circle", "square")


def make_object_image(cls_name: str, brightness: float = 1.0, noise_std: float = 0.03, occlude: bool = False, seed: int = 42) -> list[list[float]]:
    """Create 14x14 image under controllable illumination, noise, and occlusion corruptions."""
    rng = random.Random(seed)
    img = [[0.10 * brightness + rng.uniform(-noise_std, noise_std) for _ in range(14)] for _ in range(14)]
    for y in range(3, 11):
        for x in range(3, 11):
            dx, dy = x - 6.5, y - 6.5
            inside = (dx * dx + dy * dy <= 16.0) if cls_name == "circle" else (abs(dx) <= 3.5 and abs(dy) <= 3.5)
            if inside:
                img[y][x] = 0.90 * brightness + rng.uniform(-noise_std, noise_std)
    if occlude:
        for y in range(3, 7):
            for x in range(3, 7):
                img[y][x] = 0.15
    return [[max(0.0, min(1.0, px)) for px in row] for row in img]


def predict_unnormalized_model(img: list[list[float]]) -> str:
    """Biased threshold classifier sensitive to brightness drops (trained on bright images only)."""
    fg = sum(1 for row in img for px in row if px > 0.55)
    # Square has ~64 bright pixels, circle has ~48 bright pixels
    return "square" if fg >= 56 else "circle"


def predict_normalized_model(img: list[list[float]]) -> str:
    """Robustness-hardened classifier using per-image min-max normalization + multi-corner vote."""
    flat = [px for row in img for px in row]
    lo, hi = min(flat), max(flat)
    span = max(1e-6, hi - lo)
    norm_img = [[(px - lo) / span for px in row] for row in img]
    # Check 4 bounding corners (3,3), (10,3), (3,10), (10,10): bright in squares even if 1 corner occluded
    corners = [(3, 3), (10, 3), (3, 10), (10, 10)]
    bright_corners = sum(1 for cx, cy in corners if norm_img[cy][cx] > 0.55)
    return "square" if bright_corners >= 2 else "circle"


def audit_subgroups_and_corruptions(model_fn) -> dict:
    """Evaluate accuracy across lighting subgroups and corruptions, flagging bias gaps > 10%."""
    subgroups = {
        "bright_daylight": (1.0, 0.03, False),
        "dim_indoor": (0.45, 0.04, False),
        "noisy_sensor": (0.95, 0.18, False),
        "partial_occlusion": (1.0, 0.03, True),
    }
    accs: dict[str, float] = {}
    for sname, (br, nstd, occ) in subgroups.items():
        hits = 0
        total = 20
        for i in range(total):
            cls_name = CLASSES[i % 2]
            img = make_object_image(cls_name, brightness=br, noise_std=nstd, occlude=occ, seed=100 + i)
            if model_fn(img) == cls_name:
                hits += 1
        accs[sname] = round(hits / total, 4)

    gap = round(max(accs.values()) - min(accs.values()), 4)
    return {
        "subgroup_accs": accs,
        "worst_group_acc": min(accs.values()),
        "disparity_gap": gap,
        "bias_status": "PASS" if gap <= 0.10 else "BIAS_ALERT",
    }


def main() -> int:
    biased_report = audit_subgroups_and_corruptions(predict_unnormalized_model)
    robust_report = audit_subgroups_and_corruptions(predict_normalized_model)

    print("=== Unnormalized Baseline (Trained Only on Bright Daylight) ===")
    print(f"  Accs={biased_report['subgroup_accs']} | Gap={biased_report['disparity_gap']:.2%} | Status={biased_report['bias_status']}")
    print("=== Instance-Normalized + Shape-Extent Model ===")
    print(f"  Accs={robust_report['subgroup_accs']} | Gap={robust_report['disparity_gap']:.2%} | Status={robust_report['bias_status']}")

    assert biased_report["bias_status"] == "BIAS_ALERT"
    assert biased_report["subgroup_accs"]["dim_indoor"] < 0.60
    assert robust_report["bias_status"] == "PASS"
    assert robust_report["worst_group_acc"] >= 0.90
    assert robust_report["disparity_gap"] <= 0.10
    print("Station 15 Notebook: All self-checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
