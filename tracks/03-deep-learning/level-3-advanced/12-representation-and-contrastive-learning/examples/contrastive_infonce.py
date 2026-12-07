#!/usr/bin/env python3
"""Station 12 Example: L2-normalized contrastive embeddings, InfoNCE loss, and temperature scaling."""

from __future__ import annotations

import math
import random


def l2_normalize(vec: list[float], eps: float = 1e-12) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec)) or eps
    return [v / norm for v in vec]


def cosine_sim(a: list[float], b: list[float]) -> float:
    na, nb = l2_normalize(a), l2_normalize(b)
    return sum(x * y for x, y in zip(na, nb))


def infonce_loss(anchors: list[list[float]], positives: list[list[float]], tau: float = 0.2) -> float:
    """Symmetric-style batch InfoNCE: pull (anchor_i, positive_i) together, push away j != i."""
    n = len(anchors)
    norm_a = [l2_normalize(v) for v in anchors]
    norm_p = [l2_normalize(v) for v in positives]
    total_loss = 0.0
    for i in range(n):
        logits = [sum(norm_a[i][d] * norm_p[j][d] for d in range(len(norm_a[i]))) / tau for j in range(n)]
        m = max(logits)
        log_denom = m + math.log(sum(math.exp(v - m) for v in logits))
        total_loss += log_denom - logits[i]
    return total_loss / n


def alignment_and_uniformity(anchors: list[list[float]], positives: list[list[float]]) -> tuple[float, float]:
    """Wang & Isola (2020) metrics: lower alignment = tighter positive pairs, lower log-uniformity = spread out."""
    na = [l2_normalize(v) for v in anchors]
    np_ = [l2_normalize(v) for v in positives]
    align = sum(sum((a[d] - p[d]) ** 2 for d in range(len(a))) for a, p in zip(na, np_)) / len(na)
    pair_sq = []
    for i in range(len(na)):
        for j in range(i + 1, len(na)):
            d2 = sum((na[i][d] - na[j][d]) ** 2 for d in range(len(na[i])))
            pair_sq.append(math.exp(-2.0 * d2))
    uniformity = math.log(sum(pair_sq) / max(1, len(pair_sq)))
    return align, uniformity


def main() -> int:
    # Well-aligned orthogonal-ish embedding batch vs collapsed/random batch
    anchors_good = [[1.0, 0.1, 0.0], [0.0, 1.0, 0.1], [-1.0, 0.0, 0.1], [0.1, -1.0, 0.0]]
    positives_good = [[0.95, 0.15, 0.05], [0.05, 0.98, 0.05], [-0.95, 0.05, 0.12], [0.08, -0.96, 0.04]]

    rng = random.Random(42)
    anchors_collapsed = [[1.0, 0.0, 0.0] for _ in range(4)]
    positives_collapsed = [[1.0 + rng.gauss(0.0, 0.02), 0.0, 0.0] for _ in range(4)]

    for tau in [0.07, 0.2, 1.0]:
        loss_g = infonce_loss(anchors_good, positives_good, tau=tau)
        loss_c = infonce_loss(anchors_collapsed, positives_collapsed, tau=tau)
        print(f"tau={tau:<4} | InfoNCE(aligned+spread)={loss_g:.4f} | InfoNCE(collapsed)={loss_c:.4f}")

    ag, ug = alignment_and_uniformity(anchors_good, positives_good)
    ac, uc = alignment_and_uniformity(anchors_collapsed, positives_collapsed)
    print(f"\nGood Embeddings      -> alignment={ag:.4f}, uniformity={ug:.4f}")
    print(f"Collapsed Embeddings -> alignment={ac:.4f}, uniformity={uc:.4f} (higher = worse spread)")

    assert infonce_loss(anchors_good, positives_good, 0.1) < infonce_loss(anchors_collapsed, positives_collapsed, 0.1)
    assert ug < uc
    print("All Station 12 contrastive learning checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
