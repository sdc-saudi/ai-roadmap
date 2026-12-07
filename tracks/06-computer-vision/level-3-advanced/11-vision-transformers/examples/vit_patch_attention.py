#!/usr/bin/env python3
"""Station 11 Example: Vision Transformers."""

from __future__ import annotations

import math
import random


def make_vit_test_image(size: int = 16) -> list[list[float]]:
    """Create 16x16 image with a bright salient foreground patch in top-right quadrant."""
    img = [[0.08 for _ in range(size)] for _ in range(size)]
    for y in range(4, 8):
        for x in range(8, 12):
            img[y][x] = 0.95
    return img


def patchify(img: list[list[float]], patch_size: int = 4) -> list[list[float]]:
    """Split HxW image into non-overlapping flattened patches of length patch_size^2."""
    h, w = len(img), len(img[0])
    patches: list[list[float]] = []
    for py in range(0, h, patch_size):
        for px in range(0, w, patch_size):
            flat = [img[py + dy][px + dx] for dy in range(patch_size) for dx in range(patch_size)]
            patches.append(flat)
    return patches


def matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    rows, inner, cols = len(a), len(a[0]), len(b[0])
    return [
        [sum(a[i][k] * b[k][j] for k in range(inner)) for j in range(cols)]
        for i in range(rows)
    ]


def layer_norm(tokens: list[list[float]], eps: float = 1e-6) -> list[list[float]]:
    out: list[list[float]] = []
    for row in tokens:
        mu = sum(row) / len(row)
        var = sum((x - mu) ** 2 for x in row) / len(row)
        inv_std = 1.0 / math.sqrt(var + eps)
        out.append([(x - mu) * inv_std for x in row])
    return out


def softmax_row(vals: list[float]) -> list[float]:
    m = max(vals)
    exps = [math.exp(v - m) for v in vals]
    s = sum(exps)
    return [e / s for e in exps]


class MiniViTEncoder:
    """Minimal pure-Python Vision Transformer: PatchProj + [CLS] + 2D PosEmbed + Self-Attention."""

    def __init__(self, patch_dim: int = 16, embed_dim: int = 8, num_patches: int = 16, seed: int = 42) -> None:
        rng = random.Random(seed)
        self.patch_dim = patch_dim
        self.embed_dim = embed_dim
        # Patch projection maps intensity energy cleanly into first dims + orthogonal mix
        self.proj_w = [[(0.25 if j < 4 else rng.uniform(-0.15, 0.15)) for j in range(embed_dim)] for _ in range(patch_dim)]
        self.cls_token = [0.6 if j < 4 else 0.1 for j in range(embed_dim)]
        self.pos_embed = [
            [math.sin((pos + 1) * (d + 1) * 0.35) * 0.25 for d in range(embed_dim)]
            for pos in range(num_patches + 1)
        ]
        # Identity-biased Q/K/V weights so high-energy salient patches attend strongly to [CLS]
        self.wq = [[(1.0 if i == j else 0.0) for j in range(embed_dim)] for i in range(embed_dim)]
        self.wk = [[(1.0 if i == j else 0.0) for j in range(embed_dim)] for i in range(embed_dim)]
        self.wv = [[(1.0 if i == j else 0.0) for j in range(embed_dim)] for i in range(embed_dim)]

    def forward(
        self, img: list[list[float]], patch_size: int = 4, use_pos_embed: bool = True
    ) -> tuple[list[list[float]], list[list[float]]]:
        patches = patchify(img, patch_size=patch_size)
        toks = matmul(patches, self.proj_w)
        seq = [self.cls_token[:]] + toks
        if use_pos_embed:
            seq = [
                [seq[i][d] + self.pos_embed[i][d] for d in range(self.embed_dim)]
                for i in range(len(seq))
            ]
        normed = layer_norm(seq)
        Q = matmul(normed, self.wq)
        K = matmul(normed, self.wk)
        V = matmul(normed, self.wv)
        scale = 1.0 / math.sqrt(self.embed_dim)
        attn_weights: list[list[float]] = []
        for i in range(len(Q)):
            scores = [sum(Q[i][d] * K[j][d] for d in range(self.embed_dim)) * scale for j in range(len(K))]
            attn_weights.append(softmax_row(scores))
        out = matmul(attn_weights, V)
        return out, attn_weights


def main() -> int:
    img = make_vit_test_image(16)
    patches = patchify(img, patch_size=4)
    vit = MiniViTEncoder(patch_dim=16, embed_dim=8, num_patches=len(patches), seed=42)

    out_pos, attn_pos = vit.forward(img, patch_size=4, use_pos_embed=True)
    # Patch index 6 corresponds to row=1 (y=4..7), col=2 (x=8..11) -> token index 7 after [CLS]
    cls_to_patches = attn_pos[0][1:]
    salient_patch_idx = 6
    salient_attn = cls_to_patches[salient_patch_idx]
    bg_attn = cls_to_patches[0]

    # Check positional sensitivity: flip image horizontally & compare [CLS] embedding with vs without pos_embed
    flipped_img = [list(reversed(r)) for r in img]
    out_flip_pos, _ = vit.forward(flipped_img, use_pos_embed=True)
    out_nopos_a, _ = vit.forward(img, use_pos_embed=False)
    out_nopos_b, _ = vit.forward(flipped_img, use_pos_embed=False)

    diff_with_pos = sum(abs(a - b) for a, b in zip(out_pos[0], out_flip_pos[0]))
    diff_without_pos = sum(abs(a - b) for a, b in zip(out_nopos_a[0], out_nopos_b[0]))

    print(f"ViT Sequence: {len(patches)} patches + 1 [CLS] = {len(out_pos)} tokens x {len(out_pos[0])} dims")
    print(f"[CLS] Attention -> Salient Patch #6={salient_attn:.4f} vs Background Patch #0={bg_attn:.4f}")
    print(f"Horizontal Flip [CLS] Delta: with_pos={diff_with_pos:.4f} vs without_pos={diff_without_pos:.4f}")

    assert len(patches) == 16 and len(out_pos) == 17
    assert abs(sum(attn_pos[0]) - 1.0) < 1e-6
    assert salient_attn > bg_attn
    assert diff_with_pos > 1e-3 and diff_without_pos < 1e-9
    print("Station 11 Notebook: All self-checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
