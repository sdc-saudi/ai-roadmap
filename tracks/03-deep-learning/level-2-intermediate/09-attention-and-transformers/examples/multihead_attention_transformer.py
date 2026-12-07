#!/usr/bin/env python3
"""Station 09 Example: Sinusoidal Positional Encoding, Scaled Dot-Product & Multi-Head Causal Attention."""

from __future__ import annotations

import math
import random


def softmax_row(row: list[float]) -> list[float]:
    m = max(row)
    exps = [math.exp(v - m) for v in row]
    s = sum(exps)
    return [e / s for e in exps]


def positional_encoding(seq_len: int, d_model: int) -> list[list[float]]:
    pe = []
    for pos in range(seq_len):
        row = []
        for i in range(d_model):
            denom = 10000.0 ** ((2 * (i // 2)) / d_model)
            row.append(math.sin(pos / denom) if i % 2 == 0 else math.cos(pos / denom))
        pe.append(row)
    return pe


def scaled_dot_product_attention(
    Q: list[list[float]], K: list[list[float]], V: list[list[float]], causal: bool = False
) -> tuple[list[list[float]], list[list[float]]]:
    seq_len, d_k = len(Q), len(Q[0])
    scale = 1.0 / math.sqrt(d_k)
    weights: list[list[float]] = []

    for i in range(seq_len):
        scores = []
        for j in range(len(K)):
            if causal and j > i:
                scores.append(-1e9)
            else:
                dot = sum(Q[i][d] * K[j][d] for d in range(d_k)) * scale
                scores.append(dot)
        weights.append(softmax_row(scores))

    d_v = len(V[0])
    out = [
        [sum(weights[i][j] * V[j][d] for j in range(len(V))) for d in range(d_v)]
        for i in range(seq_len)
    ]
    return out, weights


def matmul(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    return [[sum(A[i][k] * B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]


def multi_head_attention(
    X: list[list[float]], num_heads: int = 2, causal: bool = True, seed: int = 42
) -> tuple[list[list[float]], list[list[list[float]]]]:
    seq_len, d_model = len(X), len(X[0])
    assert d_model % num_heads == 0
    d_head = d_model // num_heads
    rng = random.Random(seed)

    def rand_proj() -> list[list[float]]:
        return [[rng.gauss(0.0, 1.0 / math.sqrt(d_model)) for _ in range(d_model)] for _ in range(d_model)]

    Q_all = matmul(X, rand_proj())
    K_all = matmul(X, rand_proj())
    V_all = matmul(X, rand_proj())

    head_outputs = []
    head_weights = []
    for h in range(num_heads):
        sl = slice(h * d_head, (h + 1) * d_head)
        Qh = [row[sl] for row in Q_all]
        Kh = [row[sl] for row in K_all]
        Vh = [row[sl] for row in V_all]
        out_h, w_h = scaled_dot_product_attention(Qh, Kh, Vh, causal=causal)
        head_outputs.append(out_h)
        head_weights.append(w_h)

    concat = [
        [val for h in range(num_heads) for val in head_outputs[h][t]]
        for t in range(seq_len)
    ]
    final_out = matmul(concat, rand_proj())
    return final_out, head_weights


def main() -> int:
    seq_len, d_model = 4, 8
    rng = random.Random(7)
    X_tok = [[rng.gauss(0.0, 0.5) for _ in range(d_model)] for _ in range(seq_len)]
    PE = positional_encoding(seq_len, d_model)
    X = [[X_tok[t][d] + PE[t][d] for d in range(d_model)] for t in range(seq_len)]

    out, weights = multi_head_attention(X, num_heads=2, causal=True, seed=42)
    print(f"Multi-Head Output shape: ({len(out)}, {len(out[0])})")
    print("Head 0 Causal Attention Weights:")
    for t, row in enumerate(weights[0]):
        print(f"  token {t}: {[round(w, 4) for w in row]}")

    # Verify causal mask strictly zeros future tokens (j > i)
    for w_head in weights:
        for i in range(seq_len):
            assert abs(sum(w_head[i]) - 1.0) < 1e-6
            for j in range(i + 1, seq_len):
                assert w_head[i][j] < 1e-8

    print("All Station 09 attention & transformer checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
