#!/usr/bin/env python3
"""Station 17 Example: Symmetric INT8 quantization, magnitude pruning sparsity/error trade-off & KV-cache sizing."""

from __future__ import annotations

import math
import random


def symmetric_int8_quantize(weights: list[float]) -> tuple[list[int], float]:
    max_abs = max((abs(w) for w in weights), default=0.0)
    scale = (max_abs / 127.0) if max_abs > 0.0 else 1.0
    q_weights = [max(-127, min(127, round(w / scale))) for w in weights]
    return q_weights, scale


def dequantize(q_weights: list[int], scale: float) -> list[float]:
    return [q * scale for q in q_weights]


def magnitude_prune(weights: list[float], sparsity: float) -> list[float]:
    if sparsity <= 0.0:
        return list(weights)
    sorted_abs = sorted(abs(w) for w in weights)
    cutoff_idx = min(len(sorted_abs) - 1, int(sparsity * len(sorted_abs)))
    threshold = sorted_abs[cutoff_idx]
    return [w if abs(w) >= threshold else 0.0 for w in weights]


def matvec_rmse(W_orig: list[float], W_comp: list[float], xs: list[list[float]]) -> float:
    errs = []
    for x in xs:
        y_true = sum(w * xi for w, xi in zip(W_orig, x))
        y_comp = sum(w * xi for w, xi in zip(W_comp, x))
        errs.append((y_true - y_comp) ** 2)
    return math.sqrt(sum(errs) / len(errs))


def kv_cache_gb(layers: int, kv_heads: int, head_dim: int, seq_len: int, batch_size: int, bytes_per_elem: int = 2) -> float:
    # 2 tensors per layer (Key and Value)
    total_bytes = 2 * layers * kv_heads * head_dim * seq_len * batch_size * bytes_per_elem
    return round(total_bytes / (1024 ** 3), 4)


def main() -> int:
    rng = random.Random(42)
    weights = [rng.gauss(0.0, 0.5) for _ in range(128)]
    inputs = [[rng.gauss(0.0, 1.0) for _ in range(128)] for _ in range(20)]

    # 1. INT8 Quantization (4x memory savings vs FP32)
    q_w, scale = symmetric_int8_quantize(weights)
    dq_w = dequantize(q_w, scale)
    q_rmse = matvec_rmse(weights, dq_w, inputs)
    print(f"INT8 Quantization (scale={scale:.5f}) | Memory Ratio=4.0x | Output RMSE={q_rmse:.5f}")

    # 2. Magnitude Pruning across sparsity levels
    pruning_errors = {}
    for sp in [0.30, 0.50, 0.80]:
        pw = magnitude_prune(weights, sparsity=sp)
        actual_sp = sum(1 for v in pw if v == 0.0) / len(pw)
        err = matvec_rmse(weights, pw, inputs)
        pruning_errors[sp] = err
        print(f"Magnitude Pruning target={sp:.0%} (actual={actual_sp:.1%}) | Output RMSE={err:.5f}")

    # 3. KV-Cache Sizing: MHA vs GQA (Grouped-Query Attention)
    mha_gb = kv_cache_gb(layers=32, kv_heads=32, head_dim=128, seq_len=4096, batch_size=8)
    gqa_gb = kv_cache_gb(layers=32, kv_heads=8, head_dim=128, seq_len=4096, batch_size=8)
    print(f"\nKV-Cache (32L, seq=4096, bs=8, FP16): MHA(32 heads)={mha_gb} GB vs GQA(8 heads)={gqa_gb} GB")

    assert q_rmse < 0.05
    assert pruning_errors[0.30] < pruning_errors[0.80]
    assert abs(mha_gb / gqa_gb - 4.0) < 0.01
    print("All Station 17 compression & inference checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
