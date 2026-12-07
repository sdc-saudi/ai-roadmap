#!/usr/bin/env python3
"""Station 17 Example: KV-Cache Memory Calculator & Group-Wise Weight Quantization (INT8/INT4)."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


def calculate_kv_cache_gb(
    *,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    seq_len: int,
    batch_size: int = 1,
    bytes_per_elem: int = 2,  # 2=FP16, 1=INT8
) -> float:
    """Compute KV-cache footprint in GiB: 2 (K & V) * L * H_kv * D * S * B * dtype_bytes."""
    total_bytes = 2 * num_layers * num_kv_heads * head_dim * seq_len * batch_size * bytes_per_elem
    return round(total_bytes / (1024 ** 3), 4)


@dataclass(frozen=True)
class QuantResult:
    bits: int
    mse: float
    sqnr_db: float
    memory_compression_vs_fp32: float


def quantize_groupwise_symmetric(
    weights: list[list[float]],
    bits: int = 8,
    group_size: int = 8,
) -> tuple[list[list[float]], QuantResult]:
    """Symmetric group-wise uniform quantization (INT8 or INT4) with error & SQNR metrics."""
    assert bits in (4, 8)
    q_max = (1 << (bits - 1)) - 1  # 127 for INT8, 7 for INT4

    dequantized: list[list[float]] = []
    sq_err = 0.0
    sq_sig = 0.0
    total_elems = 0
    num_groups = 0

    for row in weights:
        row_hat: list[float] = []
        for start in range(0, len(row), group_size):
            grp = row[start : start + group_size]
            num_groups += 1
            max_abs = max(abs(w) for w in grp)
            scale = max_abs / q_max if max_abs > 0 else 1.0
            for w in grp:
                q = max(-q_max, min(q_max, round(w / scale)))
                w_hat = q * scale
                row_hat.append(w_hat)
                sq_err += (w - w_hat) ** 2
                sq_sig += w ** 2
                total_elems += 1
        dequantized.append(row_hat)

    mse = sq_err / max(total_elems, 1)
    sqnr_db = 10.0 * math.log10(sq_sig / max(sq_err, 1e-15))
    # Account for FP16 group scale overhead (2 bytes per group)
    fp32_bytes = total_elems * 4
    quant_bytes = total_elems * (bits / 8.0) + num_groups * 2
    compression = round(fp32_bytes / quant_bytes, 2)
    return dequantized, QuantResult(bits=bits, mse=round(mse, 8), sqnr_db=round(sqnr_db, 2), memory_compression_vs_fp32=compression)


def estimate_decode_tok_per_sec(mem_bandwidth_gb_s: float, active_model_gb: float) -> float:
    """Memory-bandwidth bound autoregressive decode throughput proxy (tokens/sec)."""
    return round(mem_bandwidth_gb_s / max(active_model_gb, 0.1), 1)


def main() -> int:
    # 1. KV-Cache Memory Comparison (7B-class Llama architecture: 32 layers, head_dim=128)
    mha_fp16 = calculate_kv_cache_gb(num_layers=32, num_kv_heads=32, head_dim=128, seq_len=8192, batch_size=4, bytes_per_elem=2)
    gqa_fp16 = calculate_kv_cache_gb(num_layers=32, num_kv_heads=8, head_dim=128, seq_len=8192, batch_size=4, bytes_per_elem=2)
    gqa_int8 = calculate_kv_cache_gb(num_layers=32, num_kv_heads=8, head_dim=128, seq_len=8192, batch_size=4, bytes_per_elem=1)

    print(f"KV-Cache (S=8192, B=4): MHA-FP16={mha_fp16} GiB | GQA-FP16={gqa_fp16} GiB | GQA-INT8={gqa_int8} GiB")

    # 2. Group-Wise Weight Quantization Benchmark (INT8 vs INT4)
    rng = random.Random(42)
    weights = [[rng.gauss(0.0, 0.05) for _ in range(64)] for _ in range(32)]
    _, res_int8 = quantize_groupwise_symmetric(weights, bits=8, group_size=16)
    _, res_int4 = quantize_groupwise_symmetric(weights, bits=4, group_size=16)

    print("INT8 Result:", res_int8)
    print("INT4 Result:", res_int4)

    # 3. Decode Throughput Estimation on 900 GB/s GPU (e.g., 7B model)
    tps_fp16 = estimate_decode_tok_per_sec(900.0, active_model_gb=14.0)
    tps_int4 = estimate_decode_tok_per_sec(900.0, active_model_gb=4.0)
    print(f"Estimated Decode Throughput: FP16={tps_fp16} tok/s vs INT4={tps_int4} tok/s")
    # Self-Check Assertions
    assert gqa_fp16 == round(mha_fp16 / 4, 4)
    assert gqa_int8 == round(gqa_fp16 / 2, 4)
    assert res_int8.mse < res_int4.mse
    assert res_int8.sqnr_db > res_int4.sqnr_db > 15.0
    assert res_int4.memory_compression_vs_fp32 > res_int8.memory_compression_vs_fp32 > 3.0
    assert tps_int4 > tps_fp16 * 3.0
    print("Station 17 checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
