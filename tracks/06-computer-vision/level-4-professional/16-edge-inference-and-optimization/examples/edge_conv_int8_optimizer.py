#!/usr/bin/env python3
"""Station 16 Example: Edge inference and optimization."""

from __future__ import annotations

import math
import random


def conv_cost_comparison(
    h_out: int = 56, w_out: int = 56, c_in: int = 64, c_out: int = 128, k: int = 3
) -> dict[str, float]:
    """Compare parameter count & MACs between Standard Conv2D and Depthwise-Separable Conv2D."""
    std_params = (k * k * c_in) * c_out
    std_macs = std_params * h_out * w_out

    dw_params = (k * k * c_in) + (c_in * c_out)
    dw_macs = dw_params * h_out * w_out
    return {
        "std_params": std_params,
        "dw_sep_params": dw_params,
        "std_macs": std_macs,
        "dw_sep_macs": dw_macs,
        "compute_reduction_x": round(std_macs / dw_macs, 2),
    }


def quantize_symmetric_int8(values: list[float]) -> tuple[list[int], float]:
    """Symmetric per-tensor INT8 quantization: q = clamp(round(x / scale), -127, 127)."""
    max_abs = max((abs(v) for v in values), default=0.0)
    scale = max_abs / 127.0 if max_abs > 1e-12 else 1.0
    q = [max(-127, min(127, int(round(v / scale)))) for v in values]
    return q, scale


def dequantize_symmetric_int8(q_values: list[int], scale: float) -> list[float]:
    """Dequantize INT8 tensor back to FP32 approximation."""
    return [q * scale for q in q_values]


def conv2d_fp32_vs_int8(img: list[list[float]], kernel: list[list[float]]) -> dict[str, float]:
    """Run 3x3 conv in FP32 and simulated INT8 quantized weights/activations, measuring error."""
    h, w = len(img), len(img[0])
    flat_img = [px for row in img for px in row]
    flat_ker = [wt for row in kernel for wt in row]

    q_img_flat, s_img = quantize_symmetric_int8(flat_img)
    q_ker_flat, s_ker = quantize_symmetric_int8(flat_ker)
    q_img = [[q_img_flat[y * w + x] for x in range(w)] for y in range(h)]
    q_ker = [[q_ker_flat[dy * 3 + dx] for dx in range(3)] for dy in range(3)]

    fp32_out: list[float] = []
    int8_deq_out: list[float] = []
    for y in range(h - 2):
        for x in range(w - 2):
            f_acc = 0.0
            i_acc = 0
            for dy in range(3):
                for dx in range(3):
                    f_acc += img[y + dy][x + dx] * kernel[dy][dx]
                    i_acc += q_img[y + dy][x + dx] * q_ker[dy][dx]
            fp32_out.append(f_acc)
            int8_deq_out.append(i_acc * s_img * s_ker)

    mse = sum((a - b) ** 2 for a, b in zip(fp32_out, int8_deq_out)) / len(fp32_out)
    rmse = math.sqrt(mse)
    dot = sum(a * b for a, b in zip(fp32_out, int8_deq_out))
    na = math.sqrt(sum(a * a for a in fp32_out))
    nb = math.sqrt(sum(b * b for b in int8_deq_out))
    cos_sim = dot / max(1e-9, na * nb)
    return {
        "fp32_bytes": (len(flat_img) + len(flat_ker)) * 4,
        "int8_bytes": (len(flat_img) + len(flat_ker)) * 1,
        "rmse": round(rmse, 6),
        "cosine_similarity": round(cos_sim, 6),
    }


def main() -> int:
    rng = random.Random(42)
    cost = conv_cost_comparison(h_out=56, w_out=56, c_in=64, c_out=128, k=3)
    sample_img = [[rng.uniform(0.0, 1.0) for _ in range(12)] for _ in range(12)]
    edge_kernel = [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
    quant_stats = conv2d_fp32_vs_int8(sample_img, edge_kernel)

    print(f"Conv2D MACs: Standard={cost['std_macs']:,} vs Depthwise-Sep={cost['dw_sep_macs']:,} ({cost['compute_reduction_x']}x fewer!)")
    print(f"INT8 Memory: {quant_stats['fp32_bytes']} B (FP32) -> {quant_stats['int8_bytes']} B (INT8, 4x smaller)")
    print(f"INT8 Accuracy Check: RMSE={quant_stats['rmse']} | Cosine Sim={quant_stats['cosine_similarity']}")

    assert cost["compute_reduction_x"] >= 7.5
    assert quant_stats["fp32_bytes"] == quant_stats["int8_bytes"] * 4
    assert quant_stats["cosine_similarity"] >= 0.999
    assert quant_stats["rmse"] < 0.02
    print("Station 16 Notebook: All self-checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
