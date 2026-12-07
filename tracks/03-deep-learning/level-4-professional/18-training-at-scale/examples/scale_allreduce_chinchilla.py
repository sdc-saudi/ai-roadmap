#!/usr/bin/env python3
"""Station 18 Example: Ring AllReduce communication overhead, ZeRO memory stages & Chinchilla compute budget."""

from __future__ import annotations

import math


def ring_allreduce_time_ms(param_count_m: float, num_gpus: int, bandwidth_gbps: float, bytes_per_grad: int = 2) -> float:
    """Ring AllReduce transfers 2*(N-1)/N * M bytes per GPU."""
    if num_gpus <= 1:
        return 0.0
    total_bytes = param_count_m * 1e6 * bytes_per_grad
    transferred_bytes = 2.0 * ((num_gpus - 1) / num_gpus) * total_bytes
    bw_bytes_per_ms = (bandwidth_gbps * 1e9 / 8.0) / 1000.0
    return round(transferred_bytes / bw_bytes_per_ms, 3)


def zero_memory_per_gpu_gb(params_b: float, num_gpus: int, zero_stage: int) -> float:
    """FP16 params (2B) + FP16 grads (2B) + Adam FP32 master/m/v (12B) = 16B * params total."""
    total_p = params_b * 1e9
    if zero_stage == 0:  # Standard DDP
        mem_bytes = total_p * (2 + 2 + 12)
    elif zero_stage == 1:  # Shard Optimizer states (12B / N)
        mem_bytes = total_p * (2 + 2 + 12 / num_gpus)
    elif zero_stage == 2:  # Shard Optimizer + Gradients ((12 + 2) / N)
        mem_bytes = total_p * (2 + (2 + 12) / num_gpus)
    elif zero_stage == 3:  # Shard Everything (16B / N)
        mem_bytes = total_p * (16 / num_gpus)
    else:
        raise ValueError("zero_stage must be 0, 1, 2, or 3")
    return round(mem_bytes / (1024 ** 3), 2)


def chinchilla_optimal_allocation(flops_budget: float, tokens_per_param: float = 20.0) -> dict[str, float]:
    """Given C = 6 * N * D and D = k * N (Chinchilla ~20 tokens/param), solve N = sqrt(C / (6*k))."""
    n_params = math.sqrt(flops_budget / (6.0 * tokens_per_param))
    d_tokens = tokens_per_param * n_params
    return {"optimal_params_b": round(n_params / 1e9, 3), "optimal_tokens_b": round(d_tokens / 1e9, 2)}


def main() -> int:
    # 1. ZeRO Memory Breakdown for a 7B model across 8 GPUs
    print("7B Model Optimizer/Weight Memory per GPU (8 GPUs):")
    mem_by_stage = {}
    for st in [0, 1, 2, 3]:
        gb = zero_memory_per_gpu_gb(7.0, num_gpus=8, zero_stage=st)
        mem_by_stage[st] = gb
        print(f"  ZeRO Stage {st}: {gb:>6.2f} GB/GPU")

    # 2. Ring AllReduce Communication vs Interconnect Bandwidth
    comm_nvlink = ring_allreduce_time_ms(param_count_m=7000, num_gpus=8, bandwidth_gbps=2400)
    comm_eth = ring_allreduce_time_ms(param_count_m=7000, num_gpus=8, bandwidth_gbps=100)
    print(f"\n7B Ring AllReduce (8 GPUs): NVLink={comm_nvlink}ms vs 100GbE={comm_eth}ms")

    # 3. Chinchilla Compute-Optimal Scaling Plan (e.g. 1e22 FLOPs)
    plan = chinchilla_optimal_allocation(1e22)
    print(f"Chinchilla Plan for 1e22 FLOPs: {plan['optimal_params_b']}B params trained on {plan['optimal_tokens_b']}B tokens")

    assert mem_by_stage[3] < mem_by_stage[2] < mem_by_stage[1] < mem_by_stage[0]
    assert comm_nvlink < comm_eth
    assert plan["optimal_tokens_b"] > plan["optimal_params_b"] * 19.0
    print("All Station 18 training at scale checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
