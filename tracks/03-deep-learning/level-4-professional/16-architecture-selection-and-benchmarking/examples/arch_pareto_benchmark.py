#!/usr/bin/env python3
"""Station 16 Example: Parameter, FLOPs, activation memory, and latency Pareto profiler for MLP vs CNN vs Transformer."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ArchProfile:
    name: str
    params: int
    flops: int
    act_memory_mb: float
    accuracy: float
    est_latency_ms: float


def profile_mlp(in_dim: int, hidden: int, layers: int, num_classes: int, acc: float) -> ArchProfile:
    params = in_dim * hidden + hidden + (layers - 1) * (hidden * hidden + hidden) + hidden * num_classes + num_classes
    flops = 2 * params
    mem_mb = round((layers * hidden * 4) / (1024 * 1024), 4)
    latency_ms = round(0.4 + flops / 50_000_000, 3)
    return ArchProfile("Tabular-MLP", params, flops, mem_mb, acc, latency_ms)


def profile_cnn(channels: int, img_size: int, blocks: int, acc: float) -> ArchProfile:
    # 3x3 conv blocks over spatial grid
    params = blocks * (9 * channels * channels + channels)
    flops = blocks * 2 * (img_size * img_size) * (9 * channels * channels)
    mem_mb = round((blocks * channels * img_size * img_size * 4) / (1024 * 1024), 4)
    latency_ms = round(0.8 + flops / 60_000_000, 3)
    return ArchProfile("Vision-CNN", params, flops, mem_mb, acc, latency_ms)


def profile_transformer(seq_len: int, d_model: int, layers: int, acc: float) -> ArchProfile:
    # Self-attention (4*d^2) + MLP (8*d^2) per layer; quadratic attention FLOPs 4*L^2*d
    params_per_layer = 12 * d_model * d_model
    params = layers * params_per_layer
    flops = layers * (2 * seq_len * params_per_layer + 4 * seq_len * seq_len * d_model)
    mem_mb = round((layers * (seq_len * d_model * 4 + seq_len * seq_len * 4)) / (1024 * 1024), 4)
    latency_ms = round(1.2 + flops / 55_000_000, 3)
    return ArchProfile("Seq-Transformer", params, flops, mem_mb, acc, latency_ms)


def pareto_frontier(profiles: list[ArchProfile], max_latency_ms: float) -> list[ArchProfile]:
    """Keep models meeting latency SLO that are not strictly dominated (higher acc & lower latency)."""
    eligible = [p for p in profiles if p.est_latency_ms <= max_latency_ms]
    frontier = []
    for p in eligible:
        dominated = any(
            (q.accuracy >= p.accuracy and q.est_latency_ms <= p.est_latency_ms)
            and (q.accuracy > p.accuracy or q.est_latency_ms < p.est_latency_ms)
            for q in eligible
        )
        if not dominated:
            frontier.append(p)
    return sorted(frontier, key=lambda x: x.accuracy, reverse=True)


def main() -> int:
    candidates = [
        profile_mlp(128, 256, 3, 10, acc=0.81),
        profile_cnn(64, 32, 4, acc=0.91),
        profile_transformer(seq_len=256, d_model=192, layers=4, acc=0.94),
        profile_transformer(seq_len=1024, d_model=384, layers=8, acc=0.95),  # Too slow for 10ms SLO!
    ]
    print(f"{'Architecture':<16} | {'Params':>10} | {'MFLOPs':>8} | {'Mem(MB)':>8} | {'Lat(ms)':>7} | {'Acc':>6}")
    print("-" * 70)
    for c in candidates:
        print(f"{c.name:<16} | {c.params:>10,} | {c.flops/1e6:>8.2f} | {c.act_memory_mb:>8.3f} | {c.est_latency_ms:>7.2f} | {c.accuracy:>5.1%}")

    winners = pareto_frontier(candidates, max_latency_ms=25.0)
    print("\nPareto-Optimal under <=25ms SLO:", [(w.name, w.accuracy, w.est_latency_ms) for w in winners])
    assert winners[0].accuracy == 0.94
    assert all(w.est_latency_ms <= 25.0 for w in winners)
    print("All Station 16 architecture benchmarking checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
