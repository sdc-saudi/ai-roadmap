#!/usr/bin/env python3
"""Station 15a Lab: PagedAttention KV-Cache, Continuous Batching, VRAM Planner & OpenAI SSE Benchmark."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
from collections.abc import AsyncIterator, Callable, Coroutine
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx
import numpy as np
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# Deterministic Injectable Virtual Clock (Zero Wall-Clock Sleeps)
# ---------------------------------------------------------------------------


class VirtualClock:
    """Monotonic virtual clock for fast, deterministic latency & scheduling benchmarks."""

    def __init__(self, initial_s: float = 0.0) -> None:
        self._now_s = float(initial_s)

    def now(self) -> float:
        return self._now_s

    def advance(self, delta_s: float) -> float:
        if delta_s < 0:
            raise ValueError("VirtualClock cannot move backwards")
        self._now_s += float(delta_s)
        return self._now_s


# ---------------------------------------------------------------------------
# 1. PagedAttention KV-Cache Block-Table Allocator + Automatic Prefix Caching
# ---------------------------------------------------------------------------


@dataclass
class PhysicalKVBlock:
    """Single fixed-size physical KV-cache block inside GPU HBM."""

    block_id: int
    block_size: int
    tokens: list[int] = field(default_factory=list)
    content_hash: str | None = None
    ref_count: int = 0


class KVCacheStats(BaseModel):
    """Snapshot of physical KV-cache pool utilization and prefix-cache sharing."""

    model_config = ConfigDict(extra="forbid")

    total_blocks: int
    allocated_blocks: int
    free_blocks: int
    cached_prefix_blocks: int
    prefix_cache_hits: int
    prefix_cache_misses: int
    prefix_cache_hit_ratio: float
    active_sequences: int
    total_logical_tokens: int
    total_physical_slot_capacity: int
    internal_fragmentation_pct: float


class FragmentationComparison(BaseModel):
    """Quantitative comparison between static contiguous KV allocation and PagedAttention."""

    model_config = ConfigDict(extra="forbid")

    sequence_count: int
    max_seq_len: int
    block_size: int
    actual_tokens_total: int
    static_reserved_tokens: int
    paged_reserved_tokens: int
    static_waste_tokens: int
    paged_waste_tokens: int
    static_waste_pct: float
    paged_waste_pct: float
    fragmentation_reduction_pct: float
    unique_physical_blocks_used: int
    logical_blocks_referenced: int
    prefix_blocks_saved: int


class PagedKVCacheAllocator:
    """PagedAttention block-table allocator with SHA-256 Automatic Prefix Caching (APC)."""

    def __init__(self, num_physical_blocks: int = 128, block_size: int = 16) -> None:
        if num_physical_blocks <= 0 or block_size <= 0:
            raise ValueError("num_physical_blocks and block_size must be positive")
        self.num_physical_blocks = num_physical_blocks
        self.block_size = block_size
        self.blocks: list[PhysicalKVBlock] = [
            PhysicalKVBlock(block_id=i, block_size=block_size) for i in range(num_physical_blocks)
        ]
        self.free_block_ids: list[int] = list(range(num_physical_blocks - 1, -1, -1))
        self.block_tables: dict[str, list[int]] = {}
        self.seq_lengths: dict[str, int] = {}
        self.hash_to_block_id: dict[str, int] = {}
        self.prefix_cache_hits: int = 0
        self.prefix_cache_misses: int = 0

    @staticmethod
    def compute_block_hash(prev_hash: str, token_ids: tuple[int, ...]) -> str:
        """Chain-hash a full block so prefix sharing requires identical preceding context."""
        payload = f"{prev_hash}:{','.join(str(t) for t in token_ids)}".encode("ascii")
        return hashlib.sha256(payload).hexdigest()

    def _allocate_fresh_block(self) -> PhysicalKVBlock:
        if not self.free_block_ids:
            # Evict an unreferenced cached prefix block (LRU-style deterministic scan)
            evict_candidate: int | None = None
            for blk in self.blocks:
                if blk.ref_count == 0 and blk.content_hash is not None:
                    evict_candidate = blk.block_id
                    break
            if evict_candidate is None:
                raise MemoryError("PagedAttention KV-cache OOM: no free or evictable physical blocks")
            evicted = self.blocks[evict_candidate]
            if evicted.content_hash is not None:
                self.hash_to_block_id.pop(evicted.content_hash, None)
            evicted.tokens.clear()
            evicted.content_hash = None
            self.free_block_ids.append(evict_candidate)

        block_id = self.free_block_ids.pop()
        blk = self.blocks[block_id]
        blk.tokens = []
        blk.content_hash = None
        blk.ref_count = 1
        return blk

    def allocate_sequence(self, seq_id: str, prompt_tokens: list[int]) -> list[int]:
        """Allocate virtual-to-physical block table for a prompt with APC block reuse."""
        if seq_id in self.block_tables:
            raise ValueError(f"Sequence {seq_id!r} is already allocated")
        if not prompt_tokens:
            raise ValueError("prompt_tokens must be non-empty")

        table: list[int] = []
        prev_hash = "ROOT"
        n_tokens = len(prompt_tokens)

        for start in range(0, n_tokens, self.block_size):
            chunk = prompt_tokens[start : start + self.block_size]
            is_full = len(chunk) == self.block_size
            if is_full:
                block_hash = self.compute_block_hash(prev_hash, tuple(chunk))
                cached_id = self.hash_to_block_id.get(block_hash)
                if cached_id is not None:
                    blk = self.blocks[cached_id]
                    if blk.ref_count == 0 and cached_id in self.free_block_ids:
                        self.free_block_ids.remove(cached_id)
                    blk.ref_count += 1
                    table.append(cached_id)
                    self.prefix_cache_hits += 1
                    prev_hash = block_hash
                    continue

                self.prefix_cache_misses += 1
                blk = self._allocate_fresh_block()
                blk.tokens = list(chunk)
                blk.content_hash = block_hash
                self.hash_to_block_id[block_hash] = blk.block_id
                table.append(blk.block_id)
                prev_hash = block_hash
            else:
                blk = self._allocate_fresh_block()
                blk.tokens = list(chunk)
                table.append(blk.block_id)

        self.block_tables[seq_id] = table
        self.seq_lengths[seq_id] = n_tokens
        return list(table)

    def append_decode_token(self, seq_id: str, token_id: int) -> int:
        """Append 1 newly decoded token to a sequence, allocating a new block only on boundary."""
        if seq_id not in self.block_tables:
            raise KeyError(f"Unknown sequence {seq_id!r}")
        table = self.block_tables[seq_id]
        last_blk = self.blocks[table[-1]]

        if len(last_blk.tokens) < self.block_size:
            # Copy-on-write safety if a partial block were ever shared
            if last_blk.ref_count > 1:
                cloned = self._allocate_fresh_block()
                cloned.tokens = list(last_blk.tokens)
                last_blk.ref_count -= 1
                table[-1] = cloned.block_id
                last_blk = cloned
            last_blk.tokens.append(token_id)
            if len(last_blk.tokens) == self.block_size:
                prev_hash = (
                    self.blocks[table[-2]].content_hash if len(table) >= 2 else "ROOT"
                ) or "ROOT"
                block_hash = self.compute_block_hash(prev_hash, tuple(last_blk.tokens))
                if block_hash not in self.hash_to_block_id:
                    last_blk.content_hash = block_hash
                    self.hash_to_block_id[block_hash] = last_blk.block_id
        else:
            new_blk = self._allocate_fresh_block()
            new_blk.tokens.append(token_id)
            table.append(new_blk.block_id)

        self.seq_lengths[seq_id] += 1
        return table[-1]

    def free_sequence(self, seq_id: str, keep_prefix_cache: bool = True) -> None:
        """Release sequence block table; retain hashed full blocks in APC pool when enabled."""
        table = self.block_tables.pop(seq_id, None)
        self.seq_lengths.pop(seq_id, None)
        if table is None:
            return
        for block_id in table:
            blk = self.blocks[block_id]
            blk.ref_count = max(0, blk.ref_count - 1)
            if blk.ref_count == 0:
                if keep_prefix_cache and blk.content_hash is not None:
                    continue
                if blk.content_hash is not None:
                    self.hash_to_block_id.pop(blk.content_hash, None)
                blk.tokens.clear()
                blk.content_hash = None
                self.free_block_ids.append(block_id)

    def stats(self) -> KVCacheStats:
        active_block_ids = {bid for tbl in self.block_tables.values() for bid in tbl}
        logical_tokens = sum(self.seq_lengths.values())
        physical_capacity = len(active_block_ids) * self.block_size
        waste_pct = (
            max(0.0, (physical_capacity - logical_tokens) / physical_capacity * 100.0)
            if physical_capacity > 0
            else 0.0
        )
        total_lookups = self.prefix_cache_hits + self.prefix_cache_misses
        hit_ratio = (self.prefix_cache_hits / total_lookups) if total_lookups > 0 else 0.0
        cached_unreferenced = sum(
            1 for blk in self.blocks if blk.ref_count == 0 and blk.content_hash is not None
        )
        return KVCacheStats(
            total_blocks=self.num_physical_blocks,
            allocated_blocks=len(active_block_ids),
            free_blocks=len(self.free_block_ids),
            cached_prefix_blocks=cached_unreferenced,
            prefix_cache_hits=self.prefix_cache_hits,
            prefix_cache_misses=self.prefix_cache_misses,
            prefix_cache_hit_ratio=round(hit_ratio, 4),
            active_sequences=len(self.block_tables),
            total_logical_tokens=logical_tokens,
            total_physical_slot_capacity=physical_capacity,
            internal_fragmentation_pct=round(waste_pct, 2),
        )


def compare_static_vs_paged_kv(
    sequences: dict[str, list[int]],
    max_seq_len: int = 2048,
    block_size: int = 16,
    num_physical_blocks: int = 512,
) -> FragmentationComparison:
    """Quantify KV-cache memory waste: static max_seq_len reservation vs PagedAttention + APC."""
    allocator = PagedKVCacheAllocator(
        num_physical_blocks=num_physical_blocks,
        block_size=block_size,
    )
    logical_blocks = 0
    for seq_id, tokens in sequences.items():
        tbl = allocator.allocate_sequence(seq_id, tokens)
        logical_blocks += len(tbl)

    unique_physical = len({bid for tbl in allocator.block_tables.values() for bid in tbl})
    actual_tokens = sum(len(toks) for toks in sequences.values())
    static_reserved = len(sequences) * max_seq_len
    paged_reserved = unique_physical * block_size

    static_waste = max(0, static_reserved - actual_tokens)
    paged_waste = max(0, paged_reserved - actual_tokens)
    static_waste_pct = (static_waste / static_reserved * 100.0) if static_reserved else 0.0
    paged_waste_pct = (paged_waste / paged_reserved * 100.0) if paged_reserved else 0.0
    reduction_pct = (
        ((static_waste - paged_waste) / static_waste * 100.0) if static_waste > 0 else 0.0
    )

    return FragmentationComparison(
        sequence_count=len(sequences),
        max_seq_len=max_seq_len,
        block_size=block_size,
        actual_tokens_total=actual_tokens,
        static_reserved_tokens=static_reserved,
        paged_reserved_tokens=paged_reserved,
        static_waste_tokens=static_waste,
        paged_waste_tokens=paged_waste,
        static_waste_pct=round(static_waste_pct, 2),
        paged_waste_pct=round(paged_waste_pct, 2),
        fragmentation_reduction_pct=round(reduction_pct, 2),
        unique_physical_blocks_used=unique_physical,
        logical_blocks_referenced=logical_blocks,
        prefix_blocks_saved=max(0, logical_blocks - unique_physical),
    )


# ---------------------------------------------------------------------------
# 2. Iteration-Level Continuous Batching vs Static Batching Scheduler
# ---------------------------------------------------------------------------


class InferenceRequestSpec(BaseModel):
    """Heterogeneous LLM generation request for scheduler comparison."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    arrival_step: int = Field(ge=0)
    prompt_tokens: int = Field(ge=1)
    output_tokens: int = Field(ge=1)


class SchedulerComparison(BaseModel):
    """Quantitative throughput & utilization benchmark: Continuous vs Static batching."""

    model_config = ConfigDict(extra="forbid")

    request_count: int
    total_generated_tokens: int
    static_total_iterations: int
    continuous_total_iterations: int
    static_slot_utilization_pct: float
    continuous_slot_utilization_pct: float
    static_padding_waste_pct: float
    continuous_padding_waste_pct: float
    throughput_speedup_x: float
    continuous_mean_ttft_iters: float
    static_mean_ttft_iters: float


def simulate_static_batching(
    requests: list[InferenceRequestSpec],
    max_batch_size: int = 4,
    prefill_chunk_tokens: int = 256,
) -> dict[str, float]:
    """Static batching: a batch cannot admit new requests until the longest output finishes."""
    ordered = sorted(requests, key=lambda r: (r.arrival_step, r.request_id))
    current_iter = 0
    total_slots = 0
    useful_slots = 0
    ttfts: list[int] = []

    for i in range(0, len(ordered), max_batch_size):
        batch = ordered[i : i + max_batch_size]
        batch_start = max(current_iter, max(r.arrival_step for r in batch))
        prefill_iters = sum(math.ceil(r.prompt_tokens / prefill_chunk_tokens) for r in batch)
        decode_iters = max(r.output_tokens for r in batch)

        for r in batch:
            ttfts.append((batch_start + prefill_iters) - r.arrival_step)
        total_slots += max_batch_size * decode_iters
        useful_slots += sum(r.output_tokens for r in batch)
        current_iter = batch_start + prefill_iters + decode_iters

    util_pct = (useful_slots / total_slots * 100.0) if total_slots > 0 else 0.0
    return {
        "total_iterations": float(current_iter),
        "slot_utilization_pct": round(util_pct, 2),
        "padding_waste_pct": round(100.0 - util_pct, 2),
        "mean_ttft_iters": round(float(np.mean(ttfts)) if ttfts else 0.0, 2),
    }


def simulate_continuous_batching(
    requests: list[InferenceRequestSpec],
    max_num_seqs: int = 4,
    max_num_batched_tokens: int = 256,
) -> dict[str, float]:
    """Iteration-level continuous batching with chunked prefill + immediate slot eviction."""
    pending = sorted(requests, key=lambda r: (r.arrival_step, r.request_id))
    waiting: list[dict[str, Any]] = []
    running: list[dict[str, Any]] = []
    completed: list[dict[str, Any]] = []

    step = 0
    total_slots = 0
    useful_slots = 0

    while pending or waiting or running:
        while pending and pending[0].arrival_step <= step:
            req = pending.pop(0)
            waiting.append(
                {
                    "id": req.request_id,
                    "arrival": req.arrival_step,
                    "prefill_rem": req.prompt_tokens,
                    "decode_rem": req.output_tokens,
                    "first_token_step": None,
                }
            )

        while waiting and len(running) < max_num_seqs:
            running.append(waiting.pop(0))

        if not running:
            step = pending[0].arrival_step
            continue

        token_budget = max_num_batched_tokens
        active_decode_slots = 0

        # Prioritize active decode tokens (1 token each) to keep ITL smooth
        for seq in running:
            if seq["prefill_rem"] == 0 and seq["decode_rem"] > 0 and token_budget >= 1:
                seq["decode_rem"] -= 1
                token_budget -= 1
                active_decode_slots += 1
                if seq["first_token_step"] is None:
                    seq["first_token_step"] = step

        # Interleave remaining token budget into chunked prefill steps
        for seq in running:
            if seq["prefill_rem"] > 0 and token_budget > 0:
                chunk = min(seq["prefill_rem"], token_budget)
                seq["prefill_rem"] -= chunk
                token_budget -= chunk
                active_decode_slots += 1
                if seq["prefill_rem"] == 0 and seq["first_token_step"] is None:
                    seq["first_token_step"] = step

        total_slots += max_num_seqs
        useful_slots += active_decode_slots

        still_running: list[dict[str, Any]] = []
        for seq in running:
            if seq["prefill_rem"] == 0 and seq["decode_rem"] == 0:
                completed.append(seq)
            else:
                still_running.append(seq)
        running = still_running
        step += 1

    util_pct = (useful_slots / total_slots * 100.0) if total_slots > 0 else 0.0
    ttfts = [max(1, int(c["first_token_step"]) - int(c["arrival"]) + 1) for c in completed]
    return {
        "total_iterations": float(step),
        "slot_utilization_pct": round(util_pct, 2),
        "padding_waste_pct": round(100.0 - util_pct, 2),
        "mean_ttft_iters": round(float(np.mean(ttfts)) if ttfts else 0.0, 2),
    }


def benchmark_schedulers(
    requests: list[InferenceRequestSpec],
    max_num_seqs: int = 4,
    max_num_batched_tokens: int = 256,
) -> SchedulerComparison:
    """Run static vs iteration-level continuous batching on identical heterogeneous workload."""
    static_res = simulate_static_batching(
        requests,
        max_batch_size=max_num_seqs,
        prefill_chunk_tokens=max_num_batched_tokens,
    )
    cont_res = simulate_continuous_batching(
        requests,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
    )
    total_gen = sum(r.output_tokens for r in requests)
    speedup = static_res["total_iterations"] / max(1.0, cont_res["total_iterations"])
    return SchedulerComparison(
        request_count=len(requests),
        total_generated_tokens=total_gen,
        static_total_iterations=int(static_res["total_iterations"]),
        continuous_total_iterations=int(cont_res["total_iterations"]),
        static_slot_utilization_pct=static_res["slot_utilization_pct"],
        continuous_slot_utilization_pct=cont_res["slot_utilization_pct"],
        static_padding_waste_pct=static_res["padding_waste_pct"],
        continuous_padding_waste_pct=cont_res["padding_waste_pct"],
        throughput_speedup_x=round(speedup, 2),
        continuous_mean_ttft_iters=cont_res["mean_ttft_iters"],
        static_mean_ttft_iters=static_res["mean_ttft_iters"],
    )


# ---------------------------------------------------------------------------
# 3. Exact GPU VRAM & KV-Cache Capacity Planner + Advanced Decoding Trade-offs
# ---------------------------------------------------------------------------

DTYPE_BYTES: dict[str, float] = {
    "bf16": 2.0,
    "fp16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "int4": 0.5,
}


class ModelArchitecture(BaseModel):
    """Transformer decoder geometry governing weights and KV-cache footprint."""

    model_config = ConfigDict(extra="forbid")

    name: str
    params_billions: float = Field(gt=0)
    num_layers: int = Field(ge=1)
    num_attention_heads: int = Field(ge=1)
    num_kv_heads: int = Field(ge=1)
    head_dim: int = Field(ge=1)

    @property
    def attention_type(self) -> Literal["MHA", "GQA", "MQA"]:
        if self.num_kv_heads == 1:
            return "MQA"
        if self.num_kv_heads < self.num_attention_heads:
            return "GQA"
        return "MHA"


class GPUSpec(BaseModel):
    """Hardware profile for inference VRAM planning."""

    model_config = ConfigDict(extra="forbid")

    name: str
    vram_gb: float = Field(gt=0)
    memory_bandwidth_gbps: float = Field(gt=0)
    gpu_memory_utilization: float = Field(default=0.90, gt=0.1, le=0.98)


class VRAMCapacityPlan(BaseModel):
    """Exact VRAM breakdown and max concurrent KV-cache batch capacity."""

    model_config = ConfigDict(extra="forbid")

    model_name: str
    attention_type: Literal["MHA", "GQA", "MQA"]
    gpu_name: str
    weight_dtype: str
    kv_dtype: str
    seq_len: int
    weights_gb: float
    runtime_overhead_gb: float
    usable_vram_gb: float
    available_kv_cache_gb: float
    kv_bytes_per_token: float
    kv_mb_per_sequence: float
    max_concurrent_batch_size: int
    max_total_kv_tokens: int
    fits_on_single_gpu: bool


GPU_CATALOG: dict[str, GPUSpec] = {
    "H100-80GB": GPUSpec(name="H100-80GB", vram_gb=80.0, memory_bandwidth_gbps=3350.0),
    "A100-80GB": GPUSpec(name="A100-80GB", vram_gb=80.0, memory_bandwidth_gbps=2039.0),
    "L4-24GB": GPUSpec(name="L4-24GB", vram_gb=24.0, memory_bandwidth_gbps=300.0),
}

MODEL_CATALOG: dict[str, ModelArchitecture] = {
    "Llama-3-8B-GQA": ModelArchitecture(
        name="Llama-3-8B-GQA",
        params_billions=8.0,
        num_layers=32,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
    ),
    "Llama-3-8B-MHA-Hypothetical": ModelArchitecture(
        name="Llama-3-8B-MHA-Hypothetical",
        params_billions=8.0,
        num_layers=32,
        num_attention_heads=32,
        num_kv_heads=32,
        head_dim=128,
    ),
    "Qwen2.5-32B-GQA": ModelArchitecture(
        name="Qwen2.5-32B-GQA",
        params_billions=32.5,
        num_layers=64,
        num_attention_heads=40,
        num_kv_heads=8,
        head_dim=128,
    ),
}


def compute_kv_cache_bytes(
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    seq_len: int,
    batch_size: int,
    kv_dtype: str = "bf16",
) -> float:
    """Exact formula: M_KV = 2 * L * H_kv * d_h * S * B * b (bytes)."""
    b = DTYPE_BYTES[kv_dtype.lower()]
    return float(2 * num_layers * num_kv_heads * head_dim * seq_len * batch_size * b)


def plan_kv_cache_capacity(
    model: ModelArchitecture,
    gpu: GPUSpec,
    seq_len: int = 4096,
    weight_dtype: str = "bf16",
    kv_dtype: str = "bf16",
    runtime_overhead_gb: float = 1.5,
) -> VRAMCapacityPlan:
    """Plan exact weights VRAM, KV-cache headroom, and max concurrent batch size on a GPU."""
    w_bytes = DTYPE_BYTES[weight_dtype.lower()]
    # 1 GiB = 1024^3 bytes; params_billions * 1e9 * w_bytes / 1024^3
    weights_gb = (model.params_billions * 1e9 * w_bytes) / (1024**3)
    usable_vram_gb = gpu.vram_gb * gpu.gpu_memory_utilization
    available_kv_gb = usable_vram_gb - weights_gb - runtime_overhead_gb

    kv_per_token_bytes = compute_kv_cache_bytes(
        num_layers=model.num_layers,
        num_kv_heads=model.num_kv_heads,
        head_dim=model.head_dim,
        seq_len=1,
        batch_size=1,
        kv_dtype=kv_dtype,
    )
    kv_per_seq_bytes = kv_per_token_bytes * seq_len
    kv_mb_per_seq = kv_per_seq_bytes / (1024**2)

    fits = available_kv_gb > 0 and (available_kv_gb * (1024**3)) >= kv_per_seq_bytes
    if not fits:
        max_batch = 0
        max_tokens = max(0, int((max(0.0, available_kv_gb) * (1024**3)) // kv_per_token_bytes))
    else:
        available_bytes = available_kv_gb * (1024**3)
        max_batch = int(available_bytes // kv_per_seq_bytes)
        max_tokens = int(available_bytes // kv_per_token_bytes)

    return VRAMCapacityPlan(
        model_name=model.name,
        attention_type=model.attention_type,
        gpu_name=gpu.name,
        weight_dtype=weight_dtype.lower(),
        kv_dtype=kv_dtype.lower(),
        seq_len=seq_len,
        weights_gb=round(weights_gb, 3),
        runtime_overhead_gb=round(runtime_overhead_gb, 3),
        usable_vram_gb=round(usable_vram_gb, 3),
        available_kv_cache_gb=round(max(0.0, available_kv_gb), 3),
        kv_bytes_per_token=kv_per_token_bytes,
        kv_mb_per_sequence=round(kv_mb_per_seq, 2),
        max_concurrent_batch_size=max_batch,
        max_total_kv_tokens=max_tokens,
        fits_on_single_gpu=fits,
    )


def evaluate_speculative_decoding_speedup(
    acceptance_rate: float,
    draft_steps: int = 4,
    draft_to_target_cost_ratio: float = 0.08,
) -> dict[str, Any]:
    """Analytical expected token speedup for speculative decoding vs standard autoregressive decode."""
    if not (0.0 <= acceptance_rate <= 1.0):
        raise ValueError("acceptance_rate must be in [0, 1]")
    if draft_steps < 1:
        raise ValueError("draft_steps must be >= 1")
    # Expected tokens accepted per target verification pass (geometric series + bonus token)
    if abs(1.0 - acceptance_rate) < 1e-9:
        expected_tokens = float(draft_steps + 1)
    else:
        expected_tokens = (1.0 - acceptance_rate ** (draft_steps + 1)) / (1.0 - acceptance_rate)
    step_cost = 1.0 + draft_steps * draft_to_target_cost_ratio
    speedup = expected_tokens / step_cost
    return {
        "acceptance_rate": acceptance_rate,
        "draft_steps": draft_steps,
        "expected_tokens_per_step": round(expected_tokens, 3),
        "relative_step_cost": round(step_cost, 3),
        "net_speedup_x": round(speedup, 3),
        "recommended": speedup >= 1.25,
    }


def evaluate_pd_disaggregation(
    avg_prompt_tokens: int,
    avg_output_tokens: int,
    strict_itl_slo_ms: float = 35.0,
    interconnect_gbps: float = 400.0,
) -> dict[str, Any]:
    """Decision helper for Prefill/Decode (PD) disaggregation trade-offs."""
    pd_ratio = avg_prompt_tokens / max(1, avg_output_tokens)
    high_prefill_interference = avg_prompt_tokens >= 2048 and pd_ratio >= 8.0
    fast_kv_fabric = interconnect_gbps >= 100.0
    recommend = high_prefill_interference and fast_kv_fabric and strict_itl_slo_ms <= 50.0
    return {
        "prefill_to_decode_ratio": round(pd_ratio, 2),
        "recommend_disaggregation": recommend,
        "rationale": (
            "disaggregate_pd_long_prompts_protect_itl"
            if recommend
            else "keep_colocated_chunked_prefill"
        ),
    }


# ---------------------------------------------------------------------------
# 4. Async OpenAI-Compatible FastAPI SSE Server + Incremental Streaming Client
# ---------------------------------------------------------------------------


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = "qwen2.5-32b-instruct"
    messages: list[ChatMessage] = Field(min_length=1)
    max_tokens: int = Field(default=12, ge=1, le=256)
    stream: bool = True


class SSEBenchmarkResult(BaseModel):
    """Measured streaming latency & throughput metrics from OpenAI-compatible SSE."""

    model_config = ConfigDict(extra="forbid")

    model: str
    chunks_received: int
    output_tokens: int
    ttft_ms: float
    mean_itl_ms: float
    p95_itl_ms: float
    total_ms: float
    output_tokens_per_sec: float
    generated_text: str


class _ASGIIncrementalByteStream(httpx.AsyncByteStream):
    """Incrementally yields ASGI http.response.body chunks without pre-buffering SSE."""

    def __init__(self, app: Any, scope: dict[str, Any], body: bytes) -> None:
        self._app = app
        self._scope = scope
        self._body = body
        self._queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        self._disconnect = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self.status_code: int = 200
        self.headers: list[tuple[bytes, bytes]] = []

    async def start(self) -> None:
        sent_request = False

        async def receive() -> dict[str, Any]:
            nonlocal sent_request
            if not sent_request:
                sent_request = True
                return {"type": "http.request", "body": self._body, "more_body": False}
            await self._disconnect.wait()
            return {"type": "http.disconnect"}

        async def send(message: dict[str, Any]) -> None:
            msg_type = message["type"]
            if msg_type == "http.response.start":
                self.status_code = int(message["status"])
                self.headers = list(message.get("headers", []))
                await self._queue.put(("start", None))
            elif msg_type == "http.response.body":
                chunk = message.get("body", b"")
                if chunk:
                    await self._queue.put(("chunk", chunk))
                if not message.get("more_body", False):
                    await self._queue.put(("done", None))

        async def runner() -> None:
            try:
                await self._app(self._scope, receive, send)
            except Exception as exc:  # pragma: no cover
                await self._queue.put(("error", exc))
            finally:
                await self._queue.put(("done", None))

        self._task = asyncio.create_task(runner())
        event, payload = await self._queue.get()
        if event == "error":
            raise payload

    async def __aiter__(self) -> AsyncIterator[bytes]:
        while True:
            event, payload = await self._queue.get()
            if event == "chunk":
                yield payload
            elif event == "done":
                break
            elif event == "error":
                raise payload

    async def aclose(self) -> None:
        self._disconnect.set()
        if self._task is not None and not self._task.done():
            await self._task


class StreamingASGITransport(httpx.AsyncBaseTransport):
    """True incremental streaming ASGI transport for accurate TTFT/ITL SSE benchmarking."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        body = await request.aread()
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": request.method,
            "scheme": request.url.scheme,
            "path": request.url.path,
            "raw_path": request.url.raw_path,
            "query_string": request.url.query,
            "headers": [(k.lower().encode("ascii"), v.encode("ascii")) for k, v in request.headers.items()],
            "client": ("127.0.0.1", 0),
            "server": (request.url.host or "testserver", request.url.port or 80),
        }
        stream = _ASGIIncrementalByteStream(self.app, scope, body)
        await stream.start()
        return httpx.Response(
            status_code=stream.status_code,
            headers=stream.headers,
            stream=stream,
            request=request,
        )


def create_vllm_compatible_app(
    clock: VirtualClock,
    prefill_ms_per_token: float = 0.8,
    base_prefill_ms: float = 35.0,
    decode_ms_per_token: float = 14.0,
) -> FastAPI:
    """Create a local OpenAI-compatible vLLM-style FastAPI SSE endpoint using VirtualClock."""
    app = FastAPI(title="SDC vLLM-Compatible Inference Engine")

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "engine": "paged-vllm-sim"}

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": "qwen2.5-32b-instruct", "object": "model", "owned_by": "sdc"}],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(payload: ChatCompletionRequest) -> Any:
        prompt_words = sum(len(m.content.split()) for m in payload.messages)
        tokens = [f"tok{i}" for i in range(1, payload.max_tokens + 1)]
        prefill_s = (base_prefill_ms + prompt_words * prefill_ms_per_token) / 1000.0
        decode_s = decode_ms_per_token / 1000.0

        if not payload.stream:
            clock.advance(prefill_s + decode_s * len(tokens))
            return {
                "id": "chatcmpl-sdc-sync",
                "object": "chat.completion",
                "model": payload.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": " ".join(tokens)},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_words,
                    "completion_tokens": len(tokens),
                    "total_tokens": prompt_words + len(tokens),
                },
            }

        async def sse_generator() -> AsyncIterator[bytes]:
            # Prefill phase completes immediately before the first token is emitted
            clock.advance(prefill_s)
            for idx, tok in enumerate(tokens):
                if idx > 0:
                    clock.advance(decode_s)
                chunk_obj = {
                    "id": "chatcmpl-sdc-stream",
                    "object": "chat.completion.chunk",
                    "model": payload.model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": tok + (" " if idx + 1 < len(tokens) else "")},
                            "finish_reason": "stop" if idx + 1 == len(tokens) else None,
                        }
                    ],
                }
                yield f"data: {json.dumps(chunk_obj)}\n\n".encode()
                await asyncio.sleep(0)
            yield b"data: [DONE]\n\n"

        return StreamingResponse(sse_generator(), media_type="text/event-stream")

    return app


async def benchmark_openai_sse_endpoint(
    prompt: str,
    model: str = "qwen2.5-32b-instruct",
    max_tokens: int = 12,
    *,
    app: FastAPI | None = None,
    clock: Callable[[], float] | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> SSEBenchmarkResult:
    """Benchmark TTFT, ITL/TPOT, and output tok/s over OpenAI-compatible SSE.

    Supports both in-process FastAPI (via incremental StreamingASGITransport) and a live
    vLLM/SGLang server when ``base_url`` (e.g. ``http://localhost:8000``) is provided.
    """
    if base_url is None and app is None:
        raise ValueError("Provide either a local FastAPI app or a live vLLM base_url")
    now_fn = clock if clock is not None else asyncio.get_running_loop().time

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    client_kwargs: dict[str, Any]
    if base_url is not None:
        client_kwargs = {"base_url": base_url.rstrip("/"), "headers": headers}
    else:
        client_kwargs = {
            "transport": StreamingASGITransport(app),
            "base_url": "http://vllm.local",
            "headers": headers,
        }

    req_body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
    }

    token_timestamps: list[float] = []
    pieces: list[str] = []
    t_start = now_fn()

    async with (
        httpx.AsyncClient(**client_kwargs) as client,
        client.stream("POST", "/v1/chat/completions", json=req_body) as resp,
    ):
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line or not line.startswith("data:"):
                continue
            data_str = line[len("data:") :].strip()
            if data_str == "[DONE]":
                break
            payload = json.loads(data_str)
            delta = payload["choices"][0].get("delta", {})
            content = delta.get("content")
            if content:
                token_timestamps.append(now_fn())
                pieces.append(content)

    t_end = now_fn()
    if not token_timestamps:
        raise RuntimeError("No SSE content tokens received from inference endpoint")

    ttft_ms = (token_timestamps[0] - t_start) * 1000.0
    itls_ms = [
        (token_timestamps[i] - token_timestamps[i - 1]) * 1000.0
        for i in range(1, len(token_timestamps))
    ]
    mean_itl_ms = float(np.mean(itls_ms)) if itls_ms else 0.0
    p95_itl_ms = float(np.percentile(itls_ms, 95)) if itls_ms else 0.0
    total_ms = (t_end - t_start) * 1000.0
    decode_span_s = max(token_timestamps[-1] - token_timestamps[0], 1e-6)
    output_tps = (len(token_timestamps) - 1) / decode_span_s if len(token_timestamps) > 1 else 0.0

    return SSEBenchmarkResult(
        model=model,
        chunks_received=len(token_timestamps),
        output_tokens=len(token_timestamps),
        ttft_ms=round(ttft_ms, 2),
        mean_itl_ms=round(mean_itl_ms, 2),
        p95_itl_ms=round(p95_itl_ms, 2),
        total_ms=round(total_ms, 2),
        output_tokens_per_sec=round(output_tps, 2),
        generated_text="".join(pieces).strip(),
    )


def _run_async(coro: Coroutine[Any, Any, Any]) -> Any:
    """Run an async coroutine cleanly from both sync CLI/pytest and active Jupyter/Colab loops."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def run_llm_inference_lab() -> dict[str, Any]:
    """Run all four Station 15a engineering benchmarks deterministically on CPU."""
    shared_sys_prompt = list(range(100, 148))  # 48 tokens = 3 full blocks of 16
    sequences = {
        "req-1": shared_sys_prompt + list(range(500, 520)),
        "req-2": shared_sys_prompt + list(range(600, 618)),
        "req-3": shared_sys_prompt + list(range(700, 725)),
        "req-4": list(range(900, 935)),
    }
    frag = compare_static_vs_paged_kv(sequences, max_seq_len=2048, block_size=16)

    workload = [
        InferenceRequestSpec(request_id="r1", arrival_step=0, prompt_tokens=180, output_tokens=6),
        InferenceRequestSpec(request_id="r2", arrival_step=0, prompt_tokens=220, output_tokens=48),
        InferenceRequestSpec(request_id="r3", arrival_step=0, prompt_tokens=160, output_tokens=8),
        InferenceRequestSpec(request_id="r4", arrival_step=0, prompt_tokens=200, output_tokens=10),
        InferenceRequestSpec(request_id="r5", arrival_step=2, prompt_tokens=140, output_tokens=12),
        InferenceRequestSpec(request_id="r6", arrival_step=4, prompt_tokens=150, output_tokens=14),
        InferenceRequestSpec(request_id="r7", arrival_step=6, prompt_tokens=120, output_tokens=9),
        InferenceRequestSpec(request_id="r8", arrival_step=8, prompt_tokens=130, output_tokens=11),
    ]
    sched = benchmark_schedulers(workload, max_num_seqs=4, max_num_batched_tokens=256)

    vram_h100_bf16 = plan_kv_cache_capacity(
        MODEL_CATALOG["Llama-3-8B-GQA"], GPU_CATALOG["H100-80GB"], seq_len=4096, weight_dtype="bf16", kv_dtype="bf16"
    )
    vram_h100_fp8 = plan_kv_cache_capacity(
        MODEL_CATALOG["Llama-3-8B-GQA"], GPU_CATALOG["H100-80GB"], seq_len=4096, weight_dtype="fp8", kv_dtype="fp8"
    )
    vram_l4_int4 = plan_kv_cache_capacity(
        MODEL_CATALOG["Llama-3-8B-GQA"], GPU_CATALOG["L4-24GB"], seq_len=4096, weight_dtype="int4", kv_dtype="fp8"
    )
    spec_decode = evaluate_speculative_decoding_speedup(acceptance_rate=0.78, draft_steps=4)
    pd_decision = evaluate_pd_disaggregation(avg_prompt_tokens=4096, avg_output_tokens=128)

    vclock = VirtualClock(initial_s=100.0)
    app = create_vllm_compatible_app(clock=vclock, prefill_ms_per_token=0.8, base_prefill_ms=35.0, decode_ms_per_token=14.0)
    sse_res = _run_async(
        benchmark_openai_sse_endpoint(
            prompt="Explain PagedAttention and continuous batching in vLLM for production GPU serving.",
            max_tokens=12,
            app=app,
            clock=vclock.now,
        )
    )

    return {
        "fragmentation": frag,
        "scheduler": sched,
        "vram_h100_bf16": vram_h100_bf16,
        "vram_h100_fp8": vram_h100_fp8,
        "vram_l4_int4": vram_l4_int4,
        "speculative_decoding": spec_decode,
        "pd_disaggregation": pd_decision,
        "sse_benchmark": sse_res,
    }


def main() -> int:
    res = run_llm_inference_lab()
    print("=== 1. PagedAttention + Automatic Prefix Caching ===")
    print(res["fragmentation"].model_dump_json(indent=2))
    print("\n=== 2. Continuous Batching vs Static Batching ===")
    print(res["scheduler"].model_dump_json(indent=2))
    print("\n=== 3. GPU VRAM & KV-Cache Capacity Planner ===")
    print("H100 BF16:", res["vram_h100_bf16"].model_dump())
    print("H100 FP8 :", res["vram_h100_fp8"].model_dump())
    print("L4 INT4  :", res["vram_l4_int4"].model_dump())
    print("Speculative Decoding:", res["speculative_decoding"])
    print("PD Disaggregation   :", res["pd_disaggregation"])
    print("\n=== 4. OpenAI-Compatible SSE Streaming Benchmark ===")
    print(res["sse_benchmark"].model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
