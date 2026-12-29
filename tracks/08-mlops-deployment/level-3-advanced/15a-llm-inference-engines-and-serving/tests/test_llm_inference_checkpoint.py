"""Proof-of-Build checkpoint tests for Track 08 / Station 15a (LLM Inference Engines & Serving)."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest


def test_paged_attention_apc_shares_physical_blocks_across_shared_prefix(
    sdc_t08_s15a_mod: Any,
) -> None:
    alloc = sdc_t08_s15a_mod.PagedKVCacheAllocator(num_physical_blocks=64, block_size=16)
    shared_sys = list(range(1, 33))  # 2 full blocks (32 tokens)
    t1 = alloc.allocate_sequence("s1", shared_sys + [901, 902, 903])
    t2 = alloc.allocate_sequence("s2", shared_sys + [801, 802, 803, 804])

    # First two physical block IDs are strictly shared via SHA-256 APC!
    assert t1[:2] == t2[:2]
    assert t1[2] != t2[2]
    assert alloc.blocks[t1[0]].ref_count == 2
    assert alloc.blocks[t1[1]].ref_count == 2
    stats = alloc.stats()
    assert stats.prefix_cache_hits == 2
    assert stats.allocated_blocks == 4  # 2 shared + 2 unique tail blocks


def test_paged_attention_chain_hash_prevents_false_prefix_collisions(
    sdc_t08_s15a_mod: Any,
) -> None:
    alloc = sdc_t08_s15a_mod.PagedKVCacheAllocator(num_physical_blocks=64, block_size=16)
    block_a = list(range(10, 26))
    block_b = list(range(30, 46))
    block_shared_second = list(range(100, 116))

    t1 = alloc.allocate_sequence("s1", block_a + block_shared_second)
    t2 = alloc.allocate_sequence("s2", block_b + block_shared_second)
    # Second block has identical tokens, but different preceding block -> MUST NOT share!
    assert t1[1] != t2[1]
    assert alloc.prefix_cache_hits == 0


def test_paged_attention_append_decode_and_free_eviction(sdc_t08_s15a_mod: Any) -> None:
    alloc = sdc_t08_s15a_mod.PagedKVCacheAllocator(num_physical_blocks=4, block_size=4)
    tbl = alloc.allocate_sequence("s1", [1, 2, 3, 4, 5])  # 2 blocks
    assert len(tbl) == 2
    for tok in (6, 7, 8):
        alloc.append_decode_token("s1", tok)
    assert len(alloc.block_tables["s1"]) == 2
    # 9th token crosses block boundary -> allocates 3rd physical block
    alloc.append_decode_token("s1", 9)
    assert len(alloc.block_tables["s1"]) == 3
    alloc.free_sequence("s1", keep_prefix_cache=True)
    assert alloc.stats().active_sequences == 0
    assert alloc.stats().cached_prefix_blocks == 2
    # New sequence requiring 4 blocks evicts unreferenced APC blocks cleanly
    tbl2 = alloc.allocate_sequence("s2", list(range(100, 116)))
    assert len(tbl2) == 4


def test_paged_attention_oom_raises_clean_memory_error(sdc_t08_s15a_mod: Any) -> None:
    alloc = sdc_t08_s15a_mod.PagedKVCacheAllocator(num_physical_blocks=2, block_size=8)
    alloc.allocate_sequence("s1", list(range(16)))
    with pytest.raises(MemoryError, match="OOM"):
        alloc.allocate_sequence("s2", [1, 2, 3])


def test_fragmentation_comparison_proves_massive_reduction(sdc_t08_s15a_mod: Any) -> None:
    shared_sys = list(range(1, 65))  # 4 full blocks
    seqs = {
        "a": shared_sys + list(range(200, 219)),
        "b": shared_sys + list(range(300, 322)),
        "c": shared_sys + list(range(400, 411)),
    }
    comp = sdc_t08_s15a_mod.compare_static_vs_paged_kv(seqs, max_seq_len=2048, block_size=16)
    assert comp.static_waste_pct > 90.0
    assert comp.paged_waste_pct < 25.0
    assert comp.fragmentation_reduction_pct > 95.0
    assert comp.prefix_blocks_saved == 8


def test_continuous_batching_outperforms_static_batching_on_heterogeneous_lengths(
    sdc_t08_s15a_mod: Any,
) -> None:
    workload = [
        sdc_t08_s15a_mod.InferenceRequestSpec(request_id="short1", arrival_step=0, prompt_tokens=128, output_tokens=5),
        sdc_t08_s15a_mod.InferenceRequestSpec(request_id="long1", arrival_step=0, prompt_tokens=128, output_tokens=60),
        sdc_t08_s15a_mod.InferenceRequestSpec(request_id="short2", arrival_step=0, prompt_tokens=128, output_tokens=6),
        sdc_t08_s15a_mod.InferenceRequestSpec(request_id="short3", arrival_step=0, prompt_tokens=128, output_tokens=7),
        sdc_t08_s15a_mod.InferenceRequestSpec(request_id="short4", arrival_step=2, prompt_tokens=128, output_tokens=8),
        sdc_t08_s15a_mod.InferenceRequestSpec(request_id="short5", arrival_step=3, prompt_tokens=128, output_tokens=8),
    ]
    cmp = sdc_t08_s15a_mod.benchmark_schedulers(workload, max_num_seqs=4, max_num_batched_tokens=256)
    assert cmp.continuous_total_iterations < cmp.static_total_iterations
    assert cmp.throughput_speedup_x > 1.15
    assert cmp.continuous_padding_waste_pct < cmp.static_padding_waste_pct
    assert cmp.continuous_mean_ttft_iters < cmp.static_mean_ttft_iters


def test_kv_cache_vram_formula_exact_for_gqa_vs_mha(sdc_t08_s15a_mod: Any) -> None:
    # Llama-3 8B GQA: 2 * 32 * 8 * 128 * 4096 * 1 * 2 = 536,870,912 bytes = 512 MiB
    gqa_bytes = sdc_t08_s15a_mod.compute_kv_cache_bytes(
        num_layers=32, num_kv_heads=8, head_dim=128, seq_len=4096, batch_size=1, kv_dtype="bf16"
    )
    mha_bytes = sdc_t08_s15a_mod.compute_kv_cache_bytes(
        num_layers=32, num_kv_heads=32, head_dim=128, seq_len=4096, batch_size=1, kv_dtype="bf16"
    )
    assert gqa_bytes == 536_870_912.0
    assert mha_bytes == 4.0 * gqa_bytes

    plan_gqa = sdc_t08_s15a_mod.plan_kv_cache_capacity(
        sdc_t08_s15a_mod.MODEL_CATALOG["Llama-3-8B-GQA"],
        sdc_t08_s15a_mod.GPU_CATALOG["H100-80GB"],
        seq_len=4096,
        weight_dtype="bf16",
        kv_dtype="bf16",
    )
    plan_mha = sdc_t08_s15a_mod.plan_kv_cache_capacity(
        sdc_t08_s15a_mod.MODEL_CATALOG["Llama-3-8B-MHA-Hypothetical"],
        sdc_t08_s15a_mod.GPU_CATALOG["H100-80GB"],
        seq_len=4096,
        weight_dtype="bf16",
        kv_dtype="bf16",
    )
    assert plan_gqa.attention_type == "GQA"
    assert plan_mha.attention_type == "MHA"
    assert plan_gqa.kv_mb_per_sequence == 512.0
    assert plan_mha.kv_mb_per_sequence == 2048.0
    assert plan_gqa.max_concurrent_batch_size >= 4 * plan_mha.max_concurrent_batch_size


def test_vram_quantization_unlocks_smaller_gpu_and_higher_batch(sdc_t08_s15a_mod: Any) -> None:
    model = sdc_t08_s15a_mod.MODEL_CATALOG["Qwen2.5-32B-GQA"]
    l4 = sdc_t08_s15a_mod.GPU_CATALOG["L4-24GB"]
    h100 = sdc_t08_s15a_mod.GPU_CATALOG["H100-80GB"]

    # 32.5B BF16 (~60.5 GiB) does NOT fit on L4-24GB
    l4_bf16 = sdc_t08_s15a_mod.plan_kv_cache_capacity(model, l4, seq_len=4096, weight_dtype="bf16", kv_dtype="bf16")
    assert l4_bf16.fits_on_single_gpu is False
    assert l4_bf16.max_concurrent_batch_size == 0

    # 32.5B INT4 (~15.1 GiB) + FP8 KV DOES fit on L4-24GB
    l4_int4 = sdc_t08_s15a_mod.plan_kv_cache_capacity(model, l4, seq_len=4096, weight_dtype="int4", kv_dtype="fp8")
    assert l4_int4.fits_on_single_gpu is True
    assert l4_int4.max_concurrent_batch_size >= 5

    # On H100, FP8 weights+KV unlocks dramatically more concurrent batch capacity than BF16
    h100_bf16 = sdc_t08_s15a_mod.plan_kv_cache_capacity(model, h100, seq_len=4096, weight_dtype="bf16", kv_dtype="bf16")
    h100_fp8 = sdc_t08_s15a_mod.plan_kv_cache_capacity(model, h100, seq_len=4096, weight_dtype="fp8", kv_dtype="fp8")
    assert h100_fp8.max_concurrent_batch_size > 4 * h100_bf16.max_concurrent_batch_size


def test_speculative_decoding_and_pd_disaggregation_decisions(sdc_t08_s15a_mod: Any) -> None:
    high_acc = sdc_t08_s15a_mod.evaluate_speculative_decoding_speedup(acceptance_rate=0.80, draft_steps=4)
    low_acc = sdc_t08_s15a_mod.evaluate_speculative_decoding_speedup(acceptance_rate=0.20, draft_steps=4)
    assert high_acc["recommended"] is True
    assert high_acc["net_speedup_x"] > 2.0
    assert low_acc["recommended"] is False

    long_prompt = sdc_t08_s15a_mod.evaluate_pd_disaggregation(avg_prompt_tokens=8192, avg_output_tokens=128)
    short_prompt = sdc_t08_s15a_mod.evaluate_pd_disaggregation(avg_prompt_tokens=256, avg_output_tokens=256)
    assert long_prompt["recommend_disaggregation"] is True
    assert short_prompt["recommend_disaggregation"] is False


def test_async_openai_sse_streaming_benchmark_measures_exact_ttft_and_itl(
    sdc_t08_s15a_mod: Any,
) -> None:
    vclock = sdc_t08_s15a_mod.VirtualClock(initial_s=50.0)
    app = sdc_t08_s15a_mod.create_vllm_compatible_app(
        clock=vclock,
        prefill_ms_per_token=1.0,
        base_prefill_ms=40.0,
        decode_ms_per_token=15.0,
    )
    # 10 words -> prefill = 40 + 10 = 50ms; 10 output tokens -> 9 decode intervals of 15ms
    res = asyncio.run(
        sdc_t08_s15a_mod.benchmark_openai_sse_endpoint(
            prompt="one two three four five six seven eight nine ten",
            max_tokens=10,
            app=app,
            clock=vclock.now,
        )
    )
    assert res.output_tokens == 10
    assert res.ttft_ms == pytest.approx(50.0, abs=0.05)
    assert res.mean_itl_ms == pytest.approx(15.0, abs=0.05)
    assert res.p95_itl_ms == pytest.approx(15.0, abs=0.05)
    assert res.total_ms == pytest.approx(50.0 + 9 * 15.0, abs=0.05)
    assert res.output_tokens_per_sec == pytest.approx(1000.0 / 15.0, rel=0.01)


def test_openai_compatible_sync_mode_and_models_endpoint(sdc_t08_s15a_mod: Any) -> None:
    import httpx

    vclock = sdc_t08_s15a_mod.VirtualClock(initial_s=0.0)
    app = sdc_t08_s15a_mod.create_vllm_compatible_app(clock=vclock)

    async def _run() -> tuple[dict[str, Any], dict[str, Any]]:
        async with httpx.AsyncClient(
            transport=sdc_t08_s15a_mod.StreamingASGITransport(app),
            base_url="http://vllm.local",
        ) as client:
            r_models = await client.get("/v1/models")
            r_sync = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "qwen2.5-32b-instruct",
                    "messages": [{"role": "user", "content": "hello vllm"}],
                    "max_tokens": 5,
                    "stream": False,
                },
            )
            assert r_models.status_code == 200
            assert r_sync.status_code == 200
            return r_models.json(), r_sync.json()

    models_json, sync_json = asyncio.run(_run())
    assert models_json["data"][0]["id"] == "qwen2.5-32b-instruct"
    assert sync_json["usage"]["completion_tokens"] == 5
    assert sync_json["choices"][0]["finish_reason"] == "stop"


def test_run_llm_inference_lab_end_to_end(sdc_t08_s15a_lab_result: dict[str, Any]) -> None:
    assert sdc_t08_s15a_lab_result["fragmentation"].fragmentation_reduction_pct > 90.0
    assert sdc_t08_s15a_lab_result["scheduler"].throughput_speedup_x > 1.1
    assert sdc_t08_s15a_lab_result["vram_h100_fp8"].max_concurrent_batch_size > (
        sdc_t08_s15a_lab_result["vram_h100_bf16"].max_concurrent_batch_size
    )
    assert sdc_t08_s15a_lab_result["sse_benchmark"].ttft_ms > 0.0
    assert sdc_t08_s15a_lab_result["sse_benchmark"].output_tokens_per_sec > 50.0
