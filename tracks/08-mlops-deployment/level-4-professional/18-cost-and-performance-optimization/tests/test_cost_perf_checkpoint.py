"""Proof-of-Build checkpoint suite for Track 08 / Station 18: Cost & Performance Optimization."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def test_real_onnx_int8_quantization_reduces_size_and_preserves_quality(
    sdc_t08_s18_lab_result: dict[str, Any],
) -> None:
    """Real sklearn MLP -> skl2onnx -> onnxruntime.quantization achieves > 50% byte reduction with tight quality."""
    q = sdc_t08_s18_lab_result["onnx_quantization"]
    assert q["fp32_bytes"] > q["int8_bytes"]
    assert q["size_reduction_pct"] >= 50.0
    assert q["fp32_p50_ms"] > 0.0 and q["int8_p50_ms"] > 0.0
    assert q["roc_auc_fp32"] >= 0.90 and q["roc_auc_int8"] >= 0.90
    assert abs(q["roc_auc_delta"]) <= 0.015
    assert q["brier_int8"] - q["brier_fp32"] <= 0.015
    assert q["quality_gate_passed"] is True


def test_roofline_distinguishes_prefill_compute_bound_from_decode_memory_bound(
    sdc_t08_s18_lab_result: dict[str, Any],
) -> None:
    prefill = sdc_t08_s18_lab_result["roofline_prefill"]
    decode = sdc_t08_s18_lab_result["roofline_decode"]
    assert prefill["regime"] == "compute_bound"
    assert decode["regime"] == "memory_bandwidth_bound"
    assert prefill["operational_intensity"] > prefill["ridge_point"]
    assert decode["operational_intensity"] < decode["ridge_point"]
    assert prefill["tokens_per_second"] > decode["tokens_per_second"]


def test_quantization_halves_bytes_and_accelerates_memory_bound_decode(
    sdc_t08_s18_mod: Any,
) -> None:
    gpu = sdc_t08_s18_mod.GPUSpec(
        name="NVIDIA-L40S-48GB",
        peak_tflops=362.0,
        hbm_bandwidth_tb_s=0.864,
        vram_gb=48.0,
        on_demand_usd_hr=1.65,
    )
    dec_fp16 = sdc_t08_s18_mod.analyze_llm_roofline(gpu, phase="decode", bytes_per_param=2.0, batch_size=4)
    dec_int8 = sdc_t08_s18_mod.analyze_llm_roofline(gpu, phase="decode", bytes_per_param=1.0, batch_size=4)
    assert dec_fp16.regime == "memory_bandwidth_bound"
    assert dec_int8.tokens_per_second > dec_fp16.tokens_per_second * 1.7


def test_spot_plan_models_reserve_and_drain_overhead_without_slashing_rps(
    sdc_t08_s18_mod: Any,
) -> None:
    gpu = sdc_t08_s18_mod.GPUSpec(
        name="NVIDIA-L40S-48GB",
        peak_tflops=362.0,
        hbm_bandwidth_tb_s=0.864,
        vram_gb=48.0,
        on_demand_usd_hr=1.65,
    )
    od_plan = sdc_t08_s18_mod.SpotFleetPlan(
        on_demand_usd_hr=1.65,
        spot_discount_pct=0.0,
        on_demand_base_fraction=1.0,
        spot_interruptions_per_day=0.0,
        graceful_drain_and_warmup_minutes=0.0,
    )
    spot_plan = sdc_t08_s18_mod.SpotFleetPlan(
        on_demand_usd_hr=1.65,
        spot_discount_pct=0.60,
        on_demand_base_fraction=0.30,
        spot_interruptions_per_day=2.0,
        graceful_drain_and_warmup_minutes=5.0,
    )
    opt_od = sdc_t08_s18_mod.ServingOption(
        name="od", gpu=gpu, precision="INT8", bytes_per_param=1.0, batch_size=8, fleet_plan=od_plan, roc_auc=0.94
    ).evaluate()
    opt_spot = sdc_t08_s18_mod.ServingOption(
        name="spot", gpu=gpu, precision="INT8", bytes_per_param=1.0, batch_size=8, fleet_plan=spot_plan, roc_auc=0.94
    ).evaluate()

    # Grounded FinOps: identical GPU serves identical RPS; savings come from blended hourly cost!
    assert opt_spot["requests_per_second"] == opt_od["requests_per_second"]
    assert opt_spot["effective_hourly_usd"] < opt_od["effective_hourly_usd"]
    assert opt_spot["cost_per_1m_tokens_usd"] < opt_od["cost_per_1m_tokens_usd"]


def test_prefix_caching_reduces_prefill_latency_and_unit_cost(
    sdc_t08_s18_mod: Any,
) -> None:
    gpu = sdc_t08_s18_mod.GPUSpec(
        name="NVIDIA-L40S-48GB",
        peak_tflops=362.0,
        hbm_bandwidth_tb_s=0.864,
        vram_gb=48.0,
        on_demand_usd_hr=1.65,
    )
    plan = sdc_t08_s18_mod.SpotFleetPlan(
        on_demand_usd_hr=1.65,
        spot_discount_pct=0.5,
        on_demand_base_fraction=0.3,
        spot_interruptions_per_day=1.0,
        graceful_drain_and_warmup_minutes=4.0,
    )
    no_cache = sdc_t08_s18_mod.ServingOption(
        name="no-cache",
        gpu=gpu,
        precision="INT8",
        bytes_per_param=1.0,
        batch_size=16,
        prompt_tokens=2048,
        output_tokens=64,
        prefix_cache_hit_ratio=0.0,
        fleet_plan=plan,
        roc_auc=0.94,
    ).evaluate()
    with_cache = sdc_t08_s18_mod.ServingOption(
        name="with-cache",
        gpu=gpu,
        precision="INT8",
        bytes_per_param=1.0,
        batch_size=16,
        prompt_tokens=2048,
        output_tokens=64,
        prefix_cache_hit_ratio=0.80,
        fleet_plan=plan,
        roc_auc=0.94,
    ).evaluate()
    assert with_cache["p95_latency_ms"] < no_cache["p95_latency_ms"]
    assert with_cache["cost_per_1m_tokens_usd"] < no_cache["cost_per_1m_tokens_usd"]
    assert with_cache["cost_per_1m_requests_usd"] < no_cache["cost_per_1m_requests_usd"]


def test_pareto_frontier_excludes_low_quality_and_selects_nondominated_options(
    sdc_t08_s18_lab_result: dict[str, Any],
) -> None:
    pareto = sdc_t08_s18_lab_result["pareto"]
    assert "L40S-INT4-Aggressive-b32" not in pareto["pareto_frontier"]
    assert len(pareto["pareto_frontier"]) >= 2
    assert pareto["recommended_lowest_cost"] in pareto["pareto_frontier"]
    by_name = {r["name"]: r for r in pareto["evaluated"]}
    assert by_name["L40S-INT4-Aggressive-b32"]["eligible"] is False
    assert (
        by_name["L40S-INT8-HybridSpot-b16-Prefix70"]["cost_per_1m_requests_usd"]
        < by_name["L40S-FP16-OnDemand-b1"]["cost_per_1m_requests_usd"]
    )


def test_vram_overflow_option_is_rejected_by_pareto_filter(sdc_t08_s18_mod: Any) -> None:
    small_gpu = sdc_t08_s18_mod.GPUSpec(
        name="NVIDIA-L4-24GB",
        peak_tflops=121.0,
        hbm_bandwidth_tb_s=0.30,
        vram_gb=24.0,
        on_demand_usd_hr=0.80,
    )
    plan = sdc_t08_s18_mod.SpotFleetPlan(
        on_demand_usd_hr=0.80,
        spot_discount_pct=0.0,
        on_demand_base_fraction=1.0,
        spot_interruptions_per_day=0.0,
        graceful_drain_and_warmup_minutes=0.0,
    )
    too_big = sdc_t08_s18_mod.ServingOption(
        name="32B-FP16-OOM",
        gpu=small_gpu,
        precision="FP16",
        bytes_per_param=2.0,
        params_billions=32.0,
        batch_size=4,
        fleet_plan=plan,
        roc_auc=0.95,
    )
    res = sdc_t08_s18_mod.find_pareto_frontier([too_big], max_p95_ms=5000.0, min_roc_auc=0.90)
    assert res["evaluated"][0]["vram_fits"] is False
    assert res["pareto_frontier"] == []


def test_no_stray_onnx_artifacts_left_in_station_dir() -> None:
    station_dir = Path(__file__).resolve().parent.parent
    stray_onnx = list(station_dir.rglob("*.onnx"))
    assert stray_onnx == []
