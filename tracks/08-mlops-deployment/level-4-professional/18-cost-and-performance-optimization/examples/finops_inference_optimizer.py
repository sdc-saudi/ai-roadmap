#!/usr/bin/env python3
"""Station 18 Reference Lab: Real ONNX FP32 vs INT8 Quantization Benchmark & Grounded Roofline GPU/LLM FinOps."""

from __future__ import annotations

import logging
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any, Literal

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from pydantic import BaseModel, ConfigDict, Field
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType


# ---------------------------------------------------------------------------
# 1. Real scikit-learn MLP -> ONNX FP32 vs. Dynamic INT8 Quantization Benchmark
# ---------------------------------------------------------------------------


class ONNXQuantizationReport(BaseModel):
    """Measured ONNX Runtime FP32 vs. INT8 dynamic quantization benchmark results."""

    model_config = ConfigDict(extra="forbid")

    fp32_bytes: int = Field(gt=0)
    int8_bytes: int = Field(gt=0)
    size_reduction_pct: float
    fp32_p50_ms: float = Field(gt=0.0)
    fp32_p95_ms: float = Field(gt=0.0)
    int8_p50_ms: float = Field(gt=0.0)
    int8_p95_ms: float = Field(gt=0.0)
    roc_auc_fp32: float = Field(ge=0.0, le=1.0)
    roc_auc_int8: float = Field(ge=0.0, le=1.0)
    roc_auc_delta: float
    brier_fp32: float = Field(ge=0.0, le=1.0)
    brier_int8: float = Field(ge=0.0, le=1.0)
    max_abs_prob_diff: float = Field(ge=0.0)
    quality_gate_passed: bool


def _generate_tabular_risk_dataset(
    n_samples: int = 1600, n_features: int = 32, *, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic synthetic tabular risk features with non-linear interactions."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(n_samples, n_features)).astype(np.float32)
    weights = rng.normal(0.0, 0.55, size=n_features).astype(np.float32)
    logits = x @ weights + 0.45 * (x[:, 0] * x[:, 1]) - 0.30 * np.square(x[:, 2])
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (probs >= 0.5).astype(int)
    return x, y


def _benchmark_ort_session(
    sess: ort.InferenceSession,
    input_name: str,
    x_batch: np.ndarray,
    *,
    warmup_runs: int = 5,
    timed_runs: int = 30,
) -> tuple[float, float]:
    """Measure real p50 and p95 inference latency in milliseconds via perf_counter."""
    for _ in range(warmup_runs):
        sess.run(None, {input_name: x_batch})
    latencies_ms: list[float] = []
    for _ in range(timed_runs):
        t0 = time.perf_counter()
        sess.run(None, {input_name: x_batch})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return round(float(np.percentile(arr, 50)), 4), round(float(np.percentile(arr, 95)), 4)


def run_onnx_quantization_benchmark(
    work_dir: Path | None = None,
    *,
    hidden_layers: tuple[int, ...] = (256, 128),
    max_roc_auc_drop: float = 0.01,
    max_brier_increase: float = 0.015,
    timed_runs: int = 25,
) -> ONNXQuantizationReport:
    """Train a real sklearn MLPClassifier, export FP32 ONNX via skl2onnx, quantize to INT8, and measure real deltas."""
    x_all, y_all = _generate_tabular_risk_dataset(n_samples=1600, n_features=32, seed=42)
    x_train, y_train = x_all[:1200], y_all[:1200]
    x_eval, y_eval = x_all[1200:], y_all[1200:]

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("mlp", MLPClassifier(hidden_layer_sizes=hidden_layers, max_iter=60, random_state=42)),
        ]
    )
    pipe.fit(x_train, y_train)

    def _run_in_dir(target_dir: Path) -> ONNXQuantizationReport:
        target_dir.mkdir(parents=True, exist_ok=True)
        fp32_path = target_dir / "risk_mlp_fp32.onnx"
        int8_path = target_dir / "risk_mlp_int8.onnx"

        onnx_model = convert_sklearn(
            pipe,
            initial_types=[("float_input", FloatTensorType([None, x_train.shape[1]]))],
            options={id(pipe.named_steps["mlp"]): {"zipmap": False}},
            target_opset=15,
        )
        fp32_path.write_bytes(onnx_model.SerializeToString())

        # Quiet upstream root logger hint while executing real dynamic INT8 quantization
        root_logger = logging.getLogger()
        prev_level = root_logger.level
        root_logger.setLevel(logging.ERROR)
        try:
            quantize_dynamic(
                model_input=str(fp32_path),
                model_output=str(int8_path),
                weight_type=QuantType.QUInt8,
            )
        finally:
            root_logger.setLevel(prev_level)

        fp32_bytes = fp32_path.stat().st_size
        int8_bytes = int8_path.stat().st_size
        size_reduction_pct = round((1.0 - int8_bytes / fp32_bytes) * 100.0, 2)

        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        sess_fp32 = ort.InferenceSession(str(fp32_path), sess_options=so, providers=["CPUExecutionProvider"])
        sess_int8 = ort.InferenceSession(str(int8_path), sess_options=so, providers=["CPUExecutionProvider"])
        input_name = sess_fp32.get_inputs()[0].name

        fp32_p50, fp32_p95 = _benchmark_ort_session(sess_fp32, input_name, x_eval[:64], timed_runs=timed_runs)
        int8_p50, int8_p95 = _benchmark_ort_session(sess_int8, input_name, x_eval[:64], timed_runs=timed_runs)

        probs_fp32 = np.asarray(sess_fp32.run(None, {input_name: x_eval})[1], dtype=np.float64)[:, 1]
        probs_int8 = np.asarray(sess_int8.run(None, {input_name: x_eval})[1], dtype=np.float64)[:, 1]

        auc_fp32 = round(float(roc_auc_score(y_eval, probs_fp32)), 5)
        auc_int8 = round(float(roc_auc_score(y_eval, probs_int8)), 5)
        brier_fp32 = round(float(brier_score_loss(y_eval, probs_fp32)), 5)
        brier_int8 = round(float(brier_score_loss(y_eval, probs_int8)), 5)
        auc_delta = round(auc_int8 - auc_fp32, 5)
        max_diff = round(float(np.max(np.abs(probs_fp32 - probs_int8))), 5)

        quality_ok = (auc_fp32 - auc_int8) <= max_roc_auc_drop and (brier_int8 - brier_fp32) <= max_brier_increase

        return ONNXQuantizationReport(
            fp32_bytes=fp32_bytes,
            int8_bytes=int8_bytes,
            size_reduction_pct=size_reduction_pct,
            fp32_p50_ms=fp32_p50,
            fp32_p95_ms=fp32_p95,
            int8_p50_ms=int8_p50,
            int8_p95_ms=int8_p95,
            roc_auc_fp32=auc_fp32,
            roc_auc_int8=auc_int8,
            roc_auc_delta=auc_delta,
            brier_fp32=brier_fp32,
            brier_int8=brier_int8,
            max_abs_prob_diff=max_diff,
            quality_gate_passed=quality_ok,
        )

    if work_dir is not None:
        return _run_in_dir(work_dir)
    with tempfile.TemporaryDirectory(prefix="sdc_t08_s18_onnx_") as tmp:
        return _run_in_dir(Path(tmp))


# ---------------------------------------------------------------------------
# 2. Grounded Roofline Compute vs. Memory-Bandwidth Model (Prefill vs. Decode)
# ---------------------------------------------------------------------------


class GPUSpec(BaseModel):
    """Physical hardware limits for Roofline analysis."""

    model_config = ConfigDict(extra="forbid")

    name: str
    peak_tflops: float = Field(gt=0.0)
    hbm_bandwidth_tb_s: float = Field(gt=0.0)
    vram_gb: float = Field(gt=0.0)
    on_demand_usd_hr: float = Field(gt=0.0)

    @property
    def ridge_point_flops_per_byte(self) -> float:
        """Hardware Roofline ridge point OI* = Peak FLOP/s / HBM Bandwidth (Byte/s)."""
        return round(self.peak_tflops / self.hbm_bandwidth_tb_s, 2)


class RooflineAnalysis(BaseModel):
    """Roofline operational intensity and achievable throughput for an LLM phase."""

    model_config = ConfigDict(extra="forbid")

    phase: Literal["prefill", "decode"]
    batch_size: int
    operational_intensity: float
    ridge_point: float
    regime: Literal["compute_bound", "memory_bandwidth_bound"]
    step_time_ms: float
    tokens_per_second: float
    compute_utilization_pct: float


def analyze_llm_roofline(
    gpu: GPUSpec,
    *,
    phase: Literal["prefill", "decode"],
    params_billions: float = 8.0,
    bytes_per_param: float = 2.0,
    batch_size: int = 8,
    prompt_tokens: int = 512,
    kv_bytes_per_token: int = 131_072,
    context_tokens: int = 1024,
    mfu_efficiency: float = 0.55,
    bw_efficiency: float = 0.75,
) -> RooflineAnalysis:
    """Compute grounded Roofline operational intensity (FLOPs/Bytes) and regime for prefill vs. decode."""
    n_params = params_billions * 1e9
    weight_bytes = n_params * bytes_per_param
    effective_peak_flops_s = gpu.peak_tflops * 1e12 * mfu_efficiency
    effective_bw_bytes_s = gpu.hbm_bandwidth_tb_s * 1e12 * bw_efficiency
    effective_ridge = effective_peak_flops_s / effective_bw_bytes_s

    if phase == "prefill":
        total_tokens = batch_size * prompt_tokens
        flops = 2.0 * n_params * total_tokens
        # Weights loaded once per forward pass; KV cache written for prompt tokens
        total_bytes = weight_bytes + (total_tokens * kv_bytes_per_token)
    else:
        total_tokens = batch_size
        flops = 2.0 * n_params * batch_size
        # Each decode step streams model weights + active KV cache across the batch
        total_bytes = weight_bytes + (batch_size * context_tokens * kv_bytes_per_token)

    oi = flops / total_bytes
    regime: Literal["compute_bound", "memory_bandwidth_bound"] = (
        "compute_bound" if oi >= effective_ridge else "memory_bandwidth_bound"
    )
    t_compute_s = flops / effective_peak_flops_s
    t_memory_s = total_bytes / effective_bw_bytes_s
    step_time_s = max(t_compute_s, t_memory_s)
    tps = total_tokens / step_time_s
    achieved_flops_s = flops / step_time_s
    util_pct = round(min(100.0, (achieved_flops_s / effective_peak_flops_s) * 100.0), 2)

    return RooflineAnalysis(
        phase=phase,
        batch_size=batch_size,
        operational_intensity=round(oi, 2),
        ridge_point=round(effective_ridge, 2),
        regime=regime,
        step_time_ms=round(step_time_s * 1000.0, 3),
        tokens_per_second=round(tps, 2),
        compute_utilization_pct=util_pct,
    )


# ---------------------------------------------------------------------------
# 3. Grounded Spot/Preemptible Fleet Pricing, Prefix Caching & Pareto Frontier
# ---------------------------------------------------------------------------


class SpotFleetPlan(BaseModel):
    """Grounded Spot + On-Demand hybrid capacity plan (never slashes per-GPU RPS!)."""

    model_config = ConfigDict(extra="forbid")

    on_demand_usd_hr: float = Field(gt=0.0)
    spot_discount_pct: float = Field(ge=0.0, le=0.90)
    on_demand_base_fraction: float = Field(ge=0.0, le=1.0)
    spot_interruptions_per_day: float = Field(ge=0.0)
    graceful_drain_and_warmup_minutes: float = Field(ge=0.0)

    def effective_hourly_cost_usd(self) -> float:
        """Compute blended hourly cost including explicit checkpoint/drain & replacement capacity overhead."""
        spot_fraction = 1.0 - self.on_demand_base_fraction
        spot_rate = self.on_demand_usd_hr * (1.0 - self.spot_discount_pct)
        # Expected fraction of time a spot node spends draining/replacing (paid standby/fallback reserve)
        reclaim_overhead_frac = (self.spot_interruptions_per_day * self.graceful_drain_and_warmup_minutes) / (24.0 * 60.0)
        # During interruption, fallback runs on On-Demand reserve; per-GPU serving RPS is untouched
        blended = (
            self.on_demand_base_fraction * self.on_demand_usd_hr
            + spot_fraction * spot_rate
            + spot_fraction * reclaim_overhead_frac * self.on_demand_usd_hr
        )
        return round(blended, 4)


class ServingOption(BaseModel):
    """Grounded serving configuration evaluated on Roofline throughput, VRAM, cost/1M requests & tokens."""

    model_config = ConfigDict(extra="forbid")

    name: str
    gpu: GPUSpec
    precision: Literal["FP16", "INT8", "FP8", "INT4"]
    bytes_per_param: float = Field(gt=0.0)
    batch_size: int = Field(ge=1)
    params_billions: float = Field(default=8.0, gt=0.0)
    prompt_tokens: int = Field(default=512, ge=1)
    output_tokens: int = Field(default=128, ge=1)
    prefix_cache_hit_ratio: float = Field(default=0.0, ge=0.0, le=0.95)
    fleet_plan: SpotFleetPlan
    roc_auc: float = Field(ge=0.0, le=1.0)
    batch_queue_wait_ms_per_item: float = Field(default=2.2, ge=0.0)

    def evaluate(self) -> dict[str, Any]:
        """Derive VRAM, Roofline p95 latency, throughput, $/1M requests, and $/1M tokens from first principles."""
        weight_vram_gb = (self.params_billions * 1e9 * self.bytes_per_param) / (1024**3)
        kv_vram_gb = (self.batch_size * (self.prompt_tokens + self.output_tokens) * 131_072) / (1024**3)
        vram_required_gb = round((weight_vram_gb + kv_vram_gb) * 1.15, 2)

        effective_prompt_tokens = max(1, int(round(self.prompt_tokens * (1.0 - self.prefix_cache_hit_ratio))))
        prefill = analyze_llm_roofline(
            self.gpu,
            phase="prefill",
            params_billions=self.params_billions,
            bytes_per_param=self.bytes_per_param,
            batch_size=self.batch_size,
            prompt_tokens=effective_prompt_tokens,
        )
        decode = analyze_llm_roofline(
            self.gpu,
            phase="decode",
            params_billions=self.params_billions,
            bytes_per_param=self.bytes_per_param,
            batch_size=self.batch_size,
            context_tokens=self.prompt_tokens + (self.output_tokens // 2),
        )

        # Total request latency = batch formation wait + prefill + output_tokens * decode_step
        queue_wait_ms = (self.batch_size - 1) * self.batch_queue_wait_ms_per_item
        decode_total_ms = decode.step_time_ms * self.output_tokens
        total_batch_s = (prefill.step_time_ms + decode_total_ms) / 1000.0
        requests_per_second = self.batch_size / total_batch_s
        total_tokens_per_request = self.prompt_tokens + self.output_tokens
        tokens_per_second = requests_per_second * total_tokens_per_request

        p95_latency_ms = round(queue_wait_ms + prefill.step_time_ms + decode_total_ms, 2)
        hourly_cost = self.fleet_plan.effective_hourly_cost_usd()
        cost_per_1m_requests = round((hourly_cost / (requests_per_second * 3600.0)) * 1_000_000.0, 4)
        cost_per_1m_tokens = round((hourly_cost / (tokens_per_second * 3600.0)) * 1_000_000.0, 4)

        return {
            "name": self.name,
            "precision": self.precision,
            "batch_size": self.batch_size,
            "prefix_cache_hit_ratio": self.prefix_cache_hit_ratio,
            "vram_required_gb": vram_required_gb,
            "vram_fits": vram_required_gb <= self.gpu.vram_gb,
            "effective_hourly_usd": hourly_cost,
            "requests_per_second": round(requests_per_second, 3),
            "tokens_per_second": round(tokens_per_second, 1),
            "p95_latency_ms": p95_latency_ms,
            "cost_per_1m_requests_usd": cost_per_1m_requests,
            "cost_per_1m_tokens_usd": cost_per_1m_tokens,
            "roc_auc": self.roc_auc,
            "decode_regime": decode.regime,
            "prefill_regime": prefill.regime,
        }


def find_pareto_frontier(
    options: list[ServingOption],
    *,
    max_p95_ms: float = 2200.0,
    min_roc_auc: float = 0.90,
) -> dict[str, Any]:
    """Filter candidate serving configs by VRAM, p95 SLO, and quality, then extract Pareto frontier (cost vs p95)."""
    evaluated: list[dict[str, Any]] = []
    eligible: list[dict[str, Any]] = []

    for opt in options:
        row = opt.evaluate()
        ok = (
            row["vram_fits"]
            and float(row["p95_latency_ms"]) <= max_p95_ms
            and float(row["roc_auc"]) >= min_roc_auc
        )
        row["eligible"] = ok
        evaluated.append(row)
        if ok:
            eligible.append(row)

    pareto_names: list[str] = []
    for cand in eligible:
        dominated = any(
            (
                other["name"] != cand["name"]
                and other["cost_per_1m_tokens_usd"] <= cand["cost_per_1m_tokens_usd"]
                and other["p95_latency_ms"] <= cand["p95_latency_ms"]
                and (
                    other["cost_per_1m_tokens_usd"] < cand["cost_per_1m_tokens_usd"]
                    or other["p95_latency_ms"] < cand["p95_latency_ms"]
                )
            )
            for other in eligible
        )
        if not dominated:
            pareto_names.append(str(cand["name"]))

    best_cost = min(eligible, key=lambda r: float(r["cost_per_1m_tokens_usd"])) if eligible else None
    return {
        "evaluated": evaluated,
        "pareto_frontier": pareto_names,
        "recommended_lowest_cost": str(best_cost["name"]) if best_cost else None,
    }


def build_default_finops_catalog() -> list[ServingOption]:
    """Construct realistic 2026 GPU serving candidates (On-Demand FP16 vs INT8/FP8 + Hybrid Spot + Prefix Cache)."""
    l40s = GPUSpec(name="NVIDIA-L40S-48GB", peak_tflops=362.0, hbm_bandwidth_tb_s=0.864, vram_gb=48.0, on_demand_usd_hr=1.65)
    h100 = GPUSpec(name="NVIDIA-H100-80GB", peak_tflops=989.0, hbm_bandwidth_tb_s=3.350, vram_gb=80.0, on_demand_usd_hr=3.40)

    od_l40s = SpotFleetPlan(
        on_demand_usd_hr=l40s.on_demand_usd_hr,
        spot_discount_pct=0.0,
        on_demand_base_fraction=1.0,
        spot_interruptions_per_day=0.0,
        graceful_drain_and_warmup_minutes=0.0,
    )
    hybrid_l40s = SpotFleetPlan(
        on_demand_usd_hr=l40s.on_demand_usd_hr,
        spot_discount_pct=0.60,
        on_demand_base_fraction=0.30,
        spot_interruptions_per_day=1.5,
        graceful_drain_and_warmup_minutes=4.0,
    )
    od_h100 = SpotFleetPlan(
        on_demand_usd_hr=h100.on_demand_usd_hr,
        spot_discount_pct=0.0,
        on_demand_base_fraction=1.0,
        spot_interruptions_per_day=0.0,
        graceful_drain_and_warmup_minutes=0.0,
    )
    hybrid_h100 = SpotFleetPlan(
        on_demand_usd_hr=h100.on_demand_usd_hr,
        spot_discount_pct=0.55,
        on_demand_base_fraction=0.35,
        spot_interruptions_per_day=1.2,
        graceful_drain_and_warmup_minutes=5.0,
    )

    return [
        ServingOption(
            name="L40S-FP16-OnDemand-b1",
            gpu=l40s,
            precision="FP16",
            bytes_per_param=2.0,
            batch_size=1,
            fleet_plan=od_l40s,
            roc_auc=0.942,
        ),
        ServingOption(
            name="L40S-INT8-HybridSpot-b8",
            gpu=l40s,
            precision="INT8",
            bytes_per_param=1.0,
            batch_size=8,
            fleet_plan=hybrid_l40s,
            roc_auc=0.939,
        ),
        ServingOption(
            name="L40S-INT8-HybridSpot-b16-Prefix70",
            gpu=l40s,
            precision="INT8",
            bytes_per_param=1.0,
            batch_size=16,
            prefix_cache_hit_ratio=0.70,
            fleet_plan=hybrid_l40s,
            roc_auc=0.939,
        ),
        ServingOption(
            name="H100-FP8-OnDemand-b1-Prefix70",
            gpu=h100,
            precision="FP8",
            bytes_per_param=1.0,
            batch_size=1,
            prefix_cache_hit_ratio=0.70,
            fleet_plan=od_h100,
            roc_auc=0.940,
        ),
        ServingOption(
            name="H100-FP8-HybridSpot-b16-Prefix70",
            gpu=h100,
            precision="FP8",
            bytes_per_param=1.0,
            batch_size=16,
            prefix_cache_hit_ratio=0.70,
            fleet_plan=hybrid_h100,
            roc_auc=0.940,
        ),
        ServingOption(
            name="L40S-INT4-Aggressive-b32",
            gpu=l40s,
            precision="INT4",
            bytes_per_param=0.5,
            batch_size=32,
            fleet_plan=hybrid_l40s,
            roc_auc=0.865,  # Fails quality gate (< 0.90)
        ),
    ]


def run_cost_perf_lab(work_dir: Path | None = None) -> dict[str, Any]:
    """Run the full Station 18 ONNX quantization benchmark + Roofline + Pareto FinOps lab."""
    onnx_report = run_onnx_quantization_benchmark(work_dir=work_dir)
    h100 = GPUSpec(name="NVIDIA-H100-80GB", peak_tflops=989.0, hbm_bandwidth_tb_s=3.350, vram_gb=80.0, on_demand_usd_hr=3.40)
    roofline_prefill = analyze_llm_roofline(h100, phase="prefill", batch_size=8, prompt_tokens=1024)
    roofline_decode = analyze_llm_roofline(h100, phase="decode", batch_size=8, context_tokens=1024)
    pareto = find_pareto_frontier(build_default_finops_catalog(), max_p95_ms=2500.0, min_roc_auc=0.90)
    return {
        "onnx_quantization": onnx_report.model_dump(),
        "roofline_prefill": roofline_prefill.model_dump(),
        "roofline_decode": roofline_decode.model_dump(),
        "pareto": pareto,
    }


def main() -> int:
    res = run_cost_perf_lab()
    q = res["onnx_quantization"]
    print(
        f"ONNX FP32 vs INT8 : {q['fp32_bytes']}B -> {q['int8_bytes']}B "
        f"(-{q['size_reduction_pct']}%) | AUC {q['roc_auc_fp32']} -> {q['roc_auc_int8']} | "
        f"Brier {q['brier_fp32']} -> {q['brier_int8']}"
    )
    print(
        f"Roofline Prefill  : OI={res['roofline_prefill']['operational_intensity']} "
        f"vs ridge={res['roofline_prefill']['ridge_point']} -> {res['roofline_prefill']['regime']}"
    )
    print(
        f"Roofline Decode   : OI={res['roofline_decode']['operational_intensity']} "
        f"vs ridge={res['roofline_decode']['ridge_point']} -> {res['roofline_decode']['regime']}"
    )
    print("Pareto Frontier   :", res["pareto"]["pareto_frontier"])
    print("Lowest Cost Config:", res["pareto"]["recommended_lowest_cost"])

    assert q["size_reduction_pct"] >= 50.0
    assert q["quality_gate_passed"] is True
    assert res["roofline_prefill"]["regime"] == "compute_bound"
    assert res["roofline_decode"]["regime"] == "memory_bandwidth_bound"
    assert "L40S-INT4-Aggressive-b32" not in res["pareto"]["pareto_frontier"]
    print("Station 18 real ONNX quantization & Roofline FinOps checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
