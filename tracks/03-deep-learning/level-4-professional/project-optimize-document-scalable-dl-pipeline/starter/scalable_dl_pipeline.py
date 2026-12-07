#!/usr/bin/env python3
"""Starter Kit for Level 4 Capstone: End-to-End Scalable, Compressed, Audited & Reproducible DL Pipeline."""

from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class PipelineSpec:
    arch_name: str
    params_m: float
    seq_len: int
    d_model: int
    layers: int
    num_gpus: int
    quantization: str  # "fp32" or "int8"

    def spec_hash(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:12]


def estimate_resources(spec: PipelineSpec) -> dict[str, float]:
    bytes_per_weight = 1 if spec.quantization == "int8" else 4
    model_mb = round((spec.params_m * 1e6 * bytes_per_weight) / (1024 ** 2), 2)
    zero3_train_gb_per_gpu = round((spec.params_m * 1e6 * 16.0 / spec.num_gpus) / (1024 ** 3), 2)
    flops_per_token = 2.0 * spec.params_m * 1e6
    est_latency_ms = round(1.5 + (flops_per_token * spec.seq_len) / (8e10 if spec.quantization == "int8" else 3e10), 2)
    return {
        "inference_model_mb": model_mb,
        "zero3_train_gb_per_gpu": zero3_train_gb_per_gpu,
        "est_latency_ms": est_latency_ms,
    }


def evaluate_reproducible_accuracy(spec: PipelineSpec, seeds: list[int]) -> dict[str, float]:
    scores = []
    for s in seeds:
        rng = random.Random(s)
        base = 0.935 if spec.layers >= 6 else 0.89
        quant_penalty = -0.004 if spec.quantization == "int8" else 0.0
        scores.append(round(base + quant_penalty + rng.gauss(0.0, 0.003), 4))
    return {
        "mean_acc": round(statistics.mean(scores), 4),
        "std_acc": round(statistics.stdev(scores), 4),
    }


def run_model_card_gate(eval_stats: dict[str, float], res: dict[str, float], max_latency_ms: float = 20.0) -> dict[str, object]:
    subgroups = {"ar": eval_stats["mean_acc"] - 0.01, "en": eval_stats["mean_acc"] + 0.01}
    gap = round(max(subgroups.values()) - min(subgroups.values()), 4)
    reasons = []
    if res["est_latency_ms"] > max_latency_ms:
        reasons.append(f"LATENCY_EXCEEDS_SLO:{res['est_latency_ms']}ms")
    if gap > 0.05:
        reasons.append(f"FAIRNESS_GAP:{gap}")
    return {
        "release_status": "APPROVED" if not reasons else "BLOCKED",
        "subgroup_gap": gap,
        "reasons": reasons,
    }


def main() -> int:
    seeds = [11, 22, 33, 44, 55]
    fp32_spec = PipelineSpec("Transformer-Prod", params_m=350.0, seq_len=512, d_model=1024, layers=12, num_gpus=4, quantization="fp32")
    int8_spec = PipelineSpec("Transformer-Prod", params_m=350.0, seq_len=512, d_model=1024, layers=12, num_gpus=4, quantization="int8")

    for sp in [fp32_spec, int8_spec]:
        res = estimate_resources(sp)
        ev = evaluate_reproducible_accuracy(sp, seeds)
        gate = run_model_card_gate(ev, res, max_latency_ms=10.0)
        print(f"Spec[{sp.quantization.upper()} | hash={sp.spec_hash()}]: res={res} | eval={ev} | gate={gate}")

    res_int8 = estimate_resources(int8_spec)
    res_fp32 = estimate_resources(fp32_spec)
    gate_int8 = run_model_card_gate(evaluate_reproducible_accuracy(int8_spec, seeds), res_int8, max_latency_ms=10.0)
    assert res_int8["inference_model_mb"] < res_fp32["inference_model_mb"] * 0.3
    assert gate_int8["release_status"] == "APPROVED"
    print("Starter Level 4 Scalable DL pipeline checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
