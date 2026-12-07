#!/usr/bin/env python3
"""Station 18 Example: ML Inference FinOps Optimizer (INT8, Batching, Spot & Pareto Frontier)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ServingProfile:
    """Hardware, precision, batching, and pricing profile for model serving."""

    name: str
    precision: str
    pricing_model: str
    hourly_cost_usd: float
    batch_size: int
    base_rps: float
    quant_speedup: float
    p95_latency_ms: float
    accuracy: float

    @property
    def effective_rps(self) -> float:
        # Batching improves throughput sub-linearly while spot includes 10% standby overhead
        batch_gain = 1.0 + 0.55 * max(0, self.batch_size - 1) ** 0.7
        spot_factor = 0.90 if self.pricing_model == "spot" else 1.0
        return round(self.base_rps * self.quant_speedup * batch_gain * spot_factor, 2)

    @property
    def cost_per_1m_predictions(self) -> float:
        preds_per_hour = self.effective_rps * 3600.0
        return round((self.hourly_cost_usd / preds_per_hour) * 1_000_000.0, 4)


def find_pareto_frontier(
    profiles: list[ServingProfile],
    max_p95_ms: float = 120.0,
    min_accuracy: float = 0.90,
) -> dict[str, object]:
    """Filter eligible profiles by SLO & quality, then return Pareto-optimal points (cost vs latency)."""
    evaluated: list[dict[str, object]] = []
    eligible: list[ServingProfile] = []

    for prof in profiles:
        passes_slo = prof.p95_latency_ms <= max_p95_ms and prof.accuracy >= min_accuracy
        if passes_slo:
            eligible.append(prof)
        evaluated.append(
            {
                "name": prof.name,
                "effective_rps": prof.effective_rps,
                "cost_per_1m_usd": prof.cost_per_1m_predictions,
                "p95_ms": prof.p95_latency_ms,
                "accuracy": prof.accuracy,
                "eligible": passes_slo,
            }
        )

    pareto: list[str] = []
    for cand in eligible:
        dominated = any(
            (
                other.name != cand.name
                and other.cost_per_1m_predictions <= cand.cost_per_1m_predictions
                and other.p95_latency_ms <= cand.p95_latency_ms
                and (
                    other.cost_per_1m_predictions < cand.cost_per_1m_predictions
                    or other.p95_latency_ms < cand.p95_latency_ms
                )
            )
            for other in eligible
        )
        if not dominated:
            pareto.append(cand.name)

    best_cost = min(eligible, key=lambda p: p.cost_per_1m_predictions) if eligible else None
    return {
        "evaluated": evaluated,
        "pareto_frontier": pareto,
        "recommended_lowest_cost": best_cost.name if best_cost else None,
    }


def main() -> int:
    profiles = [
        ServingProfile("CPU-FP32-b1", "FP32", "on-demand", 0.34, 1, 22.0, 1.0, 145.0, 0.925),
        ServingProfile("GPU-FP16-OnDemand-b1", "FP16", "on-demand", 1.10, 1, 95.0, 1.0, 42.0, 0.925),
        ServingProfile("GPU-INT8-OnDemand-b1", "INT8", "on-demand", 1.10, 1, 95.0, 1.85, 28.0, 0.921),
        ServingProfile("GPU-INT8-Spot-b1", "INT8", "spot", 0.39, 1, 95.0, 1.85, 29.0, 0.921),
        ServingProfile("GPU-INT8-Spot-b8", "INT8", "spot", 0.39, 8, 95.0, 1.85, 64.0, 0.921),
        ServingProfile("GPU-INT4-Spot-b16", "INT4", "spot", 0.39, 16, 95.0, 2.30, 88.0, 0.878),
    ]

    result = find_pareto_frontier(profiles, max_p95_ms=120.0, min_accuracy=0.90)
    for row in result["evaluated"]:  # type: ignore[attr-defined]
        print(
            f"{row['name']:22s} | rps={row['effective_rps']:7.2f} | "
            f"$/1M={row['cost_per_1m_usd']:6.4f} | p95={row['p95_ms']:5.1f}ms | "
            f"acc={row['accuracy']:.3f} | ok={row['eligible']}"
        )
    print("Pareto Frontier:", result["pareto_frontier"])
    print("Recommended Lowest Cost:", result["recommended_lowest_cost"])

    assert result["recommended_lowest_cost"] == "GPU-INT8-Spot-b8"
    assert "GPU-INT4-Spot-b16" not in result["pareto_frontier"]  # type: ignore[operator]
    assert "GPU-INT8-Spot-b1" in result["pareto_frontier"]  # type: ignore[operator]
    assert "GPU-INT8-Spot-b8" in result["pareto_frontier"]  # type: ignore[operator]
    print("Station 18 FinOps optimization checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
