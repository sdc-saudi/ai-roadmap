#!/usr/bin/env python3
"""Station 18 Example: Enterprise AI FinOps cost calculator comparing Baseline vs Optimized architecture."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPricing:
    name: str
    input_per_1m: float
    output_per_1m: float


PRO_PRICING = ModelPricing("pro", input_per_1m=2.50, output_per_1m=10.00)
MINI_PRICING = ModelPricing("mini", input_per_1m=0.15, output_per_1m=0.60)


def monthly_cost_usd(
    monthly_requests: int,
    avg_in_tokens: int,
    avg_out_tokens: int,
    cache_hit_rate: float,
    mini_share: float,
) -> float:
    """Calculate total monthly LLM spend under caching and model routing ratios."""
    billed_requests = monthly_requests * (1.0 - cache_hit_rate)
    mini_reqs = billed_requests * mini_share
    pro_reqs = billed_requests * (1.0 - mini_share)

    def _tier_cost(reqs: float, p: ModelPricing) -> float:
        return (reqs * avg_in_tokens / 1_000_000) * p.input_per_1m + (
            reqs * avg_out_tokens / 1_000_000
        ) * p.output_per_1m

    return round(_tier_cost(mini_reqs, MINI_PRICING) + _tier_cost(pro_reqs, PRO_PRICING), 2)


def main() -> int:
    baseline = monthly_cost_usd(
        monthly_requests=50_000,
        avg_in_tokens=2_400,
        avg_out_tokens=350,
        cache_hit_rate=0.0,
        mini_share=0.0,
    )
    optimized = monthly_cost_usd(
        monthly_requests=50_000,
        avg_in_tokens=1_400,
        avg_out_tokens=350,
        cache_hit_rate=0.35,
        mini_share=0.70,
    )
    savings_pct = round((1.0 - optimized / baseline) * 100, 1)

    print(f"Baseline Monthly Cost (All-Pro, No Cache) : ${baseline:.2f}")
    print(f"Optimized Monthly Cost (Cache+Route+Trim) : ${optimized:.2f}")
    print(f"Monthly Cost Reduction                    : {savings_pct}%")

    assert baseline == 475.0
    assert optimized < 100.0
    assert savings_pct >= 80.0
    print("All AI FinOps governance cost checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
