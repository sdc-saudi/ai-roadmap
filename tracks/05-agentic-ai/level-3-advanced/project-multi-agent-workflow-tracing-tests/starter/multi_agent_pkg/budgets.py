"""tiktoken-backed multi-agent cost, cached/reasoning token, and TTFT/e2e latency budget governor."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any, Literal

import tiktoken
from pydantic import BaseModel, ConfigDict, Field

ModelTier = Literal["frontier", "fast"]
ReasoningEffort = Literal["high", "low"]


class TokenCounter:
    """tiktoken o200k_base counter with deterministic offline fallback."""

    def __init__(self, encoding_name: str = "o200k_base") -> None:
        self._enc: Any | None = None
        try:
            self._enc = tiktoken.get_encoding(encoding_name)
        except Exception:
            self._enc = None

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._enc is not None:
            return len(self._enc.encode(text))
        return max(1, math.ceil(len(text.encode("utf-8")) / 3.5))


class TierRate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    input_per_1m: float
    cache_discount: float
    reasoning_per_1m: float
    output_per_1m: float
    model_name: str
    default_effort: ReasoningEffort


TIER_RATES: dict[ModelTier, TierRate] = {
    "frontier": TierRate(
        input_per_1m=5.00,
        cache_discount=0.75,
        reasoning_per_1m=20.00,
        output_per_1m=15.00,
        model_name="gpt-4.1",
        default_effort="high",
    ),
    "fast": TierRate(
        input_per_1m=0.60,
        cache_discount=0.50,
        reasoning_per_1m=2.40,
        output_per_1m=2.40,
        model_name="gpt-4.1-mini",
        default_effort="low",
    ),
}


class CapstoneBudgetPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_cost_usd: float = Field(default=0.06, gt=0.0)
    max_total_tokens: int = Field(default=15_000, ge=200)
    max_e2e_latency_ms: float = Field(default=5_500.0, gt=0.0)
    max_step_ttft_ms: float = Field(default=800.0, gt=0.0)
    soft_downgrade_ratio: float = Field(default=0.65, gt=0.0, lt=1.0)


class CapstoneBudgetGovernor:
    """Per-run FinOps & SLA governor shared across LangGraph Orchestrator-Workers nodes."""

    def __init__(
        self,
        policy: CapstoneBudgetPolicy,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.policy = policy
        self._clock = clock
        self._counter = TokenCounter("o200k_base")
        self.current_tier: ModelTier = "frontier"
        self.current_effort: ReasoningEffort = "high"
        self.downgraded: bool = False
        self.uncached_input_tokens: int = 0
        self.cached_input_tokens: int = 0
        self.reasoning_tokens: int = 0
        self.output_tokens: int = 0
        self.total_cost_usd: float = 0.0
        self.total_e2e_latency_ms: float = 0.0
        self.events: list[str] = []

    @property
    def total_tokens(self) -> int:
        return (
            self.uncached_input_tokens
            + self.cached_input_tokens
            + self.reasoning_tokens
            + self.output_tokens
        )

    def utilization_ratio(self) -> float:
        return max(
            self.total_cost_usd / self.policy.max_cost_usd,
            self.total_tokens / self.policy.max_total_tokens,
            self.total_e2e_latency_ms / self.policy.max_e2e_latency_ms,
        )

    def select_tier(self) -> tuple[ModelTier, ReasoningEffort]:
        if self.utilization_ratio() >= self.policy.soft_downgrade_ratio and self.current_tier != "fast":
            self.current_tier = "fast"
            self.current_effort = "low"
            self.downgraded = True
            self.events.append("SOFT_DOWNGRADE:frontier/high->fast/low")
        return self.current_tier, self.current_effort

    def check_before_step(
        self,
        *,
        static_prefix: str,
        dynamic_input: str,
        estimated_reasoning: int,
        estimated_output: int,
        prefix_cached: bool,
        estimated_e2e_ms: float,
    ) -> tuple[bool, str]:
        tier, _ = self.select_tier()
        rate = TIER_RATES[tier]
        pref_toks = self._counter.count(static_prefix)
        dyn_toks = self._counter.count(dynamic_input)
        cached = pref_toks if prefix_cached else 0
        uncached = dyn_toks if prefix_cached else (pref_toks + dyn_toks)
        est_cost = (
            (uncached / 1_000_000.0) * rate.input_per_1m
            + (cached / 1_000_000.0) * rate.input_per_1m * (1.0 - rate.cache_discount)
            + (estimated_reasoning / 1_000_000.0) * rate.reasoning_per_1m
            + (estimated_output / 1_000_000.0) * rate.output_per_1m
        )
        if self.total_cost_usd + est_cost > self.policy.max_cost_usd:
            return False, "HARD_COST_CAP_EXCEEDED"
        if self.total_e2e_latency_ms + estimated_e2e_ms > self.policy.max_e2e_latency_ms:
            return False, "LATENCY_SLA_EXCEEDED"
        if self.total_tokens + uncached + cached + estimated_reasoning + estimated_output > self.policy.max_total_tokens:
            return False, "TOKEN_CAP_EXCEEDED"
        return True, "OK"

    def record_step(
        self,
        *,
        static_prefix: str,
        dynamic_input: str,
        output_text: str,
        reasoning_tokens: int,
        prefix_cached: bool,
        ttft_ms: float,
        e2e_ms: float,
    ) -> tuple[bool, str, float, int]:
        tier, _ = self.select_tier()
        rate = TIER_RATES[tier]
        pref_toks = self._counter.count(static_prefix)
        dyn_toks = self._counter.count(dynamic_input)
        out_toks = self._counter.count(output_text)
        cached = pref_toks if prefix_cached else 0
        uncached = dyn_toks if prefix_cached else (pref_toks + dyn_toks)
        step_cost = round(
            (uncached / 1_000_000.0) * rate.input_per_1m
            + (cached / 1_000_000.0) * rate.input_per_1m * (1.0 - rate.cache_discount)
            + (reasoning_tokens / 1_000_000.0) * rate.reasoning_per_1m
            + (out_toks / 1_000_000.0) * rate.output_per_1m,
            6,
        )
        self.uncached_input_tokens += uncached
        self.cached_input_tokens += cached
        self.reasoning_tokens += reasoning_tokens
        self.output_tokens += out_toks
        self.total_cost_usd = round(self.total_cost_usd + step_cost, 6)
        self.total_e2e_latency_ms = round(self.total_e2e_latency_ms + e2e_ms, 2)
        step_tokens = uncached + cached + reasoning_tokens + out_toks

        if ttft_ms > self.policy.max_step_ttft_ms:
            return False, "TTFT_SLA_EXCEEDED", step_cost, step_tokens
        if self.total_cost_usd > self.policy.max_cost_usd:
            return False, "HARD_COST_CAP_EXCEEDED", step_cost, step_tokens
        if self.total_e2e_latency_ms > self.policy.max_e2e_latency_ms:
            return False, "LATENCY_SLA_EXCEEDED", step_cost, step_tokens
        return True, "OK", step_cost, step_tokens
