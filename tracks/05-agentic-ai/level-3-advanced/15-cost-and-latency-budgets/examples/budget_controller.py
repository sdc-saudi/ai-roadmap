#!/usr/bin/env python3
"""Station 15: Production Cost, Reasoning/Cached Token & Latency SLA Budget Governor.

Production-grade FinOps & SLA controller for agentic workflows implementing:
1. Exact `tiktoken` (`o200k_base` with deterministic air-gapped fallback) token accounting across
   four separate cost buckets: uncached `input_tokens`, `cached_input_tokens` (50%-90% prompt
   cache discount), `reasoning_tokens` (effort-scaled thinking budget), and `output_tokens`.
2. Injectable monotonic clock (`clock: Callable[[], float] = time.monotonic`) tracking streaming
   Time-to-First-Token (`ttft_ms`) and cumulative end-to-end latency (`e2e_latency_ms`) with
   zero blocking `time.sleep` calls.
3. Two-stage adaptive control:
   - Soft downgrade (`frontier / reasoning_effort=high -> fast / reasoning_effort=low`) when
     peak resource utilization reaches `soft_downgrade_ratio` (default `0.75`; lowering to `0.50`
     triggers earlier downgrade and increases cost/latency savings).
   - Hard circuit-break termination (`HARD_COST_CAP_EXCEEDED`, `LATENCY_SLA_EXCEEDED`,
     `TTFT_SLA_EXCEEDED`, `TOKEN_CAP_EXCEEDED`, `STEP_CAP_EXCEEDED`) before runaway spend,
     returning structured partial progress.
4. Fleet SLA telemetry via `numpy.percentile` (`p50` / `p95` TTFT, e2e latency, and run cost)
   plus `frontier`-only baseline savings comparison and hex-safe audit log redaction.
"""

from __future__ import annotations

import copy
import math
import re
import time
from collections.abc import Callable, Sequence
from typing import Any, Literal

import numpy as np
import tiktoken
from pydantic import BaseModel, ConfigDict, Field, model_validator

ModelTier = Literal["frontier", "fast"]
ReasoningEffort = Literal["high", "low"]
StopReason = Literal[
    "COMPLETED",
    "HARD_COST_CAP_EXCEEDED",
    "LATENCY_SLA_EXCEEDED",
    "TTFT_SLA_EXCEEDED",
    "TOKEN_CAP_EXCEEDED",
    "STEP_CAP_EXCEEDED",
]

# Hex-safe boundaries preserve 32-hex trace_ids and 64-hex SHA-256 hashes in FinOps logs.
_SECRET_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:sk-proj-[A-Za-z0-9_-]{12,}|sk-ant-[A-Za-z0-9_-]{12,}|"
    r"sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{16,})(?![A-Za-z0-9_])"
)
_SAUDI_IBAN_RE = re.compile(r"(?<![A-Za-z0-9_])SA\d{22}(?![A-Za-z0-9_])")
_SAUDI_MOBILE_RE = re.compile(r"(?<![A-Za-z0-9_])(?:\+966|0)5\d{8}(?![A-Za-z0-9_])")
_SAUDI_ID_RE = re.compile(r"(?<![A-Za-z0-9_])[12]\d{9}(?![A-Za-z0-9_])")


# ---------------------------------------------------------------------------
# 1. Exact tiktoken Counter (with Air-Gapped Fallback) & Strict Schema Helper
# ---------------------------------------------------------------------------


class TokenCounter:
    """Wrapper over tiktoken `o200k_base` with deterministic air-gapped fallback."""

    def __init__(self, encoding_name: str = "o200k_base") -> None:
        self.encoding_name = encoding_name
        self._encoding: Any | None = None
        self.using_fallback: bool = False
        try:
            self._encoding = tiktoken.get_encoding(encoding_name)
        except Exception:
            self._encoding = None
            self.using_fallback = True

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._encoding is not None:
            return len(self._encoding.encode(text))
        # Deterministic byte-length fallback if BPE vocabulary cache is absent offline
        return max(1, math.ceil(len(text.encode("utf-8")) / 3.5))


DEFAULT_TOKEN_COUNTER = TokenCounter("o200k_base")


def _enforce_openai_strict_node(node: Any) -> Any:
    if isinstance(node, list):
        return [_enforce_openai_strict_node(item) for item in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        return {"$ref": node["$ref"]}
    out: dict[str, Any] = {}
    for key, val in node.items():
        if key == "default":
            continue
        out[key] = _enforce_openai_strict_node(val)
    if out.get("type") == "object" or "properties" in out:
        props = out.get("properties", {})
        out["type"] = "object"
        out["additionalProperties"] = False
        out["required"] = list(props.keys())
    return out


def enforce_openai_strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Recursively enforce OpenAI strict=True invariants on a JSON Schema."""
    return _enforce_openai_strict_node(copy.deepcopy(schema))


def redact_finops_metadata(text: str) -> tuple[str, int]:
    """Redact API keys and Saudi PII from FinOps log entries using hex-safe boundaries."""
    hits = 0

    def _sub(pat: re.Pattern[str], token: str, src: str) -> str:
        nonlocal hits
        cleaned, cnt = pat.subn(token, src)
        hits += cnt
        return cleaned

    out = _sub(_SECRET_RE, "[REDACTED_SECRET]", text)
    out = _sub(_SAUDI_IBAN_RE, "[REDACTED_SA_IBAN]", out)
    out = _sub(_SAUDI_MOBILE_RE, "[REDACTED_SA_MOBILE]", out)
    out = _sub(_SAUDI_ID_RE, "[REDACTED_SA_ID]", out)
    return out, hits


# ---------------------------------------------------------------------------
# 2. Tier Pricing (Prompt Cache Discount + Reasoning Token Rates) & Policy
# ---------------------------------------------------------------------------


class TierPricing(BaseModel):
    """Per-1M-token pricing and nominal streaming latency profile for a model tier."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tier: ModelTier
    default_reasoning_effort: ReasoningEffort
    input_per_1m_usd: float = Field(gt=0.0)
    cache_discount_ratio: float = Field(ge=0.50, le=0.90)
    reasoning_per_1m_usd: float = Field(gt=0.0)
    output_per_1m_usd: float = Field(gt=0.0)
    nominal_ttft_ms: float = Field(gt=0.0)
    nominal_e2e_ms: float = Field(gt=0.0)

    @property
    def cached_input_per_1m_usd(self) -> float:
        return self.input_per_1m_usd * (1.0 - self.cache_discount_ratio)


DEFAULT_TIER_PRICING: dict[ModelTier, TierPricing] = {
    "frontier": TierPricing(
        tier="frontier",
        default_reasoning_effort="high",
        input_per_1m_usd=5.00,
        cache_discount_ratio=0.75,  # 75% prompt-cache discount ($1.25 / 1M cached tokens)
        reasoning_per_1m_usd=20.00,
        output_per_1m_usd=15.00,
        nominal_ttft_ms=420.0,
        nominal_e2e_ms=1150.0,
    ),
    "fast": TierPricing(
        tier="fast",
        default_reasoning_effort="low",
        input_per_1m_usd=0.60,
        cache_discount_ratio=0.50,  # 50% prompt-cache discount ($0.30 / 1M cached tokens)
        reasoning_per_1m_usd=2.40,
        output_per_1m_usd=2.40,
        nominal_ttft_ms=130.0,
        nominal_e2e_ms=340.0,
    ),
}


class BudgetPolicy(BaseModel):
    """Per-run hard caps and soft downgrade threshold for an agentic workflow."""

    model_config = ConfigDict(extra="forbid")

    max_steps: int = Field(default=8, ge=1)
    max_total_tokens: int = Field(default=12_000, ge=100)
    max_cost_usd: float = Field(default=0.030, gt=0.0)
    max_e2e_latency_ms: float = Field(default=3_600.0, gt=0.0)
    max_step_ttft_ms: float = Field(default=700.0, gt=0.0)
    soft_downgrade_ratio: float = Field(default=0.75, gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> BudgetPolicy:
        if self.max_step_ttft_ms > self.max_e2e_latency_ms:
            raise ValueError("max_step_ttft_ms cannot exceed max_e2e_latency_ms")
        return self


class StepUsage(BaseModel):
    """Exact token, cost, and streaming latency telemetry for a single agent step."""

    model_config = ConfigDict(extra="forbid")

    step_index: int
    tier: ModelTier
    reasoning_effort: ReasoningEffort
    uncached_input_tokens: int = Field(ge=0)
    cached_input_tokens: int = Field(ge=0)
    reasoning_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    step_cost_usd: float = Field(ge=0.0)
    cache_savings_usd: float = Field(ge=0.0)
    ttft_ms: float = Field(ge=0.0)
    e2e_latency_ms: float = Field(ge=0.0)
    downgraded_before_step: bool = False

    @property
    def total_tokens(self) -> int:
        return (
            self.uncached_input_tokens
            + self.cached_input_tokens
            + self.reasoning_tokens
            + self.output_tokens
        )


class AgentStepSpec(BaseModel):
    """Deterministic workload descriptor for a single agent step."""

    model_config = ConfigDict(extra="forbid")

    step_name: str
    static_prefix_prompt: str
    dynamic_user_prompt: str
    output_text: str
    reasoning_tokens_high: int = Field(default=320, ge=0)
    reasoning_tokens_low: int = Field(default=60, ge=0)
    prefix_cache_hit: bool = True
    ttft_override_ms: float | None = None
    e2e_override_ms: float | None = None


class BudgetRunReport(BaseModel):
    """Complete structured FinOps and SLA summary returned by BudgetGovernor."""

    model_config = ConfigDict(extra="forbid")

    status: StopReason
    completed_steps: int
    planned_steps: int
    final_tier: ModelTier
    final_reasoning_effort: ReasoningEffort
    downgraded_at_step: int | None
    uncached_input_tokens: int
    cached_input_tokens: int
    reasoning_tokens: int
    output_tokens: int
    total_tokens: int
    total_cost_usd: float
    total_cache_savings_usd: float
    total_e2e_latency_ms: float
    max_observed_ttft_ms: float
    steps: list[StepUsage] = Field(default_factory=list)
    events: list[str] = Field(default_factory=list)


class SavingsComparisonReport(BaseModel):
    """Comparison of governed adaptive run vs pure frontier/high baseline."""

    model_config = ConfigDict(extra="forbid")

    soft_downgrade_ratio: float
    governed_status: StopReason
    governed_cost_usd: float
    frontier_only_cost_usd: float
    absolute_savings_usd: float
    savings_percent: float
    governed_latency_ms: float
    frontier_only_latency_ms: float
    latency_reduction_percent: float


class FleetSLASummary(BaseModel):
    """Percentile SLA and FinOps statistics computed via numpy.percentile."""

    model_config = ConfigDict(extra="forbid")

    run_count: int
    ttft_p50_ms: float
    ttft_p95_ms: float
    e2e_latency_p50_ms: float
    e2e_latency_p95_ms: float
    cost_p50_usd: float
    cost_p95_usd: float
    completion_rate: float


# ---------------------------------------------------------------------------
# 3. Core Cost Formula & BudgetGovernor with Injectable Monotonic Clock
# ---------------------------------------------------------------------------


def compute_step_cost_usd(
    *,
    tier: ModelTier,
    uncached_input_tokens: int,
    cached_input_tokens: int,
    reasoning_tokens: int,
    output_tokens: int,
    pricing: dict[ModelTier, TierPricing] = DEFAULT_TIER_PRICING,
) -> tuple[float, float]:
    """Compute exact step cost USD and prompt-cache savings USD."""
    rate = pricing[tier]
    uncached_cost = (uncached_input_tokens / 1_000_000.0) * rate.input_per_1m_usd
    cached_cost = (cached_input_tokens / 1_000_000.0) * rate.cached_input_per_1m_usd
    reasoning_cost = (reasoning_tokens / 1_000_000.0) * rate.reasoning_per_1m_usd
    output_cost = (output_tokens / 1_000_000.0) * rate.output_per_1m_usd
    total_cost = round(uncached_cost + cached_cost + reasoning_cost + output_cost, 6)

    full_input_if_uncached = (cached_input_tokens / 1_000_000.0) * rate.input_per_1m_usd
    cache_savings = round(full_input_if_uncached - cached_cost, 6)
    return total_cost, cache_savings


class BudgetGovernor:
    """Real-time FinOps & SLA circuit-breaker with soft model/reasoning downgrade."""

    def __init__(
        self,
        policy: BudgetPolicy,
        *,
        pricing: dict[ModelTier, TierPricing] = DEFAULT_TIER_PRICING,
        token_counter: TokenCounter = DEFAULT_TOKEN_COUNTER,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.policy = policy
        self.pricing = pricing
        self.token_counter = token_counter
        self._clock = clock
        self._run_started_s: float = self._clock()

        self.current_tier: ModelTier = "frontier"
        self.current_reasoning_effort: ReasoningEffort = pricing["frontier"].default_reasoning_effort
        self.downgraded_at_step: int | None = None

        self.steps: list[StepUsage] = []
        self.events: list[str] = []
        self.uncached_input_tokens: int = 0
        self.cached_input_tokens: int = 0
        self.reasoning_tokens: int = 0
        self.output_tokens: int = 0
        self.total_cost_usd: float = 0.0
        self.total_cache_savings_usd: float = 0.0
        self.total_e2e_latency_ms: float = 0.0
        self.max_observed_ttft_ms: float = 0.0

    @property
    def total_tokens(self) -> int:
        return (
            self.uncached_input_tokens
            + self.cached_input_tokens
            + self.reasoning_tokens
            + self.output_tokens
        )

    @property
    def elapsed_clock_ms(self) -> float:
        return max(0.0, (self._clock() - self._run_started_s) * 1000.0)

    def peak_utilization_ratio(self) -> float:
        """Compute maximum utilization ratio across cost, tokens, e2e latency, and steps."""
        effective_latency = max(self.total_e2e_latency_ms, self.elapsed_clock_ms)
        return max(
            self.total_cost_usd / self.policy.max_cost_usd,
            self.total_tokens / self.policy.max_total_tokens,
            effective_latency / self.policy.max_e2e_latency_ms,
            len(self.steps) / self.policy.max_steps,
        )

    def check_pre_step_circuit_breaker(
        self,
        *,
        projected_cost_usd: float = 0.0,
        projected_tokens: int = 0,
        projected_e2e_ms: float = 0.0,
    ) -> tuple[bool, StopReason]:
        """Fail-closed hard budget & SLA check executed BEFORE paying for the next step."""
        if len(self.steps) >= self.policy.max_steps:
            return False, "STEP_CAP_EXCEEDED"
        if self.total_cost_usd + projected_cost_usd > self.policy.max_cost_usd:
            return False, "HARD_COST_CAP_EXCEEDED"
        if self.total_tokens + projected_tokens > self.policy.max_total_tokens:
            return False, "TOKEN_CAP_EXCEEDED"
        effective_latency = max(self.total_e2e_latency_ms, self.elapsed_clock_ms)
        if effective_latency + projected_e2e_ms > self.policy.max_e2e_latency_ms:
            return False, "LATENCY_SLA_EXCEEDED"
        return True, "COMPLETED"

    def select_tier_and_effort(self) -> tuple[ModelTier, ReasoningEffort, bool]:
        """Apply soft downgrade (frontier/high -> fast/low) once utilization >= soft_downgrade_ratio."""
        downgraded_now = False
        ratio = self.peak_utilization_ratio()
        if ratio >= self.policy.soft_downgrade_ratio and self.current_tier != "fast":
            self.current_tier = "fast"
            self.current_reasoning_effort = self.pricing["fast"].default_reasoning_effort
            self.downgraded_at_step = len(self.steps) + 1
            downgraded_now = True
            self.events.append(
                f"SOFT_DOWNGRADE frontier/high -> fast/low before step {self.downgraded_at_step} "
                f"(utilization={ratio:.2%} >= {self.policy.soft_downgrade_ratio:.0%})"
            )
        return self.current_tier, self.current_reasoning_effort, downgraded_now

    def record_measured_step(
        self,
        *,
        step_name: str,
        static_prefix_prompt: str,
        dynamic_user_prompt: str,
        output_text: str,
        reasoning_tokens: int,
        prefix_cache_hit: bool,
        step_start_s: float,
        first_token_s: float,
        step_end_s: float,
        tier: ModelTier,
        reasoning_effort: ReasoningEffort,
        downgraded_before_step: bool = False,
    ) -> tuple[bool, StopReason, StepUsage]:
        """Count exact tiktoken usage, measure clock-based TTFT/e2e, and enforce TTFT SLA."""
        prefix_tokens = self.token_counter.count(static_prefix_prompt)
        dynamic_tokens = self.token_counter.count(dynamic_user_prompt)
        if prefix_cache_hit:
            cached_toks = prefix_tokens
            uncached_toks = dynamic_tokens
        else:
            cached_toks = 0
            uncached_toks = prefix_tokens + dynamic_tokens
        out_toks = self.token_counter.count(output_text)

        ttft_ms = round(max(0.0, (first_token_s - step_start_s) * 1000.0), 2)
        e2e_ms = round(max(ttft_ms, (step_end_s - step_start_s) * 1000.0), 2)
        step_cost, cache_savings = compute_step_cost_usd(
            tier=tier,
            uncached_input_tokens=uncached_toks,
            cached_input_tokens=cached_toks,
            reasoning_tokens=reasoning_tokens,
            output_tokens=out_toks,
            pricing=self.pricing,
        )

        usage = StepUsage(
            step_index=len(self.steps) + 1,
            tier=tier,
            reasoning_effort=reasoning_effort,
            uncached_input_tokens=uncached_toks,
            cached_input_tokens=cached_toks,
            reasoning_tokens=reasoning_tokens,
            output_tokens=out_toks,
            step_cost_usd=step_cost,
            cache_savings_usd=cache_savings,
            ttft_ms=ttft_ms,
            e2e_latency_ms=e2e_ms,
            downgraded_before_step=downgraded_before_step,
        )
        self.steps.append(usage)
        self.uncached_input_tokens += uncached_toks
        self.cached_input_tokens += cached_toks
        self.reasoning_tokens += reasoning_tokens
        self.output_tokens += out_toks
        self.total_cost_usd = round(self.total_cost_usd + step_cost, 6)
        self.total_cache_savings_usd = round(self.total_cache_savings_usd + cache_savings, 6)
        self.total_e2e_latency_ms = round(self.total_e2e_latency_ms + e2e_ms, 2)
        self.max_observed_ttft_ms = max(self.max_observed_ttft_ms, ttft_ms)
        self.events.append(
            f"step={usage.step_index}({step_name}) tier={tier}/{reasoning_effort} "
            f"tok={usage.total_tokens}(cached={cached_toks},reason={reasoning_tokens}) "
            f"cost=${step_cost:.6f} ttft={ttft_ms:.1f}ms e2e={e2e_ms:.1f}ms"
        )

        if ttft_ms > self.policy.max_step_ttft_ms:
            self.events.append(
                f"CIRCUIT_BREAK TTFT_SLA_EXCEEDED: {ttft_ms:.1f}ms > {self.policy.max_step_ttft_ms:.1f}ms"
            )
            return False, "TTFT_SLA_EXCEEDED", usage
        if self.total_cost_usd > self.policy.max_cost_usd:
            self.events.append(
                f"CIRCUIT_BREAK HARD_COST_CAP_EXCEEDED: ${self.total_cost_usd:.6f} > ${self.policy.max_cost_usd:.6f}"
            )
            return False, "HARD_COST_CAP_EXCEEDED", usage
        if self.total_e2e_latency_ms > self.policy.max_e2e_latency_ms:
            self.events.append(
                f"CIRCUIT_BREAK LATENCY_SLA_EXCEEDED: {self.total_e2e_latency_ms:.1f}ms > {self.policy.max_e2e_latency_ms:.1f}ms"
            )
            return False, "LATENCY_SLA_EXCEEDED", usage
        if self.total_tokens > self.policy.max_total_tokens:
            self.events.append(
                f"CIRCUIT_BREAK TOKEN_CAP_EXCEEDED: {self.total_tokens} > {self.policy.max_total_tokens}"
            )
            return False, "TOKEN_CAP_EXCEEDED", usage
        return True, "COMPLETED", usage

    def build_report(self, *, status: StopReason, planned_steps: int) -> BudgetRunReport:
        return BudgetRunReport(
            status=status,
            completed_steps=len(self.steps),
            planned_steps=planned_steps,
            final_tier=self.current_tier,
            final_reasoning_effort=self.current_reasoning_effort,
            downgraded_at_step=self.downgraded_at_step,
            uncached_input_tokens=self.uncached_input_tokens,
            cached_input_tokens=self.cached_input_tokens,
            reasoning_tokens=self.reasoning_tokens,
            output_tokens=self.output_tokens,
            total_tokens=self.total_tokens,
            total_cost_usd=self.total_cost_usd,
            total_cache_savings_usd=self.total_cache_savings_usd,
            total_e2e_latency_ms=self.total_e2e_latency_ms,
            max_observed_ttft_ms=self.max_observed_ttft_ms,
            steps=list(self.steps),
            events=list(self.events),
        )


# ---------------------------------------------------------------------------
# 4. Deterministic Workload Execution, Savings Baseline & numpy SLA Metrics
# ---------------------------------------------------------------------------


class DeterministicClock:
    """Fast injectable monotonic clock for zero-sleep deterministic SLA simulation."""

    def __init__(self, start_seconds: float = 100.0) -> None:
        self._now = start_seconds

    def __call__(self) -> float:
        return self._now

    def advance_ms(self, milliseconds: float) -> float:
        self._now += milliseconds / 1000.0
        return self._now


def run_governed_workflow(
    step_specs: Sequence[AgentStepSpec],
    policy: BudgetPolicy,
    *,
    pricing: dict[ModelTier, TierPricing] = DEFAULT_TIER_PRICING,
    token_counter: TokenCounter = DEFAULT_TOKEN_COUNTER,
    clock: DeterministicClock | None = None,
) -> BudgetRunReport:
    """Execute a multi-step agent workload under BudgetGovernor with zero wall-clock sleeps."""
    sim_clock = clock or DeterministicClock()
    governor = BudgetGovernor(policy, pricing=pricing, token_counter=token_counter, clock=sim_clock)
    final_status: StopReason = "COMPLETED"

    for spec in step_specs:
        tier, effort, downgraded_now = governor.select_tier_and_effort()
        rate = pricing[tier]

        prefix_toks = token_counter.count(spec.static_prefix_prompt)
        dyn_toks = token_counter.count(spec.dynamic_user_prompt)
        out_toks = token_counter.count(spec.output_text)
        reason_toks = spec.reasoning_tokens_high if effort == "high" else spec.reasoning_tokens_low
        cached_toks = prefix_toks if spec.prefix_cache_hit else 0
        uncached_toks = dyn_toks if spec.prefix_cache_hit else (prefix_toks + dyn_toks)
        est_cost, _ = compute_step_cost_usd(
            tier=tier,
            uncached_input_tokens=uncached_toks,
            cached_input_tokens=cached_toks,
            reasoning_tokens=reason_toks,
            output_tokens=out_toks,
            pricing=pricing,
        )
        est_ttft = spec.ttft_override_ms if spec.ttft_override_ms is not None else rate.nominal_ttft_ms
        est_e2e = spec.e2e_override_ms if spec.e2e_override_ms is not None else rate.nominal_e2e_ms

        ok, stop_reason = governor.check_pre_step_circuit_breaker(
            projected_cost_usd=est_cost,
            projected_tokens=uncached_toks + cached_toks + reason_toks + out_toks,
            projected_e2e_ms=est_e2e,
        )
        if not ok:
            governor.events.append(
                f"CIRCUIT_BREAK {stop_reason} before step {len(governor.steps) + 1} ({spec.step_name})"
            )
            final_status = stop_reason
            break

        step_start_s = sim_clock()
        first_token_s = sim_clock.advance_ms(est_ttft)
        step_end_s = sim_clock.advance_ms(max(0.0, est_e2e - est_ttft))

        step_ok, post_reason, _ = governor.record_measured_step(
            step_name=spec.step_name,
            static_prefix_prompt=spec.static_prefix_prompt,
            dynamic_user_prompt=spec.dynamic_user_prompt,
            output_text=spec.output_text,
            reasoning_tokens=reason_toks,
            prefix_cache_hit=spec.prefix_cache_hit,
            step_start_s=step_start_s,
            first_token_s=first_token_s,
            step_end_s=step_end_s,
            tier=tier,
            reasoning_effort=effort,
            downgraded_before_step=downgraded_now,
        )
        if not step_ok:
            final_status = post_reason
            break

    return governor.build_report(status=final_status, planned_steps=len(step_specs))


def compute_frontier_only_baseline(
    step_specs: Sequence[AgentStepSpec],
    *,
    pricing: dict[ModelTier, TierPricing] = DEFAULT_TIER_PRICING,
    token_counter: TokenCounter = DEFAULT_TOKEN_COUNTER,
) -> tuple[float, float]:
    """Compute exact (cost_usd, latency_ms) if every step ran on frontier/high without downgrade."""
    rate = pricing["frontier"]
    total_cost = 0.0
    total_latency = 0.0
    for spec in step_specs:
        prefix_toks = token_counter.count(spec.static_prefix_prompt)
        dyn_toks = token_counter.count(spec.dynamic_user_prompt)
        out_toks = token_counter.count(spec.output_text)
        cached_toks = prefix_toks if spec.prefix_cache_hit else 0
        uncached_toks = dyn_toks if spec.prefix_cache_hit else (prefix_toks + dyn_toks)
        cost, _ = compute_step_cost_usd(
            tier="frontier",
            uncached_input_tokens=uncached_toks,
            cached_input_tokens=cached_toks,
            reasoning_tokens=spec.reasoning_tokens_high,
            output_tokens=out_toks,
            pricing=pricing,
        )
        total_cost += cost
        total_latency += (
            spec.e2e_override_ms if spec.e2e_override_ms is not None else rate.nominal_e2e_ms
        )
    return round(total_cost, 6), round(total_latency, 2)


def build_savings_report(
    step_specs: Sequence[AgentStepSpec],
    governed_report: BudgetRunReport,
    soft_downgrade_ratio: float,
    *,
    pricing: dict[ModelTier, TierPricing] = DEFAULT_TIER_PRICING,
    token_counter: TokenCounter = DEFAULT_TOKEN_COUNTER,
) -> SavingsComparisonReport:
    """Quantify cost and latency savings against a pure frontier/high baseline."""
    executed_specs = step_specs[: governed_report.completed_steps]
    frontier_cost, frontier_latency = compute_frontier_only_baseline(
        executed_specs, pricing=pricing, token_counter=token_counter
    )
    abs_savings = round(max(0.0, frontier_cost - governed_report.total_cost_usd), 6)
    savings_pct = round((abs_savings / frontier_cost) * 100.0, 2) if frontier_cost > 0 else 0.0
    lat_pct = (
        round(((frontier_latency - governed_report.total_e2e_latency_ms) / frontier_latency) * 100.0, 2)
        if frontier_latency > 0
        else 0.0
    )
    return SavingsComparisonReport(
        soft_downgrade_ratio=soft_downgrade_ratio,
        governed_status=governed_report.status,
        governed_cost_usd=governed_report.total_cost_usd,
        frontier_only_cost_usd=frontier_cost,
        absolute_savings_usd=abs_savings,
        savings_percent=savings_pct,
        governed_latency_ms=governed_report.total_e2e_latency_ms,
        frontier_only_latency_ms=frontier_latency,
        latency_reduction_percent=lat_pct,
    )


def compute_sla_percentiles(reports: Sequence[BudgetRunReport]) -> FleetSLASummary:
    """Compute p50/p95 TTFT, e2e latency, and cost distributions using numpy.percentile."""
    if not reports:
        raise ValueError("reports must be non-empty")
    ttft_values = np.array(
        [st.ttft_ms for r in reports for st in r.steps] or [0.0],
        dtype=np.float64,
    )
    e2e_values = np.array([r.total_e2e_latency_ms for r in reports], dtype=np.float64)
    cost_values = np.array([r.total_cost_usd for r in reports], dtype=np.float64)
    completed = sum(1 for r in reports if r.status == "COMPLETED")
    return FleetSLASummary(
        run_count=len(reports),
        ttft_p50_ms=round(float(np.percentile(ttft_values, 50)), 2),
        ttft_p95_ms=round(float(np.percentile(ttft_values, 95)), 2),
        e2e_latency_p50_ms=round(float(np.percentile(e2e_values, 50)), 2),
        e2e_latency_p95_ms=round(float(np.percentile(e2e_values, 95)), 2),
        cost_p50_usd=round(float(np.percentile(cost_values, 50)), 6),
        cost_p95_usd=round(float(np.percentile(cost_values, 95)), 6),
        completion_rate=round(completed / len(reports), 4),
    )


def build_default_incident_workload(num_steps: int = 5) -> list[AgentStepSpec]:
    """Build a realistic 5-step incident-triage agent workload with shared cached prefix."""
    shared_system_prefix = (
        "You are an enterprise SRE incident triage orchestrator. "
        "Follow strict schema validation, cite telemetry evidence, protect PII, "
        "and summarize root cause and mitigation steps concisely. "
    ) * 18  # Stable static prefix (~650 tokens) eligible for prompt cache hits
    step_names = [
        "triage_plan",
        "log_correlation",
        "metrics_diagnosis",
        "mitigation_draft",
        "executive_summary",
        "postmortem_followup",
        "compliance_audit",
        "runbook_patch",
        "alert_dedup",
        "capacity_check",
        "final_signoff",
        "archive_handoff",
    ]
    specs: list[AgentStepSpec] = []
    for idx in range(num_steps):
        name = step_names[idx % len(step_names)]
        specs.append(
            AgentStepSpec(
                step_name=name,
                static_prefix_prompt=shared_system_prefix,
                dynamic_user_prompt=(
                    f"Step {idx + 1} ({name}): Analyze p95 latency spike on payments-api "
                    "in Riyadh cluster and emit structured remediation actions."
                ),
                output_text=(
                    f"Completed {name}: identified Redis connection pool saturation; "
                    "recommended pool resize from 64 to 192 with circuit-breaker backoff."
                ),
                reasoning_tokens_high=380,
                reasoning_tokens_low=70,
                prefix_cache_hit=(idx > 0),  # Step 1 warms the prompt cache; steps 2..N hit cache
            )
        )
    return specs


def main() -> int:
    workload_5 = build_default_incident_workload(5)

    # Scenario 1: Default soft_downgrade_ratio=0.75 downgrades frontier/high -> fast/low and completes
    policy_75 = BudgetPolicy(
        max_steps=6,
        max_total_tokens=10_000,
        max_cost_usd=0.045,
        max_e2e_latency_ms=4_500.0,
        max_step_ttft_ms=650.0,
        soft_downgrade_ratio=0.75,
    )
    run_75 = run_governed_workflow(workload_5, policy_75)
    savings_75 = build_savings_report(workload_5, run_75, policy_75.soft_downgrade_ratio)

    # Scenario 2: Lowering soft_downgrade_ratio from 0.75 -> 0.50 downgrades earlier & saves MORE
    policy_50 = policy_75.model_copy(update={"soft_downgrade_ratio": 0.50})
    run_50 = run_governed_workflow(workload_5, policy_50)
    savings_50 = build_savings_report(workload_5, run_50, policy_50.soft_downgrade_ratio)

    # Scenario 3: Tight budget triggers hard circuit-break before runaway 12-step loop
    workload_12 = build_default_incident_workload(12)
    policy_tight = BudgetPolicy(
        max_steps=12,
        max_total_tokens=9_000,
        max_cost_usd=0.024,
        max_e2e_latency_ms=3_200.0,
        max_step_ttft_ms=650.0,
        soft_downgrade_ratio=0.60,
    )
    run_stopped = run_governed_workflow(workload_12, policy_tight)
    sla = compute_sla_percentiles([run_75, run_50, run_stopped])

    print("Run 1 (soft=0.75):", savings_75.model_dump())
    print("Run 2 (soft=0.50):", savings_50.model_dump())
    print(
        "Run 3 (hard stop):",
        {
            "status": run_stopped.status,
            "completed_steps": run_stopped.completed_steps,
            "planned_steps": run_stopped.planned_steps,
            "cost_usd": run_stopped.total_cost_usd,
            "latency_ms": run_stopped.total_e2e_latency_ms,
        },
    )
    print("Fleet SLA p50/p95:", sla.model_dump())

    assert run_75.status == "COMPLETED" and run_75.final_tier == "fast"
    assert run_50.status == "COMPLETED" and run_50.final_tier == "fast"
    assert savings_50.savings_percent > savings_75.savings_percent
    assert run_stopped.status in {"HARD_COST_CAP_EXCEEDED", "LATENCY_SLA_EXCEEDED"}
    assert run_stopped.completed_steps < 12
    print("\nStation 15 checks passed: tiktoken cached/reasoning accounting, soft downgrade & hard SLA circuit-break.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
