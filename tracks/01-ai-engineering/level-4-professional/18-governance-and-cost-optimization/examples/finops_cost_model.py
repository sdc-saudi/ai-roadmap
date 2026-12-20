#!/usr/bin/env python3
"""Station 18: Late-2026 AI Systems TCO, Prompt Caching, Batch 50%, Reasoning Overhead,
Vector/Reranker Infrastructure Costing, Sensitivity Percentiles, and Tenant Spend-Cap Circuit-Breakers.

Uses Pydantic v2 (`extra="forbid"`), real `tiktoken` (`o200k_base` with air-gapped fallback),
and `numpy` for workload token-distribution percentiles and sensitivity projections.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from typing import Any, Literal

import numpy as np
import tiktoken
from pydantic import BaseModel, ConfigDict, Field, model_validator

ReasoningEffort = Literal["none", "low", "medium", "high"]
CircuitBreakerState = Literal[
    "OK",
    "SOFT_ALERT",
    "DEGRADE_TO_FAST_MODEL",
    "HARD_CAP_BLOCK",
]

# Calibrated hidden thinking-token multipliers relative to visible output tokens.
REASONING_TOKEN_MULTIPLIERS: dict[ReasoningEffort, float] = {
    "none": 0.0,
    "low": 0.5,
    "medium": 1.5,
    "high": 3.0,
}

_FALLBACK_WORD_RE = re.compile(r"[\u0600-\u06FF]+|[A-Za-z0-9_]+|[^\s\w]", re.UNICODE)


def count_tokens_bilingual(text: str, encoding_name: str = "o200k_base") -> tuple[int, str]:
    """Count tokens using real `tiktoken` (`o200k_base`) with deterministic air-gapped fallback."""
    if not text:
        return 0, f"tiktoken:{encoding_name}"
    try:
        enc = tiktoken.get_encoding(encoding_name)
        return len(enc.encode(text)), f"tiktoken:{encoding_name}"
    except Exception:
        # Deterministic air-gapped estimator calibrated for Arabic fertility (~1.9x words) vs English (~1.25x).
        tokens = 0
        for part in _FALLBACK_WORD_RE.findall(text):
            if any("\u0600" <= ch <= "\u06ff" for ch in part):
                tokens += max(1, math.ceil(len(part) / 2.2))
            else:
                tokens += max(1, math.ceil(len(part) / 3.8))
        return tokens, "airgapped_bpe_fallback"


# ---------------------------------------------------------------------------
# Strict Pydantic v2 FinOps Contracts
# ---------------------------------------------------------------------------


class ModelTierPricing(BaseModel):
    """Per-1M token pricing including Prompt Caching write/read economics and Batch API discount."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1)
    input_per_1m_usd: float = Field(..., ge=0.0)
    output_per_1m_usd: float = Field(..., ge=0.0)
    cached_input_read_multiplier: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description="Discounted price factor for prompt-cached prefix tokens (e.g., 0.25 = 75% off, 0.10 = 90% off).",
    )
    cached_input_write_multiplier: float = Field(
        default=1.0,
        ge=1.0,
        le=2.0,
        description="Cache-write surcharge multiplier (1.0 for automatic OpenAI caching, 1.25 for Anthropic 5m write).",
    )
    batch_discount_multiplier: float = Field(
        default=0.50,
        gt=0.0,
        le=1.0,
        description="Async Batch API price multiplier (standard 0.50 = 50% discount).",
    )


class VectorInfraProfile(BaseModel):
    """Vector DB, embedding, and cross-encoder reranker infrastructure TCO parameters."""

    model_config = ConfigDict(extra="forbid")

    vector_db_base_monthly_usd: float = Field(default=65.0, ge=0.0)
    stored_vectors_millions: float = Field(default=0.5, ge=0.0)
    vector_storage_per_1m_monthly_usd: float = Field(default=40.0, ge=0.0)
    embedding_per_1m_tokens_usd: float = Field(default=0.02, ge=0.0)
    avg_query_embed_tokens: int = Field(default=64, ge=0)
    monthly_ingestion_tokens: int = Field(default=5_000_000, ge=0)
    reranker_enabled: bool = Field(default=True)
    reranker_per_1k_searches_usd: float = Field(default=2.00, ge=0.0)


class WorkloadProfile(BaseModel):
    """Complete production AI workload specification for TCO & sensitivity modeling."""

    model_config = ConfigDict(extra="forbid")

    scenario_name: str = Field(..., min_length=1)
    monthly_requests: int = Field(..., ge=1)
    avg_input_tokens: int = Field(..., ge=1)
    avg_output_tokens: int = Field(..., ge=1)
    semantic_cache_hit_rate: float = Field(default=0.0, ge=0.0, le=0.95)
    fast_tier_share: float = Field(default=0.0, ge=0.0, le=1.0)
    batch_api_share: float = Field(default=0.0, ge=0.0, le=1.0)
    prompt_cache_hit_rate: float = Field(default=0.0, ge=0.0, le=0.95)
    cached_prefix_fraction: float = Field(
        default=0.60,
        ge=0.0,
        le=1.0,
        description="Share of input tokens belonging to the stable system+policy prefix eligible for prompt caching.",
    )
    prompt_cache_write_fraction: float = Field(
        default=0.05,
        ge=0.0,
        le=1.0,
        description="Share of cache-eligible prefix traffic that incurs a cache write miss.",
    )
    reasoning_effort: ReasoningEffort = Field(default="none")
    pro_pricing: ModelTierPricing = Field(
        default_factory=lambda: ModelTierPricing(
            name="gpt-4.1",
            input_per_1m_usd=2.50,
            output_per_1m_usd=10.00,
            cached_input_read_multiplier=0.25,
            cached_input_write_multiplier=1.00,
            batch_discount_multiplier=0.50,
        )
    )
    fast_pricing: ModelTierPricing = Field(
        default_factory=lambda: ModelTierPricing(
            name="gpt-4.1-mini",
            input_per_1m_usd=0.15,
            output_per_1m_usd=0.60,
            cached_input_read_multiplier=0.25,
            cached_input_write_multiplier=1.00,
            batch_discount_multiplier=0.50,
        )
    )
    vector_infra: VectorInfraProfile = Field(default_factory=VectorInfraProfile)

    @model_validator(mode="after")
    def _validate_cache_fractions(self) -> WorkloadProfile:
        if self.prompt_cache_hit_rate + self.prompt_cache_write_fraction > 1.0 + 1e-9:
            raise ValueError(
                "prompt_cache_hit_rate + prompt_cache_write_fraction cannot exceed 1.0"
            )
        return self


class TCOBreakdown(BaseModel):
    """Auditable monthly AI TCO breakdown separating LLM, caching, batch, reasoning, and retrieval infra."""

    model_config = ConfigDict(extra="forbid")

    scenario_name: str
    monthly_requests: int
    billed_llm_requests: float
    llm_input_cost_usd: float
    llm_output_visible_cost_usd: float
    llm_reasoning_overhead_cost_usd: float
    llm_total_cost_usd: float
    vector_db_cost_usd: float
    embedding_cost_usd: float
    reranker_cost_usd: float
    infra_total_cost_usd: float
    total_monthly_tco_usd: float
    cost_per_1k_requests_usd: float
    effective_reasoning_multiplier: float
    prompt_cache_savings_usd: float
    batch_api_savings_usd: float


class TokenDistributionStats(BaseModel):
    """NumPy workload token & per-request cost percentile distribution."""

    model_config = ConfigDict(extra="forbid")

    sample_size: int
    input_tokens_p50: float
    input_tokens_p95: float
    input_tokens_p99: float
    cost_per_req_p50_usd: float
    cost_per_req_p95_usd: float
    cost_per_req_p99_usd: float
    projected_p95_monthly_llm_usd: float


class SensitivityPoint(BaseModel):
    """Single cell in a volume x cache-hit sensitivity projection."""

    model_config = ConfigDict(extra="forbid")

    monthly_requests: int
    prompt_cache_hit_rate: float
    total_monthly_tco_usd: float
    llm_share_pct: float
    infra_share_pct: float


class TenantBudgetPolicy(BaseModel):
    """Hard tenant spend-cap policy with three progressive circuit-breaker thresholds."""

    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(..., min_length=1)
    monthly_budget_usd: float = Field(..., gt=0.0)
    soft_alert_ratio: float = Field(default=0.80, gt=0.0, lt=1.0)
    degrade_ratio: float = Field(default=0.90, gt=0.0, lt=1.0)
    hard_cap_ratio: float = Field(default=1.00, gt=0.0)
    primary_model: str = Field(default="gpt-4.1")
    fallback_fast_model: str = Field(default="gpt-4.1-mini")

    @model_validator(mode="after")
    def _validate_monotonic_thresholds(self) -> TenantBudgetPolicy:
        if not (self.soft_alert_ratio < self.degrade_ratio < self.hard_cap_ratio):
            raise ValueError(
                "Thresholds must satisfy soft_alert_ratio < degrade_ratio < hard_cap_ratio"
            )
        return self


class SpendCapDecision(BaseModel):
    """Deterministic circuit-breaker verdict for a tenant spend check."""

    model_config = ConfigDict(extra="forbid")

    tenant_id: str
    current_spend_usd: float = Field(..., ge=0.0)
    projected_spend_usd: float = Field(..., ge=0.0)
    monthly_budget_usd: float = Field(..., gt=0.0)
    utilization_pct: float = Field(..., ge=0.0)
    state: CircuitBreakerState
    allow_request: bool
    http_status: int
    routed_model: str | None
    action: str
    alert_channel: str


class FinOpsAuditReport(BaseModel):
    """Deterministic JSON audit artifact combining baseline, optimized, sensitivity, and circuit-breakers."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "finops_tco_audit_v2"
    audit_hash: str
    tokenizer_backend: str
    sample_ar_tokens: int
    sample_en_tokens: int
    ar_to_en_fertility_ratio: float
    baseline: TCOBreakdown
    optimized: TCOBreakdown
    tco_savings_usd: float
    tco_savings_pct: float
    optimized_distribution: TokenDistributionStats
    sensitivity_grid: list[SensitivityPoint]
    spend_cap_checks: list[SpendCapDecision]


# ---------------------------------------------------------------------------
# Core TCO Math, Sensitivity & Circuit-Breaker Engine
# ---------------------------------------------------------------------------


def _compute_tier_llm_components(
    tier_requests: float,
    profile: WorkloadProfile,
    pricing: ModelTierPricing,
    *,
    apply_prompt_cache: bool,
    apply_batch_discount: bool,
) -> tuple[float, float, float]:
    """Return (input_cost_usd, visible_output_cost_usd, reasoning_overhead_cost_usd) for one model tier."""
    if tier_requests <= 0.0:
        return 0.0, 0.0, 0.0

    # Sync vs Async Batch API blended price multiplier (50% off for batch_api_share)
    if apply_batch_discount:
        batch_factor = (1.0 - profile.batch_api_share) + (
            profile.batch_api_share * pricing.batch_discount_multiplier
        )
    else:
        batch_factor = 1.0

    # Input tokens split into dynamic suffix + stable cache-eligible prefix
    prefix_tokens = profile.avg_input_tokens * profile.cached_prefix_fraction
    dynamic_tokens = profile.avg_input_tokens - prefix_tokens

    if apply_prompt_cache and profile.prompt_cache_hit_rate > 0.0:
        uncached_prefix_share = max(
            0.0, 1.0 - profile.prompt_cache_hit_rate - profile.prompt_cache_write_fraction
        )
        effective_prefix_tokens = prefix_tokens * (
            profile.prompt_cache_hit_rate * pricing.cached_input_read_multiplier
            + profile.prompt_cache_write_fraction * pricing.cached_input_write_multiplier
            + uncached_prefix_share
        )
    else:
        effective_prefix_tokens = prefix_tokens

    effective_input_tokens = dynamic_tokens + effective_prefix_tokens
    input_cost = (
        (tier_requests * effective_input_tokens / 1_000_000.0)
        * pricing.input_per_1m_usd
        * batch_factor
    )

    visible_output_cost = (
        (tier_requests * profile.avg_output_tokens / 1_000_000.0)
        * pricing.output_per_1m_usd
        * batch_factor
    )

    reasoning_mult = REASONING_TOKEN_MULTIPLIERS[profile.reasoning_effort]
    reasoning_tokens = profile.avg_output_tokens * reasoning_mult
    reasoning_cost = (
        (tier_requests * reasoning_tokens / 1_000_000.0)
        * pricing.output_per_1m_usd
        * batch_factor
    )
    return input_cost, visible_output_cost, reasoning_cost


def calculate_monthly_tco(profile: WorkloadProfile) -> TCOBreakdown:
    """Calculate full monthly AI Systems TCO (LLM + Prompt Cache + Batch 50% + Reasoning + Vector/Reranker)."""
    billed_llm_requests = profile.monthly_requests * (1.0 - profile.semantic_cache_hit_rate)
    fast_reqs = billed_llm_requests * profile.fast_tier_share
    pro_reqs = billed_llm_requests * (1.0 - profile.fast_tier_share)

    fast_in, fast_out, fast_reas = _compute_tier_llm_components(
        fast_reqs, profile, profile.fast_pricing, apply_prompt_cache=True, apply_batch_discount=True
    )
    pro_in, pro_out, pro_reas = _compute_tier_llm_components(
        pro_reqs, profile, profile.pro_pricing, apply_prompt_cache=True, apply_batch_discount=True
    )

    llm_in = fast_in + pro_in
    llm_out = fast_out + pro_out
    llm_reas = fast_reas + pro_reas
    llm_total = llm_in + llm_out + llm_reas

    # Isolate prompt-cache savings (holding batch discount at profile's actual setting)
    no_pc_fast = sum(
        _compute_tier_llm_components(
            fast_reqs, profile, profile.fast_pricing, apply_prompt_cache=False, apply_batch_discount=True
        )
    )
    no_pc_pro = sum(
        _compute_tier_llm_components(
            pro_reqs, profile, profile.pro_pricing, apply_prompt_cache=False, apply_batch_discount=True
        )
    )
    prompt_cache_savings = max(0.0, (no_pc_fast + no_pc_pro) - llm_total)

    # Isolate Batch API savings (holding prompt cache at profile's actual setting)
    no_batch_fast = sum(
        _compute_tier_llm_components(
            fast_reqs, profile, profile.fast_pricing, apply_prompt_cache=True, apply_batch_discount=False
        )
    )
    no_batch_pro = sum(
        _compute_tier_llm_components(
            pro_reqs, profile, profile.pro_pricing, apply_prompt_cache=True, apply_batch_discount=False
        )
    )
    batch_api_savings = max(0.0, (no_batch_fast + no_batch_pro) - llm_total)

    # Vector DB + Embedding + Reranker infrastructure TCO
    vi = profile.vector_infra
    vector_db_cost = vi.vector_db_base_monthly_usd + (
        vi.stored_vectors_millions * vi.vector_storage_per_1m_monthly_usd
    )
    # Every request still embeds its query for semantic cache / retrieval, plus monthly corpus re-ingestion
    total_embed_tokens = (profile.monthly_requests * vi.avg_query_embed_tokens) + vi.monthly_ingestion_tokens
    embedding_cost = (total_embed_tokens / 1_000_000.0) * vi.embedding_per_1m_tokens_usd
    # Reranker runs only on semantic-cache misses (billed_llm_requests)
    reranker_cost = (
        (billed_llm_requests / 1_000.0) * vi.reranker_per_1k_searches_usd
        if vi.reranker_enabled
        else 0.0
    )
    infra_total = vector_db_cost + embedding_cost + reranker_cost
    total_tco = llm_total + infra_total

    return TCOBreakdown(
        scenario_name=profile.scenario_name,
        monthly_requests=profile.monthly_requests,
        billed_llm_requests=round(billed_llm_requests, 2),
        llm_input_cost_usd=round(llm_in, 4),
        llm_output_visible_cost_usd=round(llm_out, 4),
        llm_reasoning_overhead_cost_usd=round(llm_reas, 4),
        llm_total_cost_usd=round(llm_total, 2),
        vector_db_cost_usd=round(vector_db_cost, 2),
        embedding_cost_usd=round(embedding_cost, 4),
        reranker_cost_usd=round(reranker_cost, 2),
        infra_total_cost_usd=round(infra_total, 2),
        total_monthly_tco_usd=round(total_tco, 2),
        cost_per_1k_requests_usd=round((total_tco / profile.monthly_requests) * 1_000.0, 4),
        effective_reasoning_multiplier=REASONING_TOKEN_MULTIPLIERS[profile.reasoning_effort],
        prompt_cache_savings_usd=round(prompt_cache_savings, 2),
        batch_api_savings_usd=round(batch_api_savings, 2),
    )


def simulate_token_cost_percentiles(
    profile: WorkloadProfile,
    *,
    sample_size: int = 2_000,
    seed: int = 2026,
) -> TokenDistributionStats:
    """Model heavy-tailed input/output token distributions via NumPy lognormal sampling."""
    rng = np.random.default_rng(seed)
    sigma = 0.45
    mu_in = math.log(max(1.0, float(profile.avg_input_tokens))) - 0.5 * sigma**2
    mu_out = math.log(max(1.0, float(profile.avg_output_tokens))) - 0.5 * sigma**2

    in_samples = np.clip(rng.lognormal(mean=mu_in, sigma=sigma, size=sample_size), 32.0, None)
    out_samples = np.clip(rng.lognormal(mean=mu_out, sigma=sigma, size=sample_size), 16.0, None)

    # Blended effective per-1M rates reflecting routing, caching, batch, and reasoning effort
    base = calculate_monthly_tco(profile)
    billed_reqs = max(1.0, base.billed_llm_requests)
    eff_in_rate = (base.llm_input_cost_usd / (billed_reqs * profile.avg_input_tokens / 1_000_000.0))
    eff_out_rate = (
        (base.llm_output_visible_cost_usd + base.llm_reasoning_overhead_cost_usd)
        / (billed_reqs * profile.avg_output_tokens / 1_000_000.0)
    )

    per_req_cost = (in_samples / 1_000_000.0) * eff_in_rate + (out_samples / 1_000_000.0) * eff_out_rate

    in_p50, in_p95, in_p99 = np.percentile(in_samples, [50, 95, 99])
    c_p50, c_p95, c_p99 = np.percentile(per_req_cost, [50, 95, 99])

    return TokenDistributionStats(
        sample_size=sample_size,
        input_tokens_p50=round(float(in_p50), 1),
        input_tokens_p95=round(float(in_p95), 1),
        input_tokens_p99=round(float(in_p99), 1),
        cost_per_req_p50_usd=round(float(c_p50), 6),
        cost_per_req_p95_usd=round(float(c_p95), 6),
        cost_per_req_p99_usd=round(float(c_p99), 6),
        projected_p95_monthly_llm_usd=round(float(c_p95) * billed_reqs, 2),
    )


def run_sensitivity_grid(
    base_profile: WorkloadProfile,
    *,
    request_volumes: tuple[int, ...] = (50_000, 150_000, 250_000),
    cache_hit_rates: tuple[float, ...] = (0.0, 0.50, 0.80),
) -> list[SensitivityPoint]:
    """Generate a deterministic volume x prompt-cache sensitivity matrix using NumPy-backed ratios."""
    points: list[SensitivityPoint] = []
    for vol in request_volumes:
        for hit_rate in cache_hit_rates:
            write_frac = min(base_profile.prompt_cache_write_fraction, max(0.0, 1.0 - hit_rate))
            variant = base_profile.model_copy(
                update={
                    "monthly_requests": vol,
                    "prompt_cache_hit_rate": hit_rate,
                    "prompt_cache_write_fraction": write_frac,
                }
            )
            tco = calculate_monthly_tco(variant)
            denom = max(tco.total_monthly_tco_usd, 1e-9)
            llm_share = float(np.round((tco.llm_total_cost_usd / denom) * 100.0, 1))
            infra_share = float(np.round((tco.infra_total_cost_usd / denom) * 100.0, 1))
            points.append(
                SensitivityPoint(
                    monthly_requests=vol,
                    prompt_cache_hit_rate=hit_rate,
                    total_monthly_tco_usd=tco.total_monthly_tco_usd,
                    llm_share_pct=llm_share,
                    infra_share_pct=infra_share,
                )
            )
    return points


def evaluate_tenant_spend_cap(
    policy: TenantBudgetPolicy,
    current_spend_usd: float,
    estimated_request_cost_usd: float = 0.0,
) -> SpendCapDecision:
    """Enforce progressive tenant budget circuit-breakers: OK -> SOFT_ALERT (80%) -> DEGRADE (90%) -> HARD_CAP_BLOCK (100%)."""
    if current_spend_usd < 0.0 or estimated_request_cost_usd < 0.0:
        raise ValueError("Spend amounts must be non-negative.")

    projected = current_spend_usd + estimated_request_cost_usd
    ratio = projected / policy.monthly_budget_usd
    util_pct = round(ratio * 100.0, 2)

    if ratio >= policy.hard_cap_ratio:
        return SpendCapDecision(
            tenant_id=policy.tenant_id,
            current_spend_usd=round(current_spend_usd, 4),
            projected_spend_usd=round(projected, 4),
            monthly_budget_usd=policy.monthly_budget_usd,
            utilization_pct=util_pct,
            state="HARD_CAP_BLOCK",
            allow_request=False,
            http_status=429,
            routed_model=None,
            action="Block paid inference immediately; return HTTP 429 with Retry-After and require FinOps approval.",
            alert_channel="pagerduty_finops_sev2",
        )
    if ratio >= policy.degrade_ratio:
        return SpendCapDecision(
            tenant_id=policy.tenant_id,
            current_spend_usd=round(current_spend_usd, 4),
            projected_spend_usd=round(projected, 4),
            monthly_budget_usd=policy.monthly_budget_usd,
            utilization_pct=util_pct,
            state="DEGRADE_TO_FAST_MODEL",
            allow_request=True,
            http_status=200,
            routed_model=policy.fallback_fast_model,
            action="Force-route all non-critical traffic to fast mini tier and cap max_output_tokens.",
            alert_channel="slack_ai_ops_high",
        )
    if ratio >= policy.soft_alert_ratio:
        return SpendCapDecision(
            tenant_id=policy.tenant_id,
            current_spend_usd=round(current_spend_usd, 4),
            projected_spend_usd=round(projected, 4),
            monthly_budget_usd=policy.monthly_budget_usd,
            utilization_pct=util_pct,
            state="SOFT_ALERT",
            allow_request=True,
            http_status=200,
            routed_model=policy.primary_model,
            action="Emit 80% budget warning to FinOps and owner; keep primary routing active.",
            alert_channel="slack_finops_alerts",
        )
    return SpendCapDecision(
        tenant_id=policy.tenant_id,
        current_spend_usd=round(current_spend_usd, 4),
        projected_spend_usd=round(projected, 4),
        monthly_budget_usd=policy.monthly_budget_usd,
        utilization_pct=util_pct,
        state="OK",
        allow_request=True,
        http_status=200,
        routed_model=policy.primary_model,
        action="Normal operation within tenant budget envelope.",
        alert_channel="none",
    )


def default_saudi_enterprise_profiles(monthly_requests: int = 50_000) -> tuple[WorkloadProfile, WorkloadProfile]:
    """Build the canonical Saudi Enterprise RAG Assistant Baseline vs Governed Optimized profiles."""
    baseline = WorkloadProfile(
        scenario_name="baseline_unoptimized_all_pro",
        monthly_requests=monthly_requests,
        avg_input_tokens=2_400,
        avg_output_tokens=350,
        semantic_cache_hit_rate=0.0,
        fast_tier_share=0.0,
        batch_api_share=0.0,
        prompt_cache_hit_rate=0.0,
        cached_prefix_fraction=0.60,
        prompt_cache_write_fraction=0.0,
        reasoning_effort="medium",
        vector_infra=VectorInfraProfile(
            vector_db_base_monthly_usd=65.0,
            stored_vectors_millions=0.5,
            vector_storage_per_1m_monthly_usd=40.0,
            embedding_per_1m_tokens_usd=0.02,
            avg_query_embed_tokens=64,
            monthly_ingestion_tokens=5_000_000,
            reranker_enabled=True,
            reranker_per_1k_searches_usd=2.00,
        ),
    )

    optimized = WorkloadProfile(
        scenario_name="optimized_governed_finops",
        monthly_requests=monthly_requests,
        avg_input_tokens=1_400,
        avg_output_tokens=350,
        semantic_cache_hit_rate=0.30,
        fast_tier_share=0.70,
        batch_api_share=0.25,
        prompt_cache_hit_rate=0.75,
        cached_prefix_fraction=0.60,
        prompt_cache_write_fraction=0.05,
        reasoning_effort="low",
        vector_infra=VectorInfraProfile(
            vector_db_base_monthly_usd=65.0,
            stored_vectors_millions=0.5,
            vector_storage_per_1m_monthly_usd=40.0,
            embedding_per_1m_tokens_usd=0.02,
            avg_query_embed_tokens=64,
            monthly_ingestion_tokens=5_000_000,
            reranker_enabled=True,
            reranker_per_1k_searches_usd=2.00,
        ),
    )
    return baseline, optimized


def build_finops_audit_report(monthly_requests: int = 50_000) -> FinOpsAuditReport:
    """Execute the full FinOps audit pipeline and emit a deterministic hash-stamped JSON contract."""
    sample_ar = (
        "سياسة حماية البيانات الشخصية السعودية PDPL تلزم بحجب الهوية الوطنية والآيبان قبل إرسال السجلات للمراقبة."
    )
    sample_en = (
        "Saudi PDPL data protection policy mandates scrubbing National ID and IBAN before exporting telemetry logs."
    )
    ar_toks, backend = count_tokens_bilingual(sample_ar)
    en_toks, _ = count_tokens_bilingual(sample_en)
    fertility_ratio = round(ar_toks / max(1, en_toks), 2)

    baseline_prof, optimized_prof = default_saudi_enterprise_profiles(monthly_requests=monthly_requests)
    baseline_tco = calculate_monthly_tco(baseline_prof)
    optimized_tco = calculate_monthly_tco(optimized_prof)

    savings_usd = round(baseline_tco.total_monthly_tco_usd - optimized_tco.total_monthly_tco_usd, 2)
    savings_pct = round((savings_usd / max(baseline_tco.total_monthly_tco_usd, 1e-9)) * 100.0, 1)

    dist = simulate_token_cost_percentiles(optimized_prof)
    grid = run_sensitivity_grid(optimized_prof)

    tenant_policy = TenantBudgetPolicy(
        tenant_id="tenant_riyadh_enterprise",
        monthly_budget_usd=300.0,
    )
    cap_checks = [
        evaluate_tenant_spend_cap(tenant_policy, current_spend_usd=180.0),  # 60% -> OK
        evaluate_tenant_spend_cap(tenant_policy, current_spend_usd=243.0),  # 81% -> SOFT_ALERT
        evaluate_tenant_spend_cap(tenant_policy, current_spend_usd=276.0),  # 92% -> DEGRADE_TO_FAST_MODEL
        evaluate_tenant_spend_cap(tenant_policy, current_spend_usd=301.5),  # 100.5% -> HARD_CAP_BLOCK
    ]

    payload_for_hash: dict[str, Any] = {
        "baseline": baseline_tco.model_dump(),
        "optimized": optimized_tco.model_dump(),
        "sensitivity": [p.model_dump() for p in grid],
        "spend_caps": [c.model_dump() for c in cap_checks],
    }
    digest = hashlib.sha256(
        json.dumps(payload_for_hash, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]

    return FinOpsAuditReport(
        audit_hash=digest,
        tokenizer_backend=backend,
        sample_ar_tokens=ar_toks,
        sample_en_tokens=en_toks,
        ar_to_en_fertility_ratio=fertility_ratio,
        baseline=baseline_tco,
        optimized=optimized_tco,
        tco_savings_usd=savings_usd,
        tco_savings_pct=savings_pct,
        optimized_distribution=dist,
        sensitivity_grid=grid,
        spend_cap_checks=cap_checks,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Station 18 AI FinOps TCO, Prompt Caching, Batch 50%, Reasoning & Spend-Cap Engine"
    )
    parser.add_argument(
        "--requests",
        type=int,
        default=50_000,
        help="Monthly request volume to model (default: 50000).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit deterministic JSON audit report only.",
    )
    args = parser.parse_args(argv)

    report = build_finops_audit_report(monthly_requests=args.requests)
    if args.json:
        print(report.model_dump_json(indent=2))
        return 0

    print(f"=== AI FinOps TCO Audit (hash={report.audit_hash}, tokenizer={report.tokenizer_backend}) ===")
    print(
        f"Bilingual Token Fertility : AR={report.sample_ar_tokens} tok vs EN={report.sample_en_tokens} tok "
        f"({report.ar_to_en_fertility_ratio}x)"
    )
    print(
        f"Baseline Monthly TCO      : ${report.baseline.total_monthly_tco_usd:.2f} "
        f"(LLM=${report.baseline.llm_total_cost_usd:.2f} [reasoning=${report.baseline.llm_reasoning_overhead_cost_usd:.2f}], "
        f"Infra=${report.baseline.infra_total_cost_usd:.2f})"
    )
    print(
        f"Optimized Monthly TCO     : ${report.optimized.total_monthly_tco_usd:.2f} "
        f"(LLM=${report.optimized.llm_total_cost_usd:.2f} [prompt_cache_saved=${report.optimized.prompt_cache_savings_usd:.2f}, "
        f"batch_50pct_saved=${report.optimized.batch_api_savings_usd:.2f}], "
        f"Infra=${report.optimized.infra_total_cost_usd:.2f})"
    )
    print(f"Total Monthly TCO Savings : ${report.tco_savings_usd:.2f} ({report.tco_savings_pct}%)")
    print(
        f"Optimized Token Tail      : p50={report.optimized_distribution.input_tokens_p50} tok, "
        f"p95={report.optimized_distribution.input_tokens_p95} tok, "
        f"p99={report.optimized_distribution.input_tokens_p99} tok"
    )
    print("Tenant Spend-Cap Circuit-Breakers:")
    for chk in report.spend_cap_checks:
        print(
            f"  - {chk.utilization_pct:6.2f}% -> {chk.state:<22} | allow={str(chk.allow_request):<5} "
            f"| http={chk.http_status} | model={chk.routed_model}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
