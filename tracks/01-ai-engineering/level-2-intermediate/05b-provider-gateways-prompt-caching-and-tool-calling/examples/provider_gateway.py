#!/usr/bin/env python3
"""Station 05b: Unified Multi-Provider Gateway, Deterministic Prompt Caching,
Reasoning-Effort Budget Routing, and Strict Single-Turn Typed Tool Calling.

Architectural Boundary:
- This module covers **single-turn typed tool calling** (1 gateway call -> strict Pydantic v2
  schema validation -> deterministic read-only tool execution -> typed `ToolCallResult` envelope).
- Multi-step autonomous agent loops, memory persistence, MCP server orchestration, and write/approval
  workflows are deliberately deferred to **Track 05 (Agentic AI)**.

Dual-Mode Contract:
- `MODE=LIVE_API`: Resolves `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` via Google Colab Secrets
  (`google.colab.userdata`) or environment variables and executes real `httpx.AsyncClient` requests
  against `POST /v1/responses` (OpenAI) and `POST /v1/messages` (Anthropic).
- `MODE=OFFLINE_VCR_CASSETTE`: Mounts an isolated `respx.MockRouter` recorded HTTP cassette
  (`examples/fixtures/recorded_gateway_cassette.json`) for deterministic CI and zero-cost Colab labs.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import httpx
import respx
import tiktoken
from pydantic import BaseModel, ConfigDict, Field, ValidationError, computed_field, model_validator
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential_jitter

OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
ANTHROPIC_MESSAGES_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_API_VERSION = "2023-06-01"
DEFAULT_CASSETTE_PATH = Path(__file__).resolve().parent / "fixtures" / "recorded_gateway_cassette.json"

ProviderName = Literal["openai", "anthropic"]
ReasoningEffort = Literal["low", "medium", "high"]
TaskComplexity = Literal["simple_lookup", "structured_analysis", "deep_synthesis"]
RuntimeMode = Literal["LIVE_API", "OFFLINE_VCR_CASSETTE"]

TRANSIENT_HTTP_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
PERMANENT_CLIENT_STATUSES = frozenset({400, 401, 403, 404, 422})

# Pricing in USD per 1M tokens: (base_input, cache_write_mult, cache_read_mult, output)
PROVIDER_PRICING: dict[str, tuple[float, float, float, float]] = {
    "gpt-4.1-mini": (0.40, 1.00, 0.25, 1.60),
    "gpt-4.1": (2.00, 1.00, 0.25, 8.00),
    "o4-mini": (1.10, 1.00, 0.25, 4.40),
    "claude-3-5-haiku-20241022": (0.80, 1.25, 0.10, 4.00),
    "claude-sonnet-4-20250514": (3.00, 1.25, 0.10, 15.00),
}

# Patterns that bust provider KV prompt caches when accidentally placed inside system prompts
VOLATILE_PREFIX_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("iso_timestamp", re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}")),
    ("uuid_v4", re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)),
    ("request_or_session_id", re.compile(r"\b(?:request_id|session_id|trace_id)\s*[:=]\s*\S+", re.I)),
)


# ---------------------------------------------------------------------------
# Dual-Mode Credential Resolution & Safe Offline tiktoken Loader
# ---------------------------------------------------------------------------


def resolve_api_key(secret_name: str = "OPENAI_API_KEY") -> str | None:
    """Resolve provider credentials from Google Colab Secrets (`userdata`) first, then env vars."""
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        val = userdata.get(secret_name)
        if val:
            return str(val).strip()
    except Exception:
        pass
    env_val = os.getenv(secret_name)
    return env_val.strip() if env_val else None


def build_runtime_mode_banner(*, force_offline: bool = False) -> str:
    """Return an explicit runtime banner separating Live Provider APIs from Offline VCR Cassettes."""
    oai = None if force_offline else resolve_api_key("OPENAI_API_KEY")
    ant = None if force_offline else resolve_api_key("ANTHROPIC_API_KEY")
    if oai or ant:
        live_providers = [name for name, key in (("openai", oai), ("anthropic", ant)) if key]
        return (
            f"MODE=LIVE_API (providers={','.join(live_providers)} resolved via Colab Secrets / env; "
            "live httpx requests enabled)"
        )
    return (
        "MODE=OFFLINE_VCR_CASSETTE (recorded OpenAI Responses + Anthropic Messages JSON cassette "
        "mounted via respx — NOT a live remote LLM; set OPENAI_API_KEY or ANTHROPIC_API_KEY for Live API)"
    )


def _build_airgapped_byte_bpe_fallback(encoding_name: str) -> tiktoken.Encoding:
    """Deterministic byte-level tiktoken.Encoding fallback ONLY when BPE vocab cache is offline."""
    return tiktoken.Encoding(
        name=f"{encoding_name}_offline_byte_bpe",
        pat_str=r".",
        mergeable_ranks={bytes([i]): i for i in range(256)},
        special_tokens={"<|endoftext|>": 256},
    )


@lru_cache(maxsize=4)
def load_tiktoken_encoding(encoding_name: str = "o200k_base") -> tiktoken.Encoding:
    """Load real `o200k_base` tiktoken BPE vocabulary with safe offline fallback."""
    try:
        return tiktoken.get_encoding(encoding_name)
    except Exception:
        return _build_airgapped_byte_bpe_fallback(encoding_name)


def count_tokens(text: str, encoding_name: str = "o200k_base") -> int:
    """Count BPE tokens using `tiktoken`."""
    if not text:
        return 0
    return len(load_tiktoken_encoding(encoding_name).encode(text))


def load_gateway_cassette(cassette_path: Path | None = None) -> dict[str, Any]:
    """Load recorded dual-provider HTTP cassette fixture."""
    target = cassette_path or DEFAULT_CASSETTE_PATH
    return json.loads(target.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Strict Pydantic v2 Contracts (`extra="forbid"`)
# ---------------------------------------------------------------------------


class GatewayHTTPError(RuntimeError):
    """Structured upstream provider HTTP failure carrying status code and retryability."""

    def __init__(self, provider: ProviderName, status_code: int, message: str) -> None:
        super().__init__(f"[{provider} HTTP {status_code}] {message}")
        self.provider = provider
        self.status_code = status_code
        self.message = message

    @property
    def is_transient(self) -> bool:
        return self.status_code in TRANSIENT_HTTP_STATUSES


class BudgetGuardrailExceededError(ValueError):
    """Raised when no reasoning tier fits within the caller's hard cost or token guardrails."""


class StablePromptPrefix(BaseModel):
    """Canonical cache-friendly prompt layout placing ALL immutable blocks strictly before volatile turns."""

    model_config = ConfigDict(extra="forbid")

    system_prompt: str = Field(..., min_length=1)
    sorted_tool_schemas: list[dict[str, Any]] = Field(default_factory=list)
    static_context: str = ""
    canonical_prefix_text: str = Field(..., min_length=1)
    prefix_sha256: str = Field(..., min_length=64, max_length=64)
    prefix_tokens: int = Field(..., ge=1)
    volatile_user_turn: str = Field(..., min_length=1)
    volatile_tokens: int = Field(..., ge=1)
    cache_hazards: list[str] = Field(default_factory=list)

    @computed_field
    @property
    def cacheable_prefix_ratio(self) -> float:
        total = self.prefix_tokens + self.volatile_tokens
        return round(self.prefix_tokens / total, 4) if total > 0 else 0.0


class NormalizedUsage(BaseModel):
    """Canonical token accounting normalized across OpenAI (inclusive) and Anthropic (additive)."""

    model_config = ConfigDict(extra="forbid")

    provider: ProviderName
    model: str = Field(..., min_length=1)
    uncached_input_tokens: int = Field(..., ge=0)
    cache_creation_input_tokens: int = Field(default=0, ge=0)
    cache_read_input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(..., ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)

    @computed_field
    @property
    def total_input_tokens(self) -> int:
        return self.uncached_input_tokens + self.cache_creation_input_tokens + self.cache_read_input_tokens

    @computed_field
    @property
    def cache_hit_ratio(self) -> float:
        total = self.total_input_tokens
        return round(self.cache_read_input_tokens / total, 4) if total > 0 else 0.0


class PromptCacheSavings(BaseModel):
    """Exact USD cost breakdown comparing prompt caching vs an uncached baseline."""

    model_config = ConfigDict(extra="forbid")

    provider: ProviderName
    model: str
    uncached_input_cost_usd: float = Field(..., ge=0.0)
    cache_write_cost_usd: float = Field(..., ge=0.0)
    cache_read_cost_usd: float = Field(..., ge=0.0)
    output_cost_usd: float = Field(..., ge=0.0)
    total_cost_usd: float = Field(..., ge=0.0)
    baseline_without_cache_usd: float = Field(..., ge=0.0)
    savings_usd: float
    savings_pct: float


class ReasoningRoutePlan(BaseModel):
    """Selected reasoning effort tier, model, token budgets, and wire parameters for a provider."""

    model_config = ConfigDict(extra="forbid")

    provider: ProviderName
    model: str = Field(..., min_length=1)
    requested_complexity: TaskComplexity
    selected_effort: ReasoningEffort
    downgraded: bool = False
    downgrade_reason: str | None = None
    max_output_tokens: int = Field(..., ge=64)
    reasoning_budget_tokens: int = Field(..., ge=0)
    estimated_worst_case_cost_usd: float = Field(..., ge=0.0)
    estimated_p95_latency_ms: int = Field(..., gt=0)
    provider_reasoning_param: dict[str, Any]

    @model_validator(mode="after")
    def _ensure_visible_output_headroom(self) -> ReasoningRoutePlan:
        if self.max_output_tokens <= self.reasoning_budget_tokens:
            raise ValueError("max_output_tokens must strictly exceed reasoning_budget_tokens.")
        return self


class EmittedToolCall(BaseModel):
    """Provider-normalized single-turn tool invocation emitted by the LLM."""

    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    raw_arguments: str | dict[str, Any]


class ToolCallResult(BaseModel):
    """Typed single-turn tool execution or safe-rejection envelope."""

    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(..., min_length=1)
    tool_name: str = Field(..., min_length=1)
    status: Literal["executed", "rejected_unknown_tool", "rejected_invalid_args"]
    output: dict[str, Any] | None = None
    error_code: str | None = None
    error_message: str | None = None
    latency_ms: float = Field(..., ge=0.0)


class GatewayRequest(BaseModel):
    """Canonical provider-agnostic request accepted by `ProviderGateway`."""

    model_config = ConfigDict(extra="forbid")

    system_prompt: str = Field(..., min_length=1)
    user_message: str = Field(..., min_length=1)
    static_context: str = ""
    request_metadata: dict[str, str] = Field(default_factory=dict)
    primary_provider: ProviderName = "openai"
    model: str | None = None
    complexity: TaskComplexity = "structured_analysis"
    max_latency_ms: int = Field(default=6000, gt=0)
    max_cost_usd: float = Field(default=0.05, gt=0.0)
    max_total_tokens: int = Field(default=32000, ge=256)
    enable_tools: bool = False
    enable_failover: bool = True
    cassette_scenario: str = "warm_prefix"


class GatewayResponse(BaseModel):
    """Canonical normalized response returned by `ProviderGateway` across OpenAI & Anthropic."""

    model_config = ConfigDict(extra="forbid")

    response_id: str = Field(..., min_length=1)
    provider_used: ProviderName
    model_used: str = Field(..., min_length=1)
    mode: RuntimeMode
    output_text: str = ""
    reasoning_plan: ReasoningRoutePlan
    prefix_sha256: str = Field(..., min_length=64, max_length=64)
    prefix_cache_hazards: list[str] = Field(default_factory=list)
    usage: NormalizedUsage
    cache_savings: PromptCacheSavings
    tool_calls: list[EmittedToolCall] = Field(default_factory=list)
    tool_results: list[ToolCallResult] = Field(default_factory=list)
    attempts_on_primary: int = Field(..., ge=1)
    failover_used: bool = False
    attempted_providers: list[ProviderName]


# ---------------------------------------------------------------------------
# Pillar 1: Deterministic Prompt Prefix Caching & USD Savings Math
# ---------------------------------------------------------------------------


def detect_prefix_cache_hazards(system_prompt: str, static_context: str = "") -> list[str]:
    """Scan immutable prefix blocks for volatile values (timestamps, UUIDs, request IDs) that bust KV cache."""
    combined = f"{system_prompt}\n{static_context}"
    hazards: list[str] = []
    for label, pattern in VOLATILE_PREFIX_PATTERNS:
        if pattern.search(combined):
            hazards.append(label)
    return hazards


def build_stable_prompt_prefix(
    *,
    system_prompt: str,
    user_message: str,
    static_context: str = "",
    tool_schemas: list[dict[str, Any]] | None = None,
    request_metadata: dict[str, str] | None = None,
) -> StablePromptPrefix:
    """Enforce deterministic cache prefix ordering: system -> sorted tools -> static context -> volatile turn."""
    normalized_tools = sorted(
        list(tool_schemas or []),
        key=lambda t: str(t.get("name", "")),
    )
    canonical_tools_json = json.dumps(normalized_tools, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    prefix_sections = [
        f"[SYSTEM]\n{system_prompt.strip()}",
        f"[TOOLS]\n{canonical_tools_json}",
    ]
    if static_context.strip():
        prefix_sections.append(f"[STATIC_CONTEXT]\n{static_context.strip()}")
    canonical_prefix = "\n\n".join(prefix_sections)
    prefix_sha = hashlib.sha256(canonical_prefix.encode("utf-8")).hexdigest()

    # Volatile metadata (timestamps, session IDs, current date) MUST live inside the trailing user turn.
    meta_suffix = ""
    if request_metadata:
        meta_pairs = ", ".join(f"{k}={v}" for k, v in sorted(request_metadata.items()))
        meta_suffix = f"\n[REQUEST_META] {meta_pairs}"
    volatile_turn = f"{user_message.strip()}{meta_suffix}"

    return StablePromptPrefix(
        system_prompt=system_prompt.strip(),
        sorted_tool_schemas=normalized_tools,
        static_context=static_context.strip(),
        canonical_prefix_text=canonical_prefix,
        prefix_sha256=prefix_sha,
        prefix_tokens=max(1, count_tokens(canonical_prefix)),
        volatile_user_turn=volatile_turn,
        volatile_tokens=max(1, count_tokens(volatile_turn)),
        cache_hazards=detect_prefix_cache_hazards(system_prompt, static_context),
    )


def compute_cache_cost_breakdown(usage: NormalizedUsage) -> PromptCacheSavings:
    """Compute exact USD cost with prompt caching vs an uncached baseline."""
    if usage.model not in PROVIDER_PRICING:
        raise KeyError(f"Unknown model pricing for {usage.model!r}")
    base_in, write_mult, read_mult, out_rate = PROVIDER_PRICING[usage.model]
    per_tok = 1_000_000.0

    uncached_cost = (usage.uncached_input_tokens * base_in) / per_tok
    write_cost = (usage.cache_creation_input_tokens * base_in * write_mult) / per_tok
    read_cost = (usage.cache_read_input_tokens * base_in * read_mult) / per_tok
    output_cost = (usage.output_tokens * out_rate) / per_tok

    total_cost = uncached_cost + write_cost + read_cost + output_cost
    baseline_cost = (usage.total_input_tokens * base_in) / per_tok + output_cost
    savings = baseline_cost - total_cost
    savings_pct = (savings / baseline_cost * 100.0) if baseline_cost > 0 else 0.0

    return PromptCacheSavings(
        provider=usage.provider,
        model=usage.model,
        uncached_input_cost_usd=round(uncached_cost, 6),
        cache_write_cost_usd=round(write_cost, 6),
        cache_read_cost_usd=round(read_cost, 6),
        output_cost_usd=round(output_cost, 6),
        total_cost_usd=round(total_cost, 6),
        baseline_without_cache_usd=round(baseline_cost, 6),
        savings_usd=round(savings, 6),
        savings_pct=round(savings_pct, 2),
    )


def compute_cache_breakeven_calls(*, write_multiplier: float = 1.25, read_multiplier: float = 0.10) -> int:
    """Return minimum calls N* inside the cache TTL window where caching beats uncached baseline."""
    if read_multiplier >= 1.0:
        raise ValueError("read_multiplier must be < 1.0 to realize savings.")
    if write_multiplier <= 1.0:
        return 2
    # Solve: write_mult + (N - 1) * read_mult < N  =>  N > (write_mult - read_mult) / (1 - read_mult)
    exact_threshold = (write_multiplier - read_multiplier) / (1.0 - read_multiplier)
    return int(math.floor(exact_threshold)) + 1


# ---------------------------------------------------------------------------
# Pillar 2: Reasoning-Effort Budget Router (`low` / `medium` / `high`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _TierProfile:
    effort: ReasoningEffort
    openai_model: str
    anthropic_model: str
    max_output_tokens: int
    reasoning_budget_tokens: int
    estimated_p95_latency_ms: int


REASONING_TIERS: dict[ReasoningEffort, _TierProfile] = {
    "low": _TierProfile(
        effort="low",
        openai_model="gpt-4.1-mini",
        anthropic_model="claude-3-5-haiku-20241022",
        max_output_tokens=768,
        reasoning_budget_tokens=256,
        estimated_p95_latency_ms=1400,
    ),
    "medium": _TierProfile(
        effort="medium",
        openai_model="o4-mini",
        anthropic_model="claude-sonnet-4-20250514",
        max_output_tokens=2048,
        reasoning_budget_tokens=1024,
        estimated_p95_latency_ms=3600,
    ),
    "high": _TierProfile(
        effort="high",
        openai_model="o4-mini",
        anthropic_model="claude-sonnet-4-20250514",
        max_output_tokens=4096,
        reasoning_budget_tokens=2560,
        estimated_p95_latency_ms=8500,
    ),
}

COMPLEXITY_DEFAULT_EFFORT: dict[TaskComplexity, ReasoningEffort] = {
    "simple_lookup": "low",
    "structured_analysis": "medium",
    "deep_synthesis": "high",
}

EFFORT_FALLBACK_ORDER: dict[ReasoningEffort, tuple[ReasoningEffort, ...]] = {
    "high": ("high", "medium", "low"),
    "medium": ("medium", "low"),
    "low": ("low",),
}


def route_reasoning_budget(
    *,
    provider: ProviderName,
    complexity: TaskComplexity,
    estimated_input_tokens: int,
    max_latency_ms: int,
    max_cost_usd: float,
    max_total_tokens: int,
    model_override: str | None = None,
) -> ReasoningRoutePlan:
    """Select `low` / `medium` / `high` reasoning effort honoring latency, token, and USD guardrails."""
    desired_effort = COMPLEXITY_DEFAULT_EFFORT[complexity]
    rejection_reasons: list[str] = []

    for candidate_effort in EFFORT_FALLBACK_ORDER[desired_effort]:
        profile = REASONING_TIERS[candidate_effort]
        model = model_override or (profile.openai_model if provider == "openai" else profile.anthropic_model)
        if model not in PROVIDER_PRICING:
            raise BudgetGuardrailExceededError(f"Unsupported model {model!r} in pricing table.")
        base_in, _, _, out_rate = PROVIDER_PRICING[model]
        total_toks = estimated_input_tokens + profile.max_output_tokens
        worst_case_cost = (estimated_input_tokens * base_in + profile.max_output_tokens * out_rate) / 1_000_000.0

        reasons_here: list[str] = []
        if profile.estimated_p95_latency_ms > max_latency_ms:
            reasons_here.append(
                f"p95 {profile.estimated_p95_latency_ms}ms > SLA {max_latency_ms}ms"
            )
        if worst_case_cost > max_cost_usd:
            reasons_here.append(f"worst-case ${worst_case_cost:.5f} > cap ${max_cost_usd:.5f}")
        if total_toks > max_total_tokens:
            reasons_here.append(f"total tokens {total_toks} > cap {max_total_tokens}")

        if reasons_here:
            rejection_reasons.append(f"{candidate_effort}: " + "; ".join(reasons_here))
            continue

        if provider == "openai":
            wire_param: dict[str, Any] = {"reasoning": {"effort": candidate_effort}}
        else:
            wire_param = {"thinking": {"type": "enabled", "budget_tokens": profile.reasoning_budget_tokens}}

        downgraded = candidate_effort != desired_effort
        return ReasoningRoutePlan(
            provider=provider,
            model=model,
            requested_complexity=complexity,
            selected_effort=candidate_effort,
            downgraded=downgraded,
            downgrade_reason="; ".join(rejection_reasons) if downgraded else None,
            max_output_tokens=profile.max_output_tokens,
            reasoning_budget_tokens=profile.reasoning_budget_tokens,
            estimated_worst_case_cost_usd=round(worst_case_cost, 6),
            estimated_p95_latency_ms=profile.estimated_p95_latency_ms,
            provider_reasoning_param=wire_param,
        )

    raise BudgetGuardrailExceededError(
        f"Hard guardrails rejected all reasoning tiers for {provider}: " + " | ".join(rejection_reasons)
    )


# ---------------------------------------------------------------------------
# Pillar 3: Strict Single-Turn Typed Tool / Function Calling (`extra="forbid"`)
# ---------------------------------------------------------------------------


class PolicyLookupArgs(BaseModel):
    """Strict argument schema for deterministic read-only policy lookup."""

    model_config = ConfigDict(extra="forbid")

    policy_code: Literal["PDPL-01", "SLA-02", "CACHE-03"]
    locale: Literal["ar", "en"] = "ar"


class TokenCostEstimatorArgs(BaseModel):
    """Strict argument schema for deterministic USD token-cost estimation."""

    model_config = ConfigDict(extra="forbid")

    model: Literal[
        "gpt-4.1-mini",
        "gpt-4.1",
        "o4-mini",
        "claude-3-5-haiku-20241022",
        "claude-sonnet-4-20250514",
    ]
    input_tokens: int = Field(..., ge=0, le=10_000_000)
    cached_tokens: int = Field(default=0, ge=0, le=10_000_000)
    output_tokens: int = Field(..., ge=0, le=2_000_000)

    @model_validator(mode="after")
    def _validate_cached_subset(self) -> TokenCostEstimatorArgs:
        if self.cached_tokens > self.input_tokens:
            raise ValueError("cached_tokens cannot exceed input_tokens.")
        return self


class OrderStatusArgs(BaseModel):
    """Strict argument schema for read-only order status lookup."""

    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(..., pattern=r"^ORD-\d{4}$")


def _enforce_openai_strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Normalize a Pydantic JSON Schema for OpenAI `strict: true` tool calling.

    OpenAI Responses API strict mode requires `additionalProperties: false`, every key in
    `properties` listed in `required`, and no `default` keywords on strict property nodes.
    """
    strict_copy: dict[str, Any] = json.loads(json.dumps(schema))

    def _visit(node: Any) -> None:
        if not isinstance(node, dict):
            return
        if node.get("type") == "object" or "properties" in node:
            node["additionalProperties"] = False
            props = node.get("properties")
            if isinstance(props, dict):
                node["required"] = list(props.keys())
                for prop_schema in props.values():
                    if isinstance(prop_schema, dict):
                        prop_schema.pop("default", None)
                        _visit(prop_schema)
        for defs_key in ("$defs", "definitions"):
            defs = node.get(defs_key)
            if isinstance(defs, dict):
                for sub in defs.values():
                    _visit(sub)
        if isinstance(node.get("items"), dict):
            _visit(node["items"])
        for comb_key in ("anyOf", "oneOf", "allOf"):
            comb = node.get(comb_key)
            if isinstance(comb, list):
                for sub in comb:
                    _visit(sub)

    _visit(strict_copy)
    return strict_copy


@dataclass(frozen=True)
class RegisteredTool:
    """Single deterministic read-only tool entry bound to a strict Pydantic v2 argument schema."""

    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[BaseModel], dict[str, Any]]

    def canonical_json_schema(self) -> dict[str, Any]:
        schema = self.args_model.model_json_schema()
        schema.setdefault("additionalProperties", False)
        return schema

    def openai_strict_json_schema(self) -> dict[str, Any]:
        return _enforce_openai_strict_schema(self.canonical_json_schema())

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": self.openai_strict_json_schema(),
            "strict": True,
        }

    def to_anthropic_tool(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.canonical_json_schema(),
        }


class TypedToolRegistry:
    """Deterministic registry exporting sorted JSON schemas and safely executing read-only single-turn tools."""

    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    def register(
        self,
        *,
        name: str,
        description: str,
        args_model: type[BaseModel],
        handler: Callable[[Any], dict[str, Any]],
    ) -> None:
        self._tools[name] = RegisteredTool(
            name=name,
            description=description,
            args_model=args_model,
            handler=handler,
        )

    def sorted_names(self) -> list[str]:
        return sorted(self._tools.keys())

    def export_schemas(self, provider: ProviderName) -> list[dict[str, Any]]:
        """Export deterministically sorted tool schemas (stable ordering preserves prompt cache prefix!)."""
        ordered = [self._tools[name] for name in self.sorted_names()]
        if provider == "openai":
            return [t.to_openai_tool() for t in ordered]
        return [t.to_anthropic_tool() for t in ordered]

    def execute_single_turn(self, emitted: EmittedToolCall) -> ToolCallResult:
        """Strictly validate emitted JSON against registered Pydantic v2 schema before executing read-only handler."""
        t0 = time.perf_counter()
        tool = self._tools.get(emitted.name)
        if tool is None:
            return ToolCallResult(
                call_id=emitted.call_id,
                tool_name=emitted.name,
                status="rejected_unknown_tool",
                output=None,
                error_code="UNKNOWN_TOOL",
                error_message=f"Tool {emitted.name!r} is not registered in the read-only gateway whitelist.",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        if isinstance(emitted.raw_arguments, str):
            try:
                parsed_dict = json.loads(emitted.raw_arguments)
            except json.JSONDecodeError as exc:
                return ToolCallResult(
                    call_id=emitted.call_id,
                    tool_name=emitted.name,
                    status="rejected_invalid_args",
                    output=None,
                    error_code="MALFORMED_TOOL_JSON",
                    error_message=f"Tool arguments are not valid JSON: {exc.msg}",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                )
        else:
            parsed_dict = emitted.raw_arguments

        if not isinstance(parsed_dict, dict):
            return ToolCallResult(
                call_id=emitted.call_id,
                tool_name=emitted.name,
                status="rejected_invalid_args",
                output=None,
                error_code="INVALID_TOOL_ARGS",
                error_message="Tool arguments must decode to a JSON object.",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        try:
            validated_args = tool.args_model.model_validate(parsed_dict)
        except ValidationError as exc:
            return ToolCallResult(
                call_id=emitted.call_id,
                tool_name=emitted.name,
                status="rejected_invalid_args",
                output=None,
                error_code="INVALID_TOOL_ARGS",
                error_message=f"Strict Pydantic validation failed ({exc.error_count()} error(s)).",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        result_payload = tool.handler(validated_args)
        return ToolCallResult(
            call_id=emitted.call_id,
            tool_name=emitted.name,
            status="executed",
            output=result_payload,
            error_code=None,
            error_message=None,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )


def build_default_tool_registry() -> TypedToolRegistry:
    """Build deterministic read-only tool registry for SDC AI Engineering gateway exercises."""
    policies: dict[str, dict[str, str]] = {
        "PDPL-01": {
            "ar": "يُمنع تخزين البيانات الشخصية الحساسة في سجلات الموجهات دون تنقيح مسبق وفق نظام حماية البيانات الشخصية (PDPL).",
            "en": "Sensitive PII must be redacted before prompt logging under the Saudi Personal Data Protection Law (PDPL).",
        },
        "SLA-02": {
            "ar": "الحد المستهدف لزمن الاستجابة p95 للاستعلامات البسيطة هو 1500ms مع تحويل تلقائي للمزوّد الاحتياطي عند فشل 503.",
            "en": "Simple lookup p95 latency target is 1500ms with automatic secondary provider failover on 503.",
        },
        "CACHE-03": {
            "ar": "يجب وضع تعليمات النظام ومخططات الأدوات المرتبة والسياق الثابت في بداية الموجه قبل بيانات الجلسة المتغيرة.",
            "en": "System instructions, sorted tool schemas, and static context must precede volatile user metadata.",
        },
    }
    orders: dict[str, dict[str, str]] = {
        "ORD-1001": {"status": "shipped", "city": "Riyadh", "eta_days": "1"},
        "ORD-1002": {"status": "processing", "city": "Jeddah", "eta_days": "3"},
    }

    def _lookup_policy(args: PolicyLookupArgs) -> dict[str, Any]:
        return {
            "policy_code": args.policy_code,
            "locale": args.locale,
            "summary": policies[args.policy_code][args.locale],
        }

    def _estimate_token_cost(args: TokenCostEstimatorArgs) -> dict[str, Any]:
        provider: ProviderName = "anthropic" if args.model.startswith("claude") else "openai"
        uncached = args.input_tokens - args.cached_tokens
        usage = NormalizedUsage(
            provider=provider,
            model=args.model,
            uncached_input_tokens=uncached,
            cache_creation_input_tokens=0,
            cache_read_input_tokens=args.cached_tokens,
            output_tokens=args.output_tokens,
        )
        breakdown = compute_cache_cost_breakdown(usage)
        return breakdown.model_dump()

    def _check_order_status(args: OrderStatusArgs) -> dict[str, Any]:
        entry = orders.get(args.order_id, {"status": "not_found", "city": "unknown", "eta_days": "0"})
        return {"order_id": args.order_id, **entry}

    registry = TypedToolRegistry()
    registry.register(
        name="lookup_policy",
        description="Read-only lookup of SDC governance, SLA, and caching policy summaries.",
        args_model=PolicyLookupArgs,
        handler=_lookup_policy,
    )
    registry.register(
        name="estimate_token_cost",
        description="Deterministic USD cost calculator comparing cached vs uncached token usage.",
        args_model=TokenCostEstimatorArgs,
        handler=_estimate_token_cost,
    )
    registry.register(
        name="check_order_status",
        description="Read-only order tracking lookup by ORD-XXXX identifier.",
        args_model=OrderStatusArgs,
        handler=_check_order_status,
    )
    return registry


# ---------------------------------------------------------------------------
# Pillar 4: Unified Multi-Provider Gateway + Tenacity Retries & Failover
# ---------------------------------------------------------------------------


class RespxRouterTransport(httpx.AsyncBaseTransport):
    """Isolated `httpx.AsyncBaseTransport` backed by a local `respx.MockRouter`."""

    def __init__(self, router: respx.MockRouter) -> None:
        self.router = router

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return await self.router.async_handler(request)


def build_provider_headers(provider: ProviderName, api_key: str) -> dict[str, str]:
    """Build exact wire-level auth headers for OpenAI Responses API or Anthropic Messages API."""
    if provider == "openai":
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
    return {
        "x-api-key": api_key,
        "anthropic-version": ANTHROPIC_API_VERSION,
        "Content-Type": "application/json",
    }


def build_offline_gateway_router(
    cassette: dict[str, Any],
    *,
    openai_status_sequence: list[int] | None = None,
    anthropic_status_sequence: list[int] | None = None,
) -> respx.MockRouter:
    """Mount OpenAI Responses and Anthropic Messages recorded cassettes with programmable fault sequences."""
    router = respx.MockRouter(assert_all_called=False)
    oai_queue = list(openai_status_sequence or [])
    ant_queue = list(anthropic_status_sequence or [])

    def _next_status(queue: list[int]) -> int:
        return int(queue.pop(0)) if queue else 200

    async def _handle_openai(request: httpx.Request) -> httpx.Response:
        status = _next_status(oai_queue)
        if status != 200:
            return httpx.Response(status_code=status, json={"error": {"message": f"Recorded OpenAI HTTP {status}"}})
        scenario = request.headers.get("x-sdc-cassette-scenario", "warm_prefix")
        entry = cassette["openai"].get(scenario, cassette["openai"]["warm_prefix"])
        return httpx.Response(status_code=int(entry["status_code"]), json=entry["body"])

    async def _handle_anthropic(request: httpx.Request) -> httpx.Response:
        status = _next_status(ant_queue)
        if status != 200:
            return httpx.Response(status_code=status, json={"error": {"message": f"Recorded Anthropic HTTP {status}"}})
        scenario = request.headers.get("x-sdc-cassette-scenario", "warm_prefix")
        entry = cassette["anthropic"].get(scenario, cassette["anthropic"]["warm_prefix"])
        return httpx.Response(status_code=int(entry["status_code"]), json=entry["body"])

    router.post(OPENAI_RESPONSES_URL).mock(side_effect=_handle_openai)
    router.post(ANTHROPIC_MESSAGES_URL).mock(side_effect=_handle_anthropic)
    return router


def normalize_provider_payload(
    provider: ProviderName,
    raw_json: dict[str, Any],
) -> tuple[str, str, str, NormalizedUsage, list[EmittedToolCall]]:
    """Normalize OpenAI Responses API & Anthropic Messages API payloads into canonical gateway models."""
    response_id = str(raw_json.get("id", "unknown_id"))
    model = str(raw_json.get("model", "gpt-4.1-mini"))
    usage_raw = raw_json.get("usage") or {}
    text_parts: list[str] = []
    tool_calls: list[EmittedToolCall] = []

    if provider == "openai":
        for item in raw_json.get("output", []):
            item_type = item.get("type")
            if item_type == "message":
                for block in item.get("content", []):
                    if block.get("type") == "output_text" and block.get("text"):
                        text_parts.append(str(block["text"]))
            elif item_type == "function_call":
                tool_calls.append(
                    EmittedToolCall(
                        call_id=str(item.get("call_id") or item.get("id") or "call_0"),
                        name=str(item.get("name", "")),
                        raw_arguments=item.get("arguments", "{}"),
                    )
                )
        # OpenAI usage.input_tokens is INCLUSIVE of input_tokens_details.cached_tokens
        total_in = int(usage_raw.get("input_tokens", 0))
        cached_in = int((usage_raw.get("input_tokens_details") or {}).get("cached_tokens", 0))
        uncached_in = max(0, total_in - cached_in)
        out_toks = int(usage_raw.get("output_tokens", 0))
        reasoning_toks = int((usage_raw.get("output_tokens_details") or {}).get("reasoning_tokens", 0))
        usage = NormalizedUsage(
            provider="openai",
            model=model,
            uncached_input_tokens=uncached_in,
            cache_creation_input_tokens=0,
            cache_read_input_tokens=cached_in,
            output_tokens=out_toks,
            reasoning_tokens=reasoning_toks,
        )
    else:
        for block in raw_json.get("content", []):
            btype = block.get("type")
            if btype == "text" and block.get("text"):
                text_parts.append(str(block["text"]))
            elif btype == "tool_use":
                tool_calls.append(
                    EmittedToolCall(
                        call_id=str(block.get("id", "toolu_0")),
                        name=str(block.get("name", "")),
                        raw_arguments=block.get("input", {}),
                    )
                )
        # Anthropic usage fields are ADDITIVE: input_tokens + cache_creation + cache_read
        usage = NormalizedUsage(
            provider="anthropic",
            model=model,
            uncached_input_tokens=int(usage_raw.get("input_tokens", 0)),
            cache_creation_input_tokens=int(usage_raw.get("cache_creation_input_tokens", 0)),
            cache_read_input_tokens=int(usage_raw.get("cache_read_input_tokens", 0)),
            output_tokens=int(usage_raw.get("output_tokens", 0)),
            reasoning_tokens=0,
        )

    return response_id, model, "".join(text_parts).strip(), usage, tool_calls


def _is_retryable_gateway_error(exc: BaseException) -> bool:
    """Retry ONLY transient HTTP failures (429/5xx/408) and network errors; NEVER retry 400/401/403/422."""
    if isinstance(exc, GatewayHTTPError):
        return exc.is_transient
    return isinstance(exc, (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError))


class ProviderGateway:
    """Thin production-style multi-provider gateway uniting OpenAI Responses and Anthropic Messages."""

    def __init__(
        self,
        *,
        tool_registry: TypedToolRegistry | None = None,
        force_offline: bool = True,
        cassette_path: Path | None = None,
        openai_status_sequence: list[int] | None = None,
        anthropic_status_sequence: list[int] | None = None,
        max_attempts_per_provider: int = 3,
        backoff_initial_s: float = 0.005,
        backoff_max_s: float = 0.025,
        backoff_jitter_s: float = 0.005,
    ) -> None:
        self.tool_registry = tool_registry or build_default_tool_registry()
        self.force_offline = force_offline
        self.max_attempts_per_provider = max_attempts_per_provider
        self.backoff_initial_s = backoff_initial_s
        self.backoff_max_s = backoff_max_s
        self.backoff_jitter_s = backoff_jitter_s

        self._openai_key = None if force_offline else resolve_api_key("OPENAI_API_KEY")
        self._anthropic_key = None if force_offline else resolve_api_key("ANTHROPIC_API_KEY")
        self.mode: RuntimeMode = "LIVE_API" if (self._openai_key or self._anthropic_key) else "OFFLINE_VCR_CASSETTE"
        self.cassette = load_gateway_cassette(cassette_path)
        self.router: respx.MockRouter | None = None

        if self.mode == "OFFLINE_VCR_CASSETTE":
            self.router = build_offline_gateway_router(
                self.cassette,
                openai_status_sequence=openai_status_sequence,
                anthropic_status_sequence=anthropic_status_sequence,
            )

    def _build_wire_request(
        self,
        provider: ProviderName,
        req: GatewayRequest,
        prefix: StablePromptPrefix,
        plan: ReasoningRoutePlan,
        *,
        cassette_scenario: str,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        if self.mode == "LIVE_API":
            live_key = self._openai_key if provider == "openai" else self._anthropic_key
            if not live_key:
                env_name = "OPENAI_API_KEY" if provider == "openai" else "ANTHROPIC_API_KEY"
                raise RuntimeError(
                    f"{env_name} is required when MODE=LIVE_API targets provider={provider!r}."
                )
            api_key = live_key
        else:
            api_key = f"offline-vcr-{provider}-key"
        headers = build_provider_headers(provider, api_key)
        if self.mode == "OFFLINE_VCR_CASSETTE":
            headers["X-SDC-Cassette-Scenario"] = cassette_scenario

        if provider == "openai":
            body: dict[str, Any] = {
                "model": plan.model,
                "instructions": prefix.system_prompt,
                "input": (
                    f"{prefix.static_context}\n\n{prefix.volatile_user_turn}"
                    if prefix.static_context
                    else prefix.volatile_user_turn
                ),
                "max_output_tokens": plan.max_output_tokens,
            }
            if plan.model.startswith("o"):
                body.update(plan.provider_reasoning_param)
            if req.enable_tools:
                body["tools"] = self.tool_registry.export_schemas("openai")
            return OPENAI_RESPONSES_URL, headers, body

        # Anthropic Messages API uses explicit cache_control breakpoints on immutable system/static blocks
        system_blocks: list[dict[str, Any]] = [
            {"type": "text", "text": prefix.system_prompt, "cache_control": {"type": "ephemeral"}}
        ]
        if prefix.static_context:
            system_blocks.append(
                {"type": "text", "text": prefix.static_context, "cache_control": {"type": "ephemeral"}}
            )
        body = {
            "model": plan.model,
            "max_tokens": plan.max_output_tokens,
            "system": system_blocks,
            "messages": [{"role": "user", "content": prefix.volatile_user_turn}],
        }
        if plan.selected_effort != "low":
            body.update(plan.provider_reasoning_param)
        if req.enable_tools:
            body["tools"] = self.tool_registry.export_schemas("anthropic")
        return ANTHROPIC_MESSAGES_URL, headers, body

    async def _post_with_retries(
        self,
        client: httpx.AsyncClient,
        provider: ProviderName,
        url: str,
        headers: dict[str, str],
        body: dict[str, Any],
    ) -> tuple[dict[str, Any], int]:
        attempts = 0
        retrying = AsyncRetrying(
            stop=stop_after_attempt(self.max_attempts_per_provider),
            wait=wait_exponential_jitter(
                multiplier=self.backoff_initial_s,
                max=self.backoff_max_s,
                jitter=self.backoff_jitter_s,
            ),
            retry=retry_if_exception(_is_retryable_gateway_error),
            reraise=True,
        )
        async for attempt in retrying:
            with attempt:
                attempts = attempt.retry_state.attempt_number
                resp = await client.post(url, headers=headers, json=body)
                if resp.status_code != 200:
                    raise GatewayHTTPError(provider, resp.status_code, resp.text[:240])
                return resp.json(), attempts
        raise RuntimeError("Unreachable retry loop exit.")

    async def invoke(self, req: GatewayRequest) -> GatewayResponse:
        """Execute unified multi-provider call with caching, reasoning routing, retry, failover, and typed tools."""
        secondary: ProviderName = "anthropic" if req.primary_provider == "openai" else "openai"
        provider_chain: list[ProviderName] = [req.primary_provider, secondary] if req.enable_failover else [req.primary_provider]

        # Build canonical stable prefix once (tool schemas sorted deterministically for cache stability)
        canonical_tools = self.tool_registry.export_schemas("openai") if req.enable_tools else []
        prefix = build_stable_prompt_prefix(
            system_prompt=req.system_prompt,
            user_message=req.user_message,
            static_context=req.static_context,
            tool_schemas=canonical_tools,
            request_metadata=req.request_metadata,
        )

        transport = RespxRouterTransport(self.router) if self.router is not None else None
        attempted_providers: list[ProviderName] = []
        primary_attempts = 1
        last_transient_error: GatewayHTTPError | None = None

        async with httpx.AsyncClient(transport=transport, timeout=httpx.Timeout(15.0)) as client:
            for idx, provider in enumerate(provider_chain):
                is_failover = idx > 0
                plan = route_reasoning_budget(
                    provider=provider,
                    complexity=req.complexity,
                    estimated_input_tokens=prefix.prefix_tokens + prefix.volatile_tokens,
                    max_latency_ms=req.max_latency_ms,
                    max_cost_usd=req.max_cost_usd,
                    max_total_tokens=req.max_total_tokens,
                    model_override=req.model if not is_failover else None,
                )
                scenario = "failover_ok" if is_failover else req.cassette_scenario
                url, headers, body = self._build_wire_request(
                    provider, req, prefix, plan, cassette_scenario=scenario
                )
                attempted_providers.append(provider)
                try:
                    raw_json, attempts = await self._post_with_retries(client, provider, url, headers, body)
                    if not is_failover:
                        primary_attempts = attempts
                    response_id, model_used, output_text, usage, tool_calls = normalize_provider_payload(
                        provider, raw_json
                    )
                    cache_savings = compute_cache_cost_breakdown(usage)
                    tool_results = [self.tool_registry.execute_single_turn(tc) for tc in tool_calls]
                    return GatewayResponse(
                        response_id=response_id,
                        provider_used=provider,
                        model_used=model_used,
                        mode=self.mode,
                        output_text=output_text,
                        reasoning_plan=plan,
                        prefix_sha256=prefix.prefix_sha256,
                        prefix_cache_hazards=prefix.cache_hazards,
                        usage=usage,
                        cache_savings=cache_savings,
                        tool_calls=tool_calls,
                        tool_results=tool_results,
                        attempts_on_primary=primary_attempts,
                        failover_used=is_failover,
                        attempted_providers=attempted_providers,
                    )
                except GatewayHTTPError as exc:
                    if not is_failover:
                        primary_attempts = self.max_attempts_per_provider if exc.is_transient else 1
                    # Permanent 400/401/403/422 errors are caller/config bugs -> NEVER retry, NEVER failover
                    if exc.status_code in PERMANENT_CLIENT_STATUSES or not req.enable_failover:
                        raise
                    last_transient_error = exc

        assert last_transient_error is not None
        raise last_transient_error


async def _run_demo() -> int:
    print(build_runtime_mode_banner(force_offline=True))

    system_prompt = "You are an SDC AI Engineering assistant. Follow PDPL-01 and respond concisely."
    static_context = "SDC Policy Manual v2.4: Prompt caching requires identical leading bytes across turns."

    # 1. Deterministic prefix stability vs accidental cache-busting timestamp
    p_turn1 = build_stable_prompt_prefix(
        system_prompt=system_prompt,
        static_context=static_context,
        user_message="What is PDPL-01?",
        request_metadata={"timestamp": "2026-12-19T20:00:01Z"},
    )
    p_turn2 = build_stable_prompt_prefix(
        system_prompt=system_prompt,
        static_context=static_context,
        user_message="How does cache_control work?",
        request_metadata={"timestamp": "2026-12-19T20:01:45Z"},
    )
    p_busted = build_stable_prompt_prefix(
        system_prompt=f"{system_prompt} Current time: 2026-12-19T20:01:45Z",
        static_context=static_context,
        user_message="How does cache_control work?",
    )
    assert p_turn1.prefix_sha256 == p_turn2.prefix_sha256
    assert p_busted.prefix_sha256 != p_turn1.prefix_sha256 and "iso_timestamp" in p_busted.cache_hazards
    print(
        f"[1. Prefix Cache Key] stable_match=True ({p_turn1.prefix_sha256[:12]}...) "
        f"| timestamp_in_system_hazards={p_busted.cache_hazards}"
    )

    # 2. Warm OpenAI vs Anthropic prompt caching savings
    gw = ProviderGateway(force_offline=True)
    oai_warm = await gw.invoke(
        GatewayRequest(
            system_prompt=system_prompt,
            static_context=static_context,
            user_message="Explain OpenAI prompt caching.",
            primary_provider="openai",
            complexity="simple_lookup",
            cassette_scenario="warm_prefix",
        )
    )
    ant_warm = await gw.invoke(
        GatewayRequest(
            system_prompt=system_prompt,
            static_context=static_context,
            user_message="Explain Anthropic prompt caching.",
            primary_provider="anthropic",
            complexity="structured_analysis",
            cassette_scenario="warm_prefix",
        )
    )
    print(
        f"[2. Caching Savings] OpenAI={oai_warm.cache_savings.savings_pct}% (${oai_warm.cache_savings.savings_usd:.6f}) "
        f"| Anthropic={ant_warm.cache_savings.savings_pct}% (${ant_warm.cache_savings.savings_usd:.6f}) "
        f"| Anthropic break-even={compute_cache_breakeven_calls()} calls"
    )

    # 3. Failover from OpenAI 503 outage to Anthropic
    gw_fail = ProviderGateway(
        force_offline=True,
        openai_status_sequence=[503, 503],
        max_attempts_per_provider=2,
    )
    fo_res = await gw_fail.invoke(
        GatewayRequest(
            system_prompt=system_prompt,
            user_message="Trigger automatic failover.",
            primary_provider="openai",
            complexity="structured_analysis",
        )
    )
    print(
        f"[3. Provider Failover] providers={fo_res.attempted_providers} -> used={fo_res.provider_used} "
        f"(failover_used={fo_res.failover_used})"
    )

    # 4. Single-turn strict typed tool calling
    tool_res = await gw.invoke(
        GatewayRequest(
            system_prompt=system_prompt,
            user_message="Look up PDPL-01 in Arabic.",
            primary_provider="openai",
            complexity="simple_lookup",
            enable_tools=True,
            cassette_scenario="tool_call_valid",
        )
    )
    print(
        f"[4. Single-Turn Tool Call] tool={tool_res.tool_results[0].tool_name} "
        f"| status={tool_res.tool_results[0].status} | output={tool_res.tool_results[0].output}"
    )

    print("\nAll Station 05b Gateway, Prompt Caching, Reasoning Routing & Typed Tool Calling checks passed!")
    return 0


def main() -> int:
    return asyncio.run(_run_demo())


if __name__ == "__main__":
    raise SystemExit(main())
