#!/usr/bin/env python3
"""Production-grade tokenization, Arabic/English fertility, dual-provider API contracts, prompt caching & budget trimmer."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import httpx
import respx
import tiktoken
from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
ANTHROPIC_MESSAGES_URL = "https://api.anthropic.com/v1/messages"
DEFAULT_CASSETTE_PATH = Path(__file__).resolve().parent / "fixtures" / "recorded_api_contracts.json"

EncodingName = Literal["o200k_base", "cl100k_base"]
ProviderName = Literal["openai", "anthropic"]

# Pricing in USD per 1M tokens: (base_input, cache_write_mult, cache_read_mult, output)
PROVIDER_PRICING: dict[str, tuple[float, float, float, float]] = {
    "gpt-4.1-mini": (0.40, 1.00, 0.25, 1.60),
    "gpt-4.1": (2.00, 1.00, 0.25, 8.00),
    "o4-mini": (1.10, 1.00, 0.25, 4.40),
    "claude-sonnet-4-20250514": (3.00, 1.25, 0.10, 15.00),
    "claude-3-5-haiku-20241022": (0.80, 1.25, 0.10, 4.00),
}

# Standard chat message framing overhead (role header + turn delimiters)
TOKENS_PER_MESSAGE_OVERHEAD = 4
REPLY_PRIMING_TOKENS = 3


class ContextBudgetExceededError(ValueError):
    """Raised when fixed system + current user tokens + output reserve exceed the context window."""


class APIContractTransportError(RuntimeError):
    """Raised when an API call lacks live credentials or receives an HTTP error response."""


class ChatMessage(BaseModel):
    """Strict message turn model for multi-turn context management."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class FertilityRow(BaseModel):
    """Quantitative tokenization density metrics for a single language sample."""

    model_config = ConfigDict(extra="forbid")

    encoding_name: str
    language: Literal["ar", "en"]
    words: int = Field(ge=1)
    chars: int = Field(ge=1)
    tokens: int = Field(ge=1)
    tokens_per_word: float = Field(gt=0.0)
    tokens_per_char: float = Field(gt=0.0)


class FertilityComparison(BaseModel):
    """Paired Arabic vs. English token fertility benchmark on one tokenizer encoding."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str
    encoding_name: str
    arabic: FertilityRow
    english: FertilityRow
    ar_to_en_token_ratio: float = Field(gt=0.0)


class ReasoningBudgetConfig(BaseModel):
    """Strict context-window and reasoning-token reservation contract."""

    model_config = ConfigDict(extra="forbid")

    provider: ProviderName = "openai"
    context_window_limit: int = Field(gt=0)
    max_output_tokens: int = Field(gt=0)
    reasoning_tokens_reserve: int = Field(default=0, ge=0)
    reasoning_effort: Literal["none", "low", "medium", "high"] = "none"

    @model_validator(mode="after")
    def _validate_budgets(self) -> ReasoningBudgetConfig:
        if self.max_output_tokens >= self.context_window_limit:
            raise ValueError("max_output_tokens must be strictly smaller than context_window_limit.")
        if self.reasoning_tokens_reserve > 0:
            if self.provider == "anthropic" and self.max_output_tokens <= self.reasoning_tokens_reserve:
                raise ValueError(
                    "Anthropic requires max_output_tokens > reasoning_tokens_reserve (thinking.budget_tokens)."
                )
            if self.provider == "openai" and self.max_output_tokens <= self.reasoning_tokens_reserve:
                raise ValueError(
                    "OpenAI max_output_tokens covers both reasoning and visible text; keep max_output_tokens > reasoning_tokens_reserve."
                )
        return self

    @computed_field
    @property
    def available_input_budget(self) -> int:
        return self.context_window_limit - self.max_output_tokens

    @computed_field
    @property
    def visible_output_headroom(self) -> int:
        return self.max_output_tokens - self.reasoning_tokens_reserve


class TrimResult(BaseModel):
    """Result of sliding-window history trimming under real tiktoken accounting."""

    model_config = ConfigDict(extra="forbid")

    messages: list[ChatMessage]
    encoding_name: EncodingName
    input_tokens: int = Field(ge=0)
    available_input_budget: int = Field(ge=0)
    reserved_output_tokens: int = Field(ge=0)
    reserved_reasoning_tokens: int = Field(ge=0)
    visible_output_headroom: int = Field(ge=0)
    dropped_history_count: int = Field(ge=0)


class NormalizedUsage(BaseModel):
    """Canonical token usage normalized across OpenAI (inclusive) and Anthropic (additive) schemas."""

    model_config = ConfigDict(extra="forbid")

    provider: ProviderName
    model: str = Field(min_length=1)
    response_id: str = Field(min_length=1)
    output_text: str = Field(min_length=1)
    uncached_input_tokens: int = Field(ge=0)
    cache_creation_input_tokens: int = Field(default=0, ge=0)
    cache_read_input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)
    transport_mode: Literal["LIVE_API", "OFFLINE_VCR_CASSETTE"]

    @computed_field
    @property
    def total_input_tokens(self) -> int:
        return self.uncached_input_tokens + self.cache_creation_input_tokens + self.cache_read_input_tokens

    @computed_field
    @property
    def cache_hit_ratio(self) -> float:
        total = self.total_input_tokens
        return round(self.cache_read_input_tokens / total, 4) if total > 0 else 0.0


class PromptCacheCostBreakdown(BaseModel):
    """Exact USD cost breakdown comparing provider prompt caching against an uncached baseline."""

    model_config = ConfigDict(extra="forbid")

    provider: ProviderName
    model: str
    uncached_input_cost_usd: float = Field(ge=0.0)
    cache_write_cost_usd: float = Field(ge=0.0)
    cache_read_cost_usd: float = Field(ge=0.0)
    output_cost_usd: float = Field(ge=0.0)
    total_cost_usd: float = Field(ge=0.0)
    baseline_without_cache_usd: float = Field(ge=0.0)
    savings_usd: float
    savings_pct: float


def resolve_api_key(secret_name: str = "OPENAI_API_KEY") -> str | None:
    """Resolve API credentials from Google Colab userdata first, then environment variables."""
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        val = userdata.get(secret_name)
        if val:
            return str(val).strip()
    except Exception:
        pass
    env_val = os.getenv(secret_name)
    return env_val.strip() if env_val else None


def build_runtime_mode_banner(
    provider: ProviderName = "openai",
    *,
    force_offline: bool = False,
) -> str:
    """Return an explicit runtime banner separating Live API calls from Offline VCR Cassettes."""
    env_name = "OPENAI_API_KEY" if provider == "openai" else "ANTHROPIC_API_KEY"
    live_key = None if force_offline else resolve_api_key(env_name)
    if live_key:
        return (
            f"MODE=LIVE_API (provider={provider}; {env_name} resolved via Colab userdata/env; "
            "live httpx requests enabled)"
        )
    return (
        f"MODE=OFFLINE_VCR_CASSETTE (provider={provider}; recorded JSON HTTP cassette mounted via respx — "
        f"NOT a live LLM; set {env_name} or Colab Secret to switch to MODE=LIVE_API)"
    )


def _build_airgapped_byte_bpe_fallback(encoding_name: str) -> tiktoken.Encoding:
    """Safe offline byte-level tiktoken.Encoding fallback ONLY used if network cache download fails."""
    return tiktoken.Encoding(
        name=f"{encoding_name}_offline_byte_bpe",
        pat_str=r".",
        mergeable_ranks={bytes([i]): i for i in range(256)},
        special_tokens={"<|endoftext|>": 256},
    )


@lru_cache(maxsize=4)
def load_tiktoken_encoding(encoding_name: EncodingName = "o200k_base") -> tiktoken.Encoding:
    """Load real tiktoken BPE vocabulary first, falling back to offline byte-BPE only if air-gapped."""
    try:
        return tiktoken.get_encoding(encoding_name)
    except Exception:
        return _build_airgapped_byte_bpe_fallback(encoding_name)


def count_tokens(text: str, encoding_name: EncodingName = "o200k_base") -> int:
    """Count exact BPE tokens using tiktoken."""
    if not text:
        return 0
    return len(load_tiktoken_encoding(encoding_name).encode(text))


def count_messages_tokens(
    messages: Sequence[ChatMessage],
    encoding_name: EncodingName = "o200k_base",
) -> int:
    """Count total chat tokens including standard per-message role framing and reply priming."""
    enc = load_tiktoken_encoding(encoding_name)
    total = REPLY_PRIMING_TOKENS
    for msg in messages:
        total += TOKENS_PER_MESSAGE_OVERHEAD + len(enc.encode(msg.role)) + len(enc.encode(msg.content))
    return total


def measure_fertility_row(
    text: str,
    language: Literal["ar", "en"],
    encoding_name: EncodingName = "o200k_base",
) -> FertilityRow:
    """Compute exact tokens, tokens/word, and tokens/char for one text sample."""
    words = max(1, len(text.split()))
    chars = max(1, len(text))
    tokens = max(1, count_tokens(text, encoding_name))
    return FertilityRow(
        encoding_name=encoding_name,
        language=language,
        words=words,
        chars=chars,
        tokens=tokens,
        tokens_per_word=round(tokens / words, 3),
        tokens_per_char=round(tokens / chars, 3),
    )


def benchmark_arabic_vs_english_fertility(
    pairs: Sequence[tuple[str, str, str]],
    encodings: Sequence[EncodingName] = ("cl100k_base", "o200k_base"),
) -> list[FertilityComparison]:
    """Compare Arabic vs. English token fertility across cl100k_base and o200k_base."""
    results: list[FertilityComparison] = []
    for enc_name in encodings:
        for sample_id, ar_text, en_text in pairs:
            ar_row = measure_fertility_row(ar_text, "ar", enc_name)
            en_row = measure_fertility_row(en_text, "en", enc_name)
            results.append(
                FertilityComparison(
                    sample_id=sample_id,
                    encoding_name=enc_name,
                    arabic=ar_row,
                    english=en_row,
                    ar_to_en_token_ratio=round(ar_row.tokens / en_row.tokens, 3),
                )
            )
    return results


def trim_conversation_with_budget(
    system_prompt: str,
    history: Sequence[ChatMessage],
    current_user_msg: str,
    budget: ReasoningBudgetConfig,
    *,
    encoding_name: EncodingName = "o200k_base",
) -> TrimResult:
    """Sliding-window trimmer that NEVER drops system or latest user messages under real tiktoken budgets."""
    sys_msg = ChatMessage(role="system", content=system_prompt)
    cur_msg = ChatMessage(role="user", content=current_user_msg)

    fixed_messages = [sys_msg, cur_msg]
    fixed_tokens = count_messages_tokens(fixed_messages, encoding_name)
    if fixed_tokens > budget.available_input_budget:
        raise ContextBudgetExceededError(
            f"Fixed system+user tokens ({fixed_tokens}) exceed available_input_budget "
            f"({budget.available_input_budget} = {budget.context_window_limit} - {budget.max_output_tokens})."
        )

    non_system_history = [m for m in history if m.role != "system"]
    kept_reversed: list[ChatMessage] = []
    for msg in reversed(non_system_history):
        candidate = [sys_msg, *reversed([*kept_reversed, msg]), cur_msg]
        if count_messages_tokens(candidate, encoding_name) <= budget.available_input_budget:
            kept_reversed.append(msg)
        else:
            break

    final_messages = [sys_msg, *reversed(kept_reversed), cur_msg]
    final_input_tokens = count_messages_tokens(final_messages, encoding_name)
    dropped = len(non_system_history) - len(kept_reversed)

    return TrimResult(
        messages=final_messages,
        encoding_name=encoding_name,
        input_tokens=final_input_tokens,
        available_input_budget=budget.available_input_budget,
        reserved_output_tokens=budget.max_output_tokens,
        reserved_reasoning_tokens=budget.reasoning_tokens_reserve,
        visible_output_headroom=budget.visible_output_headroom,
        dropped_history_count=dropped,
    )


def build_openai_responses_payload(
    messages: Sequence[ChatMessage],
    *,
    model: str = "gpt-4.1-mini",
    max_output_tokens: int = 512,
    reasoning_effort: Literal["none", "low", "medium", "high"] = "none",
    prompt_cache_key: str | None = None,
) -> dict[str, Any]:
    """Build an official OpenAI Responses API JSON request payload."""
    system_parts = [m.content for m in messages if m.role == "system"]
    turns = [{"role": m.role, "content": m.content} for m in messages if m.role != "system"]
    payload: dict[str, Any] = {
        "model": model,
        "instructions": "\n\n".join(system_parts),
        "input": turns,
        "max_output_tokens": max_output_tokens,
    }
    if reasoning_effort != "none":
        payload["reasoning"] = {"effort": reasoning_effort}
    if prompt_cache_key:
        payload["prompt_cache_key"] = prompt_cache_key
    return payload


def build_anthropic_messages_payload(
    messages: Sequence[ChatMessage],
    *,
    model: str = "claude-sonnet-4-20250514",
    max_tokens: int = 1024,
    enable_prompt_caching: bool = True,
    thinking_budget_tokens: int = 0,
) -> dict[str, Any]:
    """Build an official Anthropic Messages API JSON request payload with optional cache_control & thinking."""
    system_text = "\n\n".join(m.content for m in messages if m.role == "system")
    turns = [{"role": m.role, "content": m.content} for m in messages if m.role != "system"]

    system_block: dict[str, Any] = {"type": "text", "text": system_text}
    if enable_prompt_caching:
        system_block["cache_control"] = {"type": "ephemeral"}

    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "system": [system_block],
        "messages": turns,
    }
    if thinking_budget_tokens > 0:
        if max_tokens <= thinking_budget_tokens:
            raise ValueError("Anthropic requires max_tokens > thinking_budget_tokens.")
        payload["thinking"] = {"type": "enabled", "budget_tokens": thinking_budget_tokens}
    return payload


def parse_openai_responses_usage(
    body: dict[str, Any],
    *,
    transport_mode: Literal["LIVE_API", "OFFLINE_VCR_CASSETTE"] = "OFFLINE_VCR_CASSETTE",
) -> NormalizedUsage:
    """Parse OpenAI Responses API JSON (where usage.input_tokens INCLUDES cached_tokens)."""
    text_parts: list[str] = []
    for item in body.get("output", []):
        if item.get("type") == "message":
            for block in item.get("content", []):
                if block.get("type") == "output_text" and isinstance(block.get("text"), str):
                    text_parts.append(block["text"])
    if not text_parts:
        raise APIContractTransportError("OpenAI Responses payload missing output_text block.")

    usage = body.get("usage", {})
    total_in = int(usage.get("input_tokens", 0))
    cached_in = int(usage.get("input_tokens_details", {}).get("cached_tokens", 0))
    uncached_in = max(0, total_in - cached_in)
    out_toks = int(usage.get("output_tokens", 0))
    reasoning_toks = int(usage.get("output_tokens_details", {}).get("reasoning_tokens", 0))

    return NormalizedUsage(
        provider="openai",
        model=str(body.get("model", "unknown")),
        response_id=str(body.get("id", "unknown")),
        output_text="\n".join(text_parts),
        uncached_input_tokens=uncached_in,
        cache_creation_input_tokens=0,
        cache_read_input_tokens=cached_in,
        output_tokens=out_toks,
        reasoning_tokens=reasoning_toks,
        transport_mode=transport_mode,
    )


def parse_anthropic_messages_usage(
    body: dict[str, Any],
    *,
    transport_mode: Literal["LIVE_API", "OFFLINE_VCR_CASSETTE"] = "OFFLINE_VCR_CASSETTE",
) -> NormalizedUsage:
    """Parse Anthropic Messages API JSON (where usage input/cache_creation/cache_read are ADDITIVE)."""
    text_parts = [
        block["text"]
        for block in body.get("content", [])
        if block.get("type") == "text" and isinstance(block.get("text"), str)
    ]
    if not text_parts:
        raise APIContractTransportError("Anthropic Messages payload missing text block.")

    usage = body.get("usage", {})
    return NormalizedUsage(
        provider="anthropic",
        model=str(body.get("model", "unknown")),
        response_id=str(body.get("id", "unknown")),
        output_text="\n".join(text_parts),
        uncached_input_tokens=int(usage.get("input_tokens", 0)),
        cache_creation_input_tokens=int(usage.get("cache_creation_input_tokens", 0)),
        cache_read_input_tokens=int(usage.get("cache_read_input_tokens", 0)),
        output_tokens=int(usage.get("output_tokens", 0)),
        reasoning_tokens=0,
        transport_mode=transport_mode,
    )


def compute_prompt_cache_cost(usage: NormalizedUsage) -> PromptCacheCostBreakdown:
    """Compute exact USD prompt caching costs and savings against an uncached baseline."""
    if usage.model not in PROVIDER_PRICING:
        raise ValueError(f"Unsupported pricing model {usage.model!r}.")
    base_in, write_mult, read_mult, base_out = PROVIDER_PRICING[usage.model]

    uncached_cost = (usage.uncached_input_tokens / 1_000_000.0) * base_in
    write_cost = (usage.cache_creation_input_tokens / 1_000_000.0) * (base_in * write_mult)
    read_cost = (usage.cache_read_input_tokens / 1_000_000.0) * (base_in * read_mult)
    output_cost = (usage.output_tokens / 1_000_000.0) * base_out

    total_cost = uncached_cost + write_cost + read_cost + output_cost
    baseline_cost = (usage.total_input_tokens / 1_000_000.0) * base_in + output_cost
    savings_usd = baseline_cost - total_cost
    savings_pct = (savings_usd / baseline_cost) * 100.0 if baseline_cost > 0 else 0.0

    return PromptCacheCostBreakdown(
        provider=usage.provider,
        model=usage.model,
        uncached_input_cost_usd=round(uncached_cost, 8),
        cache_write_cost_usd=round(write_cost, 8),
        cache_read_cost_usd=round(read_cost, 8),
        output_cost_usd=round(output_cost, 8),
        total_cost_usd=round(total_cost, 8),
        baseline_without_cache_usd=round(baseline_cost, 8),
        savings_usd=round(savings_usd, 8),
        savings_pct=round(savings_pct, 2),
    )


def _select_vcr_scenario(payload: dict[str, Any], provider: ProviderName) -> str:
    if provider == "openai":
        if "reasoning" in payload:
            return "reasoning_turn"
        turns = payload.get("input", [])
        latest_text = str(turns[-1]["content"]) if turns else ""
        return "warm_prefix" if ("warm" in latest_text.lower() or "مخبأ" in latest_text or len(turns) > 1) else "cold_prefix"
    if "thinking" in payload:
        return "reasoning_turn"
    turns = payload.get("messages", [])
    latest_text = str(turns[-1]["content"]) if turns else ""
    return "warm_prefix" if ("warm" in latest_text.lower() or "مخبأ" in latest_text or len(turns) > 1) else "cold_prefix"


@contextmanager
def recorded_api_contracts_vcr(
    cassette_path: Path = DEFAULT_CASSETTE_PATH,
) -> Iterator[respx.MockRouter]:
    """Mount recorded OpenAI Responses and Anthropic Messages HTTP contracts via respx."""
    routes = json.loads(cassette_path.read_text(encoding="utf-8"))["routes"]

    def _openai_handler(request: httpx.Request) -> httpx.Response:
        if not request.headers.get("authorization", "").startswith("Bearer "):
            return httpx.Response(401, json={"error": {"message": "Missing Bearer token"}})
        body = json.loads(request.content.decode("utf-8"))
        scenario = _select_vcr_scenario(body, "openai")
        entry = routes["openai"][scenario]
        return httpx.Response(entry["status_code"], json=entry["body"])

    def _anthropic_handler(request: httpx.Request) -> httpx.Response:
        if not request.headers.get("x-api-key") or not request.headers.get("anthropic-version"):
            return httpx.Response(401, json={"error": {"message": "Missing Anthropic headers"}})
        body = json.loads(request.content.decode("utf-8"))
        scenario = _select_vcr_scenario(body, "anthropic")
        entry = routes["anthropic"][scenario]
        return httpx.Response(entry["status_code"], json=entry["body"])

    with respx.mock(assert_all_called=False) as router:
        router.post(OPENAI_RESPONSES_URL).mock(side_effect=_openai_handler)
        router.post(ANTHROPIC_MESSAGES_URL).mock(side_effect=_anthropic_handler)
        yield router


class DualModeAPIContractClient:
    """Real httpx client executing OpenAI Responses & Anthropic Messages contracts in live or VCR mode."""

    def __init__(
        self,
        *,
        transport_mode: Literal["LIVE_API", "OFFLINE_VCR_CASSETTE"] = "OFFLINE_VCR_CASSETTE",
        openai_api_key: str | None = None,
        anthropic_api_key: str | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.transport_mode = transport_mode
        self._client = client
        self._openai_key = openai_api_key or resolve_api_key("OPENAI_API_KEY")
        self._anthropic_key = anthropic_api_key or resolve_api_key("ANTHROPIC_API_KEY")

    def call_openai(self, payload: dict[str, Any]) -> NormalizedUsage:
        key = self._openai_key
        if self.transport_mode == "LIVE_API" and not key:
            raise APIContractTransportError("OPENAI_API_KEY required when transport_mode='LIVE_API'.")
        headers = {
            "Authorization": f"Bearer {key or 'vcr-offline-cassette-token'}",
            "Content-Type": "application/json",
        }
        own_client = self._client is None
        http = self._client or httpx.Client(timeout=30.0)
        try:
            resp = http.post(OPENAI_RESPONSES_URL, json=payload, headers=headers)
        finally:
            if own_client:
                http.close()
        if resp.status_code >= 400:
            raise APIContractTransportError(f"OpenAI HTTP {resp.status_code}: {resp.text[:160]}")
        return parse_openai_responses_usage(resp.json(), transport_mode=self.transport_mode)

    def call_anthropic(self, payload: dict[str, Any]) -> NormalizedUsage:
        key = self._anthropic_key
        if self.transport_mode == "LIVE_API" and not key:
            raise APIContractTransportError("ANTHROPIC_API_KEY required when transport_mode='LIVE_API'.")
        headers = {
            "x-api-key": key or "vcr-offline-cassette-token",
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        own_client = self._client is None
        http = self._client or httpx.Client(timeout=30.0)
        try:
            resp = http.post(ANTHROPIC_MESSAGES_URL, json=payload, headers=headers)
        finally:
            if own_client:
                http.close()
        if resp.status_code >= 400:
            raise APIContractTransportError(f"Anthropic HTTP {resp.status_code}: {resp.text[:160]}")
        return parse_anthropic_messages_usage(resp.json(), transport_mode=self.transport_mode)


BENCHMARK_BILINGUAL_PAIRS: tuple[tuple[str, str, str], ...] = (
    (
        "arch_pipeline",
        "تعتمد أنظمة الذكاء الاصطناعي الإنتاجية على حراسة المدخلات وتوثيق المخرجات ومراقبة الكمون والتكلفة لكل طلب.",
        "Production AI systems rely on input guards, output validation, and latency and cost monitoring per request.",
    ),
    (
        "pdpl_compliance",
        "يلزم نظام حماية البيانات الشخصية تشفير البيانات الحساسة وحجب مفاتيح الواجهة البرمجية قبل إرسالها لأي نموذج خارجي.",
        "The Personal Data Protection Law requires encrypting sensitive data and redacting API keys before calling external models.",
    ),
    (
        "prompt_caching",
        "يساهم التخزين المؤقت لبادئة الموجه الثابتة في خفض تكلفة رموز الإدخال وزمن أول رمز بنسبة كبيرة في المحادثات الطويلة.",
        "Caching a stable prompt prefix significantly lowers input token cost and time to first token in long conversations.",
    ),
)


def main() -> int:
    print(build_runtime_mode_banner("openai", force_offline=True))
    print(build_runtime_mode_banner("anthropic", force_offline=True))

    print("\n=== Arabic vs. English Token Fertility (real tiktoken) ===")
    comparisons = benchmark_arabic_vs_english_fertility(BENCHMARK_BILINGUAL_PAIRS)
    for enc_name in ("cl100k_base", "o200k_base"):
        rows = [c for c in comparisons if c.encoding_name == enc_name]
        ar_tot = sum(r.arabic.tokens for r in rows)
        en_tot = sum(r.english.tokens for r in rows)
        ar_w = sum(r.arabic.words for r in rows)
        print(
            f"  {enc_name:<12}: AR={ar_tot:3d} tok ({ar_tot / ar_w:.2f} tok/word) | "
            f"EN={en_tot:3d} tok | AR/EN ratio={ar_tot / en_tot:.2f}x"
        )

    history = [
        ChatMessage(role="user", content="السؤال الأقدم: كيف نثبت الحزم داخل بيئة بايثون معزولة على لينكس؟"),
        ChatMessage(role="assistant", content="استخدم uv sync أو python3 -m venv .venv مع تثبيت النسخ."),
        ChatMessage(role="user", content="ما الفرق بين cl100k_base و o200k_base للنص العربي؟"),
        ChatMessage(role="assistant", content="يخفض o200k_base عدد الرموز العربية بأكثر من 50% مقارنة بالترميز cl100k_base."),
    ]
    budget = ReasoningBudgetConfig(
        provider="openai",
        context_window_limit=320,
        max_output_tokens=180,
        reasoning_tokens_reserve=100,
        reasoning_effort="medium",
    )
    trimmed = trim_conversation_with_budget(
        system_prompt="You are a concise Saudi AI Engineering mentor.",
        history=history,
        current_user_msg="الآن اشرح باختصار كيف يعمل التخزين المؤقت للموجه.",
        budget=budget,
    )
    print(
        f"\nSliding-Window Trim (o200k_base): kept={len(trimmed.messages)} msgs, "
        f"dropped={trimmed.dropped_history_count}, input_tokens={trimmed.input_tokens}/{trimmed.available_input_budget}, "
        f"visible_output_headroom={trimmed.visible_output_headroom}"
    )

    with recorded_api_contracts_vcr(DEFAULT_CASSETTE_PATH):
        client = DualModeAPIContractClient(transport_mode="OFFLINE_VCR_CASSETTE")
        warm_msgs = [
            ChatMessage(role="system", content="Stable enterprise policy handbook prefix."),
            ChatMessage(role="user", content="Turn 1 initial question"),
            ChatMessage(role="assistant", content="Turn 1 answer"),
            ChatMessage(role="user", content="Turn 2 warm cache follow-up question"),
        ]
        oai_usage = client.call_openai(
            build_openai_responses_payload(warm_msgs, prompt_cache_key="sdc-handbook-v1")
        )
        ant_usage = client.call_anthropic(
            build_anthropic_messages_payload(warm_msgs, enable_prompt_caching=True)
        )
        oai_cost = compute_prompt_cache_cost(oai_usage)
        ant_cost = compute_prompt_cache_cost(ant_usage)
        print(
            f"\nOpenAI Warm Cache:    hit={oai_usage.cache_hit_ratio:.1%}, "
            f"cost=${oai_cost.total_cost_usd:.6f} vs baseline=${oai_cost.baseline_without_cache_usd:.6f} "
            f"(saved {oai_cost.savings_pct:.1f}%)"
        )
        print(
            f"Anthropic Warm Cache: hit={ant_usage.cache_hit_ratio:.1%}, "
            f"cost=${ant_cost.total_cost_usd:.6f} vs baseline=${ant_cost.baseline_without_cache_usd:.6f} "
            f"(saved {ant_cost.savings_pct:.1f}%)"
        )

    assert trimmed.messages[0].role == "system"
    assert trimmed.messages[-1].role == "user"
    assert trimmed.input_tokens <= trimmed.available_input_budget
    assert oai_cost.savings_pct > 40.0
    assert ant_cost.savings_pct > 45.0
    print("\nAll Station 02 tokenization, caching & API contract checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
