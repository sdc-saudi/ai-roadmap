"""Real tiktoken budgeting, prompt-cache cost math, and secret redaction for Arabic/English tickets."""

from __future__ import annotations

import re
from functools import lru_cache

import tiktoken
from pydantic import BaseModel, ConfigDict, Field

SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._-]{12,}\b", re.IGNORECASE),
    re.compile(r"\b(?:4[0-9]{12}(?:[0-9]{3})?|5[1-5][0-9]{14})\b"),
)


class TokenBudgetError(ValueError):
    """Raised when a ticket plus system instructions exceeds the configured token budget."""


class TokenBudgetPolicy(BaseModel):
    """Hard token limits and per-1M-token pricing schedule (USD)."""

    model_config = ConfigDict(extra="forbid")

    encoding_name: str = "o200k_base"
    context_limit: int = Field(default=16_384, ge=512)
    max_input_tokens: int = Field(default=1_200, ge=64)
    max_output_tokens: int = Field(default=450, ge=64)
    input_price_per_1m: float = Field(default=0.40, ge=0.0)
    cached_input_price_per_1m: float = Field(default=0.10, ge=0.0)
    output_price_per_1m: float = Field(default=1.60, ge=0.0)


@lru_cache(maxsize=4)
def load_encoding(encoding_name: str = "o200k_base") -> tiktoken.Encoding:
    """Load real tiktoken BPE encoding; fall back to offline byte-BPE only on air-gapped cold machines."""
    try:
        return tiktoken.get_encoding(encoding_name)
    except Exception:
        return tiktoken.Encoding(
            name=f"{encoding_name}_offline_byte_fallback",
            pat_str=r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
            mergeable_ranks={bytes([i]): i for i in range(256)},
            special_tokens={"<|endoftext|>": 256},
        )


def sanitize_and_redact(text: str) -> tuple[str, int]:
    """Normalize whitespace and redact leaked API keys, Bearer tokens, or card numbers before LLM calls."""
    cleaned = " ".join(text.split())
    redactions = 0
    for pattern in SECRET_PATTERNS:
        cleaned, count = pattern.subn("[REDACTED_SECRET]", cleaned)
        redactions += count
    return cleaned, redactions


class TokenBudgetGuard:
    """Enforces real tiktoken context budgets and calculates prompt-cached USD request costs."""

    def __init__(self, policy: TokenBudgetPolicy | None = None) -> None:
        self.policy = policy or TokenBudgetPolicy()
        self.encoding = load_encoding(self.policy.encoding_name)

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self.encoding.encode(text))

    def assert_within_budget(self, system_prompt: str, user_payload: str) -> int:
        """Verify combined input tokens stay within both max_input_tokens and (context_limit - max_output_tokens)."""
        total_input = self.count_tokens(system_prompt) + self.count_tokens(user_payload)
        effective_ceiling = min(
            self.policy.max_input_tokens,
            self.policy.context_limit - self.policy.max_output_tokens,
        )
        if total_input > effective_ceiling:
            raise TokenBudgetError(
                f"Input budget exceeded: {total_input} tokens > allowed ceiling {effective_ceiling} tokens."
            )
        return total_input

    def estimate_cost_usd(
        self,
        *,
        input_tokens: int,
        output_tokens: int,
        cached_input_tokens: int = 0,
    ) -> float:
        """Compute exact request cost accounting for discounted cached input tokens."""
        cached = max(0, min(cached_input_tokens, input_tokens))
        uncached = max(0, input_tokens - cached)
        cost = (
            (uncached / 1_000_000.0) * self.policy.input_price_per_1m
            + (cached / 1_000_000.0) * self.policy.cached_input_price_per_1m
            + (output_tokens / 1_000_000.0) * self.policy.output_price_per_1m
        )
        return round(cost, 8)
