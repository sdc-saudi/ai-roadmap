"""Prompt-cache-safe context manager with exact tiktoken accounting and strictly monotonic turn IDs."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Literal

import tiktoken
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from .schemas import redact_saudi_pii

_FALLBACK_TOK_RE = re.compile(r"[A-Za-z0-9_]+|[\u0600-\u06FF]+|[^\sA-Za-z0-9_\u0600-\u06FF]")


class TokenAccountant:
    """Exact tiktoken (o200k_base) token and USD cost accountant with an air-gapped fallback."""

    def __init__(
        self,
        encoding_name: str = "o200k_base",
        *,
        input_usd_per_1m: float = 0.40,
        output_usd_per_1m: float = 1.60,
    ) -> None:
        self.encoding_name = encoding_name
        self.input_usd_per_1m = input_usd_per_1m
        self.output_usd_per_1m = output_usd_per_1m
        self._encoder: tiktoken.Encoding | None = None
        self.is_fallback = False
        try:
            self._encoder = tiktoken.get_encoding(encoding_name)
        except Exception:
            self._encoder = None
            self.is_fallback = True

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        if self._encoder is not None:
            return len(self._encoder.encode(text))
        total = 0
        for piece in _FALLBACK_TOK_RE.findall(text):
            if any("\u0600" <= ch <= "\u06ff" for ch in piece):
                total += max(1, (len(piece) + 1) // 2)
            else:
                total += max(1, (len(piece) + 3) // 4)
        return max(1, total)

    def estimate_cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        return round(
            (input_tokens / 1_000_000.0) * self.input_usd_per_1m
            + (output_tokens / 1_000_000.0) * self.output_usd_per_1m,
            8,
        )


class FrozenPrefix(BaseModel):
    """Immutable cacheable prefix (system instructions + sorted tool schemas + static safety policy)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    system_prompt: str = Field(min_length=10)
    static_policy: str = Field(default="")
    tool_schemas: list[dict[str, Any]] = Field(default_factory=list)

    def canonical_text(self) -> str:
        sorted_tools = sorted(self.tool_schemas, key=lambda item: str(item.get("name", "")))
        parts = [f"[SYSTEM]\n{self.system_prompt.strip()}"]
        if self.static_policy.strip():
            parts.append(f"[POLICY]\n{self.static_policy.strip()}")
        if sorted_tools:
            parts.append(
                "[TOOLS]\n"
                + json.dumps(sorted_tools, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            )
        return "\n\n".join(parts)

    @property
    def prefix_sha256(self) -> str:
        return hashlib.sha256(self.canonical_text().encode("utf-8")).hexdigest()


class TurnMessage(BaseModel):
    """Conversation turn with strictly monotonic turn_id."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    turn_id: StrictInt = Field(ge=1)
    role: Literal["user", "assistant", "tool"]
    content: str = Field(min_length=1)
    token_count: StrictInt = Field(ge=1)


class SafeContextWindow:
    """Bounded context manager enforcing frozen prefix invariance and monotonic turn IDs."""

    def __init__(
        self,
        frozen_prefix: FrozenPrefix,
        *,
        max_context_tokens: int = 2400,
        reserve_output_tokens: int = 400,
        keep_recent: int = 4,
        max_summary_tokens: int = 120,
        accountant: TokenAccountant | None = None,
    ) -> None:
        if max_context_tokens <= reserve_output_tokens:
            raise ValueError("max_context_tokens must exceed reserve_output_tokens.")
        self.frozen_prefix = frozen_prefix
        self.max_context_tokens = max_context_tokens
        self.reserve_output_tokens = reserve_output_tokens
        self.available_input_budget = max_context_tokens - reserve_output_tokens
        self.keep_recent = keep_recent
        self.max_summary_tokens = max_summary_tokens
        self.accountant = accountant or TokenAccountant()

        self._initial_prefix_sha256 = self.frozen_prefix.prefix_sha256
        self._frozen_text = self.frozen_prefix.canonical_text()
        self._frozen_tokens = 4 + self.accountant.count_tokens(self._frozen_text)

        self._next_turn_id = 0
        self._assigned_turn_ids: list[int] = []
        self.scratchpad: dict[str, str] = {}
        self.messages: list[TurnMessage] = []
        self._summary_parts: list[str] = []
        self.compactions_count = 0

    @property
    def prefix_sha256(self) -> str:
        return self.frozen_prefix.prefix_sha256

    @property
    def assigned_turn_ids(self) -> list[int]:
        return list(self._assigned_turn_ids)

    @property
    def compacted_summary(self) -> str:
        return " | ".join(self._summary_parts)

    def set_fact(self, key: str, value: str) -> None:
        cleaned, _ = redact_saudi_pii(value)
        self.scratchpad[key] = cleaned
        self._compact_if_needed()

    def _volatile_block(self) -> str:
        lines: list[str] = []
        if self.scratchpad:
            facts = "; ".join(f"{k}={self.scratchpad[k]}" for k in sorted(self.scratchpad))
            lines.append(f"Pinned Facts: {facts}")
        if self._summary_parts:
            lines.append(f"Compacted Summary: {self.compacted_summary}")
        return "\n".join(lines)

    def total_input_tokens(self) -> int:
        volatile = self._volatile_block()
        volatile_toks = (4 + self.accountant.count_tokens(volatile)) if volatile else 0
        rolling_toks = sum(m.token_count for m in self.messages)
        return self._frozen_tokens + volatile_toks + rolling_toks

    def add_message(self, role: Literal["user", "assistant", "tool"], content: str) -> tuple[TurnMessage, int]:
        cleaned, redactions = redact_saudi_pii(content.strip())
        self._next_turn_id += 1
        turn_id = self._next_turn_id
        self._assigned_turn_ids.append(turn_id)

        msg = TurnMessage(
            turn_id=turn_id,
            role=role,
            content=cleaned,
            token_count=4 + self.accountant.count_tokens(cleaned),
        )
        self.messages.append(msg)
        self._compact_if_needed()
        return msg, redactions

    def _compact_if_needed(self) -> None:
        while self.total_input_tokens() > self.available_input_budget and len(self.messages) > self.keep_recent:
            evicted = self.messages.pop(0)
            snippet = " ".join(evicted.content.split())[:64]
            self._summary_parts.append(f"[T{evicted.turn_id}:{evicted.role}] {snippet}")
            while (
                len(self._summary_parts) > 1
                and self.accountant.count_tokens(self.compacted_summary) > self.max_summary_tokens
            ):
                self._summary_parts.pop(0)
            if self.frozen_prefix.prefix_sha256 != self._initial_prefix_sha256:
                raise RuntimeError("Frozen prefix hash mutated during compaction.")
            self.compactions_count += 1

    def render_messages(self) -> list[dict[str, Any]]:
        window: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": self._frozen_text,
                "cache_control": {"type": "ephemeral"},
                "prefix_sha256": self.prefix_sha256,
            }
        ]
        volatile = self._volatile_block()
        if volatile:
            window.append({"role": "system", "content": volatile})
        for msg in self.messages:
            window.append({"role": msg.role, "content": msg.content, "turn_id": msg.turn_id})
        return window
