#!/usr/bin/env python3
"""Station 04: Cache-Prefix-Safe Agent Context Manager with Exact tiktoken Accounting & NumPy Telemetry."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Literal

import numpy as np
import tiktoken
from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator

# Hex-safe word boundaries prevent matching digits embedded inside hex hashes or IDs.
_SAUDI_NATIONAL_ID_RE = re.compile(r"(?<![A-Za-z0-9_])[12]\d{9}(?![A-Za-z0-9_])")
_SAUDI_MOBILE_RE = re.compile(r"(?<![A-Za-z0-9_])(?:\+966|0)5\d{8}(?![A-Za-z0-9_])")
_API_SECRET_RE = re.compile(r"(?<![A-Za-z0-9_])sk-[A-Za-z0-9_-]{16,}(?![A-Za-z0-9_])")
_FALLBACK_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u0600-\u06FF]+|[^\sA-Za-z0-9_\u0600-\u06FF]")


def _reject_bool_as_int(value: Any) -> Any:
    """Explicitly reject booleans before integer validation (isinstance(True, int) is True in Python)."""
    if isinstance(value, bool):
        raise ValueError("Boolean values (True/False) are not valid integers.")
    return value


def redact_saudi_pii(text: str) -> tuple[str, int]:
    """Redact Saudi National ID/Iqama, Saudi mobile numbers, and API secrets with hex-safe boundaries."""
    redactions = 0

    def _sub(pattern: re.Pattern[str], replacement: str, source: str) -> str:
        nonlocal redactions
        updated, count = pattern.subn(replacement, source)
        redactions += count
        return updated

    cleaned = _sub(_API_SECRET_RE, "[REDACTED_API_KEY]", text)
    cleaned = _sub(_SAUDI_MOBILE_RE, "[REDACTED_SA_MOBILE]", cleaned)
    cleaned = _sub(_SAUDI_NATIONAL_ID_RE, "[REDACTED_SA_ID]", cleaned)
    return cleaned, redactions


def truncate_tool_observation(text: str, max_chars: int = 240) -> tuple[str, bool]:
    """Clip oversized raw tool observations cleanly before insertion into rolling context."""
    if max_chars < 40:
        raise ValueError("max_chars must be at least 40 characters.")
    if len(text) <= max_chars:
        return text, False
    omitted = len(text) - max_chars
    head = text[:max_chars].rstrip()
    return f"{head} ... [truncated {omitted} chars]", True


class BilingualTokenCounter:
    """Exact tiktoken (o200k_base) token counter with a deterministic air-gapped fallback."""

    def __init__(self, encoding_name: str = "o200k_base") -> None:
        self.encoding_name = encoding_name
        self._encoder: tiktoken.Encoding | None = None
        self.is_fallback = False
        try:
            self._encoder = tiktoken.get_encoding(encoding_name)
        except Exception:
            self._encoder = None
            self.is_fallback = True

    def count_tokens(self, text: str) -> int:
        """Return exact o200k_base token count (or deterministic bilingual fallback in air-gapped hosts)."""
        if not text:
            return 0
        if self._encoder is not None:
            return len(self._encoder.encode(text))
        # Conservative deterministic fallback preserving Arabic > English subword expansion.
        tokens = 0
        for piece in _FALLBACK_TOKEN_RE.findall(text):
            if any("\u0600" <= ch <= "\u06ff" for ch in piece):
                tokens += max(1, (len(piece) + 1) // 2)
            else:
                tokens += max(1, (len(piece) + 3) // 4)
        return max(1, tokens)

    def count_message_tokens(self, role: str, content: str) -> int:
        """Count tokens for a chat/responses message including role and 4-token framing overhead."""
        return 4 + self.count_tokens(role) + self.count_tokens(content)


class BilingualPairMetrics(BaseModel):
    """Quantitative Arabic vs English tokenization comparison for a single equivalent sentence pair."""

    model_config = ConfigDict(extra="forbid")

    label: str
    english_tokens: StrictInt = Field(ge=1)
    arabic_tokens: StrictInt = Field(ge=1)
    ar_to_en_ratio: float = Field(gt=0.0)


class BilingualFootprintReport(BaseModel):
    """Aggregated NumPy summary of Arabic-to-English token inflation under o200k_base."""

    model_config = ConfigDict(extra="forbid")

    encoding_name: str
    is_fallback: bool
    pairs: list[BilingualPairMetrics]
    mean_ar_to_en_ratio: float = Field(gt=0.0)
    max_ar_to_en_ratio: float = Field(gt=0.0)
    total_english_tokens: StrictInt = Field(ge=1)
    total_arabic_tokens: StrictInt = Field(ge=1)


def measure_bilingual_footprint(
    pairs: list[tuple[str, str, str]],
    counter: BilingualTokenCounter | None = None,
) -> BilingualFootprintReport:
    """Measure exact Arabic vs English token counts across semantically equivalent operational prompts."""
    if not pairs:
        raise ValueError("pairs must contain at least one (label, english_text, arabic_text) tuple.")
    tok = counter or BilingualTokenCounter()
    rows: list[BilingualPairMetrics] = []
    ratios: list[float] = []
    for label, en_text, ar_text in pairs:
        en_toks = max(1, tok.count_tokens(en_text))
        ar_toks = max(1, tok.count_tokens(ar_text))
        ratio = round(ar_toks / en_toks, 3)
        ratios.append(ratio)
        rows.append(
            BilingualPairMetrics(
                label=label,
                english_tokens=en_toks,
                arabic_tokens=ar_toks,
                ar_to_en_ratio=ratio,
            )
        )
    ratio_arr = np.asarray(ratios, dtype=np.float64)
    return BilingualFootprintReport(
        encoding_name=tok.encoding_name,
        is_fallback=tok.is_fallback,
        pairs=rows,
        mean_ar_to_en_ratio=round(float(np.mean(ratio_arr)), 3),
        max_ar_to_en_ratio=round(float(np.max(ratio_arr)), 3),
        total_english_tokens=int(sum(r.english_tokens for r in rows)),
        total_arabic_tokens=int(sum(r.arabic_tokens for r in rows)),
    )


class FrozenPrefix(BaseModel):
    """Immutable cacheable prompt prefix (system prompt + sorted tool schemas + static policy)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    system_prompt: str = Field(min_length=8)
    tool_schemas: list[dict[str, Any]] = Field(default_factory=list)
    static_policy: str = Field(default="")

    def canonical_payload(self) -> str:
        """Render a deterministic canonical string whose SHA-256 anchors prompt-cache stability."""
        sorted_tools = sorted(
            self.tool_schemas,
            key=lambda item: str(item.get("name", "")),
        )
        sections = [
            f"[SYSTEM_PROMPT]\n{self.system_prompt.strip()}",
        ]
        if self.static_policy.strip():
            sections.append(f"[STATIC_POLICY]\n{self.static_policy.strip()}")
        if sorted_tools:
            serialized = json.dumps(sorted_tools, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            sections.append(f"[TOOL_SCHEMAS]\n{serialized}")
        return "\n\n".join(sections)

    @property
    def prefix_sha256(self) -> str:
        """Cryptographic fingerprint proving the frozen prefix never mutates across turns."""
        return hashlib.sha256(self.canonical_payload().encode("utf-8")).hexdigest()


class ContextMessage(BaseModel):
    """Single conversation turn with strictly monotonic turn_id and exact token accounting."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    turn_id: StrictInt = Field(ge=1)
    role: Literal["user", "assistant", "tool"]
    content: str = Field(min_length=1)
    token_count: StrictInt = Field(ge=1)
    tool_call_id: str | None = None
    truncated: bool = False
    redactions: StrictInt = Field(default=0, ge=0)

    @field_validator("turn_id", "token_count", "redactions", mode="before")
    @classmethod
    def _no_bool_ints(cls, value: Any) -> Any:
        return _reject_bool_as_int(value)


class ScratchpadFact(BaseModel):
    """Structured pinned fact kept outside rolling turn eviction while leaving frozen prefix untouched."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    key: str = Field(min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_.-]+$")
    value: str = Field(min_length=1, max_length=240)
    source_turn_id: StrictInt = Field(default=0, ge=0)
    pinned: bool = True

    @field_validator("source_turn_id", mode="before")
    @classmethod
    def _no_bool_source_turn(cls, value: Any) -> Any:
        return _reject_bool_as_int(value)


class CompactionEvent(BaseModel):
    """Audit record emitted whenever sliding-window compaction evicts an old turn."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    evicted_turn_id: StrictInt = Field(ge=1)
    evicted_role: Literal["user", "assistant", "tool"]
    tokens_before: StrictInt = Field(ge=1)
    tokens_after: StrictInt = Field(ge=1)
    prefix_sha256_before: str = Field(min_length=64, max_length=64)
    prefix_sha256_after: str = Field(min_length=64, max_length=64)
    summary_tokens_after: StrictInt = Field(ge=0)


class TurnTelemetry(BaseModel):
    """Per-turn context budget telemetry capturing cache-prefix stability and utilization."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    turn_id: StrictInt = Field(ge=1)
    role: Literal["user", "assistant", "tool"]
    total_input_tokens: StrictInt = Field(ge=1)
    frozen_prefix_tokens: StrictInt = Field(ge=1)
    volatile_tokens: StrictInt = Field(ge=0)
    available_input_budget: StrictInt = Field(ge=1)
    compactions_total: StrictInt = Field(ge=0)
    prefix_cache_stable: bool


class SessionBudgetStats(BaseModel):
    """NumPy-aggregated token budget and cache-stability summary across a full agent session."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    total_turns: StrictInt = Field(ge=0)
    active_messages: StrictInt = Field(ge=0)
    evicted_messages: StrictInt = Field(ge=0)
    compactions_count: StrictInt = Field(ge=0)
    max_context_tokens: StrictInt = Field(ge=1)
    reserve_output_tokens: StrictInt = Field(ge=1)
    available_input_budget: StrictInt = Field(ge=1)
    frozen_prefix_tokens: StrictInt = Field(ge=1)
    mean_tokens: float = Field(ge=0.0)
    p95_tokens: float = Field(ge=0.0)
    max_tokens_seen: StrictInt = Field(ge=0)
    std_tokens: float = Field(ge=0.0)
    peak_utilization_pct: float = Field(ge=0.0)
    prefix_cache_hit_ratio: float = Field(ge=0.0, le=1.0)
    prefix_sha256: str = Field(min_length=64, max_length=64)
    monotonic_turn_ids: bool


class CacheAwareContextManager:
    """Prompt-cache-safe context manager separating an immutable prefix from volatile state & rolling turns."""

    def __init__(
        self,
        frozen_prefix: FrozenPrefix,
        *,
        max_context_tokens: int = 460,
        reserve_output_tokens: int = 120,
        keep_recent: int = 2,
        max_summary_tokens: int = 70,
        max_tool_observation_chars: int = 220,
        redact_pii: bool = True,
        counter: BilingualTokenCounter | None = None,
    ) -> None:
        if isinstance(max_context_tokens, bool) or isinstance(reserve_output_tokens, bool):
            raise ValueError("Budget parameters must be integers, not booleans.")
        if max_context_tokens <= reserve_output_tokens:
            raise ValueError("max_context_tokens must exceed reserve_output_tokens.")
        if keep_recent < 1:
            raise ValueError("keep_recent must be at least 1.")
        if max_summary_tokens < 24:
            raise ValueError("max_summary_tokens must be at least 24.")

        self.frozen_prefix = frozen_prefix
        self.max_context_tokens = max_context_tokens
        self.reserve_output_tokens = reserve_output_tokens
        self.available_input_budget = max_context_tokens - reserve_output_tokens
        self.keep_recent = keep_recent
        self.max_summary_tokens = max_summary_tokens
        self.max_tool_observation_chars = max_tool_observation_chars
        self.redact_pii = redact_pii
        self.counter = counter or BilingualTokenCounter()

        self._initial_prefix_sha256 = self.frozen_prefix.prefix_sha256
        self._frozen_prefix_block = self.frozen_prefix.canonical_payload()
        self._frozen_prefix_tokens = self.counter.count_message_tokens("system", self._frozen_prefix_block)
        if self._frozen_prefix_tokens >= self.available_input_budget:
            raise ValueError(
                f"Frozen prefix ({self._frozen_prefix_tokens} tokens) leaves zero budget inside "
                f"available_input_budget={self.available_input_budget}."
            )

        # Strictly monotonic turn counter — never derived from len(self.messages)!
        self._next_turn_id: int = 0
        self._assigned_turn_ids: list[int] = []
        self.scratchpad: dict[str, ScratchpadFact] = {}
        self.messages: list[ContextMessage] = []
        self._summary_entries: list[str] = []
        self.compaction_events: list[CompactionEvent] = []
        self.telemetry: list[TurnTelemetry] = []

    @property
    def prefix_sha256(self) -> str:
        """Current SHA-256 of the immutable frozen prefix."""
        return self.frozen_prefix.prefix_sha256

    @property
    def frozen_prefix_tokens(self) -> int:
        return self._frozen_prefix_tokens

    @property
    def compacted_summary(self) -> str:
        return " | ".join(self._summary_entries)

    @property
    def compactions_count(self) -> int:
        return len(self.compaction_events)

    @property
    def assigned_turn_ids(self) -> list[int]:
        return list(self._assigned_turn_ids)

    def set_fact(self, key: str, value: str, *, source_turn_id: int | None = None) -> ScratchpadFact:
        """Pin a verified structured fact into volatile working memory without touching the frozen prefix."""
        cleaned_val = value
        if self.redact_pii:
            cleaned_val, _ = redact_saudi_pii(value)
        fact = ScratchpadFact(
            key=key,
            value=cleaned_val,
            source_turn_id=self._next_turn_id if source_turn_id is None else source_turn_id,
            pinned=True,
        )
        self.scratchpad[key] = fact
        self._compact_if_needed()
        return fact

    def _render_volatile_state_block(self) -> str:
        sections: list[str] = []
        if self.scratchpad:
            facts = "; ".join(f"{k}={self.scratchpad[k].value}" for k in sorted(self.scratchpad))
            sections.append(f"Pinned Scratchpad Facts: {facts}")
        if self._summary_entries:
            sections.append(f"Compacted Earlier Turns: {self.compacted_summary}")
        return "\n".join(sections)

    def volatile_state_tokens(self) -> int:
        block = self._render_volatile_state_block()
        if not block:
            return 0
        return self.counter.count_message_tokens("system", block)

    def total_input_tokens(self) -> int:
        """Exact input token total across frozen prefix, volatile scratchpad/summary, and active turns."""
        rolling_tokens = sum(msg.token_count for msg in self.messages)
        return self._frozen_prefix_tokens + self.volatile_state_tokens() + rolling_tokens

    def add_message(
        self,
        role: Literal["user", "assistant", "tool"],
        content: str,
        *,
        tool_call_id: str | None = None,
    ) -> ContextMessage:
        """Append a turn with monotonic turn_id, optional PII redaction, tool truncation, and budget compaction."""
        cleaned = content.strip()
        if not cleaned:
            raise ValueError("Message content must not be empty.")

        redactions = 0
        if self.redact_pii:
            cleaned, redactions = redact_saudi_pii(cleaned)

        truncated = False
        if role == "tool" and len(cleaned) > self.max_tool_observation_chars:
            cleaned, truncated = truncate_tool_observation(cleaned, max_chars=self.max_tool_observation_chars)

        # Monotonic ID prevents turn_id collisions after sliding-window eviction.
        self._next_turn_id += 1
        turn_id = self._next_turn_id
        self._assigned_turn_ids.append(turn_id)

        msg = ContextMessage(
            turn_id=turn_id,
            role=role,
            content=cleaned,
            token_count=self.counter.count_message_tokens(role, cleaned),
            tool_call_id=tool_call_id,
            truncated=truncated,
            redactions=redactions,
        )
        self.messages.append(msg)
        self._compact_if_needed()

        total_now = self.total_input_tokens()
        cache_stable = self.frozen_prefix.prefix_sha256 == self._initial_prefix_sha256
        self.telemetry.append(
            TurnTelemetry(
                turn_id=turn_id,
                role=role,
                total_input_tokens=total_now,
                frozen_prefix_tokens=self._frozen_prefix_tokens,
                volatile_tokens=total_now - self._frozen_prefix_tokens,
                available_input_budget=self.available_input_budget,
                compactions_total=self.compactions_count,
                prefix_cache_stable=cache_stable,
            )
        )
        return msg

    def _trim_summary_to_budget(self) -> int:
        """Keep the rolling compacted summary strictly bounded by max_summary_tokens."""
        while self._summary_entries and self.counter.count_tokens(self.compacted_summary) > self.max_summary_tokens:
            if len(self._summary_entries) > 1:
                self._summary_entries.pop(0)
            else:
                # Trim the single remaining entry conservatively so summary never breaches cap.
                entry = self._summary_entries[0]
                words = entry.split()
                if len(words) <= 4:
                    break
                self._summary_entries[0] = " ".join(words[:-2]) + "..."
        return self.counter.count_tokens(self.compacted_summary)

    def _compact_if_needed(self) -> None:
        """Evict oldest rolling turns when input exceeds available_input_budget while preserving frozen prefix."""
        while self.total_input_tokens() > self.available_input_budget and len(self.messages) > self.keep_recent:
            tokens_before = self.total_input_tokens()
            sha_before = self.frozen_prefix.prefix_sha256

            evicted = self.messages.pop(0)
            snippet = " ".join(evicted.content.split())[:64]
            self._summary_entries.append(f"[T{evicted.turn_id}:{evicted.role}] {snippet}")
            summary_toks = self._trim_summary_to_budget()

            sha_after = self.frozen_prefix.prefix_sha256
            if sha_before != sha_after:
                raise RuntimeError("Cache-prefix invariant violated during compaction!")

            tokens_after = self.total_input_tokens()
            self.compaction_events.append(
                CompactionEvent(
                    evicted_turn_id=evicted.turn_id,
                    evicted_role=evicted.role,
                    tokens_before=tokens_before,
                    tokens_after=tokens_after,
                    prefix_sha256_before=sha_before,
                    prefix_sha256_after=sha_after,
                    summary_tokens_after=summary_toks,
                )
            )

    def render_prompt_window(self) -> list[dict[str, Any]]:
        """Render provider-ready messages with immutable frozen_prefix strictly at index 0."""
        window: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": self._frozen_prefix_block,
                "cache_control": {"type": "ephemeral"},
                "prefix_sha256": self.prefix_sha256,
            }
        ]
        volatile_block = self._render_volatile_state_block()
        if volatile_block:
            window.append({"role": "system", "content": volatile_block})
        for msg in self.messages:
            item: dict[str, Any] = {
                "role": msg.role,
                "content": msg.content,
                "turn_id": msg.turn_id,
            }
            if msg.tool_call_id is not None:
                item["tool_call_id"] = msg.tool_call_id
            window.append(item)
        return window

    def is_turn_id_strictly_monotonic(self) -> bool:
        """Verify all assigned turn IDs are strictly increasing with zero duplicates."""
        ids = self._assigned_turn_ids
        return all(ids[i] < ids[i + 1] for i in range(len(ids) - 1)) and len(ids) == len(set(ids))

    def compute_session_stats(self) -> SessionBudgetStats:
        """Compute NumPy-backed token distribution and prefix-cache stability telemetry."""
        if self.telemetry:
            totals = np.asarray([t.total_input_tokens for t in self.telemetry], dtype=np.float64)
            stable_flags = np.asarray([1.0 if t.prefix_cache_stable else 0.0 for t in self.telemetry], dtype=np.float64)
            mean_tok = round(float(np.mean(totals)), 2)
            p95_tok = round(float(np.percentile(totals, 95)), 2)
            max_tok = int(np.max(totals))
            std_tok = round(float(np.std(totals)), 2)
            hit_ratio = round(float(np.mean(stable_flags)), 4)
        else:
            mean_tok = 0.0
            p95_tok = 0.0
            max_tok = 0
            std_tok = 0.0
            hit_ratio = 1.0

        peak_util = round((max_tok / self.available_input_budget) * 100.0, 2) if max_tok else 0.0
        return SessionBudgetStats(
            total_turns=len(self._assigned_turn_ids),
            active_messages=len(self.messages),
            evicted_messages=len(self.compaction_events),
            compactions_count=self.compactions_count,
            max_context_tokens=self.max_context_tokens,
            reserve_output_tokens=self.reserve_output_tokens,
            available_input_budget=self.available_input_budget,
            frozen_prefix_tokens=self._frozen_prefix_tokens,
            mean_tokens=mean_tok,
            p95_tokens=p95_tok,
            max_tokens_seen=max_tok,
            std_tokens=std_tok,
            peak_utilization_pct=peak_util,
            prefix_cache_hit_ratio=hit_ratio,
            prefix_sha256=self.prefix_sha256,
            monotonic_turn_ids=self.is_turn_id_strictly_monotonic(),
        )


def build_default_frozen_prefix() -> FrozenPrefix:
    """Create a realistic Saudi cloud-ops frozen prefix with sorted tool schemas."""
    return FrozenPrefix(
        system_prompt=(
            "You are a Saudi cloud operations assistant. Preserve verified ticket IDs and regions, "
            "report evidence from tools accurately, and never fabricate remediation actions."
        ),
        static_policy="Never echo customer PII or raw API keys. Keep answers grounded in tool output.",
        tool_schemas=[
            {
                "name": "check_gateway_health",
                "parameters": {
                    "type": "object",
                    "properties": {"region": {"type": "string"}},
                    "required": ["region"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "inspect_redis_cluster",
                "parameters": {
                    "type": "object",
                    "properties": {"cluster_id": {"type": "string"}},
                    "required": ["cluster_id"],
                    "additionalProperties": False,
                },
            },
        ],
    )


def default_bilingual_pairs() -> list[tuple[str, str, str]]:
    """Return semantically matched EN/AR operational sentences for tiktoken footprint measurement."""
    return [
        (
            "gateway_check",
            "Check payment gateway latency in Riyadh region after TLS certificate rotation.",
            "تحقق من كمون بوابة الدفع في منطقة الرياض بعد تدوير شهادة الأمان.",
        ),
        (
            "redis_eviction",
            "Redis cluster memory reached 94 percent with high key evictions per minute.",
            "وصل استهلاك ذاكرة عنقود ريديس إلى أربعة وتسعين بالمئة مع طرد مرتفع للمفاتيح في الدقيقة.",
        ),
        (
            "incident_summary",
            "Preserve ticket INC-404 and escalate to the database reliability team immediately.",
            "حافظ على رقم التذكرة INC-404 وصعّد الحادثة إلى فريق موثوقية قواعد البيانات فوراً.",
        ),
    ]


def default_incident_turns() -> list[tuple[Literal["user", "assistant", "tool"], str]]:
    """Return a realistic 8-turn bilingual cloud-ops incident session (including oversized tool log & PII)."""
    oversized_log = (
        "gateway_status=degraded error_rate=12.4% upstream=redis-cluster-02 "
        "oncall_mobile=+966512345678 customer_id=1045678901 trace_hash=a1b2c3d4109876543210ff "
        + ("shard_timeout=420ms retry_queue=184 " * 14)
    )
    return [
        ("user", "تحقق من ارتفاع أخطاء بوابة الدفع في منطقة الرياض بعد تحديث الشهادة الأمنية."),
        ("tool", oversized_log),
        ("assistant", "تم رصد تدهور في بوابة الدفع بنسبة أخطاء 12.4% مع ضغط على redis-cluster-02."),
        ("user", "افحص استهلاك الذاكرة في redis-cluster-02 وتأكد من بقاء رقم التذكرة INC-404."),
        ("tool", "redis_check: cluster=redis-cluster-02 memory_used=94% evictions=1840/min p99_ms=310"),
        ("assistant", "الذاكرة في redis-cluster-02 وصلت إلى 94% مع 1840 عملية طرد في الدقيقة."),
        ("user", "لخّص السبب الجذري والتوصية التشغيلية النهائية باللغتين العربية والإنجليزية."),
        ("assistant", "السبب الجذري امتلاء ذاكرة Redis؛ يوصى بتوسيع العنقود فوراً للتذكرة INC-404."),
    ]


def run_budget_sweep(
    budgets: list[int],
    *,
    reserve_output_tokens: int = 120,
    keep_recent: int = 2,
) -> list[SessionBudgetStats]:
    """Run the same multi-turn incident session across multiple max_context_tokens budgets."""
    prefix = build_default_frozen_prefix()
    turns = default_incident_turns()
    counter = BilingualTokenCounter()
    results: list[SessionBudgetStats] = []
    for max_ctx in budgets:
        mgr = CacheAwareContextManager(
            frozen_prefix=prefix,
            max_context_tokens=max_ctx,
            reserve_output_tokens=reserve_output_tokens,
            keep_recent=keep_recent,
            counter=counter,
        )
        mgr.set_fact("ticket_id", "INC-404")
        mgr.set_fact("region", "me-central-1")
        for role, text in turns:
            mgr.add_message(role, text)
        results.append(mgr.compute_session_stats())
    return results


def main() -> int:
    counter = BilingualTokenCounter()
    bilingual = measure_bilingual_footprint(default_bilingual_pairs(), counter=counter)
    print(
        f"Tokenizer={bilingual.encoding_name} (fallback={bilingual.is_fallback}) | "
        f"Mean AR/EN token ratio={bilingual.mean_ar_to_en_ratio}x "
        f"(max={bilingual.max_ar_to_en_ratio}x)"
    )

    mgr = CacheAwareContextManager(
        frozen_prefix=build_default_frozen_prefix(),
        max_context_tokens=460,
        reserve_output_tokens=120,
        keep_recent=2,
        max_summary_tokens=65,
        counter=counter,
    )
    mgr.set_fact("ticket_id", "INC-404")
    mgr.set_fact("region", "me-central-1")

    added_messages = [mgr.add_message(role, text) for role, text in default_incident_turns()]
    tool_msg = added_messages[1]

    stats = mgr.compute_session_stats()
    window = mgr.render_prompt_window()
    joined = "\n".join(str(m["content"]) for m in window)

    print(
        f"Budget={stats.max_tokens_seen}/{stats.available_input_budget} input tokens "
        f"(reserve_output={stats.reserve_output_tokens}) | "
        f"mean={stats.mean_tokens} | p95={stats.p95_tokens} | "
        f"compactions={stats.compactions_count} | "
        f"cache_hit_ratio={stats.prefix_cache_hit_ratio:.0%}"
    )
    print(f"Prefix SHA-256={stats.prefix_sha256[:16]}... | Monotonic turn_ids={mgr.assigned_turn_ids}")

    assert mgr.total_input_tokens() <= mgr.available_input_budget
    assert stats.compactions_count >= 1
    assert stats.prefix_cache_hit_ratio == 1.0
    assert stats.monotonic_turn_ids is True
    assert "INC-404" in joined and "me-central-1" in joined
    assert "+966512345678" not in tool_msg.content and "1045678901" not in tool_msg.content
    assert "a1b2c3d4109876543210ff" in tool_msg.content  # hex-safe boundary preserved trace hash
    assert tool_msg.truncated is True and tool_msg.redactions == 2
    assert "+966512345678" not in joined and "1045678901" not in joined
    print("Station 04 checks passed: Monotonic turn_ids, frozen cache prefix & tiktoken budget verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
