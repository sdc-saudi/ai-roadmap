#!/usr/bin/env python3
"""Station 02 Example: Bilingual token estimator, sliding-window context trimmer, and cost calculator."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Message:
    role: str  # "system" | "user" | "assistant"
    content: str


def estimate_tokens(text: str) -> int:
    """Estimate token count accounting for higher token density in Arabic/non-ASCII text."""
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii_chars = len(text) - ascii_chars
    # Approximate ratios: ~4 chars/token for English, ~1.8 chars/token for Arabic, plus overhead
    return max(1, math.ceil(ascii_chars / 4.0 + non_ascii_chars / 1.8) + 3)


def estimate_cost_usd(
    input_tokens: int,
    output_tokens: int,
    input_per_1m: float = 0.15,
    output_per_1m: float = 0.60,
) -> float:
    """Compute estimated API request cost in USD."""
    return round((input_tokens / 1_000_000) * input_per_1m + (output_tokens / 1_000_000) * output_per_1m, 6)


def trim_conversation(
    system_prompt: str,
    history: list[Message],
    current_user_msg: str,
    context_limit: int,
    reserve_output_tokens: int = 250,
) -> tuple[list[Message], int]:
    """Keep system prompt + current user query, filling newest history turns within budget."""
    sys_msg = Message("system", system_prompt)
    cur_msg = Message("user", current_user_msg)
    fixed_tokens = estimate_tokens(sys_msg.content) + estimate_tokens(cur_msg.content)
    available_for_history = context_limit - reserve_output_tokens - fixed_tokens
    if available_for_history < 0:
        raise ValueError("Context limit too small for system prompt + current query + output reserve.")

    selected_reversed: list[Message] = []
    used_history_tokens = 0
    for msg in reversed(history):
        msg_tokens = estimate_tokens(msg.content)
        if used_history_tokens + msg_tokens > available_for_history:
            break
        selected_reversed.append(msg)
        used_history_tokens += msg_tokens

    final_messages = [sys_msg, *reversed(selected_reversed), cur_msg]
    total_input_tokens = fixed_tokens + used_history_tokens
    return final_messages, total_input_tokens


def main() -> int:
    en_text = "Explain how vector indexing improves retrieval latency in production systems."
    ar_text = "اشرح كيف تساعد فهرسة المتجهات على تقليل زمن استجابة البحث الدلالي في الإنتاج."
    print(f"Estimated EN tokens: {estimate_tokens(en_text)} | AR tokens: {estimate_tokens(ar_text)}")

    history = [
        Message("user", "أول سؤال قديم عن تثبيت بايثون على نظام لينكس من الأسبوع الماضي."),
        Message("assistant", "استخدم الأمر python3 -m venv .venv ثم source .venv/bin/activate لتفعيل البيئة."),
        Message("user", "ما هو الفرق بين temperature 0 و temperature 0.8؟"),
        Message("assistant", "القيمة 0 تعطي استقراراً وتكرارية عالية بينما 0.8 تزيد التنوع في الإجابات."),
    ]
    trimmed, input_toks = trim_conversation(
        system_prompt="You are a concise Saudi AI Engineering mentor.",
        history=history,
        current_user_msg="الآن لخّص متى أستخدم temperature=0.",
        context_limit=380,
        reserve_output_tokens=200,
    )
    cost = estimate_cost_usd(input_tokens=input_toks, output_tokens=150)

    print(f"Trimmed messages kept: {len(trimmed)} (total input tokens={input_toks}, est cost=${cost:.6f})")
    for m in trimmed:
        print(f"  [{m.role}] {m.content}")

    assert trimmed[0].role == "system", "System prompt must always be preserved"
    assert trimmed[-1].content.startswith("الآن لخّص"), "Current query must always be last"
    assert estimate_tokens(ar_text) > estimate_tokens(en_text) * 0.8
    assert input_toks + 200 <= 380
    print("\nAll token budget & context window assertions passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
