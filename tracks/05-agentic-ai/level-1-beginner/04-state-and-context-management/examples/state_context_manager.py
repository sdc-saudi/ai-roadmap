#!/usr/bin/env python3
"""Station 04: Bounded AgentState, Sliding-Window Context Compaction & Structured Scratchpad."""

from __future__ import annotations

from dataclasses import dataclass, field


def estimate_tokens(text: str) -> int:
    """Rough deterministic token estimator working cleanly for English and Arabic."""
    words = len(text.split())
    chars_est = (len(text) + 3) // 4
    return max(1, max(words, chars_est))


@dataclass(frozen=True)
class Message:
    role: str  # "system" | "user" | "assistant" | "tool"
    content: str
    turn_id: int


@dataclass
class AgentState:
    """Bounded context & scratchpad manager preventing silent overflow and fact drift."""

    system_prompt: str
    max_tokens: int = 240
    keep_recent: int = 3
    scratchpad: dict[str, str] = field(default_factory=dict)
    compacted_summary: str = ""
    messages: list[Message] = field(default_factory=list)
    compactions_count: int = 0

    def set_fact(self, key: str, value: str) -> None:
        self.scratchpad[key] = value

    def add_message(self, role: str, content: str) -> None:
        turn_id = len(self.messages) + 1
        self.messages.append(Message(role=role, content=content, turn_id=turn_id))
        self._compact_if_needed()

    def total_tokens(self) -> int:
        parts = [self.system_prompt, self.compacted_summary]
        parts.extend(f"{k}={v}" for k, v in sorted(self.scratchpad.items()))
        parts.extend(f"{m.role}: {m.content}" for m in self.messages)
        return sum(estimate_tokens(p) for p in parts if p)

    def _compact_if_needed(self) -> None:
        while self.total_tokens() > self.max_tokens and len(self.messages) > self.keep_recent:
            evicted = self.messages.pop(0)
            snippet = evicted.content[:48].strip()
            addition = f"[T{evicted.turn_id} {evicted.role}] {snippet}"
            if self.compacted_summary:
                merged = f"{self.compacted_summary}; {addition}"
            else:
                merged = addition
            # Cap rolling summary itself so it never grows unboundedly.
            self.compacted_summary = merged[-120:]
            self.compactions_count += 1

    def render_prompt_window(self) -> list[dict[str, str]]:
        window: list[dict[str, str]] = [{"role": "system", "content": self.system_prompt}]
        if self.scratchpad:
            facts = "; ".join(f"{k}={v}" for k, v in sorted(self.scratchpad.items()))
            window.append({"role": "system", "content": f"Pinned Facts: {facts}"})
        if self.compacted_summary:
            window.append({"role": "system", "content": f"Earlier Summary: {self.compacted_summary}"})
        for m in self.messages:
            window.append({"role": m.role, "content": m.content})
        return window


def main() -> int:
    state = AgentState(
        system_prompt="You are a concise Saudi cloud ops agent. Never drop verified ticket IDs.",
        max_tokens=125,
        keep_recent=2,
    )
    state.set_fact("ticket_id", "INC-404")
    state.set_fact("region", "me-central-1")

    turns = [
        ("user", "تحقق من حالة بوابة الدفع في المنطقة الوسطى بعد تحديث الشهادة الأمنية."),
        ("tool", "gateway_status: degraded, error_rate=12.4%, upstream=redis-cluster-02"),
        ("assistant", "تم رصد بطء في redis-cluster-02 ونسبة أخطاء 12.4% في بوابة الدفع."),
        ("user", "أعد فحص الذاكرة المؤقتة وتأكد من بقاء معرف التذكرة في السياق."),
        ("tool", "redis_check: memory_used=94%, evictions=1840/min, recommended=scale_up"),
        ("assistant", "السبب الجذري هو امتلاء ذاكرة Redis؛ يوصى برفع السعة لتذكرة INC-404."),
    ]
    for role, text in turns:
        state.add_message(role, text)

    rendered = state.render_prompt_window()
    toks = state.total_tokens()
    print(f"Total tokens={toks}/{state.max_tokens} | Compactions={state.compactions_count}")
    for msg in rendered:
        print(f"  [{msg['role']}] {msg['content']}")

    joined = "\n".join(m["content"] for m in rendered)
    assert toks <= state.max_tokens
    assert state.compactions_count >= 1
    assert "INC-404" in joined
    assert "me-central-1" in joined
    assert len(state.messages) >= state.keep_recent
    print("\nStation 04 checks passed: Context stayed bounded while pinned facts survived.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
