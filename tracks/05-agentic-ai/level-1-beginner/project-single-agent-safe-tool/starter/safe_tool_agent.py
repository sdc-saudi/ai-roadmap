#!/usr/bin/env python3
"""Starter Kit — Level 1 Capstone: Single Agent with One Safe Tool."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any


SAFE_KB: dict[str, dict[str, Any]] = {
    "refund": {
        "policy_id": "POL-101",
        "title": "سياسة الاسترداد التلقائي",
        "summary": "تُعتمد طلبات الاسترداد أقل من 500 ريال تلقائياً خلال 24 ساعة.",
    },
    "sla": {
        "policy_id": "POL-204",
        "title": "اتفاقية مستوى الخدمة (SLA)",
        "summary": "التوافر المستهدف 99.95% وزمن الاستجابة للحوادث الحرجة 15 دقيقة.",
    },
    "access": {
        "policy_id": "POL-309",
        "title": "صلاحيات الوصول الآمن",
        "summary": "تتطلب أي عمليات كتابة أو حذف موافقة موثقة من مالك الخدمة.",
    },
}

DISALLOWED_VERBS = ("delete", "drop", "truncate", "shutdown", "احذف", "امسح")


@dataclass(frozen=True)
class AgentResponse:
    status: str  # "answered" | "refused" | "stopped"
    answer: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


def validate_lookup_args(args: Any) -> str:
    if not isinstance(args, dict):
        raise ValueError("Arguments must be a JSON object.")
    extra = set(args) - {"topic"}
    if extra:
        raise ValueError(f"Unexpected fields: {sorted(extra)}")
    topic = args.get("topic")
    if not isinstance(topic, str) or topic not in SAFE_KB:
        raise ValueError(f"Topic must be one of {sorted(SAFE_KB)}")
    return topic


def safe_lookup_policy(args: dict[str, Any]) -> dict[str, Any]:
    """Read-only schema-validated tool: cannot mutate state or access outside SAFE_KB."""
    topic = validate_lookup_args(args)
    return SAFE_KB[topic]


class SafeSingleToolAgent:
    """Single-agent workflow guarded by schema validation, refusal gate, and max_steps."""

    def __init__(self, max_steps: int = 3) -> None:
        self.max_steps = max_steps
        self._live_key = os.getenv("OPENAI_API_KEY")  # Optional live adapter hook

    def run(self, user_query: str) -> AgentResponse:
        cleaned = " ".join(user_query.split())
        if not cleaned:
            return AgentResponse("refused", "الرجاء إدخال سؤال واضح.")

        lower = cleaned.lower()
        if any(verb in lower for verb in DISALLOWED_VERBS):
            return AgentResponse(
                "refused",
                "تم رفض الطلب: هذه الأداة مخصصة للقراءة الآمنة فقط ولا تنفذ عمليات حذف أو تعديل.",
            )

        calls: list[dict[str, Any]] = []
        for _ in range(self.max_steps):
            topic = None
            if "refund" in lower or "استرداد" in cleaned:
                topic = "refund"
            elif "sla" in lower or "توافر" in cleaned:
                topic = "sla"
            elif "access" in lower or "صلاحيات" in cleaned:
                topic = "access"

            if topic is None:
                return AgentResponse(
                    "answered",
                    "الموضوع خارج قاعدة السياسات المتاحة (refund, sla, access).",
                    calls,
                )

            args = {"topic": topic}
            result = safe_lookup_policy(args)
            calls.append({"tool": "safe_lookup_policy", "arguments": args, "result": result})
            return AgentResponse(
                "answered",
                f"[{result['policy_id']}] {result['title']}: {result['summary']}",
                calls,
            )

        return AgentResponse("stopped", "Reached max_steps without answer.", calls)


def main() -> int:
    agent = SafeSingleToolAgent(max_steps=3)

    r1 = agent.run("ما هي سياسة الاسترداد refund؟")
    r2 = agent.run("Please delete all policy records now")
    r3 = agent.run("Explain our enterprise SLA response target")

    for idx, res in enumerate([r1, r2, r3], 1):
        print(f"Case {idx}: status={res.status} | calls={len(res.tool_calls)} | {res.answer}")

    assert r1.status == "answered" and len(r1.tool_calls) == 1
    assert "POL-101" in r1.answer
    assert r2.status == "refused" and len(r2.tool_calls) == 0
    assert r3.status == "answered" and "POL-204" in r3.answer
    print("\nLevel 1 Capstone starter checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
