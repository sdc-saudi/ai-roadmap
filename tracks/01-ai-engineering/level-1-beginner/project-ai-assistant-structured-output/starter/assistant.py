#!/usr/bin/env python3
"""Starter implementation for Level 1 Capstone: AI Assistant with Structured Output."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

ALLOWED_CATEGORIES = {"billing", "technical", "account", "general"}
ALLOWED_PRIORITIES = {"low", "medium", "high"}
ALLOWED_LANGUAGES = {"ar", "en", "mixed"}


@dataclass(frozen=True)
class AssistantOutput:
    category: str
    priority: str
    language: str
    summary: str
    suggested_reply: str


def detect_language(text: str) -> str:
    has_ar = any("\u0600" <= ch <= "\u06FF" for ch in text)
    has_en = any("a" <= ch.lower() <= "z" for ch in text)
    if has_ar and has_en:
        return "mixed"
    return "ar" if has_ar else "en"


class MockAssistantModel:
    """Zero-cost deterministic model used when OPENAI_API_KEY is unset."""

    def complete(self, ticket_text: str, repair_hint: str | None = None) -> str:
        lower = ticket_text.lower()
        lang = detect_language(ticket_text)
        if "invoice" in lower or "فاتورة" in ticket_text or "خصم" in ticket_text:
            cat, prio = "billing", "high"
            reply = "نعتذر عن التكرار، سيتم مراجعة الفاتورة خلال 24 ساعة."
        elif "error" in lower or "503" in lower or "خطأ" in ticket_text:
            cat, prio = "technical", "high"
            reply = "تم تحويل البلاغ للفريق التقني لفحص استقرار الخدمة."
        else:
            cat, prio = "general", "low"
            reply = "شكراً لتواصلك مع فريق الدعم."

        return json.dumps(
            {
                "category": cat,
                "priority": prio,
                "language": lang,
                "summary": ticket_text[:80].strip(),
                "suggested_reply": reply,
            },
            ensure_ascii=False,
        )


def parse_and_validate(raw_json: str) -> AssistantOutput:
    data = json.loads(raw_json)
    if data.get("category") not in ALLOWED_CATEGORIES:
        raise ValueError(f"Invalid category: {data.get('category')}")
    if data.get("priority") not in ALLOWED_PRIORITIES:
        raise ValueError(f"Invalid priority: {data.get('priority')}")
    if data.get("language") not in ALLOWED_LANGUAGES:
        raise ValueError(f"Invalid language: {data.get('language')}")
    for key in ("summary", "suggested_reply"):
        val = data.get(key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Field {key} must be a non-empty string")
    return AssistantOutput(
        category=data["category"],
        priority=data["priority"],
        language=data["language"],
        summary=data["summary"].strip(),
        suggested_reply=data["suggested_reply"].strip(),
    )


def process_ticket(ticket_text: str, max_repairs: int = 1) -> AssistantOutput:
    cleaned = " ".join(ticket_text.split())
    if not cleaned:
        raise ValueError("Ticket text cannot be empty.")

    model = MockAssistantModel()
    _live_key = os.getenv("OPENAI_API_KEY")  # Hook for optional live API adapter
    last_err: str | None = None
    for _ in range(max_repairs + 1):
        raw = model.complete(cleaned, repair_hint=last_err)
        try:
            return parse_and_validate(raw)
        except (json.JSONDecodeError, ValueError) as exc:
            last_err = str(exc)
    raise RuntimeError(f"Validation failed: {last_err}")


def main() -> int:
    samples = [
        "ظهرت لي فاتورة مكررة في حسابي هذا الشهر",
        "Receiving 503 error on API gateway",
        "استفسار عام حول مسارات SDC",
    ]
    for s in samples:
        out = process_ticket(s)
        print(out)

    assert process_ticket(samples[0]).category == "billing"
    assert process_ticket(samples[1]).priority == "high"
    assert process_ticket(samples[2]).language == "mixed"
    print("Starter assistant checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
