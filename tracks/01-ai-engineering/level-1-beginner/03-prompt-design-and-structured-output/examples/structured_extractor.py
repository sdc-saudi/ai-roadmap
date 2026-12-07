#!/usr/bin/env python3
"""Station 03 Example: Structured JSON extractor with fenced-output cleanup and 1-retry error repair."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

ALLOWED_CATEGORIES = {"billing", "technical", "account", "general"}
ALLOWED_PRIORITIES = {"low", "medium", "high"}
FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


@dataclass(frozen=True)
class TicketExtraction:
    category: str
    priority: str
    summary: str
    needs_human: bool


def strip_markdown_fences(raw_text: str) -> str:
    """Remove optional ```json ... ``` wrappers around LLM JSON responses."""
    return FENCE_RE.sub("", raw_text.strip()).strip()


def validate_ticket_json(raw_text: str) -> TicketExtraction:
    """Parse JSON and strictly enforce schema keys, types, and enum values."""
    cleaned = strip_markdown_fences(raw_text)
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("Top-level JSON must be an object.")

    cat = data.get("category")
    prio = data.get("priority")
    summary = data.get("summary")
    needs_human = data.get("needs_human")

    if cat not in ALLOWED_CATEGORIES:
        raise ValueError(f"category must be one of {sorted(ALLOWED_CATEGORIES)}, got {cat!r}")
    if prio not in ALLOWED_PRIORITIES:
        raise ValueError(f"priority must be one of {sorted(ALLOWED_PRIORITIES)}, got {prio!r}")
    if not isinstance(summary, str) or len(summary.strip()) < 5:
        raise ValueError("summary must be a non-empty string of at least 5 characters.")
    if not isinstance(needs_human, bool):
        raise ValueError("needs_human must be a boolean.")

    return TicketExtraction(category=cat, priority=prio, summary=summary.strip(), needs_human=needs_human)


class FlakyThenValidExtractorModel:
    """Simulates a model that returns invalid enum on attempt 1 and repairs it when given feedback."""

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, prompt: str, repair_error: str | None = None) -> str:
        self.calls += 1
        if repair_error is None:
            # First attempt returns Markdown fences + invalid priority "urgent"
            return '```json\n{"category": "billing", "priority": "urgent", "summary": "Duplicate invoice charge", "needs_human": true}\n```'
        # Second attempt receives exact validation feedback and fixes the enum
        return json.dumps(
            {
                "category": "billing",
                "priority": "high",
                "summary": "Duplicate invoice charge requires refund",
                "needs_human": True,
            },
            ensure_ascii=False,
        )


def extract_with_repair(model: FlakyThenValidExtractorModel, ticket_text: str, max_repairs: int = 1) -> TicketExtraction:
    """Attempt structured extraction with bounded validation-error repair."""
    prompt = f"Extract JSON for <ticket>{ticket_text}</ticket>"
    last_error: str | None = None

    for attempt in range(max_repairs + 1):
        raw = model.generate(prompt, repair_error=last_error)
        try:
            return validate_ticket_json(raw)
        except (json.JSONDecodeError, ValueError) as exc:
            last_error = str(exc)
            print(f"  Attempt {attempt + 1} failed validation: {last_error}")

    raise RuntimeError(f"Structured extraction failed after {max_repairs + 1} attempts: {last_error}")


def main() -> int:
    model = FlakyThenValidExtractorModel()
    result = extract_with_repair(model, "تم خصم مبلغ الاشتراك مرتين من بطاقتي اليوم!")
    print("Final validated extraction:", result)

    # Also test valid Markdown-fenced response directly
    direct = validate_ticket_json(
        '```json\n{"category": "technical", "priority": "medium", "summary": "API timeout on upload", "needs_human": false}\n```'
    )
    assert result.priority == "high" and result.needs_human is True
    assert model.calls == 2
    assert direct.category == "technical"
    print("All structured extraction & repair checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
