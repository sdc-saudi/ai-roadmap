#!/usr/bin/env python3
"""Station 08 Example: Typed LLM API Adapter with JSON Schema Validation and Repair Loop."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Protocol


class LLMAdapter(Protocol):
    def generate_json(self, prompt: str, repair_error: str | None = None) -> str:
        ...


@dataclass
class MockRepairingLLMAdapter:
    """Offline mock simulating malformed first response followed by repaired valid JSON."""

    calls: int = 0

    def generate_json(self, prompt: str, repair_error: str | None = None) -> str:
        self.calls += 1
        # Simulate markdown-wrapped invalid JSON on first attempt for complex query
        if repair_error is None and "broken_first" in prompt:
            return '```json\n{"intent": "rag_query", "language": "ar", "confidence": 1.45}\n```'

        is_ar = any("\u0600" <= ch <= "\u06FF" for ch in prompt)
        payload = {
            "intent": "rag_query" if ("rag" in prompt.lower() or "استرجاع" in prompt) else "summarization",
            "language": "ar" if is_ar else "en",
            "entities": ["RAG", "JSON"] if "rag" in prompt.lower() else ["NLP"],
            "confidence": 0.92,
            "summary": "تحليل طلب المستخدم بصيغة مهيكلة وموثقة." if is_ar else "Structured extraction completed.",
        }
        return json.dumps(payload, ensure_ascii=False)


ALLOWED_INTENTS = {"rag_query", "summarization", "classification"}
ALLOWED_LANGS = {"ar", "en"}


def extract_json_object(raw: str) -> dict[str, Any]:
    """Strip optional markdown code fences and parse JSON object."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("Top-level JSON must be an object.")
    return data


def validate_nlp_schema(data: dict[str, Any]) -> dict[str, Any]:
    """Enforce strict types, allowed enums, and numeric confidence bounds."""
    required = ("intent", "language", "entities", "confidence", "summary")
    for key in required:
        if key not in data:
            raise ValueError(f"Missing required key: {key}")

    if data["intent"] not in ALLOWED_INTENTS:
        raise ValueError(f"Invalid intent: {data['intent']}")
    if data["language"] not in ALLOWED_LANGS:
        raise ValueError(f"Invalid language: {data['language']}")
    if not isinstance(data["entities"], list) or not all(isinstance(x, str) for x in data["entities"]):
        raise ValueError("Field 'entities' must be a list of strings")
    conf = data["confidence"]
    if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not (0.0 <= float(conf) <= 1.0):
        raise ValueError(f"Confidence out of range [0, 1]: {conf}")
    if not isinstance(data["summary"], str) or not data["summary"].strip():
        raise ValueError("Field 'summary' must be a non-empty string")
    return data


@dataclass
class StructuredOutputClient:
    adapter: LLMAdapter
    max_retries: int = 2
    history: list[dict[str, object]] = field(default_factory=list)

    def extract(self, user_text: str) -> dict[str, Any]:
        _api_key = os.getenv("OPENAI_API_KEY")  # Optional live provider hook
        last_err: str | None = None
        for attempt in range(1, self.max_retries + 2):
            raw = self.adapter.generate_json(user_text, repair_error=last_err)
            try:
                parsed = extract_json_object(raw)
                validated = validate_nlp_schema(parsed)
                self.history.append({"attempt": attempt, "status": "ok", "repaired": attempt > 1})
                return validated
            except (json.JSONDecodeError, ValueError) as exc:
                last_err = str(exc)
                self.history.append({"attempt": attempt, "status": "retry", "error": last_err})
        raise RuntimeError(f"Failed schema validation after retries: {last_err}")


def main() -> int:
    client = StructuredOutputClient(adapter=MockRepairingLLMAdapter(), max_retries=2)

    res_clean = client.extract("لخّص مقال معالجة اللغة العربية")
    res_repaired = client.extract("broken_first: بناء نظام RAG للاسترجاع والرد بصيغة JSON")

    print("Clean extraction   :", res_clean)
    print("Repaired extraction:", res_repaired)
    print("Execution trace    :", client.history)
    # Self-Check Assertions
    assert res_clean["intent"] == "summarization" and res_clean["language"] == "ar"
    assert res_repaired["intent"] == "rag_query" and 0.0 <= res_repaired["confidence"] <= 1.0
    assert any(item.get("repaired") is True for item in client.history)
    assert len(client.history) == 3  # 1 clean + 1 failed attempt + 1 repaired attempt
    print("Station 08 checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
