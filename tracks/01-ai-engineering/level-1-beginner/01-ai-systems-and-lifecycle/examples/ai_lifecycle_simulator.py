#!/usr/bin/env python3
"""Station 01 Example: Modular AI System Lifecycle pipeline (Guard -> Prompt -> Adapter -> Validate -> Telemetry)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Protocol


class ModelAdapter(Protocol):
    """Unified interface decoupling business logic from specific LLM vendors."""

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        ...


class MockLLMAdapter:
    """Deterministic zero-cost adapter for local development and CI tests."""

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        lower = user_prompt.lower()
        if "timeout" in lower or "503" in lower:
            payload = {"category": "infrastructure", "priority": "high", "summary": "Service timeout reported"}
        elif "بيئة" in user_prompt or "venv" in lower:
            payload = {"category": "setup", "priority": "medium", "summary": "Virtual environment guidance needed"}
        else:
            payload = {"category": "general", "priority": "low", "summary": "General inquiry routed"}
        return json.dumps(payload, ensure_ascii=False)


@dataclass(frozen=True)
class TelemetryEvent:
    request_id: str
    status: str
    latency_ms: float
    input_chars: int
    output_chars: int
    error: str | None = None


@dataclass
class AISystemPipeline:
    """Five-stage production-style wrapper around any ModelAdapter."""

    adapter: ModelAdapter
    max_input_chars: int = 800
    telemetry_log: list[TelemetryEvent] = field(default_factory=list)

    def guard_input(self, raw_text: str) -> str:
        cleaned = " ".join(raw_text.split())
        if not cleaned:
            raise ValueError("Input text must not be empty.")
        if len(cleaned) > self.max_input_chars:
            raise ValueError(f"Input exceeds max length ({self.max_input_chars} chars).")
        return cleaned

    def build_prompts(self, cleaned_text: str) -> tuple[str, str]:
        system = "Classify support tickets into JSON keys: category, priority, summary."
        user = f"Ticket: {cleaned_text}"
        return system, user

    def validate_output(self, raw_output: str) -> dict[str, str]:
        data = json.loads(raw_output)
        for key in ("category", "priority", "summary"):
            if key not in data or not isinstance(data[key], str) or not data[key].strip():
                raise ValueError(f"Invalid or missing field: {key}")
        return data

    def run(self, request_id: str, raw_text: str) -> dict[str, str]:
        t0 = time.perf_counter()
        try:
            cleaned = self.guard_input(raw_text)
            sys_p, usr_p = self.build_prompts(cleaned)
            raw_out = self.adapter.generate(sys_p, usr_p)
            validated = self.validate_output(raw_out)
            latency = round((time.perf_counter() - t0) * 1000, 3)
            self.telemetry_log.append(
                TelemetryEvent(request_id, "ok", latency, len(cleaned), len(raw_out))
            )
            return validated
        except Exception as exc:
            latency = round((time.perf_counter() - t0) * 1000, 3)
            self.telemetry_log.append(
                TelemetryEvent(request_id, "error", latency, len(raw_text), 0, str(exc))
            )
            raise


def main() -> int:
    pipeline = AISystemPipeline(adapter=MockLLMAdapter())

    res1 = pipeline.run("REQ-01", "  تطبيق venv لا يعمل في لينكس ")
    res2 = pipeline.run("REQ-02", "API returns 503 timeout on heavy batch")
    print("REQ-01 Output:", res1)
    print("REQ-02 Output:", res2)

    try:
        pipeline.run("REQ-03", "   ")
        raise AssertionError("Empty input should fail InputGuard")
    except ValueError as err:
        print("REQ-03 Guarded Error:", err)

    print("\nTelemetry Log:")
    for ev in pipeline.telemetry_log:
        print(" ", ev)

    assert res1["category"] == "setup"
    assert res2["priority"] == "high"
    assert len(pipeline.telemetry_log) == 3
    assert sum(1 for e in pipeline.telemetry_log if e.status == "ok") == 2
    print("\nAll AI lifecycle pipeline checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
