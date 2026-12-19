"""Dual-mode httpx provider adapter (Live OpenAI Responses API + Recorded respx VCR Cassette)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import httpx
import respx

from .resilience import ProviderHTTPError
from .schemas import export_strict_json_schema

OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
TICKET_TAG_RE = re.compile(r"<ticket_input>\s*(.*?)\s*</ticket_input>", re.DOTALL)


def resolve_api_key(secret_name: str = "OPENAI_API_KEY") -> str | None:
    """Resolve API credentials from Google Colab Secrets (userdata) first, then environment variables."""
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        val = userdata.get(secret_name)
        if val:
            return str(val).strip()
    except Exception:
        pass
    env_val = os.getenv(secret_name)
    return env_val.strip() if env_val else None


def build_runtime_mode_banner(*, force_offline: bool = False) -> str:
    """Return an explicit banner separating Live API calls from Offline Recorded VCR Cassette runs."""
    live_key = None if force_offline else resolve_api_key("OPENAI_API_KEY")
    if live_key:
        return (
            "MODE=LIVE_API (OpenAI Responses Structured Outputs via httpx; "
            "credentials detected from Colab Secrets / env)"
        )
    return (
        "MODE=OFFLINE_VCR_CASSETTE (Deterministic respx HTTP Cassette Fixture ONLY — NOT a live LLM; "
        "set OPENAI_API_KEY or pass --live for live network inference)"
    )


class OpenAIResponsesProvider:
    """Production httpx client targeting OpenAI Responses API with strict JSON Schema output."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        endpoint_url: str = OPENAI_RESPONSES_URL,
        timeout_s: float = 20.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key or resolve_api_key("OPENAI_API_KEY") or "offline-vcr-cassette-token"
        self.endpoint_url = endpoint_url
        self.timeout_s = timeout_s
        self._external_client = http_client

    def build_payload(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        max_output_tokens: int,
        repair_feedback: str | None = None,
    ) -> dict[str, Any]:
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if repair_feedback:
            messages.append(
                {
                    "role": "user",
                    "content": f"<validation_repair_feedback>{repair_feedback}</validation_repair_feedback>",
                }
            )
        return {
            "model": model,
            "input": messages,
            "max_output_tokens": max_output_tokens,
            "temperature": 0.0,
            "text": {"format": export_strict_json_schema()},
        }

    def invoke(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        max_output_tokens: int,
        repair_feedback: str | None = None,
    ) -> dict[str, Any]:
        payload = self.build_payload(
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_output_tokens=max_output_tokens,
            repair_feedback=repair_feedback,
        )
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if self._external_client is not None:
            resp = self._external_client.post(self.endpoint_url, headers=headers, json=payload)
        else:
            with httpx.Client(timeout=self.timeout_s) as client:
                resp = client.post(self.endpoint_url, headers=headers, json=payload)

        if resp.status_code != 200:
            raise ProviderHTTPError(resp.status_code, resp.text[:300])
        return resp.json()


class RecordedVCRRouter:
    """Explicit offline test/demo HTTP cassette mounted via respx.MockRouter (NEVER a live LLM)."""

    def __init__(
        self,
        cassette_path: Path,
        *,
        primary_fault_sequence: list[int] | None = None,
        inject_repair_on_ticket: str | None = None,
    ) -> None:
        self.raw_data = json.loads(cassette_path.read_text(encoding="utf-8"))
        self.responses_by_ticket: dict[str, dict[str, Any]] = self.raw_data["responses_by_ticket"]
        self.repair_before: dict[str, Any] = self.raw_data["repair_scenario"]["invalid_first_attempt"]
        self.repair_after: dict[str, Any] = self.raw_data["repair_scenario"]["repaired_second_attempt"]
        self._fault_queue = list(primary_fault_sequence or [])
        self._inject_repair_ticket = inject_repair_on_ticket
        self.primary_calls = 0
        self.fallback_calls = 0
        self.recorded_requests: list[dict[str, Any]] = []

    def _extract_ticket_text(self, body: dict[str, Any]) -> str:
        for msg in body.get("input", []):
            if msg.get("role") == "user":
                m = TICKET_TAG_RE.search(str(msg.get("content", "")))
                if m:
                    return m.group(1).strip()
        return ""

    def _has_repair_feedback(self, body: dict[str, Any]) -> bool:
        return any("<validation_repair_feedback>" in str(msg.get("content", "")) for msg in body.get("input", []))

    def _handle_request(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = str(body.get("model", ""))
        self.recorded_requests.append(body)

        is_fallback = "nano" in model or "fallback" in model
        if is_fallback:
            self.fallback_calls += 1
        else:
            self.primary_calls += 1
            if self._fault_queue:
                code = int(self._fault_queue.pop(0))
                if code != 200:
                    return httpx.Response(
                        status_code=code,
                        json={"error": {"message": f"vcr injected upstream error {code}", "type": "upstream_error"}},
                    )

        ticket_text = self._extract_ticket_text(body)
        if self._inject_repair_ticket and ticket_text == self._inject_repair_ticket:
            envelope = self.repair_after if self._has_repair_feedback(body) else self.repair_before
            return httpx.Response(status_code=200, json=envelope)

        if ticket_text in self.responses_by_ticket:
            envelope = dict(self.responses_by_ticket[ticket_text])
            envelope["model"] = model
            return httpx.Response(status_code=200, json=envelope)

        return httpx.Response(
            status_code=404,
            json={"error": {"message": f"Ticket not recorded in offline VCR cassette: {ticket_text!r}"}},
        )

    def mount(self, router: respx.MockRouter, endpoint_url: str = OPENAI_RESPONSES_URL) -> respx.Route:
        """Mount the recorded HTTP cassette onto a respx MockRouter."""
        return router.post(endpoint_url).mock(side_effect=self._handle_request)
