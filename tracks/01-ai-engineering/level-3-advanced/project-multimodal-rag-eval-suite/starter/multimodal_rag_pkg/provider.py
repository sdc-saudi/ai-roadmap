"""Dual-Mode Async Provider (`httpx.AsyncClient` + `respx` VCR Cassette + Complexity Router)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx
import respx

from .schemas import RuntimeMode, StructuredRAGAnswer, to_openai_strict_schema

OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
DEFAULT_CASSETTE_PATH = Path(__file__).resolve().parent.parent / "fixtures" / "recorded_vcr_cassette.json"


def resolve_api_key(secret_name: str = "OPENAI_API_KEY") -> str | None:
    """Resolve provider credentials via Google Colab Secrets (`userdata`) first, then env vars."""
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
    key = None if force_offline else resolve_api_key("OPENAI_API_KEY")
    if key:
        return "MODE=LIVE_API (OPENAI_API_KEY resolved via Colab Secrets / env; live httpx OpenAI Responses API active)"
    return (
        "MODE=OFFLINE_VCR_CASSETTE (recorded OpenAI /v1/responses VCR cassette mounted via respx — "
        "NOT a live remote LLM; real Pillow/PyMuPDF/Qdrant/BM25/OpenTelemetry active)"
    )


def select_model_tier(query: str, modalities: list[str]) -> str:
    """Route routine queries to gpt-4.1-mini and scanned/confidential multi-step queries to gpt-4.1."""
    if "scanned_pdf_vision" in modalities or len(query.split()) >= 16:
        return "gpt-4.1"
    return "gpt-4.1-mini"


class DualModeRAGProvider:
    """Async provider executing real `httpx.AsyncClient` requests against Live OpenAI or isolated `respx` VCR."""

    def __init__(
        self,
        *,
        cassette_path: Path = DEFAULT_CASSETTE_PATH,
        force_offline: bool = False,
    ) -> None:
        self.cassette_path = cassette_path
        self.api_key = None if force_offline else resolve_api_key("OPENAI_API_KEY")
        self.mode: RuntimeMode = "LIVE_API" if self.api_key else "OFFLINE_VCR_CASSETTE"
        self._cassette = json.loads(cassette_path.read_text(encoding="utf-8"))

    async def generate(
        self,
        *,
        messages: list[dict[str, str]],
        query: str,
        top_asset_id: str,
        modalities: list[str],
        simulate_cassette_key: str | None = None,
    ) -> tuple[StructuredRAGAnswer, dict[str, Any]]:
        model = select_model_tier(query, modalities)
        strict_schema = to_openai_strict_schema(StructuredRAGAnswer)
        body = {
            "model": model,
            "input": messages,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "multimodal_rag_answer",
                    "strict": True,
                    "schema": strict_schema,
                }
            },
        }

        if self.mode == "LIVE_API" and not simulate_cassette_key:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(OPENAI_RESPONSES_URL, headers=headers, json=body)
                resp.raise_for_status()
                raw = resp.json()
            text_out = raw.get("output_text") or raw["output"][0]["content"][0]["text"]
            return StructuredRAGAnswer.model_validate_json(text_out), raw

        entry_key = simulate_cassette_key or top_asset_id
        entries = self._cassette["entries"]
        entry = entries.get(entry_key, entries["default_safe"])
        wire_payload = {
            "id": entry["id"],
            "model": entry.get("model", model),
            "status": "completed",
            "finish_reasons": entry.get("finish_reasons", ["stop"]),
            "usage": entry["usage"],
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": json.dumps(entry["output_parsed"], ensure_ascii=False),
                        }
                    ],
                }
            ],
        }
        with respx.MockRouter(assert_all_called=True) as mock_router:
            mock_router.post(OPENAI_RESPONSES_URL).mock(
                return_value=httpx.Response(200, json=wire_payload)
            )
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.post(OPENAI_RESPONSES_URL, json=body)
                resp.raise_for_status()
                raw = resp.json()

        text_out = raw["output"][0]["content"][0]["text"]
        return StructuredRAGAnswer.model_validate_json(text_out), raw
