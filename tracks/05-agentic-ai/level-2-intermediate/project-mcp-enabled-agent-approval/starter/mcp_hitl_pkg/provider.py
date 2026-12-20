"""Dual-mode async httpx OpenAI Responses provider, respx VCR router, and MCP-to-OpenAI strict schema bridge."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
import respx

from .security import enforce_openai_strict_schema

OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
DEFAULT_MODEL = "gpt-4.1-mini"
DEFAULT_CASSETTE_PATH = (
    Path(__file__).resolve().parent.parent / "fixtures" / "recorded_mcp_agent_cassette.json"
)


def resolve_api_key(secret_name: str = "OPENAI_API_KEY") -> str | None:
    """Resolve API credentials from Google Colab Secrets (userdata) first, then environment variables."""
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        secret = userdata.get(secret_name)
        if secret:
            return str(secret).strip()
    except Exception:
        pass
    env_val = os.getenv(secret_name)
    return env_val.strip() if env_val else None


def build_runtime_mode_banner(*, force_offline: bool = False) -> str:
    """Return an explicit runtime banner separating live API calls from offline respx VCR playback."""
    key = None if force_offline else resolve_api_key("OPENAI_API_KEY")
    if key:
        return (
            "MODE=LIVE_API (OpenAI Responses API via httpx over live FastMCP stdio server; "
            "credentials resolved from Colab Secrets / environment)"
        )
    return (
        "MODE=OFFLINE_VCR_CASSETTE (Recorded multi-turn HTTP JSON VCR cassette via respx + "
        "REAL FastMCP stdio subprocess — deterministic CI/no-key mode, NOT a live LLM API call; "
        "set OPENAI_API_KEY for live LLM mode)"
    )


def mcp_tools_to_openai_strict(mcp_tool_dicts: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Convert discovered MCP tool definitions into OpenAI Responses strict=True function tools."""
    strict_tools: list[dict[str, Any]] = []
    for spec in mcp_tool_dicts:
        raw_schema = dict(spec.get("inputSchema") or {"type": "object", "properties": {}})
        strict_tools.append(
            {
                "type": "function",
                "name": str(spec["name"]),
                "description": str(spec.get("description", "")),
                "strict": True,
                "parameters": enforce_openai_strict_schema(raw_schema),
            }
        )
    return strict_tools


def load_cassette(cassette_path: Path = DEFAULT_CASSETTE_PATH) -> dict[str, Any]:
    """Load recorded multi-turn OpenAI Responses cassette JSON."""
    return json.loads(cassette_path.read_text(encoding="utf-8"))


@contextmanager
def mount_mcp_agent_vcr(cassette_path: Path = DEFAULT_CASSETTE_PATH) -> Iterator[respx.MockRouter]:
    """Mount a respx VCR router replaying recorded MCP agent trajectories keyed by metadata.scenario_id."""
    cassette = load_cassette(cassette_path)
    scenarios: dict[str, Any] = cassette["scenarios"]
    turn_counters: dict[str, int] = {}

    def _dispatch(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        metadata = body.get("metadata") or {}
        scenario_id = str(metadata.get("scenario_id", ""))
        if scenario_id not in scenarios:
            return httpx.Response(
                404,
                json={"error": {"message": f"Unknown VCR scenario_id: {scenario_id!r}"}},
            )
        turns = scenarios[scenario_id]["turns"]
        idx = turn_counters.get(scenario_id, 0)
        if idx >= len(turns):
            return httpx.Response(
                400,
                json={"error": {"message": f"VCR scenario '{scenario_id}' exhausted after {len(turns)} turn(s)"}},
            )
        turn_counters[scenario_id] = idx + 1
        return httpx.Response(200, json=turns[idx])

    with respx.mock(assert_all_called=False) as router:
        router.post(OPENAI_RESPONSES_URL).mock(side_effect=_dispatch)
        yield router
