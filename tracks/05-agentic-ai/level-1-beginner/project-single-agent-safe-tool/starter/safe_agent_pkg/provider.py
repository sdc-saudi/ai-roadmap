"""Dual-mode httpx OpenAI Responses provider and respx VCR cassette router."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
import respx

OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
DEFAULT_MODEL = "gpt-4.1-mini"
DEFAULT_CASSETTE_PATH = Path(__file__).resolve().parent.parent / "fixtures" / "recorded_agent_cassette.json"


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
    """Return an explicit banner separating live API runs from offline respx VCR cassette playback."""
    key = None if force_offline else resolve_api_key("OPENAI_API_KEY")
    if key:
        return (
            "MODE=LIVE_API (OpenAI Responses API via httpx; "
            "credentials resolved from Colab Secrets / environment)"
        )
    return (
        "MODE=OFFLINE_VCR_CASSETTE (Recorded multi-turn HTTP JSON VCR cassette mounted via respx — "
        "deterministic CI/no-key mode, NOT a live API call; set OPENAI_API_KEY for live mode)"
    )


def load_cassette(cassette_path: Path = DEFAULT_CASSETTE_PATH) -> dict[str, Any]:
    """Load recorded OpenAI Responses multi-turn cassette JSON."""
    return json.loads(cassette_path.read_text(encoding="utf-8"))


@contextmanager
def mount_capstone_vcr(cassette_path: Path = DEFAULT_CASSETTE_PATH) -> Iterator[respx.MockRouter]:
    """Mount respx VCR router replaying recorded trajectories keyed by metadata.scenario_id."""
    cassette = load_cassette(cassette_path)
    scenarios: dict[str, Any] = cassette["scenarios"]
    turn_counters: dict[str, int] = {}

    def _dispatch(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        metadata = body.get("metadata") or {}
        scenario_id = str(metadata.get("scenario_id", ""))
        if scenario_id not in scenarios:
            return httpx.Response(404, json={"error": {"message": f"Unknown VCR scenario_id '{scenario_id}'"}})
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
