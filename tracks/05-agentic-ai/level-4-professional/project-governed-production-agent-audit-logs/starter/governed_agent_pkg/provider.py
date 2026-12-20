"""Level 4 Capstone: Dual-Mode LLM Provider (`httpx` + `respx` VCR), `strict: true` Schema & `tiktoken`."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Literal

import httpx
import respx
import tiktoken
from pydantic import BaseModel, ConfigDict, Field

from .resilience import TransientUpstreamError

OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
DEFAULT_MODEL = "gpt-5.4-mini"
DEFAULT_CASSETTE_PATH = (
    Path(__file__).resolve().parent.parent / "fixtures" / "recorded_governed_cassette.json"
)


def resolve_api_key(env_var: str = "OPENAI_API_KEY") -> tuple[str | None, str]:
    """Resolve an API key from environment or Google Colab userdata secrets."""
    val = os.environ.get(env_var, "").strip()
    if val:
        return val, f"env:{env_var}"
    if "google.colab" in sys.modules or bool(os.environ.get("COLAB_RELEASE_TAG")):
        try:
            from google.colab import userdata  # type: ignore[import-not-found]

            secret = userdata.get(env_var)
            if secret and str(secret).strip():
                return str(secret).strip(), f"colab_userdata:{env_var}"
        except Exception:
            pass
    return None, "vcr_cassette"


def _enforce_strict_node(node: Any) -> Any:
    if isinstance(node, list):
        return [_enforce_strict_node(item) for item in node]
    if not isinstance(node, dict):
        return node
    cleaned: dict[str, Any] = {}
    for k, v in node.items():
        if k == "default":
            continue
        cleaned[k] = _enforce_strict_node(v)
    if cleaned.get("type") == "object" or "properties" in cleaned:
        props = cleaned.get("properties", {})
        if isinstance(props, dict):
            cleaned["additionalProperties"] = False
            cleaned["required"] = list(props.keys())
    return cleaned


def build_openai_strict_schema(model_cls: type[BaseModel], schema_name: str) -> dict[str, Any]:
    """Recursively build an OpenAI Responses API `strict: true` schema with zero `default` keys."""
    return {
        "type": "json_schema",
        "name": schema_name,
        "strict": True,
        "schema": _enforce_strict_node(model_cls.model_json_schema()),
    }


class GovernedAgentPlan(BaseModel):
    """Structured LLM decision schema returned under OpenAI `strict: true`."""

    model_config = ConfigDict(extra="forbid")

    intent: Literal["lookup_account", "disburse_refund"]
    tool_name: Literal["lookup_account_summary", "execute_refund_disbursement"]
    account_id: str = Field(pattern=r"^ACC-\d{4,6}$")
    amount_sar: float = Field(ge=0.0, le=25_000.0)
    reason: str = Field(min_length=4, max_length=240)
    external_url: str = Field(max_length=400)
    workspace_path: str = Field(max_length=240)
    assistant_reply: str = Field(min_length=4, max_length=400)


class DualModeGovernedProvider:
    """Calls OpenAI Responses API live or via `respx` VCR with `tiktoken` token/cost accounting."""

    def __init__(
        self,
        *,
        mode: Literal["VCR", "LIVE_API"] = "VCR",
        cassette_path: Path = DEFAULT_CASSETTE_PATH,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
    ) -> None:
        self.mode = mode
        self.model = model
        self.cassette = json.loads(cassette_path.read_text(encoding="utf-8"))
        resolved_key, key_source = resolve_api_key("OPENAI_API_KEY")
        self.api_key = api_key or resolved_key
        self.key_source = key_source
        self._encoding = tiktoken.get_encoding("o200k_base")
        self.last_request_payload: dict[str, Any] | None = None
        self.simulated_failures_remaining: int = 0

    def count_prompt_tokens(self, text: str) -> int:
        return len(self._encoding.encode(text))

    async def generate_plan(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        vcr_turn_key: str,
    ) -> tuple[GovernedAgentPlan, dict[str, Any]]:
        if self.simulated_failures_remaining > 0:
            self.simulated_failures_remaining -= 1
            raise TransientUpstreamError("Simulated HTTP 503 upstream provider outage")

        strict_fmt = build_openai_strict_schema(GovernedAgentPlan, "governed_agent_plan")
        payload: dict[str, Any] = {
            "model": self.model,
            "input": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "text": {"format": strict_fmt},
        }
        self.last_request_payload = payload

        if self.mode == "LIVE_API":
            if not self.api_key:
                raise RuntimeError("LIVE_API mode requires OPENAI_API_KEY in env or Colab userdata.")
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    OPENAI_RESPONSES_URL,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json=payload,
                )
                if resp.status_code in {429, 500, 502, 503, 504}:
                    raise TransientUpstreamError(f"Transient upstream HTTP {resp.status_code}")
                resp.raise_for_status()
                raw = resp.json()
        else:
            turn = self.cassette["turns"][vcr_turn_key]
            with respx.mock(assert_all_called=True) as router:
                router.post(OPENAI_RESPONSES_URL).mock(
                    return_value=httpx.Response(200, json=turn["response"])
                )
                async with httpx.AsyncClient(timeout=10.0) as client:
                    resp = await client.post(OPENAI_RESPONSES_URL, json=payload)
                    resp.raise_for_status()
                    raw = resp.json()

        plan = GovernedAgentPlan.model_validate_json(raw["output"][0]["content"][0]["text"])
        usage = dict(raw.get("usage", {}))
        usage["tiktoken_prompt_tokens"] = self.count_prompt_tokens(system_prompt + user_prompt)
        return plan, usage
