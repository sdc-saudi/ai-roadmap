#!/usr/bin/env python3
"""Station 02: Strict Pydantic v2 Tool Registry, Dual-Provider Schema Export & Multi-Turn Parallel Dispatcher."""

from __future__ import annotations

import copy
import json
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
import respx
from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError, field_validator

OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"


def _reject_bool_as_int(value: Any) -> Any:
    """Explicitly reject Python booleans before integer validation (since isinstance(True, int) is True)."""
    if isinstance(value, bool):
        raise ValueError("Boolean values (True/False) are not valid integers; provide an integer instead.")
    return value


class ToolExecutionError(RuntimeError):
    """Structured domain error raised by a tool so the model receives an actionable remediation hint."""

    def __init__(self, error_code: str, message: str, *, hint: str) -> None:
        self.error_code = error_code
        self.message = message
        self.hint = hint
        super().__init__(message)


class MaxTurnsExceededError(RuntimeError):
    """Raised when the multi-turn tool-calling loop reaches max_turns without a final assistant answer."""

    def __init__(self, max_turns: int, total_tool_calls: int) -> None:
        self.max_turns = max_turns
        self.total_tool_calls = total_tool_calls
        super().__init__(f"Tool-calling loop exceeded max_turns={max_turns} after {total_tool_calls} tool call(s).")


class OutageContext(BaseModel):
    """Nested strict outage metadata exercising recursive $defs/$ref schema enforcement."""

    model_config = ConfigDict(extra="forbid")

    region: Literal["me-central-1", "eu-west-1", "us-east-1"] = Field(
        description="Cloud region affected by the service outage."
    )
    incident_id: str = Field(
        pattern=r"^INC-\d{4,}$",
        description="Canonical incident identifier such as INC-2026.",
    )


class CalculateSlaCreditArgs(BaseModel):
    """Strict Pydantic v2 argument contract for SLA credit computation."""

    model_config = ConfigDict(extra="forbid")

    downtime_minutes: StrictInt = Field(
        ge=0,
        le=10080,
        description="Verified outage duration in whole minutes (0 to 10080).",
    )
    tier: Literal["standard", "enterprise"] = Field(
        default="standard",
        description="Customer SLA tier determining SAR compensation rate per minute.",
    )
    context: OutageContext | None = Field(
        default=None,
        description="Optional outage region and incident identifier.",
    )

    @field_validator("downtime_minutes", mode="before")
    @classmethod
    def _guard_bool_downtime(cls, value: Any) -> Any:
        return _reject_bool_as_int(value)


class LookupServiceOwnerArgs(BaseModel):
    """Strict argument contract for resolving the owning engineering team of a service."""

    model_config = ConfigDict(extra="forbid")

    service_id: str = Field(
        min_length=3,
        max_length=64,
        pattern=r"^[a-z0-9][a-z0-9-]{2,63}$",
        description="Canonical lowercase microservice slug (e.g., 'billing-api', 'auth-gateway').",
    )


class CheckServiceSloArgs(BaseModel):
    """Strict argument contract for checking recent SLO compliance and error budget."""

    model_config = ConfigDict(extra="forbid")

    service_id: str = Field(
        min_length=3,
        max_length=64,
        pattern=r"^[a-z0-9][a-z0-9-]{2,63}$",
        description="Canonical lowercase microservice slug.",
    )
    window_days: StrictInt = Field(
        default=30,
        ge=1,
        le=90,
        description="Rolling SLO evaluation window in days (1 to 90).",
    )

    @field_validator("window_days", mode="before")
    @classmethod
    def _guard_bool_window(cls, value: Any) -> Any:
        return _reject_bool_as_int(value)


class ToolResult(BaseModel):
    """Structured tool execution outcome returned to the model for observation or self-correction."""

    model_config = ConfigDict(extra="forbid")

    call_id: str
    tool_name: str
    is_error: bool
    output: dict[str, Any] | None = None
    error_code: str | None = None
    error_message: str | None = None
    hint: str | None = None
    validation_details: list[dict[str, str]] = Field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.is_error

    def to_payload(self) -> dict[str, Any]:
        if not self.is_error:
            return {"is_error": False, "output": self.output}
        payload: dict[str, Any] = {
            "is_error": True,
            "error_code": self.error_code or "TOOL_ERROR",
            "error_message": self.error_message or "Tool execution failed.",
            "hint": self.hint or "Check arguments against the tool schema and retry.",
        }
        if self.validation_details:
            payload["validation_details"] = self.validation_details
        return payload

    def to_openai_function_call_output(self) -> dict[str, Any]:
        """Format as an OpenAI Responses API function_call_output item."""
        return {
            "type": "function_call_output",
            "call_id": self.call_id,
            "output": json.dumps(self.to_payload(), ensure_ascii=False),
        }

    def to_anthropic_tool_result(self) -> dict[str, Any]:
        """Format as an Anthropic Messages API tool_result content block."""
        return {
            "type": "tool_result",
            "tool_use_id": self.call_id,
            "is_error": self.is_error,
            "content": json.dumps(self.to_payload(), ensure_ascii=False),
        }


class AgentRunTrace(BaseModel):
    """Structured trace of a completed multi-turn tool-calling run."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["completed"] = "completed"
    final_answer: str
    turns: int = Field(ge=1)
    tool_results: list[ToolResult] = Field(default_factory=list)
    response_ids: list[str] = Field(default_factory=list)


def resolve_api_key(secret_name: str = "OPENAI_API_KEY") -> str | None:
    """Resolve API credentials from Google Colab Secrets (userdata) first, then environment variables."""
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        secret_val = userdata.get(secret_name)
        if secret_val:
            return str(secret_val).strip()
    except Exception:
        pass
    env_val = os.getenv(secret_name)
    return env_val.strip() if env_val else None


def build_runtime_mode_banner(*, force_offline: bool = False) -> str:
    """Return an explicit runtime banner separating Live API calls from Offline VCR Cassette playback."""
    live_key = None if force_offline else resolve_api_key("OPENAI_API_KEY")
    if live_key:
        return (
            "MODE=LIVE_API (OpenAI Responses API Tool Calling via httpx; "
            "credentials resolved from Colab Secrets / environment)"
        )
    return (
        "MODE=OFFLINE_VCR_CASSETTE (Recorded HTTP JSON VCR Cassette mounted via respx — "
        "deterministic CI/no-key mode, NOT a live API call; set OPENAI_API_KEY for live mode)"
    )


def _enforce_openai_strict_node(node: Any) -> Any:
    """Recursively transform a JSON Schema node to satisfy OpenAI strict=True invariants."""
    if isinstance(node, list):
        return [_enforce_openai_strict_node(item) for item in node]
    if not isinstance(node, dict):
        return node

    if "$ref" in node:
        # OpenAI strict mode requires bare $ref objects with zero sibling keywords.
        return {"$ref": node["$ref"]}

    transformed: dict[str, Any] = {}
    for key, value in node.items():
        if key == "default":
            # OpenAI strict mode forbids default keys on properties.
            continue
        transformed[key] = _enforce_openai_strict_node(value)

    if transformed.get("type") == "object" or "properties" in transformed:
        props = transformed.get("properties", {})
        transformed["type"] = "object"
        transformed["additionalProperties"] = False
        transformed["required"] = list(props.keys())

    return transformed


def enforce_openai_strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy of a JSON Schema recursively complying with OpenAI strict=True rules."""
    return _enforce_openai_strict_node(copy.deepcopy(schema))


@dataclass(frozen=True)
class ToolSpec:
    """Typed tool definition backed by a strict Pydantic v2 argument model."""

    name: str
    description: str
    args_model: type[BaseModel]
    fn: Callable[[Any], dict[str, Any]]

    def to_openai_responses_tool(self) -> dict[str, Any]:
        """Export tool specification for OpenAI Responses API (type='function', strict=True)."""
        strict_params = enforce_openai_strict_schema(self.args_model.model_json_schema())
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "strict": True,
            "parameters": strict_params,
        }

    def to_anthropic_tool(self) -> dict[str, Any]:
        """Export tool specification for Anthropic tool_use (name, description, input_schema)."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": copy.deepcopy(self.args_model.model_json_schema()),
        }


class ToolRegistry:
    """Strict Pydantic v2 tool registry supporting dual-provider schema export and parallel dispatch."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"Duplicate tool name: {spec.name}")
        self._tools[spec.name] = spec

    def tool_names(self) -> list[str]:
        return sorted(self._tools)

    def export_openai_tools(self) -> list[dict[str, Any]]:
        return [self._tools[name].to_openai_responses_tool() for name in self.tool_names()]

    def export_anthropic_tools(self) -> list[dict[str, Any]]:
        return [self._tools[name].to_anthropic_tool() for name in self.tool_names()]

    def dispatch_call(
        self,
        call_id: str,
        tool_name: str,
        raw_arguments: str | dict[str, Any],
    ) -> ToolResult:
        """Validate arguments with Pydantic v2 and invoke the registered tool safely."""
        if not isinstance(tool_name, str) or tool_name not in self._tools:
            available = ", ".join(self.tool_names())
            return ToolResult(
                call_id=call_id,
                tool_name=str(tool_name),
                is_error=True,
                error_code="UNKNOWN_TOOL",
                error_message=f"Tool '{tool_name}' is not registered.",
                hint=f"Call one of the registered tools only: [{available}].",
            )

        if isinstance(raw_arguments, str):
            try:
                parsed_args = json.loads(raw_arguments)
            except json.JSONDecodeError as exc:
                return ToolResult(
                    call_id=call_id,
                    tool_name=tool_name,
                    is_error=True,
                    error_code="MALFORMED_JSON",
                    error_message=f"Malformed JSON in tool arguments: {exc.msg}",
                    hint="Emit a valid UTF-8 JSON object string matching the tool parameters schema.",
                )
        else:
            parsed_args = raw_arguments

        if not isinstance(parsed_args, dict):
            return ToolResult(
                call_id=call_id,
                tool_name=tool_name,
                is_error=True,
                error_code="INVALID_ARGUMENTS_TYPE",
                error_message=f"Tool arguments must be a JSON object, got {type(parsed_args).__name__}.",
                hint="Pass named arguments inside a top-level JSON object ({...}).",
            )

        spec = self._tools[tool_name]
        try:
            validated_args = spec.args_model.model_validate(parsed_args)
        except ValidationError as exc:
            details = [
                {
                    "field": ".".join(str(part) for part in err.get("loc", ())) or "__root__",
                    "message": str(err.get("msg", "Invalid argument")),
                    "type": str(err.get("type", "validation_error")),
                }
                for err in exc.errors()
            ]
            first = details[0]
            return ToolResult(
                call_id=call_id,
                tool_name=tool_name,
                is_error=True,
                error_code="VALIDATION_ERROR",
                error_message=f"Argument validation failed on '{first['field']}': {first['message']}",
                hint="Fix the invalid/missing/extra fields listed in validation_details and retry.",
                validation_details=details,
            )

        try:
            output = spec.fn(validated_args)
            return ToolResult(call_id=call_id, tool_name=tool_name, is_error=False, output=output)
        except ToolExecutionError as exc:
            return ToolResult(
                call_id=call_id,
                tool_name=tool_name,
                is_error=True,
                error_code=exc.error_code,
                error_message=exc.message,
                hint=exc.hint,
            )
        except Exception as exc:
            return ToolResult(
                call_id=call_id,
                tool_name=tool_name,
                is_error=True,
                error_code="TOOL_EXECUTION_ERROR",
                error_message=f"{type(exc).__name__}: {exc}",
                hint="Verify input domain constraints or escalate to an operator.",
            )

    def dispatch_json(self, raw_call_json: str) -> ToolResult:
        """Dispatch a raw JSON tool-call envelope containing id/call_id, name, and arguments."""
        try:
            envelope = json.loads(raw_call_json)
        except json.JSONDecodeError as exc:
            return ToolResult(
                call_id="unknown",
                tool_name="unknown",
                is_error=True,
                error_code="MALFORMED_JSON",
                error_message=f"Malformed JSON call envelope: {exc.msg}",
                hint="Emit a valid JSON object containing 'call_id', 'name', and 'arguments'.",
            )

        if not isinstance(envelope, dict):
            return ToolResult(
                call_id="unknown",
                tool_name="unknown",
                is_error=True,
                error_code="INVALID_CALL_ENVELOPE",
                error_message="Tool call envelope must be a JSON object.",
                hint="Wrap tool calls in a JSON object with 'name' and 'arguments'.",
            )

        call_id = str(envelope.get("call_id") or envelope.get("id") or "call-0")
        name = envelope.get("name")
        arguments = envelope.get("arguments", {})
        return self.dispatch_call(call_id=call_id, tool_name=str(name), raw_arguments=arguments)

    def dispatch_parallel(self, tool_calls: list[dict[str, Any]]) -> list[ToolResult]:
        """Dispatch all simultaneous function_call / tool_use items emitted in a single assistant turn."""
        results: list[ToolResult] = []
        for idx, item in enumerate(tool_calls):
            call_id = str(item.get("call_id") or item.get("id") or f"call-{idx}")
            name = str(item.get("name", ""))
            raw_args = item.get("arguments", item.get("input", {}))
            results.append(self.dispatch_call(call_id=call_id, tool_name=name, raw_arguments=raw_args))
        return results


SERVICE_DIRECTORY: dict[str, dict[str, Any]] = {
    "auth-gateway": {
        "owner_team": "Platform Security Team",
        "oncall_channel": "#sec-platform-oncall",
        "target_availability_pct": 99.99,
        "observed_availability_pct": 99.995,
    },
    "billing-api": {
        "owner_team": "FinOps Core Team",
        "oncall_channel": "#finops-billing-oncall",
        "target_availability_pct": 99.95,
        "observed_availability_pct": 99.82,
    },
    "search-index": {
        "owner_team": "Discovery Squad",
        "oncall_channel": "#discovery-search-oncall",
        "target_availability_pct": 99.90,
        "observed_availability_pct": 99.94,
    },
    "payments-core": {
        "owner_team": "Payments Reliability Team",
        "oncall_channel": "#payments-sre-oncall",
        "target_availability_pct": 99.99,
        "observed_availability_pct": 99.97,
    },
}


def calculate_sla_credit(args: CalculateSlaCreditArgs) -> dict[str, Any]:
    """Compute SAR SLA credit compensation from verified outage minutes and tier."""
    rates = {"standard": 1.5, "enterprise": 4.0}
    credit_sar = round(args.downtime_minutes * rates[args.tier], 2)
    result: dict[str, Any] = {
        "tier": args.tier,
        "downtime_minutes": args.downtime_minutes,
        "rate_sar_per_minute": rates[args.tier],
        "credit_sar": credit_sar,
        "currency": "SAR",
    }
    if args.context is not None:
        result["region"] = args.context.region
        result["incident_id"] = args.context.incident_id
    return result


def lookup_service_owner(args: LookupServiceOwnerArgs) -> dict[str, Any]:
    """Look up the owning engineering team and on-call channel for a canonical microservice slug."""
    record = SERVICE_DIRECTORY.get(args.service_id)
    if record is None:
        valid_slugs = ", ".join(sorted(SERVICE_DIRECTORY))
        raise ToolExecutionError(
            error_code="SERVICE_NOT_FOUND",
            message=f"Service '{args.service_id}' was not found in the service catalog.",
            hint=f"Retry with one of the registered service slugs: [{valid_slugs}].",
        )
    return {
        "service_id": args.service_id,
        "owner_team": record["owner_team"],
        "oncall_channel": record["oncall_channel"],
    }


def check_service_slo(args: CheckServiceSloArgs) -> dict[str, Any]:
    """Return rolling SLO target, observed availability, and breach indicator for a service."""
    record = SERVICE_DIRECTORY.get(args.service_id)
    if record is None:
        valid_slugs = ", ".join(sorted(SERVICE_DIRECTORY))
        raise ToolExecutionError(
            error_code="SERVICE_NOT_FOUND",
            message=f"Service '{args.service_id}' has no SLO record in the catalog.",
            hint=f"Retry with one of the registered service slugs: [{valid_slugs}].",
        )
    target = float(record["target_availability_pct"])
    observed = float(record["observed_availability_pct"])
    allowed_downtime_pct = round(100.0 - target, 4)
    consumed_pct = max(0.0, round(100.0 - observed, 4))
    remaining_ratio = max(0.0, round(100.0 * (1.0 - consumed_pct / allowed_downtime_pct), 2))
    return {
        "service_id": args.service_id,
        "window_days": args.window_days,
        "target_availability_pct": target,
        "observed_availability_pct": observed,
        "error_budget_remaining_pct": remaining_ratio,
        "breached": observed < target,
    }


def build_default_registry() -> ToolRegistry:
    """Build the default operations ToolRegistry with strict Pydantic v2 tool contracts."""
    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="calculate_sla_credit",
            description="Compute SAR SLA credit compensation from outage minutes, SLA tier, and optional outage context.",
            args_model=CalculateSlaCreditArgs,
            fn=calculate_sla_credit,
        )
    )
    reg.register(
        ToolSpec(
            name="lookup_service_owner",
            description="Find the owning engineering team and on-call channel for a canonical microservice ID.",
            args_model=LookupServiceOwnerArgs,
            fn=lookup_service_owner,
        )
    )
    reg.register(
        ToolSpec(
            name="check_service_slo",
            description="Inspect rolling SLO availability target, observed uptime, and error budget breach status.",
            args_model=CheckServiceSloArgs,
            fn=check_service_slo,
        )
    )
    return reg


class ToolCallingAgentLoop:
    """Dual-mode OpenAI Responses API multi-turn & parallel tool-calling orchestrator backed by httpx."""

    def __init__(
        self,
        registry: ToolRegistry,
        *,
        model: str = "gpt-4.1-mini",
        api_key: str | None = None,
        base_url: str = OPENAI_RESPONSES_URL,
        timeout: float = 30.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        resolved_key = api_key or resolve_api_key("OPENAI_API_KEY")
        if not resolved_key:
            raise RuntimeError(
                "OPENAI_API_KEY not found in Colab Secrets or environment. "
                "Provide api_key or mount recorded_tool_calls_vcr(...) for offline mode."
            )
        self.registry = registry
        self.model = model
        self._api_key = resolved_key
        self._base_url = base_url
        self._timeout = timeout
        self._external_client = http_client

    def _post_turn(self, input_items: list[dict[str, Any]]) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "input": input_items,
            "tools": self.registry.export_openai_tools(),
            "parallel_tool_calls": True,
            "temperature": 0,
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        if self._external_client is not None:
            resp = self._external_client.post(self._base_url, json=payload, headers=headers)
        else:
            with httpx.Client(timeout=self._timeout) as client:
                resp = client.post(self._base_url, json=payload, headers=headers)
        resp.raise_for_status()
        body = resp.json()
        if not isinstance(body, dict):
            raise ValueError("Responses API returned a non-object JSON payload.")
        return body

    def run(self, user_prompt: str, *, max_turns: int = 5) -> AgentRunTrace:
        """Execute a bounded multi-turn loop supporting parallel tool calls and error self-correction."""
        if max_turns < 1 or max_turns > 10:
            raise ValueError("max_turns must be bounded between 1 and 10.")

        input_items: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are an operations triage assistant. Use registered tools accurately, "
                    "invoke independent read-only tools in parallel, and self-correct whenever "
                    "a tool returns is_error=true with remediation hints."
                ),
            },
            {"role": "user", "content": user_prompt},
        ]
        all_tool_results: list[ToolResult] = []
        response_ids: list[str] = []

        for turn in range(1, max_turns + 1):
            envelope = self._post_turn(input_items)
            response_ids.append(str(envelope.get("id", f"resp_turn_{turn}")))
            output_items = envelope.get("output", [])

            function_calls = [
                item for item in output_items if isinstance(item, dict) and item.get("type") == "function_call"
            ]
            if function_calls:
                batch_results = self.registry.dispatch_parallel(function_calls)
                all_tool_results.extend(batch_results)
                for call_item, result in zip(function_calls, batch_results, strict=True):
                    input_items.append(call_item)
                    input_items.append(result.to_openai_function_call_output())
                continue

            text_parts: list[str] = []
            for item in output_items:
                if not isinstance(item, dict):
                    continue
                for content in item.get("content", []):
                    if isinstance(content, dict) and content.get("type") == "output_text":
                        text_parts.append(str(content.get("text", "")))

            return AgentRunTrace(
                final_answer="".join(text_parts).strip(),
                turns=turn,
                tool_results=all_tool_results,
                response_ids=response_ids,
            )

        raise MaxTurnsExceededError(max_turns=max_turns, total_tool_calls=len(all_tool_results))


@contextmanager
def recorded_tool_calls_vcr(
    cassette_path: Path,
    *,
    base_url: str = OPENAI_RESPONSES_URL,
) -> Iterator[respx.MockRouter]:
    """Mount recorded Responses API multi-turn tool-calling HTTP JSON fixtures via respx."""
    raw = json.loads(cassette_path.read_text(encoding="utf-8"))
    scenarios: dict[str, dict[str, Any]] = raw["scenarios"]
    turn_counters: dict[str, int] = {}

    def _vcr_handler(request: httpx.Request) -> httpx.Response:
        if not request.headers.get("Authorization", "").startswith("Bearer "):
            return httpx.Response(401, json={"error": {"message": "Missing Bearer token"}})

        body = json.loads(request.content.decode("utf-8"))
        tools = body.get("tools", [])
        if not tools or any(
            t.get("type") != "function"
            or t.get("strict") is not True
            or t.get("parameters", {}).get("additionalProperties") is not False
            for t in tools
        ):
            return httpx.Response(
                400,
                json={"error": {"message": "Expected strict=True function tools with additionalProperties=False"}},
            )

        input_items = body.get("input", [])
        user_text = ""
        for item in input_items:
            if isinstance(item, dict) and item.get("role") == "user":
                user_text = str(item.get("content", ""))
                break

        matched_key: str | None = None
        matched_scenario: dict[str, Any] | None = None
        for key, scenario in scenarios.items():
            if scenario["match_substring"] in user_text:
                matched_key = key
                matched_scenario = scenario
                break

        if matched_key is None or matched_scenario is None:
            return httpx.Response(
                404,
                json={"error": {"message": "No recorded VCR cassette scenario matched user prompt."}},
            )

        idx = turn_counters.get(matched_key, 0)
        turn_counters[matched_key] = idx + 1
        turns = matched_scenario["turns"]
        chosen = turns[min(idx, len(turns) - 1)]
        return httpx.Response(chosen["status_code"], json=chosen["body"])

    with respx.mock(assert_all_called=False) as router:
        router.post(base_url).mock(side_effect=_vcr_handler)
        yield router


def load_golden_agent_cases(cassette_path: Path) -> list[dict[str, Any]]:
    """Load golden multi-turn tool-calling verification cases bundled inside the VCR cassette."""
    raw = json.loads(cassette_path.read_text(encoding="utf-8"))
    return list(raw.get("golden_agent_cases", []))


def main() -> int:
    cassette_path = Path(__file__).resolve().parent / "fixtures" / "recorded_tool_calls_cassette.json"
    print(build_runtime_mode_banner(force_offline=True))

    registry = build_default_registry()
    openai_tools = registry.export_openai_tools()
    anthropic_tools = registry.export_anthropic_tools()
    print(f"Registered tools ({len(openai_tools)}): {registry.tool_names()}")
    print(f"Exported schemas: OpenAI strict={all(t['strict'] for t in openai_tools)}, Anthropic={len(anthropic_tools)}")

    # Direct strict guard probes
    bool_probe = registry.dispatch_call("probe-bool", "calculate_sla_credit", {"downtime_minutes": True})
    assert bool_probe.is_error and bool_probe.error_code == "VALIDATION_ERROR"
    assert "bool" in (bool_probe.error_message or "").lower()

    # Multi-turn & parallel VCR runs
    cases = load_golden_agent_cases(cassette_path)
    with recorded_tool_calls_vcr(cassette_path):
        agent = ToolCallingAgentLoop(registry, api_key="vcr-offline-cassette-key")
        for case in cases:
            trace = agent.run(case["prompt"], max_turns=5)
            err_count = sum(1 for r in trace.tool_results if r.is_error)
            assert trace.turns == case["expected_turns"]
            assert len(trace.tool_results) == case["expected_tool_calls"]
            assert err_count == case["expected_errors"]
            assert case["expected_substring"] in trace.final_answer
            print(
                f"[{case['case_id']}] turns={trace.turns}, calls={len(trace.tool_results)}, "
                f"errors_recovered={err_count} -> {trace.final_answer}"
            )

    print("All Station 02 strict registry, dual-provider schema, parallel dispatch, and self-correction checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
