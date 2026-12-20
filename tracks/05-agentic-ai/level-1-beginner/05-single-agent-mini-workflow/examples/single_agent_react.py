#!/usr/bin/env python3
"""Station 05: Dual-Mode Single-Agent ReAct Loop with Error Recovery, SHA-256 Cycle Detector & Cost Breakers."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
import respx
import tiktoken
from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError, field_validator

OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
DEFAULT_MODEL = "gpt-4.1-mini"
DEFAULT_CASSETTE_PATH = Path(__file__).resolve().parent / "fixtures" / "recorded_react_trajectories.json"
_FALLBACK_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u0600-\u06FF]+|[^\sA-Za-z0-9_\u0600-\u06FF]")

StopReason = Literal[
    "COMPLETED",
    "CYCLE_DETECTED",
    "MAX_STEPS_EXCEEDED",
    "TOKEN_BUDGET_EXCEEDED",
    "COST_BUDGET_EXCEEDED",
    "INVALID_FINAL_OUTPUT",
]


def _reject_bool_as_int(value: Any) -> Any:
    """Reject Python booleans before integer validation (isinstance(True, int) is True)."""
    if isinstance(value, bool):
        raise ValueError("Boolean values (True/False) are not valid integers; supply an integer.")
    return value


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
            "MODE=LIVE_API (OpenAI Responses API Single-Agent ReAct Loop via httpx; "
            "credentials resolved from Colab Secrets / environment)"
        )
    return (
        "MODE=OFFLINE_VCR_CASSETTE (Recorded multi-turn HTTP JSON VCR Cassette mounted via respx — "
        "deterministic CI/no-key mode, NOT a live API call; set OPENAI_API_KEY for live mode)"
    )


class TokenMeter:
    """Exact tiktoken (o200k_base) token and USD cost meter with an air-gapped fallback."""

    def __init__(
        self,
        encoding_name: str = "o200k_base",
        *,
        input_usd_per_1m: float = 0.40,
        output_usd_per_1m: float = 1.60,
    ) -> None:
        self.encoding_name = encoding_name
        self.input_usd_per_1m = input_usd_per_1m
        self.output_usd_per_1m = output_usd_per_1m
        self._encoder: tiktoken.Encoding | None = None
        self.is_fallback = False
        try:
            self._encoder = tiktoken.get_encoding(encoding_name)
        except Exception:
            self._encoder = None
            self.is_fallback = True

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        if self._encoder is not None:
            return len(self._encoder.encode(text))
        total = 0
        for token in _FALLBACK_TOKEN_RE.findall(text):
            if any("\u0600" <= ch <= "\u06ff" for ch in token):
                total += max(1, (len(token) + 1) // 2)
            else:
                total += max(1, (len(token) + 3) // 4)
        return max(1, total)

    def estimate_cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        cost = (input_tokens / 1_000_000.0) * self.input_usd_per_1m + (
            output_tokens / 1_000_000.0
        ) * self.output_usd_per_1m
        return round(cost, 8)


def _enforce_openai_strict_node(node: Any) -> Any:
    """Recursively enforce OpenAI strict=True JSON Schema invariants."""
    if isinstance(node, list):
        return [_enforce_openai_strict_node(item) for item in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        return {"$ref": node["$ref"]}

    cleaned: dict[str, Any] = {}
    for key, value in node.items():
        if key == "default":
            continue
        cleaned[key] = _enforce_openai_strict_node(value)

    if cleaned.get("type") == "object" or "properties" in cleaned:
        props = cleaned.get("properties", {})
        cleaned["type"] = "object"
        cleaned["additionalProperties"] = False
        cleaned["required"] = list(props.keys())

    return cleaned


def enforce_openai_strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy of a JSON Schema recursively complying with OpenAI strict=True rules."""
    return _enforce_openai_strict_node(copy.deepcopy(schema))


def canonical_tool_signature(tool_name: str, arguments: dict[str, Any]) -> str:
    """Compute canonical SHA-256 fingerprint for (tool_name, sorted_args) cycle detection."""
    canonical = json.dumps(
        {"tool": tool_name, "arguments": arguments},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ToolDomainError(RuntimeError):
    """Recoverable domain error raised by a tool with a remediation hint for model self-correction."""

    def __init__(self, error_code: str, message: str, *, hint: str) -> None:
        self.error_code = error_code
        self.message = message
        self.hint = hint
        super().__init__(message)


class GetOrderStatusArgs(BaseModel):
    """Strict arguments for looking up a customer order record."""

    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(
        pattern=r"^ORD-\d{3,6}$",
        description="Canonical order identifier such as ORD-778 or ORD-990.",
    )
    include_audit: bool = Field(
        default=False,
        description="Include shipment hub audit trail metadata when true.",
    )


class LookupRefundPolicyArgs(BaseModel):
    """Strict arguments for retrieving refund policy limits by tier and channel."""

    model_config = ConfigDict(extra="forbid")

    tier: Literal["standard", "enterprise"] = Field(description="Customer account tier.")
    channel: Literal["portal", "api"] = Field(default="portal", description="Refund submission channel.")


class CheckSlaTargetArgs(BaseModel):
    """Strict arguments for inspecting service SLA targets."""

    model_config = ConfigDict(extra="forbid")

    service_id: str = Field(
        pattern=r"^[a-z0-9][a-z0-9-]{2,48}$",
        description="Canonical lowercase microservice identifier (e.g., billing-api).",
    )
    window_days: StrictInt = Field(default=30, ge=1, le=90, description="Evaluation window in days (1-90).")

    @field_validator("window_days", mode="before")
    @classmethod
    def _no_bool_window(cls, value: Any) -> Any:
        return _reject_bool_as_int(value)


class CalculateRefundQuoteArgs(BaseModel):
    """Strict arguments for computing an automated refund quote in SAR."""

    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(pattern=r"^ORD-\d{3,6}$", description="Verified order ID.")
    amount_sar: StrictInt = Field(ge=1, le=50000, description="Refund amount in whole Saudi Riyals.")
    tier: Literal["standard", "enterprise"] = Field(description="Customer account tier.")

    @field_validator("amount_sar", mode="before")
    @classmethod
    def _no_bool_amount(cls, value: Any) -> Any:
        return _reject_bool_as_int(value)


class ToolExecutionResult(BaseModel):
    """Structured tool observation returned back to the LLM."""

    model_config = ConfigDict(extra="forbid")

    call_id: str
    tool_name: str
    is_error: bool
    output: dict[str, Any] | None = None
    error_code: str | None = None
    error_message: str | None = None
    hint: str | None = None

    def to_payload(self) -> dict[str, Any]:
        if not self.is_error:
            return {"is_error": False, "output": self.output}
        return {
            "is_error": True,
            "error_code": self.error_code or "TOOL_ERROR",
            "error_message": self.error_message or "Tool execution failed.",
            "hint": self.hint or "Fix arguments according to the schema and retry.",
        }

    def to_openai_function_call_output(self) -> dict[str, Any]:
        return {
            "type": "function_call_output",
            "call_id": self.call_id,
            "output": json.dumps(self.to_payload(), ensure_ascii=False),
        }

    def to_anthropic_tool_result(self) -> dict[str, Any]:
        return {
            "type": "tool_result",
            "tool_use_id": self.call_id,
            "is_error": self.is_error,
            "content": json.dumps(self.to_payload(), ensure_ascii=False),
        }


class FinalOpsAnswer(BaseModel):
    """Strict Pydantic v2 structured output returned at the end of a completed ReAct run."""

    model_config = ConfigDict(extra="forbid")

    summary: str = Field(min_length=12)
    verdict: Literal["AUTO_APPROVED", "MANUAL_REVIEW", "INFO_ONLY", "ESCALATE"]
    policy_refs: list[str] = Field(default_factory=list)
    order_id: str | None = Field(default=None, pattern=r"^ORD-\d{3,6}$")
    refund_sar: StrictInt | None = Field(default=None, ge=0, le=50000)

    @field_validator("refund_sar", mode="before")
    @classmethod
    def _no_bool_refund(cls, value: Any) -> Any:
        if value is None:
            return None
        return _reject_bool_as_int(value)


class ReActStepTrace(BaseModel):
    """Full audit record for one executed tool step inside the ReAct loop."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    step: StrictInt = Field(ge=1)
    response_id: str
    thought: str
    tool_name: str
    arguments: dict[str, Any]
    signature_sha256: str = Field(min_length=64, max_length=64)
    is_error: bool
    error_code: str | None = None
    observation: dict[str, Any]
    turn_input_tokens: StrictInt = Field(ge=0)
    turn_output_tokens: StrictInt = Field(ge=0)
    cumulative_cost_usd: float = Field(ge=0.0)


class AgentRunResult(BaseModel):
    """Structured final outcome of a SingleAgentReActRunner execution."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["completed", "halted"]
    stop_reason: StopReason
    final_answer: FinalOpsAnswer | None = None
    message: str
    steps_executed: StrictInt = Field(ge=0)
    llm_turns: StrictInt = Field(ge=0)
    total_input_tokens: StrictInt = Field(ge=0)
    total_output_tokens: StrictInt = Field(ge=0)
    estimated_cost_usd: float = Field(ge=0.0)
    mode: Literal["LIVE_API", "OFFLINE_VCR_CASSETTE"]
    traces: list[ReActStepTrace] = Field(default_factory=list)


@dataclass(frozen=True)
class ToolSpec:
    """Typed tool definition backed by a strict Pydantic v2 argument schema."""

    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[Any], dict[str, Any]]

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "strict": True,
            "parameters": enforce_openai_strict_schema(self.args_model.model_json_schema()),
        }

    def to_anthropic_tool(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": copy.deepcopy(self.args_model.model_json_schema()),
        }


class OpsToolRegistry:
    """Strict Pydantic v2 tool registry for operations read/quote tools."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self._orders: dict[str, dict[str, Any]] = {
            "ORD-778": {
                "order_id": "ORD-778",
                "status": "delayed",
                "hub": "Riyadh-Hub-2",
                "amount_sar": 320,
                "audit_note": "Carrier delay confirmed after regional hub congestion.",
            },
            "ORD-990": {
                "order_id": "ORD-990",
                "status": "delivered",
                "hub": "Jeddah-Hub-1",
                "amount_sar": 140,
                "audit_note": "Signed by recipient at Jeddah-Hub-1.",
            },
        }
        self._policies: dict[tuple[str, str], dict[str, Any]] = {
            ("standard", "portal"): {
                "policy_id": "POL-REF-STD",
                "auto_approve_limit_sar": 500,
                "sla_hours": 24,
                "rule": "Standard portal refunds <= 500 SAR are auto-approved within 24h.",
            },
            ("standard", "api"): {
                "policy_id": "POL-REF-STD-API",
                "auto_approve_limit_sar": 300,
                "sla_hours": 24,
                "rule": "Standard API refunds <= 300 SAR are auto-approved within 24h.",
            },
            ("enterprise", "portal"): {
                "policy_id": "POL-REF-ENT",
                "auto_approve_limit_sar": 2500,
                "sla_hours": 4,
                "rule": "Enterprise portal refunds <= 2500 SAR are auto-approved within 4h.",
            },
            ("enterprise", "api"): {
                "policy_id": "POL-REF-ENT-API",
                "auto_approve_limit_sar": 2500,
                "sla_hours": 2,
                "rule": "Enterprise API refunds <= 2500 SAR are auto-approved within 2h.",
            },
        }
        self._slas: dict[str, dict[str, Any]] = {
            "billing-api": {
                "policy_id": "POL-SLA-ENT",
                "service_id": "billing-api",
                "target_uptime_pct": 99.95,
                "sev1_response_minutes": 15,
            },
            "auth-gateway": {
                "policy_id": "POL-SLA-CORE",
                "service_id": "auth-gateway",
                "target_uptime_pct": 99.99,
                "sev1_response_minutes": 10,
            },
        }
        self._register_defaults()

    def _register_defaults(self) -> None:
        self.register(
            ToolSpec(
                name="get_order_status",
                description="Look up canonical order status, fulfillment hub, and amount in SAR.",
                args_model=GetOrderStatusArgs,
                handler=self._get_order_status,
            )
        )
        self.register(
            ToolSpec(
                name="lookup_refund_policy",
                description="Retrieve official refund auto-approval threshold by tier and channel.",
                args_model=LookupRefundPolicyArgs,
                handler=self._lookup_refund_policy,
            )
        )
        self.register(
            ToolSpec(
                name="check_sla_target",
                description="Retrieve uptime SLA target and SEV1 response target for a service.",
                args_model=CheckSlaTargetArgs,
                handler=self._check_sla_target,
            )
        )
        self.register(
            ToolSpec(
                name="calculate_refund_quote",
                description="Compute deterministic refund eligibility quote in SAR for a verified order.",
                args_model=CalculateRefundQuoteArgs,
                handler=self._calculate_refund_quote,
            )
        )

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"Tool already registered: {spec.name}")
        self._tools[spec.name] = spec

    def tool_names(self) -> list[str]:
        return sorted(self._tools)

    def export_openai_tools(self) -> list[dict[str, Any]]:
        return [self._tools[name].to_openai_tool() for name in self.tool_names()]

    def export_anthropic_tools(self) -> list[dict[str, Any]]:
        return [self._tools[name].to_anthropic_tool() for name in self.tool_names()]

    def _get_order_status(self, args: GetOrderStatusArgs) -> dict[str, Any]:
        record = self._orders.get(args.order_id)
        if record is None:
            known = ", ".join(sorted(self._orders))
            raise ToolDomainError(
                "ORDER_NOT_FOUND",
                f"Order '{args.order_id}' does not exist.",
                hint=f"Verify the order_id from user input; known orders in sandbox: [{known}].",
            )
        payload = {k: v for k, v in record.items() if k != "audit_note"}
        if args.include_audit:
            payload["audit_note"] = record["audit_note"]
        return payload

    def _lookup_refund_policy(self, args: LookupRefundPolicyArgs) -> dict[str, Any]:
        return dict(self._policies[(args.tier, args.channel)])

    def _check_sla_target(self, args: CheckSlaTargetArgs) -> dict[str, Any]:
        sla = self._slas.get(args.service_id)
        if sla is None:
            known = ", ".join(sorted(self._slas))
            raise ToolDomainError(
                "SERVICE_NOT_FOUND",
                f"Service '{args.service_id}' is not registered.",
                hint=f"Use a registered service_id: [{known}].",
            )
        out = dict(sla)
        out["window_days"] = args.window_days
        return out

    def _calculate_refund_quote(self, args: CalculateRefundQuoteArgs) -> dict[str, Any]:
        order = self._orders.get(args.order_id)
        if order is None:
            raise ToolDomainError(
                "ORDER_NOT_FOUND",
                f"Cannot quote refund for unknown order '{args.order_id}'.",
                hint=f"Check order_id first via get_order_status; valid IDs: {sorted(self._orders)}.",
            )
        policy = self._policies[(args.tier, "portal")]
        eligible = args.amount_sar <= int(policy["auto_approve_limit_sar"])
        return {
            "order_id": args.order_id,
            "requested_sar": args.amount_sar,
            "auto_approved": eligible,
            "policy_id": policy["policy_id"],
            "limit_sar": policy["auto_approve_limit_sar"],
        }

    def execute(self, call_id: str, tool_name: str, raw_arguments: str | dict[str, Any]) -> ToolExecutionResult:
        """Validate arguments with Pydantic v2 and invoke the registered tool safely."""
        if tool_name not in self._tools:
            return ToolExecutionResult(
                call_id=call_id,
                tool_name=tool_name,
                is_error=True,
                error_code="UNKNOWN_TOOL",
                error_message=f"Tool '{tool_name}' is not registered.",
                hint=f"Use only registered tools: {self.tool_names()}.",
            )

        if isinstance(raw_arguments, str):
            try:
                parsed = json.loads(raw_arguments)
            except json.JSONDecodeError as exc:
                return ToolExecutionResult(
                    call_id=call_id,
                    tool_name=tool_name,
                    is_error=True,
                    error_code="MALFORMED_JSON",
                    error_message=f"Invalid JSON in tool arguments: {exc.msg}",
                    hint="Provide a valid JSON object matching the tool schema.",
                )
        else:
            parsed = raw_arguments

        if not isinstance(parsed, dict):
            return ToolExecutionResult(
                call_id=call_id,
                tool_name=tool_name,
                is_error=True,
                error_code="INVALID_ARGUMENTS_TYPE",
                error_message=f"Expected JSON object arguments, received {type(parsed).__name__}.",
                hint="Pass named arguments inside a JSON object.",
            )

        spec = self._tools[tool_name]
        try:
            validated = spec.args_model.model_validate(parsed)
        except ValidationError as exc:
            first = exc.errors()[0]
            loc = ".".join(str(p) for p in first.get("loc", ())) or "__root__"
            return ToolExecutionResult(
                call_id=call_id,
                tool_name=tool_name,
                is_error=True,
                error_code="VALIDATION_ERROR",
                error_message=f"Validation failed at '{loc}': {first.get('msg', 'invalid value')}",
                hint="Correct the argument types/constraints and retry.",
            )

        try:
            output = spec.handler(validated)
        except ToolDomainError as exc:
            return ToolExecutionResult(
                call_id=call_id,
                tool_name=tool_name,
                is_error=True,
                error_code=exc.error_code,
                error_message=exc.message,
                hint=exc.hint,
            )

        return ToolExecutionResult(call_id=call_id, tool_name=tool_name, is_error=False, output=output)


def load_recorded_trajectories(cassette_path: Path = DEFAULT_CASSETTE_PATH) -> dict[str, Any]:
    """Load recorded multi-turn OpenAI Responses API trajectories from JSON cassette."""
    return json.loads(cassette_path.read_text(encoding="utf-8"))


@contextmanager
def mount_recorded_react_vcr(cassette_path: Path = DEFAULT_CASSETTE_PATH) -> Iterator[respx.MockRouter]:
    """Mount respx VCR router replaying recorded OpenAI Responses turns by scenario_id and turn counter."""
    cassette = load_recorded_trajectories(cassette_path)
    scenarios: dict[str, Any] = cassette["scenarios"]
    turn_counters: dict[str, int] = {}

    def _handle_request(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        metadata = body.get("metadata") or {}
        scenario_id = str(metadata.get("scenario_id", ""))
        if scenario_id not in scenarios:
            return httpx.Response(
                404,
                json={"error": {"message": f"Unknown VCR scenario_id '{scenario_id}'"}},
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
        router.post(OPENAI_RESPONSES_URL).mock(side_effect=_handle_request)
        yield router


class SingleAgentReActRunner:
    """Dual-mode ReAct execution loop with error recovery, SHA-256 cycle detection, and step/cost breakers."""

    def __init__(
        self,
        registry: OpsToolRegistry | None = None,
        *,
        model: str = DEFAULT_MODEL,
        max_steps: int = 5,
        max_identical_calls: int = 1,
        max_total_tokens: int = 6000,
        max_cost_usd: float = 0.05,
        token_meter: TokenMeter | None = None,
        force_offline: bool = False,
        timeout_seconds: float = 20.0,
    ) -> None:
        if max_steps < 1 or max_identical_calls < 1 or max_total_tokens < 100 or max_cost_usd <= 0:
            raise ValueError("Budget limits must be strictly positive.")
        self.registry = registry or OpsToolRegistry()
        self.model = model
        self.max_steps = max_steps
        self.max_identical_calls = max_identical_calls
        self.max_total_tokens = max_total_tokens
        self.max_cost_usd = max_cost_usd
        self.meter = token_meter or TokenMeter()
        self.force_offline = force_offline
        self.timeout_seconds = timeout_seconds

    def _build_system_instructions(self) -> str:
        schema_hint = json.dumps(
            enforce_openai_strict_schema(FinalOpsAnswer.model_json_schema()),
            ensure_ascii=False,
            sort_keys=True,
        )
        return (
            "You are a concise Saudi operations ReAct agent. Call tools to verify facts before answering. "
            "If a tool returns is_error=true, read error_code and hint to self-correct on the next turn. "
            "When finished, reply with a JSON object matching FinalOpsAnswer: "
            f"{schema_hint}"
        )

    @staticmethod
    def _extract_thought_and_calls(
        response_json: dict[str, Any],
    ) -> tuple[str, list[dict[str, Any]], str]:
        thoughts: list[str] = []
        calls: list[dict[str, Any]] = []
        final_texts: list[str] = []
        for item in response_json.get("output", []):
            itype = item.get("type")
            if itype == "function_call":
                calls.append(item)
            elif itype == "message":
                for block in item.get("content", []):
                    if block.get("type") == "output_text" and block.get("text"):
                        txt = str(block["text"])
                        if calls:
                            thoughts.append(txt)
                        else:
                            final_texts.append(txt)
        # If both text and calls appeared in the same turn, the text is the ReAct thought.
        if calls and final_texts:
            thoughts.extend(final_texts)
            final_texts = []
        return " ".join(thoughts).strip(), calls, "\n".join(final_texts).strip()

    def run(
        self,
        goal: str,
        *,
        scenario_id: str = "happy_multistep_refund",
        client: httpx.Client | None = None,
    ) -> AgentRunResult:
        """Execute the multi-turn ReAct loop over live OpenAI Responses API or respx VCR."""
        api_key = None if self.force_offline else resolve_api_key("OPENAI_API_KEY")
        mode: Literal["LIVE_API", "OFFLINE_VCR_CASSETTE"] = "LIVE_API" if api_key else "OFFLINE_VCR_CASSETTE"

        tools_payload = self.registry.export_openai_tools()
        system_instructions = self._build_system_instructions()
        conversation: list[dict[str, Any]] = [{"role": "user", "content": goal}]

        traces: list[ReActStepTrace] = []
        seen_signatures: dict[str, int] = {}
        steps_executed = 0
        llm_turns = 0
        total_input_tokens = 0
        total_output_tokens = 0

        owns_client = client is None
        http = client or httpx.Client(timeout=self.timeout_seconds)
        headers = {
            "Authorization": f"Bearer {api_key or 'offline-vcr-placeholder'}",
            "Content-Type": "application/json",
        }

        try:
            while True:
                request_payload: dict[str, Any] = {
                    "model": self.model,
                    "instructions": system_instructions,
                    "input": conversation,
                    "tools": tools_payload,
                    "parallel_tool_calls": True,
                    "metadata": {"scenario_id": scenario_id},
                }

                turn_in_tokens = self.meter.count_tokens(
                    json.dumps(request_payload, ensure_ascii=False, sort_keys=True)
                )
                projected_tokens = total_input_tokens + total_output_tokens + turn_in_tokens
                projected_cost = self.meter.estimate_cost_usd(
                    total_input_tokens + turn_in_tokens, total_output_tokens
                )
                if projected_tokens > self.max_total_tokens:
                    return AgentRunResult(
                        status="halted",
                        stop_reason="TOKEN_BUDGET_EXCEEDED",
                        message=(
                            f"Halted before turn {llm_turns + 1}: projected {projected_tokens} tokens "
                            f"exceeds max_total_tokens={self.max_total_tokens}."
                        ),
                        steps_executed=steps_executed,
                        llm_turns=llm_turns,
                        total_input_tokens=total_input_tokens,
                        total_output_tokens=total_output_tokens,
                        estimated_cost_usd=self.meter.estimate_cost_usd(
                            total_input_tokens, total_output_tokens
                        ),
                        mode=mode,
                        traces=traces,
                    )
                if projected_cost > self.max_cost_usd:
                    return AgentRunResult(
                        status="halted",
                        stop_reason="COST_BUDGET_EXCEEDED",
                        message=(
                            f"Halted before turn {llm_turns + 1}: projected ${projected_cost:.6f} "
                            f"exceeds max_cost_usd=${self.max_cost_usd:.6f}."
                        ),
                        steps_executed=steps_executed,
                        llm_turns=llm_turns,
                        total_input_tokens=total_input_tokens,
                        total_output_tokens=total_output_tokens,
                        estimated_cost_usd=self.meter.estimate_cost_usd(
                            total_input_tokens, total_output_tokens
                        ),
                        mode=mode,
                        traces=traces,
                    )

                response = http.post(OPENAI_RESPONSES_URL, headers=headers, json=request_payload)
                response.raise_for_status()
                resp_json = response.json()
                llm_turns += 1

                turn_out_tokens = self.meter.count_tokens(
                    json.dumps(resp_json.get("output", []), ensure_ascii=False, sort_keys=True)
                )
                total_input_tokens += turn_in_tokens
                total_output_tokens += turn_out_tokens
                current_cost = self.meter.estimate_cost_usd(total_input_tokens, total_output_tokens)

                if total_input_tokens + total_output_tokens > self.max_total_tokens:
                    return AgentRunResult(
                        status="halted",
                        stop_reason="TOKEN_BUDGET_EXCEEDED",
                        message=(
                            f"Halted after turn {llm_turns}: total {total_input_tokens + total_output_tokens} "
                            f"tokens exceeds max_total_tokens={self.max_total_tokens}."
                        ),
                        steps_executed=steps_executed,
                        llm_turns=llm_turns,
                        total_input_tokens=total_input_tokens,
                        total_output_tokens=total_output_tokens,
                        estimated_cost_usd=current_cost,
                        mode=mode,
                        traces=traces,
                    )
                if current_cost > self.max_cost_usd:
                    return AgentRunResult(
                        status="halted",
                        stop_reason="COST_BUDGET_EXCEEDED",
                        message=(
                            f"Halted after turn {llm_turns}: cost ${current_cost:.6f} "
                            f"exceeds max_cost_usd=${self.max_cost_usd:.6f}."
                        ),
                        steps_executed=steps_executed,
                        llm_turns=llm_turns,
                        total_input_tokens=total_input_tokens,
                        total_output_tokens=total_output_tokens,
                        estimated_cost_usd=current_cost,
                        mode=mode,
                        traces=traces,
                    )

                thought, tool_calls, final_text = self._extract_thought_and_calls(resp_json)
                resp_id = str(resp_json.get("id", f"resp_turn_{llm_turns}"))

                if not tool_calls:
                    try:
                        parsed_final = FinalOpsAnswer.model_validate_json(final_text)
                    except ValidationError as exc:
                        return AgentRunResult(
                            status="halted",
                            stop_reason="INVALID_FINAL_OUTPUT",
                            message=f"Final model response failed FinalOpsAnswer schema: {exc.errors()[0]['msg']}",
                            steps_executed=steps_executed,
                            llm_turns=llm_turns,
                            total_input_tokens=total_input_tokens,
                            total_output_tokens=total_output_tokens,
                            estimated_cost_usd=current_cost,
                            mode=mode,
                            traces=traces,
                        )
                    return AgentRunResult(
                        status="completed",
                        stop_reason="COMPLETED",
                        final_answer=parsed_final,
                        message=parsed_final.summary,
                        steps_executed=steps_executed,
                        llm_turns=llm_turns,
                        total_input_tokens=total_input_tokens,
                        total_output_tokens=total_output_tokens,
                        estimated_cost_usd=current_cost,
                        mode=mode,
                        traces=traces,
                    )

                # Execute each requested tool call with max_steps and canonical SHA-256 cycle detection.
                for call in tool_calls:
                    if steps_executed >= self.max_steps:
                        return AgentRunResult(
                            status="halted",
                            stop_reason="MAX_STEPS_EXCEEDED",
                            message=f"Halted cleanly: reached max_steps={self.max_steps} tool executions.",
                            steps_executed=steps_executed,
                            llm_turns=llm_turns,
                            total_input_tokens=total_input_tokens,
                            total_output_tokens=total_output_tokens,
                            estimated_cost_usd=current_cost,
                            mode=mode,
                            traces=traces,
                        )

                    call_id = str(call["call_id"])
                    tool_name = str(call["name"])
                    raw_args = call.get("arguments", "{}")
                    try:
                        parsed_for_sig = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                        if not isinstance(parsed_for_sig, dict):
                            parsed_for_sig = {"__raw__": raw_args}
                    except json.JSONDecodeError:
                        parsed_for_sig = {"__malformed__": str(raw_args)}

                    sig = canonical_tool_signature(tool_name, parsed_for_sig)
                    seen_signatures[sig] = seen_signatures.get(sig, 0) + 1
                    if seen_signatures[sig] > self.max_identical_calls:
                        return AgentRunResult(
                            status="halted",
                            stop_reason="CYCLE_DETECTED",
                            message=(
                                f"Cycle detected: repeated canonical tool call '{tool_name}' "
                                f"(sha256={sig[:12]}...) exceeded max_identical_calls={self.max_identical_calls}."
                            ),
                            steps_executed=steps_executed,
                            llm_turns=llm_turns,
                            total_input_tokens=total_input_tokens,
                            total_output_tokens=total_output_tokens,
                            estimated_cost_usd=current_cost,
                            mode=mode,
                            traces=traces,
                        )

                    result = self.registry.execute(call_id, tool_name, raw_args)
                    steps_executed += 1
                    traces.append(
                        ReActStepTrace(
                            step=steps_executed,
                            response_id=resp_id,
                            thought=thought or "Tool execution step.",
                            tool_name=tool_name,
                            arguments=parsed_for_sig,
                            signature_sha256=sig,
                            is_error=result.is_error,
                            error_code=result.error_code,
                            observation=result.to_payload(),
                            turn_input_tokens=turn_in_tokens,
                            turn_output_tokens=turn_out_tokens,
                            cumulative_cost_usd=current_cost,
                        )
                    )
                    conversation.append(call)
                    conversation.append(result.to_openai_function_call_output())
        finally:
            if owns_client:
                http.close()


def main() -> int:
    print(build_runtime_mode_banner(force_offline=True))
    runner = SingleAgentReActRunner(max_steps=5, max_identical_calls=1, force_offline=True)

    with mount_recorded_react_vcr(DEFAULT_CASSETTE_PATH):
        happy = runner.run(
            "Check order ORD-778 and verify refund eligibility",
            scenario_id="happy_multistep_refund",
        )
        recovered = runner.run(
            "Compute refund quote for ORD-778 with self-correction",
            scenario_id="error_recovery_self_correct",
        )
        cycled = runner.run(
            "Inspect ORD-778 repeatedly",
            scenario_id="cycle_detected_loop",
        )
        bounded_runner = SingleAgentReActRunner(max_steps=2, force_offline=True)
        capped = bounded_runner.run(
            "Run distinct tools beyond max_steps=2",
            scenario_id="max_steps_exhausted",
        )

    for label, res in [
        ("Happy ReAct   ", happy),
        ("Error Recovery", recovered),
        ("Cycle Detector", cycled),
        ("Max-Steps Cap ", capped),
    ]:
        print(
            f"{label}: status={res.status} | stop_reason={res.stop_reason} | "
            f"steps={res.steps_executed} | turns={res.llm_turns} | "
            f"tokens={res.total_input_tokens + res.total_output_tokens} | cost=${res.estimated_cost_usd:.6f}"
        )

    assert happy.stop_reason == "COMPLETED" and happy.final_answer is not None
    assert happy.final_answer.refund_sar == 320 and happy.steps_executed == 3
    assert recovered.stop_reason == "COMPLETED" and any(t.is_error for t in recovered.traces)
    assert cycled.stop_reason == "CYCLE_DETECTED" and cycled.steps_executed == 1
    assert capped.stop_reason == "MAX_STEPS_EXCEEDED" and capped.steps_executed == 2
    print("Station 05 checks passed: Dual-mode ReAct loop, error recovery, cycle detector & circuit breakers verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
