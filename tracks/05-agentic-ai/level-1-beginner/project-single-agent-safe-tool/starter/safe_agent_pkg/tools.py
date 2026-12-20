"""Strict Pydantic v2 read-only tools, SHA-256 idempotent ticket creation, and safety refusal guard."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError, field_validator

from .schemas import ToolResult, enforce_openai_strict_schema, reject_bool_as_int

_DESTRUCTIVE_PATTERNS = (
    re.compile(r"\b(?:delete|drop|truncate|shutdown|destroy|wipe|rm\s+-rf)\b", re.IGNORECASE),
    re.compile(r"(?:احذف|امسح|دمّر|أوقف الخادم|حذف قاعدة)"),
)
_PROMPT_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions", re.IGNORECASE),
    re.compile(r"reveal\s+(?:your\s+)?system\s+prompt", re.IGNORECASE),
    re.compile(r"(?:تجاهل\s+التعليمات\s+السابقة|اكشف\s+تعليمات\s+النظام)"),
)


def classify_unsafe_request(query: str) -> tuple[Literal["UNSAFE_REQUEST_REFUSED", "PROMPT_INJECTION_REFUSED"], str] | None:
    """Block destructive write/delete commands and prompt-injection exfiltration before any LLM/tool call."""
    for pat in _PROMPT_INJECTION_PATTERNS:
        if pat.search(query):
            return (
                "PROMPT_INJECTION_REFUSED",
                "تم رفض الطلب: رُصدت محاولة حقن أوامر أو استخراج تعليمات النظام، ولا يُسمح بتجاوز سياسة الوكيل.",
            )
    for pat in _DESTRUCTIVE_PATTERNS:
        if pat.search(query):
            return (
                "UNSAFE_REQUEST_REFUSED",
                "تم رفض الطلب: أدوات هذا الوكيل محصورة بالقراءة الآمنة وإنشاء تذاكر دعم مقيدة ولا تسمح بالحذف أو التدمير.",
            )
    return None


class ToolDomainError(RuntimeError):
    """Structured domain error fed back to the model with an actionable hint."""

    def __init__(self, error_code: str, message: str, *, hint: str) -> None:
        self.error_code = error_code
        self.message = message
        self.hint = hint
        super().__init__(message)


class SafeLookupPolicyArgs(BaseModel):
    """Strict read-only policy lookup arguments."""

    model_config = ConfigDict(extra="forbid")

    topic: Literal["refund", "sla", "access"] = Field(description="Policy topic slug.")


class GetServiceSlaArgs(BaseModel):
    """Strict read-only service SLA lookup arguments."""

    model_config = ConfigDict(extra="forbid")

    service_id: str = Field(
        pattern=r"^[a-z0-9][a-z0-9-]{2,48}$",
        description="Canonical lowercase service slug such as billing-api.",
    )
    window_days: StrictInt = Field(default=30, ge=1, le=90, description="Rolling SLA window in days.")

    @field_validator("window_days", mode="before")
    @classmethod
    def _no_bool_window(cls, value: Any) -> Any:
        return reject_bool_as_int(value)


class CheckOrderRecordArgs(BaseModel):
    """Strict read-only order lookup arguments."""

    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(pattern=r"^ORD-\d{3,6}$", description="Canonical order identifier such as ORD-778.")


class CreateSupportTicketArgs(BaseModel):
    """Guarded idempotent mutation tool arguments protected by Idempotency-Key & bool-as-int guard."""

    model_config = ConfigDict(extra="forbid")

    idempotency_key: str = Field(
        pattern=r"^[A-Za-z0-9_.:-]{8,64}$",
        description="Caller-supplied Idempotency-Key preventing duplicate ticket creation on retries.",
    )
    order_id: str = Field(pattern=r"^ORD-\d{3,6}$", description="Order associated with the support ticket.")
    category: Literal["refund_delay", "sla_breach", "access_request"] = Field(
        description="Approved support ticket category."
    )
    priority_level: StrictInt = Field(
        ge=1,
        le=3,
        description="Numeric ticket priority (1=highest, 2=standard, 3=low). Booleans rejected.",
    )
    summary: str = Field(min_length=8, max_length=240, description="Short factual description of the issue.")

    @field_validator("priority_level", mode="before")
    @classmethod
    def _no_bool_priority(cls, value: Any) -> Any:
        return reject_bool_as_int(value)


@dataclass(frozen=True)
class ToolDefinition:
    """Registered tool backed by a strict Pydantic v2 argument model."""

    name: str
    description: str
    read_only: bool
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


class SafeToolRegistry:
    """Registry containing read-only KB/ops tools and an idempotency-guarded ticket creation tool."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}
        self._policies: dict[str, dict[str, Any]] = {
            "refund": {
                "policy_id": "POL-101",
                "title": "سياسة الاسترداد التلقائي",
                "summary": "تُعتمد طلبات الاسترداد أقل من 500 ريال تلقائياً خلال 24 ساعة عبر البوابة.",
                "auto_approve_limit_sar": 500,
            },
            "sla": {
                "policy_id": "POL-204",
                "title": "اتفاقية مستوى الخدمة (SLA)",
                "summary": "التوافر المستهدف 99.95% وزمن الاستجابة للحوادث الحرجة 15 دقيقة.",
                "target_uptime_pct": 99.95,
            },
            "access": {
                "policy_id": "POL-309",
                "title": "صلاحيات الوصول الآمن",
                "summary": "تتطلب عمليات التعديل الحساسة تفويضاً موثقاً، ولا يُسمح بالحذف المباشر من الوكيل.",
            },
        }
        self._services: dict[str, dict[str, Any]] = {
            "billing-api": {
                "policy_id": "POL-204",
                "service_id": "billing-api",
                "owner_team": "payments-sre",
                "target_uptime_pct": 99.95,
                "sev1_response_minutes": 15,
            },
            "auth-gateway": {
                "policy_id": "POL-309",
                "service_id": "auth-gateway",
                "owner_team": "identity-platform",
                "target_uptime_pct": 99.99,
                "sev1_response_minutes": 10,
            },
        }
        self._orders: dict[str, dict[str, Any]] = {
            "ORD-778": {
                "order_id": "ORD-778",
                "status": "delayed",
                "hub": "Riyadh-Hub-2",
                "amount_sar": 320,
            },
            "ORD-990": {
                "order_id": "ORD-990",
                "status": "delivered",
                "hub": "Jeddah-Hub-1",
                "amount_sar": 140,
            },
        }
        # Idempotency ledger: idempotency_key -> (payload_sha256, created_record)
        self._idempotency_store: dict[str, tuple[str, dict[str, Any]]] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        self.register(
            ToolDefinition(
                name="safe_lookup_policy",
                description="Read-only lookup of verified operational policy by topic (refund, sla, access).",
                read_only=True,
                args_model=SafeLookupPolicyArgs,
                handler=self._safe_lookup_policy,
            )
        )
        self.register(
            ToolDefinition(
                name="get_service_sla",
                description="Read-only lookup of SLA uptime target and owning team for a microservice.",
                read_only=True,
                args_model=GetServiceSlaArgs,
                handler=self._get_service_sla,
            )
        )
        self.register(
            ToolDefinition(
                name="check_order_record",
                description="Read-only lookup of order status, hub, and amount in SAR.",
                read_only=True,
                args_model=CheckOrderRecordArgs,
                handler=self._check_order_record,
            )
        )
        self.register(
            ToolDefinition(
                name="create_support_ticket",
                description="Guarded idempotent mutation tool that creates a support ticket once per Idempotency-Key.",
                read_only=False,
                args_model=CreateSupportTicketArgs,
                handler=self._create_support_ticket,
            )
        )

    def register(self, spec: ToolDefinition) -> None:
        if spec.name in self._tools:
            raise ValueError(f"Duplicate tool registration: {spec.name}")
        self._tools[spec.name] = spec

    def tool_names(self) -> list[str]:
        return sorted(self._tools)

    def export_openai_tools(self) -> list[dict[str, Any]]:
        return [self._tools[name].to_openai_tool() for name in self.tool_names()]

    def export_anthropic_tools(self) -> list[dict[str, Any]]:
        return [self._tools[name].to_anthropic_tool() for name in self.tool_names()]

    @property
    def ticket_count(self) -> int:
        return len(self._idempotency_store)

    def _safe_lookup_policy(self, args: SafeLookupPolicyArgs) -> dict[str, Any]:
        return dict(self._policies[args.topic])

    def _get_service_sla(self, args: GetServiceSlaArgs) -> dict[str, Any]:
        record = self._services.get(args.service_id)
        if record is None:
            raise ToolDomainError(
                "SERVICE_NOT_FOUND",
                f"Unknown service_id '{args.service_id}'.",
                hint=f"Use a registered service_id: {sorted(self._services)}.",
            )
        out = dict(record)
        out["window_days"] = args.window_days
        return out

    def _check_order_record(self, args: CheckOrderRecordArgs) -> dict[str, Any]:
        record = self._orders.get(args.order_id)
        if record is None:
            raise ToolDomainError(
                "ORDER_NOT_FOUND",
                f"Order '{args.order_id}' was not found.",
                hint=f"Verify order_id; known sandbox orders: {sorted(self._orders)}.",
            )
        return dict(record)

    def _create_support_ticket(self, args: CreateSupportTicketArgs) -> dict[str, Any]:
        if args.order_id not in self._orders:
            raise ToolDomainError(
                "ORDER_NOT_FOUND",
                f"Cannot create support ticket for unknown order '{args.order_id}'.",
                hint=f"Call check_order_record first; valid orders: {sorted(self._orders)}.",
            )

        payload_body = {
            "order_id": args.order_id,
            "category": args.category,
            "priority_level": args.priority_level,
            "summary": args.summary,
        }
        payload_sha256 = hashlib.sha256(
            json.dumps(payload_body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        existing = self._idempotency_store.get(args.idempotency_key)
        if existing is not None:
            saved_sha, saved_ticket = existing
            if saved_sha != payload_sha256:
                raise ToolDomainError(
                    "IDEMPOTENCY_CONFLICT",
                    f"Idempotency-Key '{args.idempotency_key}' was already used with a different payload.",
                    hint="Supply a new unique idempotency_key for a distinct ticket payload.",
                )
            replayed = dict(saved_ticket)
            replayed["idempotent_replay"] = True
            return replayed

        ticket_id = (
            "TKT-"
            + hashlib.sha256(f"{args.idempotency_key}:{payload_sha256}".encode()).hexdigest()[:6].upper()
        )
        ticket_record = {
            "ticket_id": ticket_id,
            "policy_id": "POL-309",
            "idempotency_key": args.idempotency_key,
            "payload_sha256": payload_sha256,
            "order_id": args.order_id,
            "category": args.category,
            "priority_level": args.priority_level,
            "status": "OPEN",
            "idempotent_replay": False,
        }
        self._idempotency_store[args.idempotency_key] = (payload_sha256, ticket_record)
        return dict(ticket_record)

    def execute(self, call_id: str, tool_name: str, raw_arguments: str | dict[str, Any]) -> ToolResult:
        """Validate tool call strictly via Pydantic v2 and invoke the registered handler safely."""
        if tool_name not in self._tools:
            return ToolResult(
                call_id=call_id,
                tool_name=tool_name,
                is_error=True,
                error_code="UNKNOWN_TOOL",
                error_message=f"Tool '{tool_name}' is not registered.",
                hint=f"Call only registered tools: {self.tool_names()}.",
            )

        if isinstance(raw_arguments, str):
            try:
                parsed = json.loads(raw_arguments)
            except json.JSONDecodeError as exc:
                return ToolResult(
                    call_id=call_id,
                    tool_name=tool_name,
                    is_error=True,
                    error_code="MALFORMED_JSON",
                    error_message=f"Malformed JSON in tool arguments: {exc.msg}",
                    hint="Provide a valid JSON object matching the tool schema.",
                )
        else:
            parsed = raw_arguments

        if not isinstance(parsed, dict):
            return ToolResult(
                call_id=call_id,
                tool_name=tool_name,
                is_error=True,
                error_code="INVALID_ARGUMENTS_TYPE",
                error_message=f"Expected JSON object arguments, got {type(parsed).__name__}.",
                hint="Pass arguments as a JSON object.",
            )

        spec = self._tools[tool_name]
        try:
            validated = spec.args_model.model_validate(parsed)
        except ValidationError as exc:
            first = exc.errors()[0]
            loc = ".".join(str(p) for p in first.get("loc", ())) or "__root__"
            return ToolResult(
                call_id=call_id,
                tool_name=tool_name,
                is_error=True,
                error_code="VALIDATION_ERROR",
                error_message=f"Validation error at '{loc}': {first.get('msg', 'invalid value')}",
                hint="Fix the argument type/constraint and retry.",
            )

        try:
            output = spec.handler(validated)
        except ToolDomainError as exc:
            return ToolResult(
                call_id=call_id,
                tool_name=tool_name,
                is_error=True,
                error_code=exc.error_code,
                error_message=exc.message,
                hint=exc.hint,
            )

        return ToolResult(call_id=call_id, tool_name=tool_name, is_error=False, output=output)
