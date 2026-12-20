#!/usr/bin/env python3
"""Station 03: Strict FastAPI + Pydantic v2 Tool Backend, SHA-256 Idempotency-Key & OpenAPI-to-Tool-Schema Exporter."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx
from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

TicketPriority = Literal["low", "medium", "high", "critical"]
NotificationChannel = Literal["web", "email", "slack"]
DeploymentRegion = Literal["me-central-1", "eu-west-1", "us-east-1"]
TicketSource = Literal["agent-ops", "web-portal", "alertmanager"]


def _reject_bool_as_int(value: Any) -> Any:
    """Reject Python booleans before integer validation (since isinstance(True, int) is True)."""
    if isinstance(value, bool):
        raise ValueError("Boolean values (True/False) are not valid integers; provide an integer instead.")
    return value


class TicketMetadata(BaseModel):
    """Nested metadata object exercising recursive $ref / $defs conversion from OpenAPI to LLM tool schemas."""

    model_config = ConfigDict(extra="forbid")

    region: DeploymentRegion = Field(description="Cloud deployment region associated with this ticket.")
    source_system: TicketSource = Field(description="Originating system that created the support ticket.")


class TicketCreateRequest(BaseModel):
    """Strict Pydantic v2 contract for POST /v1/tickets."""

    model_config = ConfigDict(extra="forbid")

    customer_id: str = Field(
        min_length=4,
        max_length=32,
        pattern=r"^CUST-[A-Z0-9-]+$",
        description="Canonical customer identifier (e.g., CUST-901).",
    )
    title: str = Field(
        min_length=5,
        max_length=140,
        description="Concise operational summary of the customer issue.",
    )
    priority: TicketPriority = Field(description="Ticket urgency level.")
    tags: list[str] = Field(
        min_length=1,
        max_length=6,
        description="Non-empty list of lowercase routing tags (each >= 2 characters).",
    )
    escalation_hours: StrictInt = Field(
        default=24,
        ge=1,
        le=72,
        description="Maximum hours before escalation (1 to 72; critical tickets must be <= 4).",
    )
    metadata: TicketMetadata | None = Field(
        default=None,
        description="Optional region and source system metadata.",
    )

    @field_validator("escalation_hours", mode="before")
    @classmethod
    def _guard_bool_escalation(cls, value: Any) -> Any:
        return _reject_bool_as_int(value)

    @field_validator("tags")
    @classmethod
    def _validate_clean_tags(cls, raw_tags: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for tag in raw_tags:
            item = tag.strip().lower()
            if len(item) < 2:
                raise ValueError(f"Each tag must have at least 2 non-whitespace characters, got {tag!r}.")
            if item not in seen:
                seen.add(item)
                cleaned.append(item)
        return cleaned

    @model_validator(mode="after")
    def _enforce_critical_sla(self) -> TicketCreateRequest:
        if self.priority == "critical" and self.escalation_hours > 4:
            raise ValueError(
                f"critical tickets require escalation_hours <= 4, got {self.escalation_hours}."
            )
        return self


class TicketResponse(BaseModel):
    """Strict response schema returned by POST /v1/tickets and GET /v1/tickets/{ticket_id}."""

    model_config = ConfigDict(extra="forbid")

    ticket_id: str
    status: Literal["open", "resolved"]
    customer_id: str
    title: str
    priority: TicketPriority
    tags: list[str]
    escalation_hours: int
    metadata: TicketMetadata | None = None


class NotificationCreateRequest(BaseModel):
    """Strict Pydantic v2 contract for POST /v1/notifications."""

    model_config = ConfigDict(extra="forbid")

    ticket_id: str = Field(
        pattern=r"^TCK-\d{3,}$",
        description="Existing ticket identifier (e.g., TCK-101).",
    )
    channel: NotificationChannel = Field(
        description="Allowed notification delivery channel (web, email, or slack)."
    )
    recipient: str = Field(
        min_length=3,
        max_length=120,
        description="Target user handle, Slack channel, or email address.",
    )
    message: str = Field(
        min_length=5,
        max_length=400,
        description="Short notification message body.",
    )
    retry_budget: StrictInt = Field(
        default=3,
        ge=1,
        le=5,
        description="Maximum delivery retries permitted (1 to 5).",
    )

    @field_validator("retry_budget", mode="before")
    @classmethod
    def _guard_bool_retry_budget(cls, value: Any) -> Any:
        return _reject_bool_as_int(value)


class NotificationResponse(BaseModel):
    """Strict response schema returned by POST /v1/notifications."""

    model_config = ConfigDict(extra="forbid")

    notification_id: str
    ticket_id: str
    channel: NotificationChannel
    recipient: str
    message: str
    retry_budget: int
    delivery_status: Literal["queued"]


@dataclass
class IdempotencyRecord:
    """Stored SHA-256 payload digest and cached HTTP response for safe mutation replays."""

    payload_sha256: str
    status_code: int
    body: dict[str, Any]


@dataclass
class SupportBackendStore:
    """In-process state container attached to FastAPI app.state for isolated tests."""

    tickets: dict[str, dict[str, Any]] = field(default_factory=dict)
    notifications: dict[str, dict[str, Any]] = field(default_factory=dict)
    idempotency: dict[str, IdempotencyRecord] = field(default_factory=dict)
    ticket_seq: int = 100
    notification_seq: int = 500


def compute_payload_sha256(payload: dict[str, Any]) -> str:
    """Compute a deterministic canonical SHA-256 fingerprint for a JSON payload."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _missing_idempotency_response() -> JSONResponse:
    return JSONResponse(
        status_code=400,
        content={
            "error_code": "MISSING_IDEMPOTENCY_KEY",
            "message": "Header 'Idempotency-Key' is required for mutating POST endpoints.",
            "hint": "Generate a stable per-operation UUID or task key and send it in the 'Idempotency-Key' header.",
        },
    )


def _conflict_idempotency_response(idempotency_key: str) -> JSONResponse:
    return JSONResponse(
        status_code=409,
        content={
            "error_code": "IDEMPOTENCY_KEY_CONFLICT",
            "message": f"Idempotency-Key '{idempotency_key}' was already used with a different request payload.",
            "hint": "Use a brand-new Idempotency-Key for distinct payloads, or replay the exact original payload.",
        },
    )


def create_support_app() -> FastAPI:
    """Create a real FastAPI support tool backend enforcing Pydantic v2 contracts and SHA-256 idempotency."""
    fastapi_app = FastAPI(
        title="SDC Operations Support Tool API",
        version="1.0.0",
        description="Strict FastAPI backend exposing idempotent ticket and notification endpoints for AI agents.",
    )
    fastapi_app.state.store = SupportBackendStore()

    @fastapi_app.post(
        "/v1/tickets",
        response_model=TicketResponse,
        status_code=201,
        operation_id="create_support_ticket",
        summary="Create an idempotent customer support ticket with strict schema validation.",
    )
    async def create_ticket(
        payload: TicketCreateRequest,
        request: Request,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> JSONResponse:
        if not idempotency_key or not idempotency_key.strip():
            return _missing_idempotency_response()

        store: SupportBackendStore = request.app.state.store
        normalized_key = idempotency_key.strip()
        scoped_key = f"POST:/v1/tickets:{normalized_key}"
        canonical_payload = payload.model_dump(mode="json")
        digest = compute_payload_sha256(canonical_payload)

        if scoped_key in store.idempotency:
            existing = store.idempotency[scoped_key]
            if existing.payload_sha256 != digest:
                return _conflict_idempotency_response(normalized_key)
            return JSONResponse(
                status_code=existing.status_code,
                content=existing.body,
                headers={
                    "X-Idempotency-Replayed": "true",
                    "X-Payload-SHA256": existing.payload_sha256,
                },
            )

        store.ticket_seq += 1
        ticket_id = f"TCK-{store.ticket_seq}"
        record = TicketResponse(
            ticket_id=ticket_id,
            status="open",
            **canonical_payload,
        ).model_dump(mode="json")
        store.tickets[ticket_id] = record
        store.idempotency[scoped_key] = IdempotencyRecord(
            payload_sha256=digest,
            status_code=201,
            body=record,
        )
        return JSONResponse(
            status_code=201,
            content=record,
            headers={
                "X-Idempotency-Replayed": "false",
                "X-Payload-SHA256": digest,
            },
        )

    @fastapi_app.get(
        "/v1/tickets/{ticket_id}",
        response_model=TicketResponse,
        status_code=200,
        operation_id="get_support_ticket",
        summary="Fetch a support ticket record by its canonical ticket ID.",
    )
    async def get_ticket(ticket_id: str, request: Request) -> JSONResponse:
        store: SupportBackendStore = request.app.state.store
        record = store.tickets.get(ticket_id)
        if record is None:
            return JSONResponse(
                status_code=404,
                content={
                    "error_code": "TICKET_NOT_FOUND",
                    "message": f"Ticket '{ticket_id}' was not found.",
                    "hint": "Verify the ticket_id returned by POST /v1/tickets before retrying.",
                },
            )
        return JSONResponse(status_code=200, content=record)

    @fastapi_app.post(
        "/v1/notifications",
        response_model=NotificationResponse,
        status_code=201,
        operation_id="send_ticket_notification",
        summary="Queue an idempotent notification (web, email, or slack) linked to an existing ticket.",
    )
    async def create_notification(
        payload: NotificationCreateRequest,
        request: Request,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> JSONResponse:
        if not idempotency_key or not idempotency_key.strip():
            return _missing_idempotency_response()

        store: SupportBackendStore = request.app.state.store
        if payload.ticket_id not in store.tickets:
            return JSONResponse(
                status_code=404,
                content={
                    "error_code": "TICKET_NOT_FOUND",
                    "message": f"Cannot notify for unknown ticket '{payload.ticket_id}'.",
                    "hint": "Create the ticket via POST /v1/tickets first, then reference its ticket_id.",
                },
            )

        normalized_key = idempotency_key.strip()
        scoped_key = f"POST:/v1/notifications:{normalized_key}"
        canonical_payload = payload.model_dump(mode="json")
        digest = compute_payload_sha256(canonical_payload)

        if scoped_key in store.idempotency:
            existing = store.idempotency[scoped_key]
            if existing.payload_sha256 != digest:
                return _conflict_idempotency_response(normalized_key)
            return JSONResponse(
                status_code=existing.status_code,
                content=existing.body,
                headers={
                    "X-Idempotency-Replayed": "true",
                    "X-Payload-SHA256": existing.payload_sha256,
                },
            )

        store.notification_seq += 1
        notif_id = f"NTF-{store.notification_seq}"
        record = NotificationResponse(
            notification_id=notif_id,
            delivery_status="queued",
            **canonical_payload,
        ).model_dump(mode="json")
        store.notifications[notif_id] = record
        store.idempotency[scoped_key] = IdempotencyRecord(
            payload_sha256=digest,
            status_code=201,
            body=record,
        )
        return JSONResponse(
            status_code=201,
            content=record,
            headers={
                "X-Idempotency-Replayed": "false",
                "X-Payload-SHA256": digest,
            },
        )

    return fastapi_app


app = create_support_app()


def _collect_and_rewrite_component_refs(
    node: Any,
    components: dict[str, Any],
    collected_defs: dict[str, Any],
) -> Any:
    """Rewrite #/components/schemas/X references into self-contained #/$defs/X definitions."""
    if isinstance(node, list):
        return [_collect_and_rewrite_component_refs(item, components, collected_defs) for item in node]
    if not isinstance(node, dict):
        return node

    if "$ref" in node and isinstance(node["$ref"], str):
        ref_str = node["$ref"]
        prefix = "#/components/schemas/"
        if ref_str.startswith(prefix):
            schema_name = ref_str[len(prefix) :]
            if schema_name not in collected_defs and schema_name in components:
                # Reserve slot before recursing to avoid cycles on recursive models
                collected_defs[schema_name] = {}
                collected_defs[schema_name] = _collect_and_rewrite_component_refs(
                    copy.deepcopy(components[schema_name]),
                    components,
                    collected_defs,
                )
            rewritten = {k: v for k, v in node.items() if k != "$ref"}
            rewritten["$ref"] = f"#/$defs/{schema_name}"
            return rewritten
        return copy.deepcopy(node)

    return {
        key: _collect_and_rewrite_component_refs(val, components, collected_defs)
        for key, val in node.items()
    }


def _enforce_openai_strict_node(node: Any) -> Any:
    """Recursively enforce OpenAI strict=True JSON Schema invariants."""
    if isinstance(node, list):
        return [_enforce_openai_strict_node(item) for item in node]
    if not isinstance(node, dict):
        return node

    if "$ref" in node:
        # Bare $ref only (no sibling description/default/title keys).
        return {"$ref": node["$ref"]}

    transformed: dict[str, Any] = {}
    for key, value in node.items():
        if key == "default":
            continue
        transformed[key] = _enforce_openai_strict_node(value)

    if transformed.get("type") == "object" or "properties" in transformed:
        props = transformed.get("properties", {})
        transformed["type"] = "object"
        transformed["additionalProperties"] = False
        transformed["required"] = list(props.keys())

    return transformed


def enforce_openai_strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Deep-copy and transform a JSON Schema to comply recursively with OpenAI strict=True."""
    return _enforce_openai_strict_node(copy.deepcopy(schema))


def _extract_operation_base_schema(
    operation: dict[str, Any],
    components: dict[str, Any],
) -> dict[str, Any]:
    """Build a self-contained JSON Schema from an OpenAPI path operation's requestBody or path params."""
    collected_defs: dict[str, Any] = {}
    req_body = operation.get("requestBody", {})
    json_content = req_body.get("content", {}).get("application/json", {})
    body_schema = json_content.get("schema")

    if isinstance(body_schema, dict):
        # Inline the top-level request body object while preserving nested refs in $defs
        if "$ref" in body_schema and body_schema["$ref"].startswith("#/components/schemas/"):
            root_name = body_schema["$ref"][len("#/components/schemas/") :]
            root_raw = copy.deepcopy(components[root_name])
        else:
            root_raw = copy.deepcopy(body_schema)
        resolved = _collect_and_rewrite_component_refs(root_raw, components, collected_defs)
        if collected_defs:
            resolved["$defs"] = collected_defs
        return resolved

    # Otherwise extract path/query parameters (e.g., GET /v1/tickets/{ticket_id})
    props: dict[str, Any] = {}
    required: list[str] = []
    for param in operation.get("parameters", []):
        if param.get("in") not in {"path", "query"}:
            continue
        p_name = str(param["name"])
        p_schema = copy.deepcopy(param.get("schema", {"type": "string"}))
        if "description" in param and "description" not in p_schema:
            p_schema["description"] = param["description"]
        props[p_name] = p_schema
        if param.get("required"):
            required.append(p_name)

    return {
        "type": "object",
        "properties": props,
        "required": required,
        "additionalProperties": False,
    }


def export_openai_tools_from_app(fastapi_app: FastAPI) -> list[dict[str, Any]]:
    """Generate OpenAI Responses API strict=True tool definitions directly from FastAPI app.openapi()."""
    spec = fastapi_app.openapi()
    components = spec.get("components", {}).get("schemas", {})
    tools: list[dict[str, Any]] = []

    for path, methods in sorted(spec.get("paths", {}).items()):
        for method, operation in sorted(methods.items()):
            if method.lower() not in {"get", "post", "put", "patch", "delete"}:
                continue
            name = str(operation.get("operationId") or f"{method}_{path.strip('/').replace('/', '_')}")
            description = str(operation.get("summary") or operation.get("description") or f"{method.upper()} {path}")
            base_schema = _extract_operation_base_schema(operation, components)
            strict_schema = enforce_openai_strict_schema(base_schema)
            tools.append(
                {
                    "type": "function",
                    "name": name,
                    "description": description,
                    "strict": True,
                    "parameters": strict_schema,
                }
            )
    return tools


def export_anthropic_tools_from_app(fastapi_app: FastAPI) -> list[dict[str, Any]]:
    """Generate Anthropic tool_use definitions directly from FastAPI app.openapi()."""
    spec = fastapi_app.openapi()
    components = spec.get("components", {}).get("schemas", {})
    tools: list[dict[str, Any]] = []

    for path, methods in sorted(spec.get("paths", {}).items()):
        for method, operation in sorted(methods.items()):
            if method.lower() not in {"get", "post", "put", "patch", "delete"}:
                continue
            name = str(operation.get("operationId") or f"{method}_{path.strip('/').replace('/', '_')}")
            description = str(operation.get("summary") or operation.get("description") or f"{method.upper()} {path}")
            base_schema = _extract_operation_base_schema(operation, components)
            if base_schema.get("type") == "object" and "additionalProperties" not in base_schema:
                base_schema["additionalProperties"] = False
            tools.append(
                {
                    "name": name,
                    "description": description,
                    "input_schema": base_schema,
                }
            )
    return tools


async def run_asgi_demo() -> dict[str, Any]:
    """Exercise the real FastAPI app in-process via httpx.AsyncClient + ASGITransport."""
    demo_app = create_support_app()
    transport = httpx.ASGITransport(app=demo_app)

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        valid_ticket = {
            "customer_id": "CUST-901",
            "title": "API gateway returning 502 in me-central-1",
            "priority": "high",
            "tags": ["gateway", "prod"],
            "escalation_hours": 4,
            "metadata": {"region": "me-central-1", "source_system": "agent-ops"},
        }
        r_create = await client.post("/v1/tickets", json=valid_ticket, headers={"Idempotency-Key": "idem-tck-001"})
        r_replay = await client.post("/v1/tickets", json=valid_ticket, headers={"Idempotency-Key": "idem-tck-001"})
        r_conflict = await client.post(
            "/v1/tickets",
            json={**valid_ticket, "priority": "low"},
            headers={"Idempotency-Key": "idem-tck-001"},
        )
        r_missing_key = await client.post("/v1/tickets", json=valid_ticket)
        r_invalid_schema = await client.post(
            "/v1/tickets",
            json={**valid_ticket, "escalation_hours": True, "injected_field": "nope"},
            headers={"Idempotency-Key": "idem-bad-002"},
        )
        ticket_id = r_create.json()["ticket_id"]
        r_get = await client.get(f"/v1/tickets/{ticket_id}")
        r_not_found = await client.get("/v1/tickets/TCK-9999")

        notif_payload = {
            "ticket_id": ticket_id,
            "channel": "slack",
            "recipient": "#ops-incidents",
            "message": "Escalating 502 gateway errors on CUST-901.",
            "retry_budget": 3,
        }
        r_notif_1 = await client.post(
            "/v1/notifications",
            json=notif_payload,
            headers={"Idempotency-Key": "idem-ntf-001"},
        )
        r_notif_replay = await client.post(
            "/v1/notifications",
            json=notif_payload,
            headers={"Idempotency-Key": "idem-ntf-001"},
        )

    openai_tools = export_openai_tools_from_app(demo_app)
    anthropic_tools = export_anthropic_tools_from_app(demo_app)

    assert r_create.status_code == 201 and r_create.headers["X-Idempotency-Replayed"] == "false"
    assert r_replay.status_code == 201 and r_replay.headers["X-Idempotency-Replayed"] == "true"
    assert r_create.json()["ticket_id"] == r_replay.json()["ticket_id"]
    assert len(demo_app.state.store.tickets) == 1
    assert r_conflict.status_code == 409
    assert r_missing_key.status_code == 400
    assert r_invalid_schema.status_code == 422
    assert r_get.status_code == 200
    assert r_not_found.status_code == 404
    assert r_notif_1.status_code == 201 and r_notif_1.headers["X-Idempotency-Replayed"] == "false"
    assert r_notif_replay.status_code == 201 and r_notif_replay.headers["X-Idempotency-Replayed"] == "true"
    assert len(demo_app.state.store.notifications) == 1

    return {
        "ticket_id": ticket_id,
        "ticket_count": len(demo_app.state.store.tickets),
        "notification_count": len(demo_app.state.store.notifications),
        "statuses": {
            "create": r_create.status_code,
            "replay": r_replay.status_code,
            "conflict": r_conflict.status_code,
            "missing_key": r_missing_key.status_code,
            "invalid_schema": r_invalid_schema.status_code,
            "get_ok": r_get.status_code,
            "get_404": r_not_found.status_code,
            "notify_create": r_notif_1.status_code,
            "notify_replay": r_notif_replay.status_code,
        },
        "openai_tools": [t["name"] for t in openai_tools],
        "anthropic_tools": [t["name"] for t in anthropic_tools],
    }


def main() -> int:
    summary = asyncio.run(run_asgi_demo())
    print("FastAPI ASGI In-Process Demo Summary:")
    print(f"  Created Ticket: {summary['ticket_id']} (stored tickets={summary['ticket_count']})")
    print(f"  Stored Notifications: {summary['notification_count']}")
    print(f"  HTTP Status Matrix: {summary['statuses']}")
    print(f"  OpenAPI -> OpenAI strict tools: {summary['openai_tools']}")
    print(f"  OpenAPI -> Anthropic tools: {summary['anthropic_tools']}")
    print("All Station 03 FastAPI + Pydantic v2 + SHA-256 Idempotency + OpenAPI-to-Tool checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
