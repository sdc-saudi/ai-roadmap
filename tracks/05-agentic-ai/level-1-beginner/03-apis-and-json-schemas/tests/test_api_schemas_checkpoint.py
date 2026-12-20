"""Proof-of-Build checkpoint tests for Track 05 / Station 03 (APIs, FastAPI & JSON Schemas)."""

from __future__ import annotations

from typing import Any

import httpx


def _assert_openai_strict_invariants(node: Any, path: str = "$") -> None:
    """Recursively verify OpenAI strict=True invariants and ensure zero dangling OpenAPI component refs."""
    if isinstance(node, list):
        for idx, item in enumerate(node):
            _assert_openai_strict_invariants(item, f"{path}[{idx}]")
        return
    if not isinstance(node, dict):
        return

    assert "default" not in node, f"Forbidden 'default' key found at {path}"
    if "$ref" in node:
        assert set(node.keys()) == {"$ref"}, f"$ref node at {path} has forbidden sibling keys: {list(node.keys())}"
        assert node["$ref"].startswith("#/$defs/"), f"Unrewritten $ref at {path}: {node['$ref']}"
        return

    if node.get("type") == "object" or "properties" in node:
        assert node.get("additionalProperties") is False, f"Missing additionalProperties=False at {path}"
        props = node.get("properties", {})
        assert set(node.get("required", [])) == set(props.keys()), f"required mismatch at {path}"

    for key, val in node.items():
        _assert_openai_strict_invariants(val, f"{path}.{key}")


def _valid_ticket_payload() -> dict[str, Any]:
    return {
        "customer_id": "CUST-901",
        "title": "API gateway returning 502 errors",
        "priority": "high",
        "tags": ["gateway", "prod"],
        "escalation_hours": 4,
        "metadata": {"region": "me-central-1", "source_system": "agent-ops"},
    }


async def test_post_ticket_creates_201_with_replay_false(fresh_app: Any) -> None:
    """First valid POST /v1/tickets must return 201 Created and X-Idempotency-Replayed: false."""
    transport = httpx.ASGITransport(app=fresh_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        resp = await client.post(
            "/v1/tickets",
            json=_valid_ticket_payload(),
            headers={"Idempotency-Key": "req-create-01"},
        )
    assert resp.status_code == 201
    assert resp.headers["X-Idempotency-Replayed"] == "false"
    assert len(resp.headers["X-Payload-SHA256"]) == 64
    body = resp.json()
    assert body["ticket_id"] == "TCK-101"
    assert body["status"] == "open"
    assert len(fresh_app.state.store.tickets) == 1


async def test_post_ticket_exact_replay_returns_cached_201_without_duplicate(fresh_app: Any) -> None:
    """Replaying the exact payload with the same Idempotency-Key returns X-Idempotency-Replayed: true and 1 ticket."""
    transport = httpx.ASGITransport(app=fresh_app)
    payload = _valid_ticket_payload()
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        r1 = await client.post("/v1/tickets", json=payload, headers={"Idempotency-Key": "req-replay-01"})
        r2 = await client.post("/v1/tickets", json=payload, headers={"Idempotency-Key": "req-replay-01"})

    assert r1.status_code == 201 and r2.status_code == 201
    assert r1.headers["X-Idempotency-Replayed"] == "false"
    assert r2.headers["X-Idempotency-Replayed"] == "true"
    assert r1.json() == r2.json()
    assert len(fresh_app.state.store.tickets) == 1


async def test_post_ticket_conflicting_payload_same_key_returns_409(fresh_app: Any) -> None:
    """Reusing an Idempotency-Key with a modified payload must fail with 409 Conflict."""
    transport = httpx.ASGITransport(app=fresh_app)
    payload = _valid_ticket_payload()
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        r1 = await client.post("/v1/tickets", json=payload, headers={"Idempotency-Key": "req-conflict-01"})
        r2 = await client.post(
            "/v1/tickets",
            json={**payload, "priority": "low"},
            headers={"Idempotency-Key": "req-conflict-01"},
        )

    assert r1.status_code == 201
    assert r2.status_code == 409
    assert r2.json()["error_code"] == "IDEMPOTENCY_KEY_CONFLICT"
    assert len(fresh_app.state.store.tickets) == 1


async def test_post_ticket_missing_idempotency_key_returns_400(fresh_app: Any) -> None:
    """Omitting Idempotency-Key on POST /v1/tickets must return 400 Bad Request with structured error."""
    transport = httpx.ASGITransport(app=fresh_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        resp = await client.post("/v1/tickets", json=_valid_ticket_payload())

    assert resp.status_code == 400
    assert resp.json()["error_code"] == "MISSING_IDEMPOTENCY_KEY"
    assert len(fresh_app.state.store.tickets) == 0


async def test_post_ticket_rejects_extra_fields_and_invalid_enum_with_422(fresh_app: Any) -> None:
    """FastAPI + Pydantic v2 must return 422 Unprocessable Entity on undeclared keys, invalid enum, or bad SLA."""
    transport = httpx.ASGITransport(app=fresh_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        r_extra = await client.post(
            "/v1/tickets",
            json={**_valid_ticket_payload(), "shadow_admin": True},
            headers={"Idempotency-Key": "req-extra-422"},
        )
        r_enum = await client.post(
            "/v1/tickets",
            json={**_valid_ticket_payload(), "priority": "urgent_now"},
            headers={"Idempotency-Key": "req-enum-422"},
        )
        r_sla = await client.post(
            "/v1/tickets",
            json={**_valid_ticket_payload(), "priority": "critical", "escalation_hours": 12},
            headers={"Idempotency-Key": "req-sla-422"},
        )

    assert r_extra.status_code == 422
    assert r_enum.status_code == 422
    assert r_sla.status_code == 422


async def test_bool_as_int_is_rejected_with_422_on_tickets_and_notifications(fresh_app: Any) -> None:
    """StrictInt + bool guard must reject True/False on escalation_hours and retry_budget with 422."""
    transport = httpx.ASGITransport(app=fresh_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        r_ticket_bool = await client.post(
            "/v1/tickets",
            json={**_valid_ticket_payload(), "escalation_hours": True},
            headers={"Idempotency-Key": "req-bool-tck"},
        )
        assert r_ticket_bool.status_code == 422

        r_ok = await client.post(
            "/v1/tickets",
            json=_valid_ticket_payload(),
            headers={"Idempotency-Key": "req-ok-for-notif"},
        )
        ticket_id = r_ok.json()["ticket_id"]

        r_notif_bool = await client.post(
            "/v1/notifications",
            json={
                "ticket_id": ticket_id,
                "channel": "slack",
                "recipient": "#ops-alerts",
                "message": "Testing boolean retry budget guard.",
                "retry_budget": False,
            },
            headers={"Idempotency-Key": "req-bool-ntf"},
        )
        assert r_notif_bool.status_code == 422


async def test_get_ticket_returns_200_for_existing_and_404_for_missing(fresh_app: Any) -> None:
    """GET /v1/tickets/{ticket_id} must return 200 for stored tickets and structured 404 for unknown IDs."""
    transport = httpx.ASGITransport(app=fresh_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        r_create = await client.post(
            "/v1/tickets",
            json=_valid_ticket_payload(),
            headers={"Idempotency-Key": "req-get-01"},
        )
        tid = r_create.json()["ticket_id"]

        r_found = await client.get(f"/v1/tickets/{tid}")
        r_missing = await client.get("/v1/tickets/TCK-9999")

    assert r_found.status_code == 200
    assert r_found.json()["ticket_id"] == tid
    assert r_missing.status_code == 404
    assert r_missing.json()["error_code"] == "TICKET_NOT_FOUND"


async def test_post_notifications_channel_enum_idempotency_and_conflict(fresh_app: Any) -> None:
    """POST /v1/notifications must enforce channel enum (web/email/slack), 400/404/422, replay, and 409."""
    transport = httpx.ASGITransport(app=fresh_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        r_tck = await client.post(
            "/v1/tickets",
            json=_valid_ticket_payload(),
            headers={"Idempotency-Key": "req-ntf-parent"},
        )
        tid = r_tck.json()["ticket_id"]

        base_notif = {
            "ticket_id": tid,
            "channel": "slack",
            "recipient": "#sre-oncall",
            "message": "Gateway 502 spike detected for CUST-901.",
            "retry_budget": 3,
        }
        r_missing_key = await client.post("/v1/notifications", json=base_notif)
        assert r_missing_key.status_code == 400

        r_bad_channel = await client.post(
            "/v1/notifications",
            json={**base_notif, "channel": "sms"},
            headers={"Idempotency-Key": "ntf-bad-chan"},
        )
        assert r_bad_channel.status_code == 422

        r_bad_ticket = await client.post(
            "/v1/notifications",
            json={**base_notif, "ticket_id": "TCK-8888"},
            headers={"Idempotency-Key": "ntf-bad-tck"},
        )
        assert r_bad_ticket.status_code == 404

        r_first = await client.post(
            "/v1/notifications",
            json=base_notif,
            headers={"Idempotency-Key": "ntf-idem-01"},
        )
        r_replay = await client.post(
            "/v1/notifications",
            json=base_notif,
            headers={"Idempotency-Key": "ntf-idem-01"},
        )
        r_conflict = await client.post(
            "/v1/notifications",
            json={**base_notif, "channel": "email"},
            headers={"Idempotency-Key": "ntf-idem-01"},
        )

    assert r_first.status_code == 201 and r_first.headers["X-Idempotency-Replayed"] == "false"
    assert r_replay.status_code == 201 and r_replay.headers["X-Idempotency-Replayed"] == "true"
    assert r_first.json() == r_replay.json()
    assert r_conflict.status_code == 409
    assert len(fresh_app.state.store.notifications) == 1


def test_openapi_to_openai_strict_schema_export_is_recursively_valid(api_mod: Any, fresh_app: Any) -> None:
    """OpenAPI-to-OpenAI exporter must emit 3 strict=True function tools with recursive invariants and local $defs."""
    tools = api_mod.export_openai_tools_from_app(fresh_app)
    tool_names = {t["name"] for t in tools}
    assert tool_names == {"create_support_ticket", "get_support_ticket", "send_ticket_notification"}

    for tool in tools:
        assert tool["type"] == "function"
        assert tool["strict"] is True
        _assert_openai_strict_invariants(tool["parameters"], f"${tool['name']}")

    create_tool = next(t for t in tools if t["name"] == "create_support_ticket")
    assert "TicketMetadata" in create_tool["parameters"]["$defs"]
    meta_prop = create_tool["parameters"]["properties"]["metadata"]
    assert any(branch == {"$ref": "#/$defs/TicketMetadata"} for branch in meta_prop["anyOf"])


def test_openapi_to_anthropic_tool_schema_export_is_self_contained(api_mod: Any, fresh_app: Any) -> None:
    """OpenAPI-to-Anthropic exporter must emit self-contained input_schema definitions with zero component refs."""
    tools = api_mod.export_anthropic_tools_from_app(fresh_app)
    tool_names = {t["name"] for t in tools}
    assert tool_names == {"create_support_ticket", "get_support_ticket", "send_ticket_notification"}

    for tool in tools:
        assert set(tool.keys()) == {"name", "description", "input_schema"}
        schema = tool["input_schema"]
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False
        assert "#/components/schemas/" not in str(schema)


def test_sha256_payload_fingerprint_is_key_order_invariant(api_mod: Any) -> None:
    """Canonical SHA-256 payload digest must produce identical hashes regardless of JSON key insertion order."""
    d1 = api_mod.compute_payload_sha256({"b": 2, "a": {"y": True, "x": "hello"}})
    d2 = api_mod.compute_payload_sha256({"a": {"x": "hello", "y": True}, "b": 2})
    d3 = api_mod.compute_payload_sha256({"a": {"x": "changed", "y": True}, "b": 2})
    assert d1 == d2
    assert d1 != d3
    assert len(d1) == 64
