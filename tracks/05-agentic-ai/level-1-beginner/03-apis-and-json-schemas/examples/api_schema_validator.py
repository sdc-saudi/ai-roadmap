#!/usr/bin/env python3
"""Station 03: OpenAPI-Style Tool Contract, JSON Schema Validator & Idempotent REST Mock."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any


def validate_json_schema(instance: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Validate an instance against a practical JSON Schema subset."""
    errors: list[str] = []
    expected_type = schema.get("type")

    if expected_type == "object":
        if not isinstance(instance, dict):
            return [f"{path}: expected object, got {type(instance).__name__}"]
        for req in schema.get("required", []):
            if req not in instance:
                errors.append(f"{path}: missing required property '{req}'")
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            extra = set(instance) - set(props)
            if extra:
                errors.append(f"{path}: unexpected properties {sorted(extra)}")
        for k, v in instance.items():
            if k in props:
                errors.extend(validate_json_schema(v, props[k], f"{path}.{k}"))

    elif expected_type == "array":
        if not isinstance(instance, list):
            return [f"{path}: expected array, got {type(instance).__name__}"]
        item_schema = schema.get("items")
        if item_schema:
            for idx, item in enumerate(instance):
                errors.extend(validate_json_schema(item, item_schema, f"{path}[{idx}]"))

    elif expected_type == "string":
        if not isinstance(instance, str):
            return [f"{path}: expected string"]
        if "minLength" in schema and len(instance) < schema["minLength"]:
            errors.append(f"{path}: length {len(instance)} < minLength {schema['minLength']}")

    elif expected_type == "integer":
        if isinstance(instance, bool) or not isinstance(instance, int):
            return [f"{path}: expected integer"]
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: value {instance} < minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: value {instance} > maximum {schema['maximum']}")

    elif expected_type == "boolean":
        if not isinstance(instance, bool):
            return [f"{path}: expected boolean"]

    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: value {instance!r} not in enum {schema['enum']}")

    return errors


TICKET_CREATE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["customer_id", "title", "priority", "tags"],
    "properties": {
        "customer_id": {"type": "string", "minLength": 4},
        "title": {"type": "string", "minLength": 5},
        "priority": {"type": "string", "enum": ["low", "medium", "high", "critical"]},
        "tags": {
            "type": "array",
            "items": {"type": "string", "minLength": 2},
        },
        "escalation_hours": {"type": "integer", "minimum": 1, "maximum": 72},
    },
}


@dataclass(frozen=True)
class HTTPResponse:
    status_code: int
    body: dict[str, Any]


class MockSupportRESTAPI:
    """In-memory REST API simulator enforcing JSON Schema and Idempotency-Key semantics."""

    def __init__(self) -> None:
        self._tickets: dict[str, dict[str, Any]] = {}
        self._idempotency: dict[str, tuple[str, HTTPResponse]] = {}
        self._seq = 100

    def post_ticket(
        self, payload: dict[str, Any], headers: dict[str, str] | None = None
    ) -> HTTPResponse:
        headers = headers or {}
        idem_key = headers.get("Idempotency-Key")
        if not idem_key:
            return HTTPResponse(400, {"error": "Missing required Idempotency-Key header"})

        errors = validate_json_schema(payload, TICKET_CREATE_SCHEMA)
        if errors:
            return HTTPResponse(400, {"error": "Schema validation failed", "details": errors})

        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()

        if idem_key in self._idempotency:
            prev_digest, prev_resp = self._idempotency[idem_key]
            if prev_digest != digest:
                return HTTPResponse(409, {"error": "Idempotency-Key reused with different payload"})
            return prev_resp

        self._seq += 1
        ticket_id = f"TCK-{self._seq}"
        record = {"ticket_id": ticket_id, "status": "open", **payload}
        self._tickets[ticket_id] = record
        resp = HTTPResponse(201, record)
        self._idempotency[idem_key] = (digest, resp)
        return resp

    def get_ticket(self, ticket_id: str) -> HTTPResponse:
        if ticket_id not in self._tickets:
            return HTTPResponse(404, {"error": f"Ticket '{ticket_id}' not found"})
        return HTTPResponse(200, self._tickets[ticket_id])


def main() -> int:
    api = MockSupportRESTAPI()

    valid_payload = {
        "customer_id": "CUST-901",
        "title": "API gateway returning 502",
        "priority": "high",
        "tags": ["gateway", "prod"],
        "escalation_hours": 4,
    }
    r1 = api.post_ticket(valid_payload, headers={"Idempotency-Key": "req-abc-1"})
    r2 = api.post_ticket(valid_payload, headers={"Idempotency-Key": "req-abc-1"})  # safe retry
    r3 = api.post_ticket(
        {**valid_payload, "priority": "low"}, headers={"Idempotency-Key": "req-abc-1"}
    )
    r4 = api.post_ticket(
        {"customer_id": "C1", "title": "Hi", "priority": "urgent", "tags": ["x"], "extra": 1},
        headers={"Idempotency-Key": "req-bad-2"},
    )
    r5 = api.get_ticket(r1.body["ticket_id"])

    for label, resp in [("Create", r1), ("Retry", r2), ("Conflict", r3), ("BadSchema", r4), ("Get", r5)]:
        print(f"{label:<10} -> HTTP {resp.status_code}: {resp.body}")

    assert r1.status_code == 201 and r2.status_code == 201
    assert r1.body["ticket_id"] == r2.body["ticket_id"]
    assert len(api._tickets) == 1
    assert r3.status_code == 409
    assert r4.status_code == 400 and len(r4.body["details"]) >= 4
    assert r5.status_code == 200
    print("\nStation 03 checks passed: JSON Schema + idempotent REST API verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
