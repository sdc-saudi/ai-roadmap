#!/usr/bin/env python3
"""Station 02: Typed Tool Registry & Strict JSON Tool-Call Dispatcher."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable


TYPE_MAP: dict[str, type] = {
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
}


@dataclass(frozen=True)
class ParamSpec:
    name: str
    type_name: str
    description: str
    required: bool = True
    default: Any = None


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    params: tuple[ParamSpec, ...]
    fn: Callable[..., Any]

    def schema_summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                p.name: {
                    "type": p.type_name,
                    "required": p.required,
                    "description": p.description,
                }
                for p in self.params
            },
        }


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    tool_name: str
    ok: bool
    output: Any = None
    error: str | None = None


class ToolRegistry:
    """Registry holding typed tool definitions and executing validated JSON calls."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"Duplicate tool name: {spec.name}")
        self._tools[spec.name] = spec

    def list_schemas(self) -> list[dict[str, Any]]:
        return [self._tools[name].schema_summary() for name in sorted(self._tools)]

    def _validate_args(self, spec: ToolSpec, raw_args: dict[str, Any]) -> dict[str, Any]:
        param_map = {p.name: p for p in spec.params}
        unknown_keys = set(raw_args) - set(param_map)
        if unknown_keys:
            raise ValueError(f"Unexpected arguments: {sorted(unknown_keys)}")

        resolved: dict[str, Any] = {}
        for p in spec.params:
            if p.name not in raw_args:
                if p.required:
                    raise ValueError(f"Missing required argument: {p.name}")
                resolved[p.name] = p.default
                continue

            val = raw_args[p.name]
            expected_type = TYPE_MAP[p.type_name]
            # Reject bool for int/float since bool is a subclass of int in Python.
            if p.type_name == "int" and isinstance(val, bool):
                raise TypeError(f"Argument '{p.name}' must be int, got bool")
            if p.type_name == "float":
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise TypeError(f"Argument '{p.name}' must be float, got {type(val).__name__}")
                val = float(val)
            elif not isinstance(val, expected_type):
                raise TypeError(
                    f"Argument '{p.name}' must be {p.type_name}, got {type(val).__name__}"
                )
            resolved[p.name] = val
        return resolved

    def dispatch_json(self, raw_call_json: str) -> ToolResult:
        try:
            payload = json.loads(raw_call_json)
        except json.JSONDecodeError as exc:
            return ToolResult("unknown", "unknown", False, error=f"Malformed JSON: {exc}")

        if not isinstance(payload, dict):
            return ToolResult("unknown", "unknown", False, error="Tool call must be a JSON object")

        call_id = str(payload.get("id", "call-0"))
        name = payload.get("name")
        args = payload.get("arguments", {})

        if not isinstance(name, str) or name not in self._tools:
            return ToolResult(call_id, str(name), False, error=f"Unknown tool: {name}")
        if not isinstance(args, dict):
            return ToolResult(call_id, name, False, error="Field 'arguments' must be a JSON object")

        spec = self._tools[name]
        try:
            clean_args = self._validate_args(spec, args)
            out = spec.fn(**clean_args)
            return ToolResult(call_id, name, True, output=out)
        except Exception as exc:
            return ToolResult(call_id, name, False, error=f"{type(exc).__name__}: {exc}")


def calculate_sla_credit(downtime_minutes: int, tier: str = "standard") -> dict[str, Any]:
    if downtime_minutes < 0:
        raise ValueError("downtime_minutes cannot be negative")
    rates = {"standard": 1.5, "enterprise": 4.0}
    if tier not in rates:
        raise ValueError(f"Unsupported tier: {tier}")
    credit = round(downtime_minutes * rates[tier], 2)
    return {"tier": tier, "downtime_minutes": downtime_minutes, "credit_sar": credit}


def lookup_service_owner(service_id: str) -> dict[str, str]:
    owners = {
        "auth-gateway": "Platform Security Team",
        "billing-api": "FinOps Core Team",
        "search-index": "Discovery Squad",
    }
    if service_id not in owners:
        raise KeyError(f"Service '{service_id}' not found")
    return {"service_id": service_id, "owner_team": owners[service_id]}


def build_default_registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="calculate_sla_credit",
            description="Compute SAR credit compensation from outage minutes and SLA tier.",
            params=(
                ParamSpec("downtime_minutes", "int", "Outage duration in minutes", required=True),
                ParamSpec("tier", "str", "SLA tier: standard or enterprise", required=False, default="standard"),
            ),
            fn=calculate_sla_credit,
        )
    )
    reg.register(
        ToolSpec(
            name="lookup_service_owner",
            description="Find the owning engineering team for a microservice ID.",
            params=(ParamSpec("service_id", "str", "Canonical microservice slug", required=True),),
            fn=lookup_service_owner,
        )
    )
    return reg


def main() -> int:
    registry = build_default_registry()
    print("Registered Tools:", [t["name"] for t in registry.list_schemas()])

    calls = [
        '{"id": "c1", "name": "calculate_sla_credit", "arguments": {"downtime_minutes": 45, "tier": "enterprise"}}',
        '{"id": "c2", "name": "lookup_service_owner", "arguments": {"service_id": "billing-api"}}',
        '{"id": "c3", "name": "calculate_sla_credit", "arguments": {"downtime_minutes": true}}',
        '{"id": "c4", "name": "delete_all", "arguments": {}}',
        '{"id": "c5", "bad json',
    ]

    results = [registry.dispatch_json(c) for c in calls]
    for r in results:
        print(f"[{r.call_id}] {r.tool_name} -> ok={r.ok} | output={r.output} | error={r.error}")

    assert results[0].ok and results[0].output["credit_sar"] == 180.0
    assert results[1].ok and results[1].output["owner_team"] == "FinOps Core Team"
    assert not results[2].ok and "bool" in (results[2].error or "")
    assert not results[3].ok and "Unknown tool" in (results[3].error or "")
    assert not results[4].ok and "Malformed JSON" in (results[4].error or "")
    print("\nStation 02 checks passed: Strict tool registry rejected invalid calls cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
