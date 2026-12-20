#!/usr/bin/env python3
"""Level 2 Capstone: Real FastMCP subprocess server over stdio transport (`sdc-capstone-ops-mcp`).

Follows the official `mcp` Python SDK (`FastMCP`) pattern from Station 07:
- Strictly stderr-only logging so JSON-RPC 2.0 frames on stdout are never corrupted.
- Flat top-level `Annotated[..., Field(...)]` tool schemas (no nested wrapper models).
- Standard MCP `ToolAnnotations` distinguishing read-only tools (`readOnlyHint=True,
  destructiveHint=False`) from mutating operations (`destructiveHint=True, idempotentHint=False`).
- Allowlisted MCP Resources (`ops://policies/...` and `ops://services/{service}/status`) with
  path-traversal protection and bounded payload sizes.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from typing import Annotated, Literal

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field

# CRITICAL for stdio transport: NEVER log or print to stdout (corrupts JSON-RPC frames).
logging.basicConfig(
    stream=sys.stderr,
    level=logging.INFO,
    format="%(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("sdc.capstone.mcp")

SERVICE_NAME_RE = r"^[a-z0-9][a-z0-9-]{1,31}$"
CHANGE_TICKET_RE = r"^CHG-\d{4,6}$"
POLICY_SLUG_RE = re.compile(r"^[a-z0-9-]{3,48}$")
MAX_PAYLOAD_BYTES = 8192

SERVICES: dict[str, dict[str, object]] = {
    "payments-api": {
        "status": "degraded",
        "uptime_pct": 99.12,
        "error_rate_pct": 8.50,
        "active_incidents": ["INC-401: Elevated 502 checkout timeout in Riyadh edge"],
    },
    "ledger-api": {
        "status": "healthy",
        "uptime_pct": 99.97,
        "error_rate_pct": 0.04,
        "active_incidents": [],
    },
    "notifications-api": {
        "status": "healthy",
        "uptime_pct": 99.91,
        "error_rate_pct": 0.12,
        "active_incidents": [],
    },
}

POLICIES: dict[str, str] = {
    "restart-approval": (
        "# Production Restart & Traffic-Drain Policy\n"
        "- Read-only telemetry tools (readOnlyHint=True, destructiveHint=False) may auto-execute.\n"
        "- Every tool marked destructiveHint=True MUST pause behind a durable SQLite HITL approval ticket.\n"
        "- Approvals require canonical SHA-256 argument binding, valid monotonic TTL, and a CHG-XXXX ticket.\n"
    ),
    "incident-escalation": (
        "# On-Call Incident Escalation Policy\n"
        "- SEV1: Page primary SRE within 15 minutes and verify error_rate_pct before draining traffic.\n"
        "- SEV2: Open CHG ticket and obtain on-call lead sign-off prior to rolling restarts.\n"
    ),
}


class ServiceQueryInput(BaseModel):
    """Strict Pydantic v2 validator for allowlisted service queries."""

    model_config = ConfigDict(extra="forbid")
    service: str = Field(pattern=SERVICE_NAME_RE)


class ServiceStatusOutput(BaseModel):
    """Structured read-only health snapshot returned by get_service_status."""

    model_config = ConfigDict(extra="forbid")
    service: str
    status: Literal["healthy", "degraded", "unknown"]
    uptime_pct: float
    error_rate_pct: float


class IncidentListOutput(BaseModel):
    """Structured active incident list returned by list_active_incidents."""

    model_config = ConfigDict(extra="forbid")
    service: str
    incident_count: int
    incidents: list[str]


class RestartExecutionOutput(BaseModel):
    """Structured execution record returned by restart_service."""

    model_config = ConfigDict(extra="forbid")
    action: Literal["rolling_restart_executed"]
    service: str
    change_ticket: str
    reason: str
    restarted: bool


class DrainTrafficOutput(BaseModel):
    """Structured execution record returned by drain_service_traffic."""

    model_config = ConfigDict(extra="forbid")
    action: Literal["traffic_drain_applied"]
    service: str
    drain_pct: int
    change_ticket: str
    reason: str


def _ensure_payload_limit(text: str, *, context: str) -> str:
    size = len(text.encode("utf-8"))
    if size > MAX_PAYLOAD_BYTES:
        raise ValueError(f"{context} exceeds MAX_PAYLOAD_BYTES ({size} > {MAX_PAYLOAD_BYTES}).")
    return text


def read_policy_safe(slug: str) -> str:
    """Allowlisted policy reader blocking path traversal and unknown slugs."""
    if ".." in slug or "/" in slug or "\\" in slug or not POLICY_SLUG_RE.fullmatch(slug):
        raise ValueError(f"Blocked invalid or traversal policy slug: {slug!r}")
    body = POLICIES.get(slug)
    if body is None:
        raise ValueError(f"Unknown policy slug: {slug!r}")
    return _ensure_payload_limit(body, context=f"ops://policies/{slug}")


def read_service_snapshot_safe(service: str) -> str:
    """Allowlisted JSON status snapshot for ops://services/{service}/status."""
    validated = ServiceQueryInput(service=service)
    rec = SERVICES.get(validated.service)
    if rec is None:
        raise ValueError(f"Unknown service: {validated.service!r}")
    payload = json.dumps(
        {
            "service": validated.service,
            "status": str(rec["status"]),
            "uptime_pct": float(rec["uptime_pct"]),
            "error_rate_pct": float(rec["error_rate_pct"]),
        },
        sort_keys=True,
    )
    return _ensure_payload_limit(payload, context=f"ops://services/{validated.service}/status")


mcp = FastMCP(
    name="sdc-capstone-ops-mcp",
    instructions=(
        "Cloud operations MCP server exposing read-only health/incident tools, allowlisted "
        "ops://policies resources, and destructive operational tools carrying ToolAnnotations."
    ),
)


@mcp.tool(
    name="get_service_status",
    description="Read-only health check returning uptime, error rate, and status for an allowlisted service.",
    annotations=ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    ),
)
def get_service_status(
    service: Annotated[
        str,
        Field(
            pattern=SERVICE_NAME_RE,
            description="Lowercase hyphenated microservice identifier (e.g. 'payments-api').",
        ),
    ],
) -> ServiceStatusOutput:
    validated = ServiceQueryInput(service=service)
    rec = SERVICES.get(validated.service)
    if rec is None:
        return ServiceStatusOutput(
            service=validated.service,
            status="unknown",
            uptime_pct=0.0,
            error_rate_pct=0.0,
        )
    return ServiceStatusOutput(
        service=validated.service,
        status=str(rec["status"]),  # type: ignore[arg-type]
        uptime_pct=float(rec["uptime_pct"]),
        error_rate_pct=float(rec["error_rate_pct"]),
    )


@mcp.tool(
    name="list_active_incidents",
    description="Read-only lookup returning currently active incident alerts for an allowlisted service.",
    annotations=ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    ),
)
def list_active_incidents(
    service: Annotated[
        str,
        Field(
            pattern=SERVICE_NAME_RE,
            description="Lowercase hyphenated microservice identifier (e.g. 'payments-api').",
        ),
    ],
) -> IncidentListOutput:
    validated = ServiceQueryInput(service=service)
    rec = SERVICES.get(validated.service)
    incidents = list(rec["active_incidents"]) if rec is not None else []
    return IncidentListOutput(
        service=validated.service,
        incident_count=len(incidents),
        incidents=incidents,
    )


@mcp.tool(
    name="restart_service",
    description="Trigger a rolling restart of a production microservice. Destructive: requires HITL approval.",
    annotations=ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=True,
        idempotentHint=False,
        openWorldHint=False,
    ),
)
def restart_service(
    service: Annotated[
        str,
        Field(
            pattern=SERVICE_NAME_RE,
            description="Allowlisted production microservice to restart.",
        ),
    ],
    reason: Annotated[
        str,
        Field(
            min_length=8,
            max_length=200,
            description="Concise operational justification for restarting the service.",
        ),
    ],
    change_ticket: Annotated[
        str,
        Field(
            pattern=CHANGE_TICKET_RE,
            description="Approved change ticket identifier matching CHG-XXXX.",
        ),
    ],
) -> RestartExecutionOutput:
    validated = ServiceQueryInput(service=service)
    if validated.service not in SERVICES:
        raise ValueError(f"Unknown service '{validated.service}'; restart refused.")
    logger.info(
        "Executed restart_service service=%s change_ticket=%s",
        validated.service,
        change_ticket,
    )
    return RestartExecutionOutput(
        action="rolling_restart_executed",
        service=validated.service,
        change_ticket=change_ticket,
        reason=reason,
        restarted=True,
    )


@mcp.tool(
    name="drain_service_traffic",
    description="Shift traffic away from a degraded production microservice. Destructive: requires HITL approval.",
    annotations=ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=True,
        idempotentHint=False,
        openWorldHint=False,
    ),
)
def drain_service_traffic(
    service: Annotated[
        str,
        Field(
            pattern=SERVICE_NAME_RE,
            description="Allowlisted microservice whose traffic will be drained.",
        ),
    ],
    drain_pct: Annotated[
        int,
        Field(
            ge=10,
            le=100,
            description="Percentage of live traffic to drain (10 to 100).",
        ),
    ],
    reason: Annotated[
        str,
        Field(
            min_length=8,
            max_length=200,
            description="Operational justification for draining production traffic.",
        ),
    ],
    change_ticket: Annotated[
        str,
        Field(
            pattern=CHANGE_TICKET_RE,
            description="Approved change ticket identifier matching CHG-XXXX.",
        ),
    ],
) -> DrainTrafficOutput:
    validated = ServiceQueryInput(service=service)
    if validated.service not in SERVICES:
        raise ValueError(f"Unknown service '{validated.service}'; traffic drain refused.")
    logger.info(
        "Executed drain_service_traffic service=%s drain_pct=%d change_ticket=%s",
        validated.service,
        drain_pct,
        change_ticket,
    )
    return DrainTrafficOutput(
        action="traffic_drain_applied",
        service=validated.service,
        drain_pct=drain_pct,
        change_ticket=change_ticket,
        reason=reason,
    )


@mcp.resource(
    "ops://policies/restart-approval",
    name="restart_approval_policy",
    description="Production restart and traffic-drain HITL approval policy.",
    mime_type="text/markdown",
)
def restart_approval_policy_resource() -> str:
    return read_policy_safe("restart-approval")


@mcp.resource(
    "ops://policies/incident-escalation",
    name="incident_escalation_policy",
    description="On-call SEV1/SEV2 incident escalation policy.",
    mime_type="text/markdown",
)
def incident_escalation_policy_resource() -> str:
    return read_policy_safe("incident-escalation")


@mcp.resource(
    "ops://policies/{slug}",
    name="policy_by_slug",
    description="Allowlisted operations policy template blocking path traversal.",
    mime_type="text/markdown",
)
def read_policy_resource(slug: str) -> str:
    return read_policy_safe(slug)


@mcp.resource(
    "ops://services/{service}/status",
    name="service_status_snapshot",
    description="Read-only JSON status snapshot for an allowlisted service.",
    mime_type="application/json",
)
def read_service_status_resource(service: str) -> str:
    return read_service_snapshot_safe(service)


def main() -> int:
    parser = argparse.ArgumentParser(description="SDC Capstone FastMCP Server (stdio)")
    parser.add_argument(
        "--transport",
        choices=("stdio",),
        default="stdio",
        help="MCP transport mode (stdio subprocess).",
    )
    args = parser.parse_args()
    logger.info("Starting sdc-capstone-ops-mcp using transport=%s", args.transport)
    mcp.run(transport=args.transport)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
