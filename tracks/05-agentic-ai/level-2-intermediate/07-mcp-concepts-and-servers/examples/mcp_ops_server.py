#!/usr/bin/env python3
"""Track 05 / Station 07: Production-Pattern FastMCP Server (`sdc-ops-mcp`).

Implements all three core Model Context Protocol (MCP) primitives on top of the
official `mcp` Python SDK (`FastMCP`) and `Pydantic v2`:
1. Tools with FLAT top-level `Annotated[..., Field(...)]` arguments and `ToolAnnotations`
2. Resources (static allowlisted runbooks + parameterized URI templates with traversal defense)
3. Prompts (user-controlled incident triage workflow template)

Supports both local `stdio` subprocess transport (strictly stderr-only logging so
JSON-RPC frames on stdout are never corrupted) and remote `streamable-http` transport.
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

# CRITICAL for stdio transport: NEVER print or log to stdout (corrupts JSON-RPC frames).
logging.basicConfig(
    stream=sys.stderr,
    level=logging.INFO,
    format="%(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("sdc.ops.mcp")

SERVICE_NAME_RE = r"^[a-z0-9][a-z0-9-]{1,31}$"
APPROVAL_TICKET_RE = r"^CHG-\d{4,6}$"
RUNBOOK_SLUG_RE = re.compile(r"^[a-z0-9-]{3,40}$")
MAX_PAYLOAD_BYTES = 8192

SERVICE_REGISTRY: dict[str, dict[str, object]] = {
    "auth-api": {"uptime_pct": 99.94, "error_rate_pct": 0.08, "status": "healthy"},
    "billing-api": {"uptime_pct": 99.10, "error_rate_pct": 2.40, "status": "degraded"},
    "search-api": {"uptime_pct": 99.82, "error_rate_pct": 0.21, "status": "healthy"},
}

RUNBOOKS: dict[str, str] = {
    "oncall-escalation": (
        "# On-Call Escalation Policy\n"
        "- SEV1: Page primary owner within 15 minutes; open incident bridge.\n"
        "- SEV2: Notify service Slack channel; triage within 60 minutes.\n"
        "- Destructive actions require an approved CHG ticket and ops:restart scope.\n"
    ),
    "sev1-checklist": (
        "# SEV1 Mitigation Checklist\n"
        "1. Verify blast radius via get_service_health and ops://services/{service}/status.\n"
        "2. Confirm explicit human approval (CHG-XXXX) before executing restart_service.\n"
        "3. Capture incident timeline and publish postmortem within 24 hours.\n"
    ),
}


class ServiceQueryInput(BaseModel):
    """Strict Pydantic v2 validator for allowlisted backend service lookups."""

    model_config = ConfigDict(extra="forbid")

    service: str = Field(
        pattern=SERVICE_NAME_RE,
        description="Lowercase hyphenated backend service identifier (e.g., 'billing-api').",
    )


class RestartServiceInput(BaseModel):
    """Strict Pydantic v2 validator for controlled service rolling restarts."""

    model_config = ConfigDict(extra="forbid")

    service: str = Field(
        pattern=SERVICE_NAME_RE,
        description="Allowlisted backend service identifier to restart.",
    )
    reason: str = Field(
        min_length=8,
        max_length=200,
        description="Concise operational justification for restarting the service.",
    )
    approval_ticket: str = Field(
        pattern=APPROVAL_TICKET_RE,
        description="Human-approved change ticket identifier matching CHG-XXXX.",
    )
    dry_run: bool = Field(
        default=True,
        description="When True, validates preconditions without mutating production state.",
    )


class ServiceHealthOutput(BaseModel):
    """Structured read-only health snapshot returned by `get_service_health`."""

    model_config = ConfigDict(extra="forbid")

    service: str
    uptime_pct: float
    error_rate_pct: float
    status: Literal["healthy", "degraded", "unknown"]


class RestartServiceOutput(BaseModel):
    """Structured execution record returned by `restart_service`."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["dry_run_validated", "rolling_restart_scheduled"]
    service: str
    approval_ticket: str
    dry_run: bool
    reason: str


def _ensure_payload_limit(text: str, *, context: str) -> str:
    size = len(text.encode("utf-8"))
    if size > MAX_PAYLOAD_BYTES:
        raise ValueError(
            f"{context} payload size ({size} bytes) exceeds MAX_PAYLOAD_BYTES ({MAX_PAYLOAD_BYTES})."
        )
    return text


def read_runbook_safe(slug: str) -> str:
    """Allowlisted runbook reader blocking path traversal and oversized responses."""
    if ".." in slug or "/" in slug or "\\" in slug or not RUNBOOK_SLUG_RE.fullmatch(slug):
        raise ValueError(f"Blocked invalid or path-traversal runbook slug: {slug!r}")
    body = RUNBOOKS.get(slug)
    if body is None:
        raise ValueError(f"Unknown or unauthorized runbook slug: {slug!r}")
    return _ensure_payload_limit(body, context=f"runbooks://{slug}")


def read_service_status_safe(service: str) -> str:
    """Allowlisted JSON status snapshot reader for `ops://services/{service}/status`."""
    validated = ServiceQueryInput(service=service)
    record = SERVICE_REGISTRY.get(validated.service)
    if record is None:
        raise ValueError(f"Unknown service '{validated.service}' for status resource.")
    payload = json.dumps(
        {
            "service": validated.service,
            "uptime_pct": float(record["uptime_pct"]),
            "error_rate_pct": float(record["error_rate_pct"]),
            "status": str(record["status"]),
        },
        sort_keys=True,
    )
    return _ensure_payload_limit(payload, context=f"ops://services/{validated.service}/status")


mcp = FastMCP(
    name="sdc-ops-mcp",
    instructions=(
        "Read-only health inspection, allowlisted runbooks, and change-controlled operational "
        "tools. Never execute destructive actions without explicit human approval."
    ),
)


@mcp.tool(
    name="get_service_health",
    description=(
        "Read current uptime percentage, error rate, and health status for an allowlisted "
        "backend service."
    ),
    annotations=ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    ),
)
def get_service_health(
    service: Annotated[
        str,
        Field(
            pattern=SERVICE_NAME_RE,
            description="Lowercase hyphenated backend service identifier (e.g., 'billing-api').",
        ),
    ],
) -> ServiceHealthOutput:
    """Typed read-only operational health lookup with flat MCP inputSchema."""
    validated = ServiceQueryInput(service=service)
    record = SERVICE_REGISTRY.get(validated.service)
    if record is None:
        return ServiceHealthOutput(
            service=validated.service,
            uptime_pct=0.0,
            error_rate_pct=0.0,
            status="unknown",
        )
    return ServiceHealthOutput(
        service=validated.service,
        uptime_pct=float(record["uptime_pct"]),
        error_rate_pct=float(record["error_rate_pct"]),
        status=str(record["status"]),  # type: ignore[arg-type]
    )


@mcp.tool(
    name="restart_service",
    description=(
        "Trigger or dry-run a controlled rolling restart of an allowlisted backend service. "
        "Requires an approved CHG ticket and host-side ops:restart authorization."
    ),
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
            description="Allowlisted backend service identifier to restart (e.g., 'billing-api').",
        ),
    ],
    reason: Annotated[
        str,
        Field(
            min_length=8,
            max_length=200,
            description="Concise operational justification for the rolling restart.",
        ),
    ],
    approval_ticket: Annotated[
        str,
        Field(
            pattern=APPROVAL_TICKET_RE,
            description="Human-approved change ticket identifier matching CHG-XXXX.",
        ),
    ],
    dry_run: Annotated[
        bool,
        Field(
            description="When True (default), validates preconditions without mutating production state.",
        ),
    ] = True,
) -> RestartServiceOutput:
    """Controlled destructive tool exposing flat top-level parameters and strict Pydantic checks."""
    validated = RestartServiceInput(
        service=service,
        reason=reason,
        approval_ticket=approval_ticket,
        dry_run=dry_run,
    )
    if validated.service not in SERVICE_REGISTRY:
        raise ValueError(f"Unknown service '{validated.service}'; restart refused.")

    action: Literal["dry_run_validated", "rolling_restart_scheduled"] = (
        "dry_run_validated" if validated.dry_run else "rolling_restart_scheduled"
    )
    logger.info(
        "Action=%s service=%s ticket=%s dry_run=%s",
        action,
        validated.service,
        validated.approval_ticket,
        validated.dry_run,
    )
    return RestartServiceOutput(
        action=action,
        service=validated.service,
        approval_ticket=validated.approval_ticket,
        dry_run=validated.dry_run,
        reason=validated.reason,
    )


@mcp.resource(
    "runbooks://oncall-escalation",
    name="oncall_escalation_runbook",
    description="Read-only on-call SEV1/SEV2 escalation policy.",
    mime_type="text/markdown",
)
def oncall_escalation_resource() -> str:
    """Static discoverable MCP resource exposed via `resources/list`."""
    return read_runbook_safe("oncall-escalation")


@mcp.resource(
    "runbooks://sev1-checklist",
    name="sev1_checklist_runbook",
    description="Read-only SEV1 incident mitigation checklist.",
    mime_type="text/markdown",
)
def sev1_checklist_resource() -> str:
    """Static discoverable MCP resource exposed via `resources/list`."""
    return read_runbook_safe("sev1-checklist")


@mcp.resource(
    "runbooks://{slug}",
    name="runbook_by_slug",
    description="Allowlisted operational runbook template by validated slug.",
    mime_type="text/markdown",
)
def read_runbook_resource(slug: str) -> str:
    """Parameterized resource template blocking traversal outside allowlisted slugs."""
    return read_runbook_safe(slug)


@mcp.resource(
    "ops://services/{service}/status",
    name="service_status_snapshot",
    description="Read-only JSON health snapshot for an allowlisted backend service.",
    mime_type="application/json",
)
def read_service_status_resource(service: str) -> str:
    """Parameterized JSON status resource for allowlisted backend services."""
    return read_service_status_safe(service)


@mcp.prompt(
    name="triage_sev1_incident",
    description="Structured SEV1 incident triage workflow template for an allowlisted service.",
)
def triage_sev1_incident(service: str) -> str:
    """Third core MCP primitive: user-controlled reusable incident workflow prompt."""
    validated = ServiceQueryInput(service=service)
    return (
        f"You are triaging a SEV1 incident for service '{validated.service}'.\n"
        "1. Read runbooks://oncall-escalation and runbooks://sev1-checklist.\n"
        f"2. Inspect ops://services/{validated.service}/status and call "
        f"get_service_health(service='{validated.service}').\n"
        "3. Do NOT execute restart_service without an approved CHG-XXXX ticket and explicit "
        "human confirmation (prefer dry_run=True first)."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="SDC Operations FastMCP Server (stdio / streamable-http)")
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="MCP transport mode (stdio for local subprocess; streamable-http for remote deployment).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host for streamable-http mode (defaults to loopback 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Bind port for streamable-http mode (default: 8000).",
    )
    args = parser.parse_args()

    if args.transport == "streamable-http":
        mcp.settings.host = args.host
        mcp.settings.port = args.port
        logger.info(
            "Starting sdc-ops-mcp using transport=streamable-http on %s:%s%s",
            args.host,
            args.port,
            mcp.settings.streamable_http_path,
        )
    else:
        logger.info("Starting sdc-ops-mcp using transport=stdio")

    mcp.run(transport=args.transport)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
