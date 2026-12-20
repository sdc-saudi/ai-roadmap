#!/usr/bin/env python3
"""Track 05 / Station 20: Real FastMCP Operations Tool Server (`sdc-e2e-ops-mcp`).

Runs over official `mcp` SDK `stdio` subprocess transport with:
- Flat top-level `Annotated[..., Field(...)]` tool schemas (no nested `params` wrapper)
- Explicit `ToolAnnotations` distinguishing read-only vs `destructiveHint=True` actions
- Static policy resource (`ops://policies/refunds`)
- Strictly stderr-only logging (never pollutes JSON-RPC frames on stdout)
"""

from __future__ import annotations

import json
import logging
import sys
from typing import Annotated

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field

# CRITICAL: Never write logs to stdout under stdio MCP transport.
logging.basicConfig(
    stream=sys.stderr,
    level=logging.INFO,
    format="%(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("sdc.t05.s20.mcp")

ORDER_DB: dict[str, dict[str, object]] = {
    "ORD-9001": {
        "order_id": "ORD-9001",
        "customer_tier": "gold",
        "amount_sar": 450.0,
        "status": "delivered",
        "days_since_delivery": 4,
    },
    "ORD-9002": {
        "order_id": "ORD-9002",
        "customer_tier": "standard",
        "amount_sar": 1200.0,
        "status": "delivered",
        "days_since_delivery": 22,
    },
}

REFUND_POLICY_TEXT = (
    "SDC Bilingual Operations Refund Policy (v2026.4)\n"
    "1. Orders within 14 days of delivery are eligible for full refund.\n"
    "2. Any refund above 250 SAR is marked destructiveHint=True and requires HITL approval.\n"
    "3. Never include raw customer national IDs, IBANs, phone numbers, or API keys in telemetry.\n"
)


class OrderLookupInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(pattern=r"^ORD-\d{4,6}$")


class RefundIssueInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(pattern=r"^ORD-\d{4,6}$")
    amount_sar: float = Field(gt=0.0, le=10_000.0)
    reason: str = Field(min_length=4, max_length=240)
    approval_id: str = Field(pattern=r"^APR-[A-Z0-9-]{4,32}$")


mcp = FastMCP("sdc-e2e-ops-mcp")


@mcp.resource("ops://policies/refunds")
def get_refund_policy() -> str:
    """Return canonical bilingual refund policy rules."""
    logger.info("Serving resource ops://policies/refunds")
    return REFUND_POLICY_TEXT


@mcp.tool(
    annotations=ToolAnnotations(
        title="Get Order Status",
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    )
)
def get_order_status(
    order_id: Annotated[str, Field(pattern=r"^ORD-\d{4,6}$", description="Order ID such as ORD-9001")],
) -> str:
    """Read-only lookup of order status, amount, and delivery age."""
    validated = OrderLookupInput(order_id=order_id)
    logger.info("Executing read-only get_order_status for %s", validated.order_id)
    record = ORDER_DB.get(validated.order_id)
    if record is None:
        return json.dumps({"found": False, "order_id": validated.order_id})
    return json.dumps({"found": True, **record}, sort_keys=True)


@mcp.tool(
    annotations=ToolAnnotations(
        title="Issue Customer Refund",
        readOnlyHint=False,
        destructiveHint=True,
        idempotentHint=False,
        openWorldHint=False,
    )
)
def issue_customer_refund(
    order_id: Annotated[str, Field(pattern=r"^ORD-\d{4,6}$", description="Order ID to refund")],
    amount_sar: Annotated[float, Field(gt=0.0, le=10_000.0, description="Refund amount in SAR")],
    reason: Annotated[str, Field(min_length=4, max_length=240, description="Audited refund justification")],
    approval_id: Annotated[str, Field(pattern=r"^APR-[A-Z0-9-]{4,32}$", description="HITL approval identifier")],
) -> str:
    """High-impact financial refund tool guarded by HITL approval in the host agent."""
    validated = RefundIssueInput(
        order_id=order_id,
        amount_sar=amount_sar,
        reason=reason,
        approval_id=approval_id,
    )
    logger.info(
        "Executing destructive issue_customer_refund for %s amount=%.2f approval=%s",
        validated.order_id,
        validated.amount_sar,
        validated.approval_id,
    )
    order = ORDER_DB.get(validated.order_id)
    if order is None:
        return json.dumps({"refunded": False, "error": "ORDER_NOT_FOUND", "order_id": validated.order_id})
    return json.dumps(
        {
            "refunded": True,
            "order_id": validated.order_id,
            "amount_sar": validated.amount_sar,
            "approval_id": validated.approval_id,
            "reason": validated.reason,
        },
        sort_keys=True,
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
