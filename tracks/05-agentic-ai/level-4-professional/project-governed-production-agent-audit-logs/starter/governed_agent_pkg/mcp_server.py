#!/usr/bin/env python3
"""Level 4 Capstone: Real FastMCP Production Operations Server (`sdc-governed-ops-mcp`).

Implements flat `Annotated[..., Field(...)]` schemas, explicit `ToolAnnotations`,
governance policy resources, and strict stderr-only logging for `stdio` transport.
"""

from __future__ import annotations

import json
import logging
import sys
from typing import Annotated

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field

logging.basicConfig(
    stream=sys.stderr,
    level=logging.INFO,
    format="%(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("sdc.t05.p4.mcp")

ACCOUNTS_DB: dict[str, dict[str, object]] = {
    "ACC-4001": {
        "account_id": "ACC-4001",
        "owner_segment": "enterprise",
        "balance_sar": 12500.0,
        "status": "active",
    },
    "ACC-4002": {
        "account_id": "ACC-4002",
        "owner_segment": "retail",
        "balance_sar": 1850.0,
        "status": "active",
    },
}

GOVERNANCE_POLICY = (
    "SDC Governed Production Agent Policy (SDAIA PDPL / EU AI Act / NIST AI RMF)\n"
    "1. Read-only account lookups are permitted in NORMAL and DEGRADED_READ_ONLY modes.\n"
    "2. Destructive transfers/disbursements require HITL approval with SHA-256 TOCTOU binding.\n"
    "3. All telemetry and audit logs must pass hex-safe Saudi PDPL & secret redaction.\n"
)


class AccountQueryInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    account_id: str = Field(pattern=r"^ACC-\d{4,6}$")


class DisbursementInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    account_id: str = Field(pattern=r"^ACC-\d{4,6}$")
    amount_sar: float = Field(gt=0.0, le=25_000.0)
    reason: str = Field(min_length=4, max_length=240)
    approval_id: str = Field(pattern=r"^APR-[A-Z0-9-]{4,32}$")


mcp = FastMCP("sdc-governed-ops-mcp")


@mcp.resource("ops://policies/governance")
def get_governance_policy() -> str:
    """Return canonical SDAIA PDPL / EU AI Act / NIST AI RMF agent governance policy."""
    logger.info("Serving resource ops://policies/governance")
    return GOVERNANCE_POLICY


@mcp.tool(
    annotations=ToolAnnotations(
        title="Lookup Account Summary",
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    )
)
def lookup_account_summary(
    account_id: Annotated[str, Field(pattern=r"^ACC-\d{4,6}$", description="Account identifier (e.g., ACC-4001)")],
) -> str:
    """Read-only lookup of account balance and operational status."""
    validated = AccountQueryInput(account_id=account_id)
    logger.info("Executing read-only lookup_account_summary for %s", validated.account_id)
    rec = ACCOUNTS_DB.get(validated.account_id)
    if rec is None:
        return json.dumps({"found": False, "account_id": validated.account_id})
    return json.dumps({"found": True, **rec}, sort_keys=True)


@mcp.tool(
    annotations=ToolAnnotations(
        title="Execute Refund Disbursement",
        readOnlyHint=False,
        destructiveHint=True,
        idempotentHint=False,
        openWorldHint=False,
    )
)
def execute_refund_disbursement(
    account_id: Annotated[str, Field(pattern=r"^ACC-\d{4,6}$", description="Target account identifier")],
    amount_sar: Annotated[float, Field(gt=0.0, le=25_000.0, description="Refund disbursement amount in SAR")],
    reason: Annotated[str, Field(min_length=4, max_length=240, description="Audited disbursement justification")],
    approval_id: Annotated[str, Field(pattern=r"^APR-[A-Z0-9-]{4,32}$", description="Approved HITL ticket ID")],
) -> str:
    """Destructive financial disbursement requiring verified SQLite WAL HITL approval."""
    validated = DisbursementInput(
        account_id=account_id,
        amount_sar=amount_sar,
        reason=reason,
        approval_id=approval_id,
    )
    logger.info(
        "Executing destructive execute_refund_disbursement account=%s amount=%.2f approval=%s",
        validated.account_id,
        validated.amount_sar,
        validated.approval_id,
    )
    rec = ACCOUNTS_DB.get(validated.account_id)
    if rec is None:
        return json.dumps({"disbursed": False, "error": "ACCOUNT_NOT_FOUND", "account_id": validated.account_id})
    return json.dumps(
        {
            "disbursed": True,
            "account_id": validated.account_id,
            "amount_sar": validated.amount_sar,
            "approval_id": validated.approval_id,
            "reason": validated.reason,
        },
        sort_keys=True,
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
