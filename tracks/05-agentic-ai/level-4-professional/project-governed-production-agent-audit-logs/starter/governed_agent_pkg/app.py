"""Level 4 Capstone: FastAPI Lifespan Service for the Governed Production Agent."""

from __future__ import annotations

import asyncio
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .agent import GovernedProductionAgent
from .hitl_killswitch import KillSwitchMode


class RunAgentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    acting_human_id: str = Field(min_length=2, max_length=80)
    user_message: str = Field(min_length=2, max_length=2000)
    untrusted_external_note: str | None = Field(default=None, max_length=2000)
    vcr_turn_key: str = Field(default="lookup_account_ar", min_length=2, max_length=80)


class ApprovalDecisionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    approver_id: str = Field(min_length=2, max_length=80)
    decision: Literal["APPROVE", "REJECT"]
    note: str = Field(default="", max_length=240)
    override_amount_sar: float | None = Field(default=None, ge=0.0)


class KillSwitchPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: KillSwitchMode
    operator_id: str = Field(min_length=2, max_length=80)
    reason: str = Field(min_length=4, max_length=240)


def create_app(
    *,
    state_dir: Path | None = None,
    mode: Literal["VCR", "LIVE_API"] = "VCR",
    clock: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    hitl_ttl_seconds: float = 300.0,
    max_concurrent_llm: int = 4,
    circuit_failure_threshold: int = 2,
    circuit_recovery_s: float = 30.0,
) -> FastAPI:
    resolved_dir = state_dir or Path(tempfile.mkdtemp(prefix="sdc_p4_governed_"))
    agent = GovernedProductionAgent(
        state_dir=resolved_dir,
        mode=mode,
        clock=clock,
        sleep_fn=sleep_fn,
        hitl_ttl_seconds=hitl_ttl_seconds,
        max_concurrent_llm=max_concurrent_llm,
        circuit_failure_threshold=circuit_failure_threshold,
        circuit_recovery_s=circuit_recovery_s,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await agent.startup()
        yield

    app = FastAPI(
        title="SDC Governed Production Agent Service (L4 Capstone)",
        version="2.0.0",
        lifespan=lifespan,
    )
    app.state.agent = agent

    @app.get("/health")
    async def health() -> dict[str, Any]:
        ks = agent.store.get_kill_switch()
        return {
            "status": "ok",
            "mode": agent.provider.mode,
            "kill_switch_mode": ks["mode"],
            "circuit_state": agent.llm_breaker.state,
        }

    @app.get("/ready")
    async def ready() -> dict[str, Any]:
        if not agent.ready:
            raise HTTPException(status_code=503, detail="Agent MCP capabilities not initialized")
        return {
            "ready": True,
            "manifest_sha256": agent.manifest_digest,
            "tools": sorted(agent.tools_manifest.keys()),
        }

    @app.post("/v1/agent/run")
    async def run_agent(payload: RunAgentRequest) -> dict[str, Any]:
        return await agent.run_request(
            acting_human_id=payload.acting_human_id,
            user_message=payload.user_message,
            untrusted_external_note=payload.untrusted_external_note,
            vcr_turn_key=payload.vcr_turn_key,
        )

    @app.post("/v1/approvals/{approval_id}/decision")
    async def decide_approval(approval_id: str, payload: ApprovalDecisionPayload) -> dict[str, Any]:
        try:
            return await agent.decide_approval(
                approval_id,
                approver_id=payload.approver_id,
                decision=payload.decision,
                note=payload.note,
                override_amount_sar=payload.override_amount_sar,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except TimeoutError as exc:
            raise HTTPException(status_code=410, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/v1/ops/kill-switch")
    async def set_kill_switch(payload: KillSwitchPayload) -> dict[str, Any]:
        updated = agent.store.set_kill_switch(
            payload.mode,
            operator_id=payload.operator_id,
            reason=payload.reason,
        )
        agent.audit.append(
            acting_human_id=payload.operator_id,
            delegating_agent_id=agent.AGENT_ID,
            tool_name="kill_switch",
            outcome=f"KILL_SWITCH_{payload.mode}",
            summary=payload.reason,
            trace_id="0" * 32,
        )
        return updated

    @app.get("/v1/ops/audit/verify")
    async def verify_audit() -> dict[str, Any]:
        ok, err, count = agent.audit.verify()
        return {
            "verified": ok,
            "error": err,
            "entries": count,
            "active_key_id": agent.audit.active_key_id,
        }

    return app
