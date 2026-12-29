"""Level 4 Capstone: Governed Production Agent Orchestrator uniting MCP, Security, Resilience, HITL & Audit."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Literal
from collections.abc import Awaitable, Callable

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .audit_telemetry import GovernedTelemetry, SignedGovernedAuditLedger
from .hitl_killswitch import DurableGovernanceStore
from .provider import DualModeGovernedProvider
from .resilience import (
    CircuitBreaker,
    DependencyBulkhead,
    execute_with_resilience,
)
from .security import (
    SecurityViolationError,
    TaintedValue,
    WorkspaceJail,
    assert_clean_control_flow,
    compute_mcp_manifest_digest,
    spotlight_untrusted_text,
    validate_outbound_url_ssrf,
    verify_mcp_manifest_pin,
)

MCP_SERVER_SCRIPT = Path(__file__).resolve().parent / "mcp_server.py"
DEFAULT_PINNED_MANIFEST_PATH = (
    Path(__file__).resolve().parent.parent / "fixtures" / "pinned_manifest.json"
)


class GovernedMCPClient:
    """Connects to real `FastMCP` `stdio` server and exposes tools/resources/manifest."""

    def __init__(self, server_script: Path = MCP_SERVER_SCRIPT) -> None:
        self.server_script = server_script.resolve()

    def _params(self) -> StdioServerParameters:
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        return StdioServerParameters(
            command=sys.executable,
            args=[str(self.server_script)],
            env=env,
        )

    async def discover(self) -> tuple[dict[str, Any], str]:
        async with (
            stdio_client(self._params()) as (read_stream, write_stream),
            ClientSession(read_stream, write_stream) as session,
        ):
            await session.initialize()
            tools_resp = await session.list_tools()
            res_resp = await session.read_resource("ops://policies/governance")
            policy = ""
            if res_resp.contents:
                policy = getattr(res_resp.contents[0], "text", "") or ""
            manifest: dict[str, Any] = {}
            for tool in sorted(tools_resp.tools, key=lambda t: t.name):
                ann = tool.annotations
                manifest[tool.name] = {
                    "description": tool.description or "",
                    "input_schema": tool.inputSchema,
                    "read_only": bool(ann.readOnlyHint) if ann else False,
                    "destructive": bool(ann.destructiveHint) if ann else False,
                }
            return manifest, policy

    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        async with (
            stdio_client(self._params()) as (read_stream, write_stream),
            ClientSession(read_stream, write_stream) as session,
        ):
            await session.initialize()
            res = await session.call_tool(tool_name, arguments=arguments)
            raw = res.content[0].text if res.content else "{}"
            return json.loads(raw)


class GovernedProductionAgent:
    """End-to-end governed agent combining MCP pinning, taint/SSRF/jail, resilience, HITL, Kill-Switch, OTel & HMAC audit."""

    AGENT_ID = "sdc-governed-production-agent-l4"

    def __init__(
        self,
        *,
        state_dir: Path,
        mode: Literal["VCR", "LIVE_API"] = "VCR",
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], Awaitable[Any]] = asyncio.sleep,
        pinned_manifest_path: Path = DEFAULT_PINNED_MANIFEST_PATH,
        hitl_ttl_seconds: float = 300.0,
        max_concurrent_llm: int = 4,
        circuit_failure_threshold: int = 2,
        circuit_recovery_s: float = 30.0,
        allowed_outbound_hosts: set[str] | None = None,
        dns_resolver: Callable[[str], list[str]] | None = None,
    ) -> None:
        self.state_dir = state_dir
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.clock = clock
        self.sleep_fn = sleep_fn
        self.pinned_manifest_path = pinned_manifest_path
        self.allowed_outbound_hosts = allowed_outbound_hosts or {"api.sdc.sa"}
        self.dns_resolver = dns_resolver

        self.mcp_client = GovernedMCPClient()
        self.provider = DualModeGovernedProvider(mode=mode)
        self.store = DurableGovernanceStore(
            state_dir / "governance.sqlite3",
            clock=clock,
            hitl_ttl_seconds=hitl_ttl_seconds,
        )
        self.audit = SignedGovernedAuditLedger(
            state_dir / "governed_audit.jsonl",
            clock=clock,
        )
        self.telemetry = GovernedTelemetry()
        self.workspace_jail = WorkspaceJail(state_dir / "jailed_workspace")
        self.llm_breaker = CircuitBreaker(
            "llm-provider",
            failure_threshold=circuit_failure_threshold,
            recovery_timeout_s=circuit_recovery_s,
            clock=clock,
        )
        self.llm_bulkhead = DependencyBulkhead("llm-provider", max_concurrent=max_concurrent_llm)

        self.tools_manifest: dict[str, Any] = {}
        self.policy_text: str = ""
        self.manifest_digest: str = ""
        self.ready: bool = False

    async def startup(self, *, verify_pin: bool = True) -> dict[str, Any]:
        manifest, policy = await self.mcp_client.discover()
        if verify_pin and self.pinned_manifest_path.is_file():
            pinned_data = json.loads(self.pinned_manifest_path.read_text(encoding="utf-8"))
            self.manifest_digest = verify_mcp_manifest_pin(manifest, pinned_data["manifest_sha256"])
        else:
            self.manifest_digest = compute_mcp_manifest_digest(manifest)
        self.tools_manifest = manifest
        self.policy_text = policy
        self.ready = True
        return {"manifest_sha256": self.manifest_digest, "tools": sorted(manifest.keys())}

    async def run_request(
        self,
        *,
        acting_human_id: str,
        user_message: str,
        untrusted_external_note: str | None = None,
        vcr_turn_key: str = "lookup_account_ar",
    ) -> dict[str, Any]:
        if not self.ready:
            await self.startup()

        with self.telemetry.tracer.start_as_current_span("governed.agent.run") as root_span:
            trace_id = f"{root_span.get_span_context().trace_id:032x}"
            root_span.set_attribute("gen_ai.operation.name", "invoke_agent")
            root_span.set_attribute("gen_ai.agent.name", self.AGENT_ID)
            root_span.set_attribute("enduser.id", acting_human_id)
            root_span.set_attribute("app.user_message", user_message)

            # Kill-Switch pre-check for FULL_HALT before spending any LLM tokens
            ks_state = self.store.get_kill_switch()
            if ks_state["mode"] == "FULL_HALT":
                self.audit.append(
                    acting_human_id=acting_human_id,
                    delegating_agent_id=self.AGENT_ID,
                    tool_name="kill_switch",
                    outcome="KILL_SWITCH_FULL_HALT",
                    summary=f"Halted request during FULL_HALT: {ks_state['reason']}",
                    trace_id=trace_id,
                )
                return {
                    "status": "BLOCKED",
                    "code": "KILL_SWITCH_FULL_HALT",
                    "trace_id": trace_id,
                    "kill_switch_mode": "FULL_HALT",
                }

            tainted_note: TaintedValue | None = None
            prompt_user = user_message
            if untrusted_external_note:
                tainted_note = TaintedValue(
                    value=untrusted_external_note,
                    provenance="UNTRUSTED_EXTERNAL",
                    source="external_ticket_attachment",
                )
                spotlighted, _nonce = spotlight_untrusted_text(untrusted_external_note)
                prompt_user = f"{user_message}\n\nExternal data (read-only):\n{spotlighted}"

            # Resilient LLM planning protected by Bulkhead + CircuitBreaker + tenacity retry
            with self.telemetry.tracer.start_as_current_span("gen_ai.plan") as plan_span:
                plan_span.set_attribute("gen_ai.system", "openai")
                plan_span.set_attribute("gen_ai.request.model", self.provider.model)

                async def _call_llm() -> tuple[Any, dict[str, Any]]:
                    return await self.provider.generate_plan(
                        system_prompt=self.policy_text,
                        user_prompt=prompt_user,
                        vcr_turn_key=vcr_turn_key,
                    )

                try:
                    (plan, usage), _used_fb = await execute_with_resilience(
                        breaker=self.llm_breaker,
                        bulkhead=self.llm_bulkhead,
                        operation=_call_llm,
                        max_attempts=2,
                        sleep_fn=self.sleep_fn,
                    )
                except Exception as exc:
                    err_code = getattr(exc, "code", "UPSTREAM_UNAVAILABLE")
                    self.audit.append(
                        acting_human_id=acting_human_id,
                        delegating_agent_id=self.AGENT_ID,
                        tool_name="llm_planner",
                        outcome=err_code,
                        summary=str(exc),
                        trace_id=trace_id,
                    )
                    return {
                        "status": "DEGRADED",
                        "code": err_code,
                        "circuit_state": self.llm_breaker.state,
                        "trace_id": trace_id,
                    }

                plan_span.set_attribute("gen_ai.usage.input_tokens", int(usage.get("input_tokens", 0)))
                plan_span.set_attribute("gen_ai.usage.output_tokens", int(usage.get("output_tokens", 0)))

            tool_meta = self.tools_manifest.get(plan.tool_name)
            if tool_meta is None:
                return {"status": "BLOCKED", "code": "UNKNOWN_MCP_TOOL", "trace_id": trace_id}
            is_destructive = bool(tool_meta["destructive"])

            # 1. Taint & Indirect Prompt Injection Gate
            try:
                assert_clean_control_flow(
                    untrusted_note=tainted_note,
                    is_destructive_tool=is_destructive,
                )
                # 2. SSRF DNS/IP Pinning Gate (if plan requests external URL)
                if plan.external_url:
                    validate_outbound_url_ssrf(
                        plan.external_url,
                        allowed_hosts=self.allowed_outbound_hosts,
                        dns_resolver=self.dns_resolver,
                    )
                # 3. Canonical Workspace Jail Gate (if plan requests local file access)
                if plan.workspace_path:
                    self.workspace_jail.resolve_safe(plan.workspace_path)
            except SecurityViolationError as exc:
                self.audit.append(
                    acting_human_id=acting_human_id,
                    delegating_agent_id=self.AGENT_ID,
                    tool_name=plan.tool_name,
                    outcome=exc.code,
                    summary=exc.message,
                    trace_id=trace_id,
                )
                return {
                    "status": "BLOCKED",
                    "code": exc.code,
                    "detail": exc.message,
                    "trace_id": trace_id,
                }

            # 4. Dynamic Kill-Switch check (DEGRADED_READ_ONLY allows safe reads, blocks writes)
            allowed_by_ks, ks_code = self.store.check_kill_switch_allows(is_destructive=is_destructive)
            if not allowed_by_ks:
                self.audit.append(
                    acting_human_id=acting_human_id,
                    delegating_agent_id=self.AGENT_ID,
                    tool_name=plan.tool_name,
                    outcome=ks_code,
                    summary=f"Blocked destructive tool {plan.tool_name} under {ks_code}",
                    trace_id=trace_id,
                )
                return {
                    "status": "BLOCKED",
                    "code": ks_code,
                    "trace_id": trace_id,
                }

            # 5. Durable SQLite WAL HITL Gate for destructive tools
            if is_destructive:
                tool_args = {
                    "account_id": plan.account_id,
                    "amount_sar": plan.amount_sar,
                    "reason": plan.reason,
                }
                pending = self.store.create_approval(
                    acting_human_id=acting_human_id,
                    tool_name=plan.tool_name,
                    args=tool_args,
                )
                self.audit.append(
                    acting_human_id=acting_human_id,
                    delegating_agent_id=self.AGENT_ID,
                    tool_name=plan.tool_name,
                    outcome="HITL_PENDING",
                    summary=f"Paused {plan.tool_name} for {plan.account_id} ({plan.amount_sar} SAR)",
                    trace_id=trace_id,
                )
                return {
                    "status": "PENDING_APPROVAL",
                    "approval_id": pending["approval_id"],
                    "args_sha256": pending["args_sha256"],
                    "tool_name": plan.tool_name,
                    "assistant_reply": plan.assistant_reply,
                    "trace_id": trace_id,
                    "usage": usage,
                }

            # 6. Execute safe read-only FastMCP tool over real stdio
            with self.telemetry.tracer.start_as_current_span("mcp.tool_call") as tool_span:
                tool_span.set_attribute("gen_ai.operation.name", "execute_tool")
                tool_span.set_attribute("gen_ai.tool.name", plan.tool_name)
                tool_result = await self.mcp_client.call_tool(
                    plan.tool_name, {"account_id": plan.account_id}
                )

            self.audit.append(
                acting_human_id=acting_human_id,
                delegating_agent_id=self.AGENT_ID,
                tool_name=plan.tool_name,
                outcome="EXECUTED",
                summary=f"Read {plan.account_id} message={user_message}",
                trace_id=trace_id,
            )
            return {
                "status": "COMPLETED",
                "tool_name": plan.tool_name,
                "tool_result": tool_result,
                "assistant_reply": plan.assistant_reply,
                "trace_id": trace_id,
                "usage": usage,
            }

    async def decide_approval(
        self,
        approval_id: str,
        *,
        approver_id: str,
        decision: Literal["APPROVE", "REJECT"],
        note: str = "",
        override_amount_sar: float | None = None,
    ) -> dict[str, Any]:
        rec = self.store.get_approval(approval_id)
        if rec is None:
            raise KeyError(f"Unknown approval_id: {approval_id}")

        # Respect Kill-Switch even when approving an already queued destructive tool
        if decision == "APPROVE":
            allowed_by_ks, ks_code = self.store.check_kill_switch_allows(is_destructive=True)
            if not allowed_by_ks:
                raise PermissionError(ks_code)

        expected_args = json.loads(rec["args_json"])
        if override_amount_sar is not None:
            expected_args = {**expected_args, "amount_sar": override_amount_sar}

        with self.telemetry.tracer.start_as_current_span("hitl.decision") as span:
            trace_id = f"{span.get_span_context().trace_id:032x}"
            span.set_attribute("gen_ai.operation.name", "human_approval")
            span.set_attribute("hitl.approval_id", approval_id)

            resolved = self.store.resolve_approval(
                approval_id,
                approver_id=approver_id,
                decision=decision,
                note=note,
                expected_args=expected_args,
            )
            if resolved["status"] == "REJECTED":
                self.audit.append(
                    acting_human_id=approver_id,
                    delegating_agent_id=self.AGENT_ID,
                    tool_name=resolved["tool_name"],
                    outcome="HITL_REJECTED",
                    summary=f"Rejected {approval_id}: {note}",
                    trace_id=trace_id,
                )
                return {"status": "REJECTED", "approval_id": approval_id, "trace_id": trace_id}

            args = json.loads(resolved["args_json"])
            with self.telemetry.tracer.start_as_current_span("mcp.tool_call") as tool_span:
                tool_span.set_attribute("gen_ai.operation.name", "execute_tool")
                tool_span.set_attribute("gen_ai.tool.name", resolved["tool_name"])
                tool_result = await self.mcp_client.call_tool(
                    resolved["tool_name"], {**args, "approval_id": approval_id}
                )

            self.audit.append(
                acting_human_id=approver_id,
                delegating_agent_id=self.AGENT_ID,
                tool_name=resolved["tool_name"],
                outcome="HITL_APPROVED_EXECUTED",
                summary=f"Approved & executed {resolved['tool_name']} for {args['account_id']}",
                trace_id=trace_id,
            )
            return {
                "status": "EXECUTED",
                "approval_id": approval_id,
                "tool_result": tool_result,
                "trace_id": trace_id,
            }
