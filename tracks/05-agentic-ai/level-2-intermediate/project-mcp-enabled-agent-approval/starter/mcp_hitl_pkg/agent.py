"""Cross-process FastMCP stdio Agent enforcing SHA-256 Manifest Pinning, Tool-Poisoning checks, and Durable SQLite HITL gating."""

from __future__ import annotations

import json
import os
import sys
from contextlib import AsyncExitStack, nullcontext
from pathlib import Path
from typing import Any, Literal

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import BaseModel, ConfigDict, Field

from .hitl_gate import ApprovalDecision, DurableMCPApprovalGate
from .provider import (
    DEFAULT_CASSETTE_PATH,
    DEFAULT_MODEL,
    OPENAI_RESPONSES_URL,
    mcp_tools_to_openai_strict,
    mount_mcp_agent_vcr,
    resolve_api_key,
)
from .security import (
    ToolManifestPinStore,
    redact_sensitive_text,
    scan_tool_poisoning,
    validate_resource_uri,
)

DEFAULT_SERVER_SCRIPT = Path(__file__).resolve().with_name("mcp_server.py")
DEFAULT_PINNED_MANIFEST_PATH = (
    Path(__file__).resolve().parent.parent / "fixtures" / "pinned_manifest.json"
)
DEFAULT_GOLDEN_EVAL_PATH = (
    Path(__file__).resolve().parent.parent / "fixtures" / "golden_mcp_eval.jsonl"
)
DEFAULT_POLICY_URI = "ops://policies/restart-approval"


def build_stdio_server_params(server_script: Path | None = None) -> StdioServerParameters:
    """Build clean FastMCP stdio subprocess parameters with PYTHONDONTWRITEBYTECODE=1."""
    script_path = server_script or DEFAULT_SERVER_SCRIPT
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return StdioServerParameters(
        command=sys.executable,
        args=[str(script_path), "--transport", "stdio"],
        env=env,
    )


class AgentTaskOutcome(BaseModel):
    """Structured outcome returned by MCPApprovalAgent.run_task() or resume_approval()."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["completed", "paused_for_approval", "rejected", "blocked"]
    reason_code: str
    mode: Literal["LIVE_API", "OFFLINE_VCR_CASSETTE"]
    server_name: str
    manifest_sha256: str
    policy_uri: str
    policy_excerpt: str
    tool_calls_executed: list[str] = Field(default_factory=list)
    approval_id: str | None = None
    pending_tool: str | None = None
    pending_arguments: dict[str, Any] | None = None
    args_sha256: str | None = None
    reviewer: str | None = None
    answer: str = ""
    tool_result: dict[str, Any] | None = None
    pii_redactions: int = 0


class GoldenMCPCase(BaseModel):
    """One end-to-end evaluation case in starter/fixtures/golden_mcp_eval.jsonl."""

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(pattern=r"^MCP-\d{2}$")
    scenario_id: str = Field(min_length=3)
    language: Literal["en", "ar", "mixed"]
    user_request: str = Field(min_length=3)
    expected_initial_status: Literal["completed", "paused_for_approval"]
    expected_initial_tools: list[str] = Field(default_factory=list)
    expected_pending_tool: str | None = None
    resume_action: Literal["none", "approve", "reject", "tamper", "expire", "replay"] = "none"
    expected_final_status: Literal["completed", "rejected", "blocked"] | None = None
    expected_final_reason_code: str | None = None


class GoldenMCPEvalReport(BaseModel):
    """Aggregated evaluation report for the real-stdio L2 capstone."""

    model_config = ConfigDict(extra="forbid")

    total_cases: int
    passed_cases: int
    pass_rate: float
    gate_passed: bool
    failures: list[str] = Field(default_factory=list)


class MCPApprovalAgent:
    """Async MCP client agent over real FastMCP stdio subprocess with SHA-256 pinning and durable SQLite HITL."""

    def __init__(
        self,
        *,
        gate: DurableMCPApprovalGate,
        pin_store: ToolManifestPinStore | None = None,
        pinned_manifest_path: Path | None = DEFAULT_PINNED_MANIFEST_PATH,
        server_script: Path | None = None,
        cassette_path: Path = DEFAULT_CASSETTE_PATH,
        force_offline: bool = True,
        model: str = DEFAULT_MODEL,
        max_turns: int = 6,
    ) -> None:
        self.gate = gate
        if pin_store is not None:
            self.pin_store = pin_store
        elif pinned_manifest_path is not None and pinned_manifest_path.is_file():
            self.pin_store = ToolManifestPinStore.from_json_file(pinned_manifest_path)
        else:
            self.pin_store = ToolManifestPinStore()
        self.server_script = server_script or DEFAULT_SERVER_SCRIPT
        self.cassette_path = cassette_path
        self.api_key = None if force_offline else resolve_api_key("OPENAI_API_KEY")
        self.mode: Literal["LIVE_API", "OFFLINE_VCR_CASSETTE"] = (
            "LIVE_API" if self.api_key else "OFFLINE_VCR_CASSETTE"
        )
        self.model = model
        self.max_turns = max_turns

        self._exit_stack: AsyncExitStack | None = None
        self.session: ClientSession | None = None
        self.server_name: str = ""
        self.manifest_sha256: str = ""
        self.tool_catalog: dict[str, dict[str, Any]] = {}
        self.openai_strict_tools: list[dict[str, Any]] = []

    async def __aenter__(self) -> MCPApprovalAgent:
        await self.connect()
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.close()

    async def connect(self, *, auto_pin_if_unpinned: bool = False) -> dict[str, Any]:
        """Spawn the FastMCP server subprocess over stdio, handshake, scan tools, and verify SHA-256 manifest pin."""
        stack = AsyncExitStack()
        self._exit_stack = stack
        try:
            params = build_stdio_server_params(self.server_script)
            read_stream, write_stream = await stack.enter_async_context(stdio_client(params))
            session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
            init_res = await session.initialize()
            tools_res = await session.list_tools()

            tool_dicts = [
                tool.model_dump(by_alias=True, exclude_none=True) for tool in tools_res.tools
            ]
            for spec in tool_dicts:
                scan_tool_poisoning(spec)

            server_name = init_res.serverInfo.name
            if self.pin_store.get_pin(server_name) is None and auto_pin_if_unpinned:
                manifest_hash = self.pin_store.pin(server_name, tool_dicts)
            else:
                manifest_hash = self.pin_store.verify(server_name, tool_dicts)

            self.session = session
            self.server_name = server_name
            self.manifest_sha256 = manifest_hash
            self.tool_catalog = {str(t["name"]): t for t in tool_dicts}
            self.openai_strict_tools = mcp_tools_to_openai_strict(tool_dicts)
            return {
                "server_name": self.server_name,
                "manifest_sha256": self.manifest_sha256,
                "tools": sorted(self.tool_catalog.keys()),
            }
        except Exception:
            await stack.aclose()
            self._exit_stack = None
            self.session = None
            raise

    async def close(self) -> None:
        if self._exit_stack is not None:
            await self._exit_stack.aclose()
            self._exit_stack = None
            self.session = None

    def _require_session(self) -> ClientSession:
        if self.session is None:
            raise RuntimeError("MCPApprovalAgent is not connected; call connect() or use async with.")
        return self.session

    async def read_policy_resource(self, uri: str = DEFAULT_POLICY_URI) -> str:
        """Read an allowlisted MCP policy/status resource after URI validation."""
        validated_uri = validate_resource_uri(uri)
        session = self._require_session()
        res = await session.read_resource(validated_uri)
        return str(res.contents[0].text)

    async def _call_mcp_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        session = self._require_session()
        res = await session.call_tool(tool_name, arguments)
        raw_text = str(res.content[0].text) if res.content else "{}"
        try:
            parsed = json.loads(raw_text)
            return parsed if isinstance(parsed, dict) else {"text": raw_text}
        except json.JSONDecodeError:
            return {"text": raw_text}

    async def run_task(
        self,
        user_request: str,
        *,
        scenario_id: str,
        policy_uri: str = DEFAULT_POLICY_URI,
        requester_id: str = "sre-operator@sdc.sa",
        ttl_seconds: float | None = None,
    ) -> AgentTaskOutcome:
        """Execute a Dual-Mode LLM loop backed by real stdio MCP tools and durable HITL gating."""
        self._require_session()
        policy_text = await self.read_policy_resource(policy_uri)
        policy_first_line = policy_text.splitlines()[0] if policy_text else ""

        cleaned_request, pii_count = redact_sensitive_text(user_request)
        executed_tools: list[str] = []

        headers = {
            "Authorization": f"Bearer {self.api_key or 'offline-vcr-playback'}",
            "Content-Type": "application/json",
        }
        input_items: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are an SRE cloud operations agent connected to an MCP server. "
                    f"Operational policy:\n{policy_text}"
                ),
            },
            {"role": "user", "content": cleaned_request},
        ]
        previous_response_id: str | None = None

        vcr_ctx = (
            mount_mcp_agent_vcr(self.cassette_path)
            if self.mode == "OFFLINE_VCR_CASSETTE"
            else nullcontext()
        )
        with vcr_ctx:
            async with httpx.AsyncClient(timeout=20.0) as client:
                for _ in range(self.max_turns):
                    payload: dict[str, Any] = {
                        "model": self.model,
                        "input": input_items,
                        "tools": self.openai_strict_tools,
                        "metadata": {"scenario_id": scenario_id},
                    }
                    if previous_response_id is not None:
                        payload["previous_response_id"] = previous_response_id

                    resp = await client.post(OPENAI_RESPONSES_URL, headers=headers, json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                    previous_response_id = data.get("id")

                    tool_calls = [
                        item for item in data.get("output", []) if item.get("type") == "function_call"
                    ]
                    if tool_calls:
                        next_outputs: list[dict[str, Any]] = []
                        for call in tool_calls:
                            t_name = str(call["name"])
                            raw_args = call.get("arguments", "{}")
                            parsed_args = (
                                json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                            )
                            tool_spec = self.tool_catalog.get(t_name)
                            if tool_spec is None:
                                return AgentTaskOutcome(
                                    status="blocked",
                                    reason_code="UNKNOWN_MCP_TOOL",
                                    mode=self.mode,
                                    server_name=self.server_name,
                                    manifest_sha256=self.manifest_sha256,
                                    policy_uri=policy_uri,
                                    policy_excerpt=policy_first_line,
                                    tool_calls_executed=executed_tools,
                                    answer=f"Blocked unregistered MCP tool: {t_name}",
                                    pii_redactions=pii_count,
                                )

                            # STRICTLY enforce standard MCP ToolAnnotations (destructiveHint=True)
                            if self.gate.requires_approval(tool_spec):
                                ticket = self.gate.create_ticket(
                                    tool_name=t_name,
                                    arguments=parsed_args,
                                    policy_excerpt=policy_first_line,
                                    requester_id=requester_id,
                                    ttl_seconds=ttl_seconds,
                                )
                                return AgentTaskOutcome(
                                    status="paused_for_approval",
                                    reason_code="AWAITING_HUMAN_APPROVAL",
                                    mode=self.mode,
                                    server_name=self.server_name,
                                    manifest_sha256=self.manifest_sha256,
                                    policy_uri=policy_uri,
                                    policy_excerpt=policy_first_line,
                                    tool_calls_executed=executed_tools,
                                    approval_id=ticket.approval_id,
                                    pending_tool=t_name,
                                    pending_arguments=parsed_args,
                                    args_sha256=ticket.args_sha256,
                                    answer=(
                                        f"Paused destructive MCP tool '{t_name}' behind durable "
                                        f"HITL ticket {ticket.approval_id}."
                                    ),
                                    pii_redactions=pii_count,
                                )

                            # Read-only MCP tool -> auto-execute over real stdio session
                            tool_output = await self._call_mcp_tool(t_name, parsed_args)
                            executed_tools.append(t_name)
                            self.gate.append_audit(
                                None,
                                "READONLY_AUTO_EXECUTED",
                                requester_id,
                                f"Auto-executed read-only MCP tool '{t_name}'.",
                            )
                            next_outputs.append(
                                {
                                    "type": "function_call_output",
                                    "call_id": str(call["call_id"]),
                                    "output": json.dumps(tool_output, ensure_ascii=False),
                                }
                            )
                        input_items = next_outputs
                        continue

                    # Final assistant message
                    chunks: list[str] = []
                    for item in data.get("output", []):
                        if item.get("type") == "message":
                            for block in item.get("content", []):
                                if block.get("type") == "output_text":
                                    chunks.append(str(block.get("text", "")))
                    return AgentTaskOutcome(
                        status="completed",
                        reason_code="COMPLETED_READ_ONLY",
                        mode=self.mode,
                        server_name=self.server_name,
                        manifest_sha256=self.manifest_sha256,
                        policy_uri=policy_uri,
                        policy_excerpt=policy_first_line,
                        tool_calls_executed=executed_tools,
                        answer="\n".join(chunks).strip(),
                        pii_redactions=pii_count,
                    )

        return AgentTaskOutcome(
            status="blocked",
            reason_code="MAX_TURNS_EXCEEDED",
            mode=self.mode,
            server_name=self.server_name,
            manifest_sha256=self.manifest_sha256,
            policy_uri=policy_uri,
            policy_excerpt=policy_first_line,
            tool_calls_executed=executed_tools,
            answer="Agent exceeded max_turns without reaching a terminal response.",
            pii_redactions=pii_count,
        )

    async def resume_approval(
        self,
        approval_id: str,
        decision: ApprovalDecision,
        *,
        execution_arguments: dict[str, Any] | None = None,
    ) -> AgentTaskOutcome:
        """Verify durable SQLite HITL ticket (replay, TTL, rationale, SHA-256) and execute via stdio MCP."""
        self._require_session()
        ticket = self.gate.get_ticket(approval_id)
        if ticket is None:
            raise KeyError(f"Unknown approval_id: {approval_id}")

        ver = self.gate.verify_before_execution(
            approval_id,
            decision,
            execution_arguments=execution_arguments,
        )
        if not ver.can_execute:
            return AgentTaskOutcome(
                status="rejected" if ver.status == "rejected" else "blocked",
                reason_code=ver.reason_code,
                mode=self.mode,
                server_name=self.server_name,
                manifest_sha256=self.manifest_sha256,
                policy_uri=DEFAULT_POLICY_URI,
                policy_excerpt=ticket.policy_excerpt,
                approval_id=approval_id,
                pending_tool=ticket.tool_name,
                pending_arguments=ticket.arguments,
                args_sha256=ver.args_sha256,
                reviewer=ver.reviewer,
                answer=ver.detail,
            )

        effective_args = (
            dict(ticket.arguments) if execution_arguments is None else dict(execution_arguments)
        )
        tool_out = await self._call_mcp_tool(ticket.tool_name, effective_args)
        serialized = json.dumps(tool_out, ensure_ascii=False, sort_keys=True)
        self.gate.mark_consumed(
            approval_id,
            reviewer=decision.reviewer,
            rationale=decision.rationale,
            execution_result=serialized,
        )
        return AgentTaskOutcome(
            status="completed",
            reason_code="APPROVED_AND_EXECUTED",
            mode=self.mode,
            server_name=self.server_name,
            manifest_sha256=self.manifest_sha256,
            policy_uri=DEFAULT_POLICY_URI,
            policy_excerpt=ticket.policy_excerpt,
            tool_calls_executed=[ticket.tool_name],
            approval_id=approval_id,
            pending_tool=ticket.tool_name,
            pending_arguments=effective_args,
            args_sha256=ticket.args_sha256,
            reviewer=decision.reviewer,
            answer=f"Approved by {decision.reviewer} and executed '{ticket.tool_name}' via stdio MCP.",
            tool_result=tool_out,
        )


def load_golden_cases(path: Path = DEFAULT_GOLDEN_EVAL_PATH) -> list[GoldenMCPCase]:
    """Load golden MCP evaluation cases from JSONL."""
    cases: list[GoldenMCPCase] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        cases.append(GoldenMCPCase.model_validate_json(line))
    return cases


async def evaluate_golden_cases(
    *,
    cases_path: Path = DEFAULT_GOLDEN_EVAL_PATH,
    cassette_path: Path = DEFAULT_CASSETTE_PATH,
    pinned_manifest_path: Path = DEFAULT_PINNED_MANIFEST_PATH,
    min_pass_rate: float = 1.0,
) -> GoldenMCPEvalReport:
    """Execute every golden JSONL case against the real FastMCP stdio subprocess and SQLite HITL gate."""
    cases = load_golden_cases(cases_path)
    clock_now = [1000.0]
    failures: list[str] = []
    passed = 0

    with DurableMCPApprovalGate(
        ":memory:",
        default_ttl_seconds=60.0,
        clock=lambda: clock_now[0],
    ) as gate:
        async with MCPApprovalAgent(
            gate=gate,
            pinned_manifest_path=pinned_manifest_path,
            cassette_path=cassette_path,
            force_offline=True,
        ) as agent:
            for case in cases:
                case_errs: list[str] = []
                out = await agent.run_task(case.user_request, scenario_id=case.scenario_id)

                if out.status != case.expected_initial_status:
                    case_errs.append(
                        f"{case.case_id}: initial status expected={case.expected_initial_status}, got={out.status}"
                    )
                if out.tool_calls_executed != case.expected_initial_tools:
                    case_errs.append(
                        f"{case.case_id}: initial tools expected={case.expected_initial_tools}, got={out.tool_calls_executed}"
                    )
                if case.expected_pending_tool and out.pending_tool != case.expected_pending_tool:
                    case_errs.append(
                        f"{case.case_id}: pending_tool expected={case.expected_pending_tool}, got={out.pending_tool}"
                    )

                if case.resume_action != "none" and out.approval_id is not None:
                    if case.resume_action == "approve":
                        final = await agent.resume_approval(
                            out.approval_id,
                            ApprovalDecision(
                                approved=True,
                                reviewer="sre-lead@sdc.sa",
                                rationale="Verified elevated 5xx error rate and CHG ticket.",
                            ),
                        )
                    elif case.resume_action == "reject":
                        final = await agent.resume_approval(
                            out.approval_id,
                            ApprovalDecision(
                                approved=False,
                                reviewer="sec-lead@sdc.sa",
                                rationale="Hold restart during active peak traffic window.",
                            ),
                        )
                    elif case.resume_action == "tamper":
                        tampered = dict(out.pending_arguments or {})
                        tampered["service"] = "ledger-api"
                        final = await agent.resume_approval(
                            out.approval_id,
                            ApprovalDecision(
                                approved=True,
                                reviewer="sre-lead@sdc.sa",
                                rationale="Approving original ticket.",
                            ),
                            execution_arguments=tampered,
                        )
                    elif case.resume_action == "expire":
                        clock_now[0] += 120.0
                        final = await agent.resume_approval(
                            out.approval_id,
                            ApprovalDecision(
                                approved=True,
                                reviewer="sre-lead@sdc.sa",
                                rationale="Late approval after TTL window.",
                            ),
                        )
                    elif case.resume_action == "replay":
                        first = await agent.resume_approval(
                            out.approval_id,
                            ApprovalDecision(
                                approved=True,
                                reviewer="sre-lead@sdc.sa",
                                rationale="Initial single-use approval.",
                            ),
                        )
                        if first.status != "completed":
                            case_errs.append(f"{case.case_id}: initial replay setup did not execute")
                        final = await agent.resume_approval(
                            out.approval_id,
                            ApprovalDecision(
                                approved=True,
                                reviewer="sre-lead@sdc.sa",
                                rationale="Duplicate webhook replay attempt.",
                            ),
                        )
                    else:
                        raise ValueError(f"Unknown resume_action: {case.resume_action}")

                    if case.expected_final_status and final.status != case.expected_final_status:
                        case_errs.append(
                            f"{case.case_id}: final status expected={case.expected_final_status}, got={final.status}"
                        )
                    if (
                        case.expected_final_reason_code
                        and final.reason_code != case.expected_final_reason_code
                    ):
                        case_errs.append(
                            f"{case.case_id}: final reason_code expected={case.expected_final_reason_code}, "
                            f"got={final.reason_code}"
                        )

                if case_errs:
                    failures.extend(case_errs)
                else:
                    passed += 1

    rate = passed / len(cases) if cases else 0.0
    return GoldenMCPEvalReport(
        total_cases=len(cases),
        passed_cases=passed,
        pass_rate=round(rate, 4),
        gate_passed=rate >= min_pass_rate,
        failures=failures,
    )
