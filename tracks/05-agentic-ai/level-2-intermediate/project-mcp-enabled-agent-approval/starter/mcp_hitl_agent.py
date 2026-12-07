#!/usr/bin/env python3
"""Starter Kit — Level 2 Capstone: MCP-Enabled Agent with Human-in-the-Loop Approval."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class MCPToolDef:
    name: str
    description: str
    risk: str  # "LOW" | "HIGH"
    required_args: tuple[str, ...]
    handler: Callable[[dict[str, Any]], dict[str, Any]]


class MockMCPServer:
    """In-process MCP JSON-RPC 2.0 server exposing tools and resources."""

    def __init__(self) -> None:
        self._initialized = False
        self._tools: dict[str, MCPToolDef] = {}
        self._resources: dict[str, str] = {}
        self._tickets: list[dict[str, Any]] = []

    def register_tool(self, tool: MCPToolDef) -> None:
        self._tools[tool.name] = tool

    def register_resource(self, uri: str, text: str) -> None:
        self._resources[uri] = text

    def rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        params = params or {}
        if method == "initialize":
            self._initialized = True
            return {"protocolVersion": "2025-03-26", "capabilities": {"tools": {}, "resources": {}}}
        if not self._initialized:
            raise RuntimeError("MCP server not initialized")
        if method == "tools/list":
            return {
                "tools": [
                    {
                        "name": t.name,
                        "description": t.description,
                        "risk": t.risk,
                        "required": list(t.required_args),
                    }
                    for t in sorted(self._tools.values(), key=lambda x: x.name)
                ]
            }
        if method == "resources/read":
            uri = params["uri"]
            return {"contents": [{"uri": uri, "text": self._resources[uri]}]}
        if method == "tools/call":
            tool = self._tools[params["name"]]
            args = params.get("arguments", {})
            missing = [r for r in tool.required_args if r not in args]
            if missing:
                raise ValueError(f"Missing arguments: {missing}")
            return {"output": tool.handler(args)}
        raise ValueError(f"Unsupported method: {method}")


@dataclass
class PendingApproval:
    approval_id: str
    tool_name: str
    arguments: dict[str, Any]
    context_excerpt: str
    status: str = "PENDING"
    reviewer: str | None = None


class MCPApprovalAgent:
    """Discovers MCP tools/resources and gates HIGH-risk tool calls behind HITL checkpoints."""

    def __init__(self, server: MockMCPServer) -> None:
        self.server = server
        self._live_key = os.getenv("OPENAI_API_KEY")  # Optional live model hook
        self.server.rpc("initialize")
        self.tool_catalog = {t["name"]: t for t in self.server.rpc("tools/list")["tools"]}
        self.pending: dict[str, PendingApproval] = {}
        self.history: list[str] = []

    def run_task(self, user_request: str) -> dict[str, Any]:
        policy_text = self.server.rpc("resources/read", {"uri": "docs://policy/ops"})["contents"][0]["text"]
        lower = user_request.lower()

        if "restart" in lower or "إعادة تشغيل" in user_request:
            tool_name = "restart_service"
            args = {"service": "payments-api", "reason": user_request[:60]}
        else:
            tool_name = "get_service_status"
            args = {"service": "payments-api"}

        tool_meta = self.tool_catalog[tool_name]
        if tool_meta["risk"] == "LOW":
            res = self.server.rpc("tools/call", {"name": tool_name, "arguments": args})
            self.history.append(f"AUTO:{tool_name}")
            return {"status": "completed", "policy": policy_text, "result": res["output"]}

        aid = f"APR-{len(self.pending) + 1:03d}"
        self.pending[aid] = PendingApproval(aid, tool_name, args, policy_text)
        self.history.append(f"PAUSED:{aid}:{tool_name}")
        return {
            "status": "paused_for_approval",
            "approval_id": aid,
            "tool": tool_name,
            "arguments": args,
        }

    def resolve_approval(self, approval_id: str, approved: bool, reviewer: str) -> dict[str, Any]:
        cp = self.pending[approval_id]
        if cp.status != "PENDING":
            return {"status": "already_resolved", "approval_id": approval_id, "final_status": cp.status}
        cp.reviewer = reviewer
        if not approved:
            cp.status = "REJECTED"
            self.history.append(f"REJECTED:{approval_id}")
            return {"status": "rejected", "approval_id": approval_id, "reviewer": reviewer}

        cp.status = "APPROVED"
        res = self.server.rpc("tools/call", {"name": cp.tool_name, "arguments": cp.arguments})
        self.history.append(f"EXECUTED:{approval_id}")
        return {"status": "completed", "approval_id": approval_id, "reviewer": reviewer, "result": res["output"]}


def build_capstone_server() -> MockMCPServer:
    srv = MockMCPServer()
    srv.register_resource("docs://policy/ops", "All production restarts require on-call lead approval.")
    srv.register_tool(
        MCPToolDef(
            name="get_service_status",
            description="Read-only health check for a microservice.",
            risk="LOW",
            required_args=("service",),
            handler=lambda a: {"service": a["service"], "status": "degraded", "error_rate": "8.5%"},
        )
    )
    srv.register_tool(
        MCPToolDef(
            name="restart_service",
            description="Restart a production microservice container.",
            risk="HIGH",
            required_args=("service", "reason"),
            handler=lambda a: {"service": a["service"], "restarted": True, "reason": a["reason"]},
        )
    )
    return srv


def main() -> int:
    agent = MCPApprovalAgent(build_capstone_server())

    read_res = agent.run_task("Check status for payments-api")
    write_paused = agent.run_task("Restart payments-api after error spike")
    write_done = agent.resolve_approval(write_paused["approval_id"], approved=True, reviewer="sre-lead@sdc.sa")
    write_paused_2 = agent.run_task("إعادة تشغيل payments-api الآن")
    write_rejected = agent.resolve_approval(write_paused_2["approval_id"], approved=False, reviewer="sec@sdc.sa")

    print("Read      :", read_res)
    print("Paused    :", write_paused)
    print("Approved  :", write_done)
    print("Rejected  :", write_rejected)

    assert read_res["status"] == "completed"
    assert write_paused["status"] == "paused_for_approval"
    assert write_done["status"] == "completed" and write_done["result"]["restarted"] is True
    assert write_rejected["status"] == "rejected"
    print("\nLevel 2 Capstone starter checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
