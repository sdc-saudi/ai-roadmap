#!/usr/bin/env python3
"""Station 07: Complete JSON-RPC 2.0 MCP-Style Server & Client."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class MCPTool:
    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[[dict[str, Any]], dict[str, Any]]


@dataclass(frozen=True)
class MCPResource:
    uri: str
    name: str
    mime_type: str
    content: str


class MCPServer:
    """Pure-stdlib Model Context Protocol JSON-RPC 2.0 server."""

    PROTOCOL_VERSION = "2025-03-26"

    def __init__(self, server_name: str, version: str = "1.0.0") -> None:
        self.server_name = server_name
        self.version = version
        self._initialized = False
        self._tools: dict[str, MCPTool] = {}
        self._resources: dict[str, MCPResource] = {}

    def register_tool(self, tool: MCPTool) -> None:
        self._tools[tool.name] = tool

    def register_resource(self, res: MCPResource) -> None:
        self._resources[res.uri] = res

    @staticmethod
    def _ok(req_id: Any, result: dict[str, Any]) -> str:
        return json.dumps({"jsonrpc": "2.0", "id": req_id, "result": result}, ensure_ascii=False)

    @staticmethod
    def _err(req_id: Any, code: int, message: str) -> str:
        return json.dumps(
            {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}},
            ensure_ascii=False,
        )

    def handle_raw(self, raw_json: str) -> str:
        try:
            req = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            return self._err(None, -32700, f"Parse error: {exc}")

        if not isinstance(req, dict) or req.get("jsonrpc") != "2.0" or "method" not in req:
            return self._err(req.get("id") if isinstance(req, dict) else None, -32600, "Invalid JSON-RPC 2.0 request")

        req_id = req.get("id")
        method = req["method"]
        params = {} if req.get("params") is None else req.get("params")
        if not isinstance(params, dict):
            return self._err(req_id, -32602, "params must be an object")

        if method == "initialize":
            self._initialized = True
            return self._ok(
                req_id,
                {
                    "protocolVersion": self.PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}, "resources": {"subscribe": False}},
                    "serverInfo": {"name": self.server_name, "version": self.version},
                },
            )

        if not self._initialized:
            return self._err(req_id, -32002, "Server not initialized; call 'initialize' first")

        if method == "tools/list":
            tools_out = [
                {
                    "name": t.name,
                    "description": t.description,
                    "inputSchema": t.input_schema,
                }
                for t in sorted(self._tools.values(), key=lambda x: x.name)
            ]
            return self._ok(req_id, {"tools": tools_out})

        if method == "tools/call":
            tname = params.get("name")
            args = params.get("arguments", {})
            if not isinstance(tname, str) or tname not in self._tools:
                return self._err(req_id, -32602, f"Unknown tool: {tname}")
            if not isinstance(args, dict):
                return self._err(req_id, -32602, "Tool arguments must be an object")
            tool = self._tools[tname]
            missing = [r for r in tool.input_schema.get("required", []) if r not in args]
            if missing:
                return self._err(req_id, -32602, f"Missing required params: {missing}")
            data = tool.handler(args)
            return self._ok(
                req_id,
                {
                    "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}],
                    "isError": False,
                },
            )

        if method == "resources/list":
            res_out = [
                {"uri": r.uri, "name": r.name, "mimeType": r.mime_type}
                for r in sorted(self._resources.values(), key=lambda x: x.uri)
            ]
            return self._ok(req_id, {"resources": res_out})

        if method == "resources/read":
            uri = params.get("uri")
            if not isinstance(uri, str) or uri not in self._resources:
                return self._err(req_id, -32602, f"Resource not found: {uri}")
            res = self._resources[uri]
            return self._ok(
                req_id,
                {"contents": [{"uri": res.uri, "mimeType": res.mime_type, "text": res.content}]},
            )

        return self._err(req_id, -32601, f"Method not found: {method}")


class MCPClient:
    """In-process JSON-RPC 2.0 client communicating with MCPServer via serialized JSON strings."""

    def __init__(self, server: MCPServer) -> None:
        self._server = server
        self._seq = 0

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._seq += 1
        payload = {"jsonrpc": "2.0", "id": self._seq, "method": method}
        if params is not None:
            payload["params"] = params
        raw_resp = self._server.handle_raw(json.dumps(payload, ensure_ascii=False))
        return json.loads(raw_resp)


def build_demo_server() -> MCPServer:
    srv = MCPServer("sdc-ops-mcp")
    srv.register_tool(
        MCPTool(
            name="query_service_health",
            description="Inspect current error rate and uptime for a backend service.",
            input_schema={
                "type": "object",
                "required": ["service"],
                "properties": {"service": {"type": "string"}},
            },
            handler=lambda a: {
                "service": a["service"],
                "uptime_pct": 99.94 if a["service"] == "auth-api" else 99.10,
                "status": "healthy" if a["service"] == "auth-api" else "degraded",
            },
        )
    )
    srv.register_resource(
        MCPResource(
            uri="docs://runbooks/oncall-escalation",
            name="On-call Escalation Policy",
            mime_type="text/markdown",
            content="# Escalation\n- SEV1: page primary owner within 15m\n- SEV2: notify team channel",
        )
    )
    return srv


def main() -> int:
    srv = build_demo_server()
    client = MCPClient(srv)

    pre_init = client.request("tools/list")
    init_resp = client.request("initialize", {"clientInfo": {"name": "sdc-agent", "version": "0.1"}})
    tools_resp = client.request("tools/list")
    call_resp = client.request("tools/call", {"name": "query_service_health", "arguments": {"service": "billing-api"}})
    res_resp = client.request("resources/read", {"uri": "docs://runbooks/oncall-escalation"})
    bad_method = client.request("prompts/unknown")

    print("Pre-init   :", pre_init)
    print("Initialize :", init_resp["result"]["protocolVersion"], init_resp["result"]["capabilities"])
    print("Tools list :", [t["name"] for t in tools_resp["result"]["tools"]])
    print("Tools call :", call_resp["result"]["content"][0]["text"])
    print("Resource   :", res_resp["result"]["contents"][0]["uri"])
    print("Unknown    :", bad_method["error"])

    assert pre_init["error"]["code"] == -32002
    assert init_resp["result"]["protocolVersion"] == MCPServer.PROTOCOL_VERSION
    assert tools_resp["result"]["tools"][0]["name"] == "query_service_health"
    assert '"status": "degraded"' in call_resp["result"]["content"][0]["text"]
    assert "SEV1" in res_resp["result"]["contents"][0]["text"]
    assert bad_method["error"]["code"] == -32601
    print("\nStation 07 checks passed: MCP JSON-RPC 2.0 lifecycle verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
