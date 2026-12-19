#!/usr/bin/env python3
"""Track 05 / Station 07: Real Cross-Process MCP ClientSession over stdio transport.

Spawns `examples/mcp_ops_server.py` as an actual child OS process via `stdio_client`,
completes the JSON-RPC 2.0 MCP handshake, scans & SHA-256-pins discovered tools,
verifies flat top-level MCP tool schemas, enforces RFC 8707 / OAuth 2.1 capabilities,
and exercises all 3 MCP primitives (Tools, Resources, Prompts).
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def _load_security_guard_module() -> Any:
    """Resolve sibling `mcp_security_guard.py` without mutating sys.path or colliding."""
    for key in ("sdc_t05_s07_mcp_security_guard", "mcp_security_guard"):
        if key in sys.modules:
            return sys.modules[key]
    guard_path = Path(__file__).resolve().with_name("mcp_security_guard.py")
    spec = importlib.util.spec_from_file_location("sdc_t05_s07_mcp_security_guard", guard_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to locate mcp_security_guard.py at {guard_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sdc_t05_s07_mcp_security_guard"] = mod
    spec.loader.exec_module(mod)
    return mod


_GUARD = _load_security_guard_module()
CapabilityEnforcer = _GUARD.CapabilityEnforcer
CapabilityToken = _GUARD.CapabilityToken
ToolSchemaPinStore = _GUARD.ToolSchemaPinStore

SERVER_SCRIPT = Path(__file__).resolve().with_name("mcp_ops_server.py")
SERVER_RESOURCE_URI = "https://mcp.sdc.example/ops"


def build_stdio_server_params(server_script: Path | None = None) -> StdioServerParameters:
    """Construct clean subprocess parameters with bytecode writes disabled."""
    script_path = server_script or SERVER_SCRIPT
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return StdioServerParameters(
        command=sys.executable,
        args=[str(script_path), "--transport", "stdio"],
        env=env,
    )


async def run_secure_mcp_session(server_script: Path | None = None) -> dict[str, Any]:
    """Execute a full cross-process stdio MCP session guarded by all 5 security checks."""
    server_params = build_stdio_server_params(server_script)
    enforcer = CapabilityEnforcer(
        server_resource_uri=SERVER_RESOURCE_URI,
        tool_required_scopes={
            "get_service_health": "ops:read",
            "restart_service": "ops:restart",
        },
    )
    read_token = CapabilityToken(
        subject="oncall-viewer@sdc.sa",
        audience=SERVER_RESOURCE_URI,
        scopes=frozenset({"ops:read"}),
    )
    ops_token = CapabilityToken(
        subject="oncall-sre@sdc.sa",
        audience=SERVER_RESOURCE_URI,
        scopes=frozenset({"ops:read", "ops:restart"}),
    )
    pin_store = ToolSchemaPinStore()

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            init_res = await session.initialize()
            tools_res = await session.list_tools()

            tool_dicts = [
                tool.model_dump(by_alias=True, exclude_none=True) for tool in tools_res.tools
            ]
            # Scan every tool (name, description, nested inputSchema) and pin SHA-256 manifest
            pinned_hash = pin_store.pin(init_res.serverInfo.name, tool_dicts)
            # Re-verify pin before invoking any tool (Rug-Pull defense)
            pin_store.verify(init_res.serverInfo.name, tool_dicts)

            tool_input_properties = {
                tool.name: sorted(tool.inputSchema.get("properties", {}).keys())
                for tool in tools_res.tools
            }

            # 1) Flat MCP tool call: get_service_health({"service": "billing-api"})
            health_args = {"service": "billing-api"}
            enforcer.authorize_tool_call(read_token, "get_service_health", health_args)
            health_res = await session.call_tool("get_service_health", health_args)
            health_text = enforcer.check_response_payload(health_res.content[0].text)

            # 2) Flat MCP tool call (dry-run restart with ops:restart scope)
            restart_args = {
                "service": "billing-api",
                "reason": "Mitigate elevated 5xx checkout latency after canary deploy",
                "approval_ticket": "CHG-1042",
                "dry_run": True,
            }
            enforcer.authorize_tool_call(ops_token, "restart_service", restart_args)
            restart_res = await session.call_tool("restart_service", restart_args)
            restart_text = enforcer.check_response_payload(restart_res.content[0].text)

            # 3) Discover and read Resources (static runbooks + parameterized service status)
            resources_res = await session.list_resources()
            templates_res = await session.list_resource_templates()

            runbook_uri = enforcer.authorize_resource_read(
                read_token, "runbooks://oncall-escalation"
            )
            runbook_read = await session.read_resource(runbook_uri)
            runbook_text = enforcer.check_response_payload(runbook_read.contents[0].text)

            status_uri = enforcer.authorize_resource_read(
                read_token, "ops://services/billing-api/status"
            )
            status_read = await session.read_resource(status_uri)
            status_text = enforcer.check_response_payload(status_read.contents[0].text)

            # 4) Discover and render Prompts (3rd core MCP primitive)
            prompts_res = await session.list_prompts()
            prompt_msg = await session.get_prompt(
                "triage_sev1_incident", {"service": "billing-api"}
            )

            return {
                "server_name": init_res.serverInfo.name,
                "tools": [t.name for t in tools_res.tools],
                "tool_input_properties": tool_input_properties,
                "manifest_sha256": pinned_hash,
                "health_output": health_text,
                "restart_output": restart_text,
                "resources": [str(r.uri) for r in resources_res.resources],
                "resource_templates": [
                    t.uriTemplate for t in templates_res.resourceTemplates
                ],
                "runbook_excerpt": runbook_text.splitlines()[0],
                "service_status_resource": status_text,
                "prompts": [p.name for p in prompts_res.prompts],
                "prompt_ready": bool(prompt_msg.messages),
            }


def main() -> int:
    summary = asyncio.run(run_secure_mcp_session())
    for key, value in summary.items():
        print(f"{key:<24}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
