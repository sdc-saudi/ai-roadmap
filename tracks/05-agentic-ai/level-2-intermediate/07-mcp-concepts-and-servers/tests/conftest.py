"""Collision-free module loader and shared offline fixtures for Track 05 / Station 07."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

STATION_DIR = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = STATION_DIR / "examples"


def _load_unique_module(module_name: str, file_path: Path) -> Any:
    """Load a station module under a globally unique sys.modules key (zero sys.path collisions)."""
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module {module_name!r} from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session")
def ops_server_mod() -> Any:
    """Loaded examples/mcp_ops_server.py under collision-free name 'sdc_t05_s07_mcp_ops_server'."""
    return _load_unique_module("sdc_t05_s07_mcp_ops_server", EXAMPLES_DIR / "mcp_ops_server.py")


@pytest.fixture(scope="session")
def security_guard_mod() -> Any:
    """Loaded examples/mcp_security_guard.py under collision-free name 'sdc_t05_s07_mcp_security_guard'."""
    return _load_unique_module(
        "sdc_t05_s07_mcp_security_guard", EXAMPLES_DIR / "mcp_security_guard.py"
    )


@pytest.fixture(scope="session")
def client_demo_mod(security_guard_mod: Any) -> Any:
    """Loaded examples/mcp_client_demo.py bound to the exact same security guard module instance."""
    _ = security_guard_mod
    return _load_unique_module("sdc_t05_s07_mcp_client_demo", EXAMPLES_DIR / "mcp_client_demo.py")


@pytest.fixture()
def enforcer(security_guard_mod: Any, client_demo_mod: Any) -> Any:
    """Host-side CapabilityEnforcer scoped to the local operations MCP server."""
    return security_guard_mod.CapabilityEnforcer(
        server_resource_uri=client_demo_mod.SERVER_RESOURCE_URI,
        tool_required_scopes={
            "get_service_health": "ops:read",
            "restart_service": "ops:restart",
        },
        max_payload_bytes=security_guard_mod.MAX_PAYLOAD_BYTES,
    )


@pytest.fixture()
def readonly_token(security_guard_mod: Any, client_demo_mod: Any) -> Any:
    """Least-privilege read-only RFC 8707 capability token."""
    return security_guard_mod.CapabilityToken(
        subject="analyst@sdc.sa",
        audience=client_demo_mod.SERVER_RESOURCE_URI,
        scopes=frozenset({"ops:read"}),
    )


@pytest.fixture()
def admin_token(security_guard_mod: Any, client_demo_mod: Any) -> Any:
    """Operations token authorized for both ops:read and ops:restart."""
    return security_guard_mod.CapabilityToken(
        subject="oncall-sre@sdc.sa",
        audience=client_demo_mod.SERVER_RESOURCE_URI,
        scopes=frozenset({"ops:read", "ops:restart"}),
    )
