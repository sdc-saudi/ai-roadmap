"""Collision-free module loader for Track 05 / Station 14 (Prompt Injection & Tool Security)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

STATION_DIR = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = STATION_DIR / "examples"


def _load_unique_module(module_name: str, file_path: Path) -> Any:
    """Load a station module under a globally unique sys.modules key with zero sys.path collisions."""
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
def sdc_t05_s14_mod() -> Any:
    """Loaded examples/injection_tool_firewall.py under collision-free key 'sdc_t05_s14_firewall'."""
    return _load_unique_module(
        "sdc_t05_s14_firewall",
        EXAMPLES_DIR / "injection_tool_firewall.py",
    )


@pytest.fixture(scope="session")
def sdc_t05_s14_cassette_path() -> Path:
    """Path to the recorded Dual-LLM OpenAI Responses VCR cassette."""
    return EXAMPLES_DIR / "fixtures" / "recorded_dual_llm_cassette.json"


@pytest.fixture()
def sdc_t05_s14_workspace(tmp_path: Path) -> Path:
    """Isolated workspace directory with safe files and sensitive secret files for jail testing."""
    (tmp_path / "invoices").mkdir()
    (tmp_path / "invoices" / "INV-8820.txt").write_text("Invoice INV-8820: 1200 SAR", encoding="utf-8")
    (tmp_path / ".env").write_text("OPENAI_API_KEY=sk-proj-WorkspaceSecret123456", encoding="utf-8")
    (tmp_path / ".ssh").mkdir()
    (tmp_path / ".ssh" / "id_rsa").write_text("PRIVATE KEY MATERIAL", encoding="utf-8")
    return tmp_path
