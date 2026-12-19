"""Collision-free module loader for Station Zero / Module 09."""

from __future__ import annotations

import importlib.util
import sqlite3
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

MODULE_DIR = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = MODULE_DIR / "examples"


def _load_unique_module(module_name: str, file_path: Path) -> Any:
    """Load an example script under a globally unique sys.modules key."""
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
def sql_mod() -> Any:
    """Loaded examples/sdc_analytics_sql.py under collision-free key 'sdc_sz_09_analytics_sql'."""
    return _load_unique_module("sdc_sz_09_analytics_sql", EXAMPLES_DIR / "sdc_analytics_sql.py")


@pytest.fixture()
def demo_conn(sql_mod: Any) -> Iterator[sqlite3.Connection]:
    """Fresh isolated in-memory SQLite database with PRAGMA foreign_keys = ON per test."""
    conn = sql_mod.create_demo_db()
    try:
        yield conn
    finally:
        conn.close()
