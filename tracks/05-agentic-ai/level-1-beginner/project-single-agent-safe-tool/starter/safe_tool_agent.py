#!/usr/bin/env python3
"""Thin CLI entrypoint delegating to the modular safe_agent_pkg Level 1 Capstone package."""

from __future__ import annotations

import sys
from pathlib import Path

STARTER_DIR = Path(__file__).resolve().parent
if str(STARTER_DIR) not in sys.path:
    sys.path.insert(0, str(STARTER_DIR))

from safe_agent_pkg.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
