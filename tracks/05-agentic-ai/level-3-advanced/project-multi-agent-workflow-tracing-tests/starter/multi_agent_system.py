#!/usr/bin/env python3
"""Thin executable entrypoint for Track 05 Level 3 Capstone (`starter/multi_agent_pkg`)."""

from __future__ import annotations

import sys
from pathlib import Path

_STARTER_DIR = Path(__file__).resolve().parent
if str(_STARTER_DIR) not in sys.path:
    sys.path.insert(0, str(_STARTER_DIR))

from multi_agent_pkg.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
