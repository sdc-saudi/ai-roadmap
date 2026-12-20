#!/usr/bin/env python3
"""Thin ASGI & CLI entrypoint for Track 05 Level 4 Graduation Capstone."""

from __future__ import annotations

import sys
from pathlib import Path

_STARTER_DIR = Path(__file__).resolve().parent
if str(_STARTER_DIR) not in sys.path:
    sys.path.insert(0, str(_STARTER_DIR))

from governed_agent_pkg.app import create_app  # noqa: E402
from governed_agent_pkg.cli import main  # noqa: E402

app = create_app()

if __name__ == "__main__":
    main()
