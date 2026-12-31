#!/usr/bin/env python3
"""Entry script for Track 04 Level 4 Graduation Capstone: Production GenAI Service & Safety Gate."""

from __future__ import annotations

import sys
from pathlib import Path

STARTER_DIR = Path(__file__).resolve().parent
if str(STARTER_DIR) not in sys.path:
    sys.path.insert(0, str(STARTER_DIR))

from sdc_t04_p4_genai_service.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
