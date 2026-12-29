"""ASGI entrypoint for Uvicorn / Docker container execution."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from .app import create_platform_app

_DEFAULT_STATE_DIR = Path(tempfile.gettempdir()) / "sdc_l4_platform_state"
_WORK_DIR = Path(os.environ.get("PLATFORM_WORK_DIR", str(_DEFAULT_STATE_DIR)))

app = create_platform_app(work_dir=_WORK_DIR)
