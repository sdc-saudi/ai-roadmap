#!/usr/bin/env python3
"""Thin ASGI entrypoint for Level 4 Capstone Production AI Service (re-exports create_app & app)."""

from __future__ import annotations

from prod_ai_pkg.app import create_app
from prod_ai_pkg.cli import main

app = create_app(force_offline=True)

__all__ = ["app", "create_app", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
