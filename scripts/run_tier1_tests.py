#!/usr/bin/env python3
"""Discover and run deterministic offline pytest suites across all quality_tier=1 units."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml


def discover_tier1_test_dirs(
    root: Path, data: dict[str, Any], track_filter: str | None = None, unit_filter: str | None = None
) -> list[Path]:
    """Return sorted list of tests/ directories belonging to quality_tier=1 units."""
    candidates: list[Path] = []

    if not track_filter or track_filter == "00-station-zero":
        for grp in data.get("station_zero", {}).get("groups", []):
            for mod in grp.get("modules", []):
                if mod.get("quality_tier") != 1:
                    continue
                unit_dir = root / "00-station-zero" / mod["slug"]
                for rel in ("tests",):
                    tdir = unit_dir / rel
                    if tdir.is_dir() and any(tdir.glob("test_*.py")):
                        candidates.append(tdir)

    for tr in data.get("tracks", []):
        t_slug = tr["slug"]
        if track_filter and track_filter != t_slug:
            continue
        for lvl in tr.get("levels", []):
            l_slug = lvl["slug"]
            for st in lvl.get("stations", []):
                if st.get("quality_tier") != 1:
                    continue
                tdir = root / "tracks" / t_slug / l_slug / st["slug"] / "tests"
                if tdir.is_dir() and any(tdir.glob("test_*.py")):
                    candidates.append(tdir)
            proj = lvl.get("project")
            if proj and proj.get("quality_tier") == 1:
                pdir = root / "tracks" / t_slug / l_slug / proj["slug"]
                for rel in ("tests", "starter/tests"):
                    tdir = pdir / rel
                    if tdir.is_dir() and any(tdir.glob("test_*.py")):
                        candidates.append(tdir)

    if unit_filter:
        norm = unit_filter.strip("/")
        candidates = [c for c in candidates if norm in c.relative_to(root).as_posix()]

    return sorted(dict.fromkeys(candidates))


def main() -> int:
    parser = argparse.ArgumentParser(description="Run offline pytest suites across quality_tier=1 units.")
    parser.add_argument("--track", default=None, help="Optional track slug filter (e.g. 01-ai-engineering).")
    parser.add_argument("--unit", default=None, help="Optional unit path substring filter.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    data = yaml.safe_load((root / "curriculum.yaml").read_text(encoding="utf-8"))
    test_dirs = discover_tier1_test_dirs(root, data, track_filter=args.track, unit_filter=args.unit)

    if not test_dirs:
        print("OK: 0 quality_tier=1 unit test suites discovered yet; skipping pytest cleanly.")
        return 0

    rel_dirs = [d.relative_to(root).as_posix() for d in test_dirs]
    print(f"Running offline pytest across {len(rel_dirs)} quality_tier=1 unit test suite(s):")
    for rd in rel_dirs:
        print(f"  - {rd}")

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("SDC_OFFLINE_MODE", "1")
    cmd = [sys.executable, "-m", "pytest", "-q", *rel_dirs]
    proc = subprocess.run(cmd, check=False, cwd=root, env=env)
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
