#!/usr/bin/env python3
"""Discover and run deterministic offline pytest suites across all quality_tier=1 units."""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml


def discover_tier1_test_dirs(
    root: Path, data: dict[str, Any], track_filter: str | None = None, unit_filter: str | None = None
) -> tuple[list[Path], list[str]]:
    """Return `(test_dirs, missing_units)` across every quality_tier=1 unit with zero grandfather exemptions."""
    candidates: list[Path] = []
    missing_units: list[str] = []

    def _matches_unit(rel_unit: str) -> bool:
        return not unit_filter or unit_filter.strip("/") in rel_unit

    if not track_filter or track_filter == "00-station-zero":
        for grp in data.get("station_zero", {}).get("groups", []):
            for mod in grp.get("modules", []):
                if mod.get("quality_tier") != 1:
                    continue
                rel_unit = f"00-station-zero/{mod['slug']}"
                if not _matches_unit(rel_unit):
                    continue
                tdir = root / rel_unit / "tests"
                if tdir.is_dir() and any(tdir.glob("test_*.py")):
                    candidates.append(tdir)
                else:
                    missing_units.append(rel_unit)

    for tr in data.get("tracks", []):
        t_slug = tr["slug"]
        if track_filter and track_filter != t_slug:
            continue
        for lvl in tr.get("levels", []):
            l_slug = lvl["slug"]
            for st in lvl.get("stations", []):
                if st.get("quality_tier") != 1:
                    continue
                rel_unit = f"tracks/{t_slug}/{l_slug}/{st['slug']}"
                if not _matches_unit(rel_unit):
                    continue
                tdir = root / rel_unit / "tests"
                if tdir.is_dir() and any(tdir.glob("test_*.py")):
                    candidates.append(tdir)
                else:
                    missing_units.append(rel_unit)
            proj = lvl.get("project")
            if proj and proj.get("quality_tier") == 1:
                rel_unit = f"tracks/{t_slug}/{l_slug}/{proj['slug']}"
                if not _matches_unit(rel_unit):
                    continue
                pdir = root / rel_unit
                found_proj_tests = False
                for rel in ("tests", "starter/tests"):
                    tdir = pdir / rel
                    if tdir.is_dir() and any(tdir.glob("test_*.py")):
                        candidates.append(tdir)
                        found_proj_tests = True
                if not found_proj_tests:
                    missing_units.append(rel_unit)

    return sorted(dict.fromkeys(candidates)), missing_units


def main() -> int:
    parser = argparse.ArgumentParser(description="Run offline pytest suites across quality_tier=1 units.")
    parser.add_argument("--track", default=None, help="Optional track slug filter (e.g. 01-ai-engineering).")
    parser.add_argument("--unit", default=None, help="Optional unit path substring filter.")
    parser.add_argument("--no-xdist", action="store_true", help="Disable pytest-xdist parallel execution.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    data = yaml.safe_load((root / "curriculum.yaml").read_text(encoding="utf-8"))
    test_dirs, missing_units = discover_tier1_test_dirs(root, data, track_filter=args.track, unit_filter=args.unit)

    if missing_units:
        print("FAILED: quality_tier=1 unit(s) missing Proof-of-Build tests/test_*.py suites:")
        for mu in missing_units:
            print(f"  - {mu}")
        return 1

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
    env.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("LOKY_MAX_CPU_COUNT", "1")
    env.setdefault("TORCH_NUM_THREADS", "1")
    env.setdefault("OPENCV_FOR_THREADS_NUM", "1")
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    cmd = [sys.executable, "-m", "pytest", "-q"]
    if not args.no_xdist and importlib.util.find_spec("xdist") is not None:
        cmd.extend(["-n", "auto"])
    cmd.extend(rel_dirs)
    proc = subprocess.run(cmd, check=False, cwd=root, env=env)
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
