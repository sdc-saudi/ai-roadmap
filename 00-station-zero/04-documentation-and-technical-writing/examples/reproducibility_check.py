#!/usr/bin/env python3
"""Module 04 Example: Inspect a project directory for documentation & reproducibility readiness."""

from __future__ import annotations

import sys
from pathlib import Path


def audit_project(project_dir: Path) -> tuple[int, list[str]]:
    """Score a project directory out of 100 on core documentation & reproducibility checks."""
    score = 0
    report: list[str] = []

    readme = project_dir / "README.md"
    if readme.is_file() and readme.stat().st_size > 150:
        score += 30
        report.append("[+30] README.md exists and is non-trivial")
        text = readme.read_text(encoding="utf-8", errors="ignore").lower()
        if any(k in text for k in ("install", "quickstart", "التشغيل", "ابدأ")):
            score += 20
            report.append("[+20] README includes quickstart/setup guidance")
        else:
            report.append("[ +0] README missing quickstart/setup instructions")
    else:
        report.append("[ +0] Missing substantial README.md")

    has_deps = any(
        (project_dir / candidate).exists()
        for candidate in ("requirements.txt", "requirements/base.txt", "pyproject.toml", "environment.yml")
    )
    if has_deps:
        score += 25
        report.append("[+25] Dependency manifest found (requirements/pyproject)")
    else:
        report.append("[ +0] No dependency manifest found")

    if (project_dir / ".gitignore").is_file():
        score += 15
        report.append("[+15] .gitignore present")
    else:
        report.append("[ +0] Missing .gitignore")

    if (project_dir / "LICENSE").is_file() or any(project_dir.glob("*.md")):
        score += 10
        report.append("[+10] License or supporting Markdown documentation present")

    return score, report


def main() -> int:
    default_root = Path(__file__).resolve().parents[3]
    target = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else default_root
    if not target.is_dir():
        print(f"ERROR: Not a directory: {target}")
        return 1

    score, lines = audit_project(target)
    print(f"=== Documentation & Reproducibility Audit: {target.name} ===")
    for line in lines:
        print(" ", line)
    print(f"Total Hygiene Score: {score}/100")

    assert score >= 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
