#!/usr/bin/env python3
"""Station 16 Example: Automated Dockerfile security auditor and CI prompt regression gate."""

from __future__ import annotations

import re
from pathlib import Path


def audit_dockerfile(dockerfile_text: str) -> list[str]:
    """Return list of security/best-practice violations in a Dockerfile."""
    issues: list[str] = []
    lines = [ln.strip() for ln in dockerfile_text.splitlines() if ln.strip() and not ln.strip().startswith("#")]

    from_lines = [ln for ln in lines if ln.upper().startswith("FROM ")]
    if not from_lines or ":latest" in from_lines[0].lower():
        issues.append("Base image must pin a specific version tag (avoid :latest).")

    if not any(ln.upper().startswith("USER ") and "root" not in ln.lower() for ln in lines):
        issues.append("Container must switch to a non-root USER before CMD/ENTRYPOINT.")

    if not any(ln.upper().startswith("HEALTHCHECK ") for ln in lines):
        issues.append("Dockerfile should define a HEALTHCHECK instruction.")

    secret_re = re.compile(r"(OPENAI_API_KEY|API_KEY|SECRET|PASSWORD)\s*=\s*\S+", re.I)
    for ln in lines:
        if secret_re.search(ln):
            issues.append(f"Hardcoded secret detected in Dockerfile line: {ln}")

    return issues


def run_ci_eval_gate(eval_scores: list[float], min_avg: float = 0.85) -> bool:
    avg = sum(eval_scores) / max(len(eval_scores), 1)
    return avg >= min_avg


def main() -> int:
    ref_path = Path(__file__).resolve().parent / "Dockerfile.reference"
    ref_issues = audit_dockerfile(ref_path.read_text(encoding="utf-8"))
    print("Reference Dockerfile audit issues:", ref_issues)
    assert ref_issues == []

    bad_dockerfile = "FROM python:latest\nENV OPENAI_API_KEY=sk-12345\nCOPY . .\nCMD [\"python\", \"app.py\"]\n"
    bad_issues = audit_dockerfile(bad_dockerfile)
    print("Insecure Dockerfile caught:", bad_issues)
    assert len(bad_issues) == 4

    assert run_ci_eval_gate([0.9, 0.88, 0.92], min_avg=0.85) is True
    assert run_ci_eval_gate([0.7, 0.75, 0.80], min_avg=0.85) is False
    print("All CI/CD gate & container security checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
