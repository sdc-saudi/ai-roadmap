#!/usr/bin/env python3
"""Station 04 Example: Dockerfile best-practices linter, .dockerignore checker & image footprint estimator."""

from __future__ import annotations

import re
from pathlib import Path

SECRET_RE = re.compile(r"(API_KEY|SECRET|PASSWORD|TOKEN)\s*=\s*\S+", re.IGNORECASE)


def lint_dockerfile(dockerfile_text: str) -> list[str]:
    issues: list[str] = []
    lines = [ln.strip() for ln in dockerfile_text.splitlines() if ln.strip() and not ln.strip().startswith("#")]

    from_lines = [ln for ln in lines if ln.upper().startswith("FROM ")]
    if not from_lines:
        issues.append("Missing FROM instruction.")
    for fl in from_lines:
        image_ref = fl.split()[1]
        if ":latest" in image_ref.lower() or ":" not in image_ref:
            issues.append(f"Base image must pin a specific version tag (no :latest/untagged): {image_ref}")

    has_multistage = any(" AS " in ln.upper() for ln in from_lines) and any(
        "--from=" in ln.lower() for ln in lines if ln.upper().startswith("COPY ")
    )
    if not has_multistage:
        issues.append("Use a multi-stage build (FROM ... AS builder + COPY --from=...) to slim runtime image.")

    non_root = [ln for ln in lines if ln.upper().startswith("USER ") and "root" not in ln.lower()]
    if not non_root:
        issues.append("Container must switch to a non-root USER before CMD/ENTRYPOINT.")

    req_copy_idx = next((i for i, ln in enumerate(lines) if ln.upper().startswith("COPY ") and "requirements" in ln.lower()), None)
    pip_idx = next((i for i, ln in enumerate(lines) if "pip install" in ln.lower()), None)
    app_copy_idx = next(
        (
            i
            for i, ln in enumerate(lines)
            if ln.upper().startswith("COPY ") and "requirements" not in ln.lower() and "--from=" not in ln.lower()
        ),
        None,
    )
    if req_copy_idx is None or pip_idx is None or app_copy_idx is None or not (req_copy_idx < pip_idx < app_copy_idx):
        issues.append("Order layers for cache reuse: COPY requirements -> pip install -> COPY app source.")

    if pip_idx is not None and "--no-cache-dir" not in lines[pip_idx]:
        issues.append("Add '--no-cache-dir' to pip install to prevent wheel cache bloat.")

    if not any(ln.upper().startswith("HEALTHCHECK ") for ln in lines):
        issues.append("Define a HEALTHCHECK instruction for container orchestrator readiness.")

    for ln in lines:
        if SECRET_RE.search(ln):
            issues.append(f"Hardcoded secret detected in image layer: {ln}")

    return issues


def lint_dockerignore(ignore_text: str) -> list[str]:
    entries = {ln.strip() for ln in ignore_text.splitlines() if ln.strip() and not ln.strip().startswith("#")}
    required = {".git", "__pycache__", ".venv", ".env"}
    missing = sorted(required - entries)
    return [f"Missing '{item}' in .dockerignore" for item in missing]


def estimate_image_footprint_mb(dockerfile_text: str, has_clean_dockerignore: bool) -> int:
    lower = dockerfile_text.lower()
    base_mb = 145 if "-slim" in lower else (75 if "-alpine" in lower else 920)
    deps_mb = 55
    pip_cache_mb = 0 if "--no-cache-dir" in lower else 110
    build_tools_mb = 0 if "--from=" in lower else 180
    context_bloat_mb = 5 if has_clean_dockerignore else 220
    return base_mb + deps_mb + pip_cache_mb + build_tools_mb + context_bloat_mb


def main() -> int:
    ref_path = Path(__file__).resolve().parent / "Dockerfile.reference"
    ref_text = ref_path.read_text(encoding="utf-8")
    good_ignore = ".git\n__pycache__\n.venv\n.env\n*.pyc\n"

    ref_issues = lint_dockerfile(ref_text)
    ignore_issues = lint_dockerignore(good_ignore)
    ref_size = estimate_image_footprint_mb(ref_text, has_clean_dockerignore=len(ignore_issues) == 0)
    print(f"Reference Dockerfile issues: {ref_issues} | .dockerignore issues: {ignore_issues} | est={ref_size} MB")

    naive_dockerfile = """
FROM python:latest
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
ENV API_KEY=sk-hardcoded-999
CMD ["python", "app.py"]
"""
    naive_issues = lint_dockerfile(naive_dockerfile)
    naive_ignore_issues = lint_dockerignore("__pycache__\n")
    naive_size = estimate_image_footprint_mb(naive_dockerfile, has_clean_dockerignore=False)
    print(f"\nNaive Dockerfile issues ({len(naive_issues)}):")
    for iss in naive_issues:
        print(" ", "-", iss)
    print(f"Naive .dockerignore missing: {naive_ignore_issues} | est={naive_size} MB")

    assert ref_issues == []
    assert ignore_issues == []
    assert ref_size <= 220
    assert len(naive_issues) >= 6
    assert len(naive_ignore_issues) == 3
    assert naive_size > 1200
    print("\nAll Dockerfile linting & image footprint checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
