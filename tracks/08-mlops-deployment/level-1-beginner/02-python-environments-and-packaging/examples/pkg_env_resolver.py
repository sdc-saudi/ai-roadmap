#!/usr/bin/env python3
"""Station 02 Example: SemVer constraint resolver, lockfile conflict detector & pyproject.toml verifier."""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass

DEP_RE = re.compile(r"^([a-zA-Z0-9_.-]+)\s*(.*)$")
DEV_ONLY_PACKAGES = {"pytest", "ruff", "black", "mypy", "coverage"}


@dataclass(frozen=True, order=True)
class SemVer:
    major: int
    minor: int
    patch: int

    @classmethod
    def parse(cls, raw: str) -> SemVer:
        parts = [int(p) for p in raw.strip().split(".")]
        while len(parts) < 3:
            parts.append(0)
        if len(parts) != 3:
            raise ValueError(f"Invalid SemVer string: {raw!r}")
        return cls(parts[0], parts[1], parts[2])


def satisfies_single(version: SemVer, spec: str) -> bool:
    spec = spec.strip()
    if spec.startswith("~="):
        raw_v = spec[2:].strip()
        parts = [int(p) for p in raw_v.split(".")]
        base = SemVer.parse(raw_v)
        upper = SemVer(base.major, base.minor + 1, 0) if len(parts) >= 3 else SemVer(base.major + 1, 0, 0)
        return base <= version < upper
    for op in ("==", ">=", "<=", ">", "<"):
        if spec.startswith(op):
            target = SemVer.parse(spec[len(op) :])
            return {
                "==": version == target,
                ">=": version >= target,
                "<=": version <= target,
                ">": version > target,
                "<": version < target,
            }[op]
    raise ValueError(f"Unsupported version specifier: {spec!r}")


def satisfies(version_str: str, constraint_expr: str) -> bool:
    if not constraint_expr.strip():
        return True
    ver = SemVer.parse(version_str)
    return all(satisfies_single(ver, part) for part in constraint_expr.split(",") if part.strip())


def parse_dep_line(dep_line: str) -> tuple[str, str]:
    match = DEP_RE.match(dep_line.strip())
    if not match:
        raise ValueError(f"Invalid dependency declaration: {dep_line!r}")
    return match.group(1).lower(), match.group(2).strip()


def detect_lock_conflicts(
    requirements: list[str],
    lockfile: dict[str, dict[str, str]],
) -> list[str]:
    issues: list[str] = []
    for req in requirements:
        pkg, expr = parse_dep_line(req)
        entry = lockfile.get(pkg)
        if entry is None:
            issues.append(f"Missing locked package: {pkg}")
            continue
        locked_ver = entry.get("version", "")
        sha = entry.get("sha256", "")
        if not sha or len(sha) != 64:
            issues.append(f"Package {pkg}=={locked_ver} lacks valid 64-char SHA-256 lock hash")
        if not satisfies(locked_ver, expr):
            issues.append(f"Conflict for {pkg}: locked {locked_ver} violates constraint '{expr}'")
    return issues


def verify_pyproject(toml_text: str) -> list[str]:
    issues: list[str] = []
    data = tomllib.loads(toml_text)
    project = data.get("project", {})
    if not project.get("name") or not project.get("version"):
        issues.append("pyproject.toml [project] must define both 'name' and 'version'.")
    req_py = str(project.get("requires-python", ""))
    if not req_py or not any(op in req_py for op in (">=", "==")):
        issues.append("[project].requires-python must constrain minimum Python version (e.g. '>=3.12').")

    deps = project.get("dependencies", [])
    for dep in deps:
        pkg, expr = parse_dep_line(dep)
        if not expr:
            issues.append(f"Unpinned runtime dependency '{pkg}' without version constraints.")
        if pkg in DEV_ONLY_PACKAGES:
            issues.append(f"Dev-only package '{pkg}' leaked into runtime [project].dependencies.")
    return issues


def main() -> int:
    clean_pyproject = """
[build-system]
requires = ["setuptools>=69.0"]
build-backend = "setuptools.build_meta"

[project]
name = "churn-inference-api"
version = "0.4.1"
requires-python = ">=3.12,<3.13"
dependencies = [
    "fastapi>=0.115.0,<0.116.0",
    "pydantic~=2.9.0",
    "uvicorn==0.32.0",
]

[project.optional-dependencies]
dev = ["pytest>=8.3.0"]
"""
    clean_lock = {
        "fastapi": {"version": "0.115.4", "sha256": "a" * 64},
        "pydantic": {"version": "2.9.2", "sha256": "b" * 64},
        "uvicorn": {"version": "0.32.0", "sha256": "c" * 64},
    }
    reqs = tomllib.loads(clean_pyproject)["project"]["dependencies"]
    py_issues_ok = verify_pyproject(clean_pyproject)
    lock_issues_ok = detect_lock_conflicts(reqs, clean_lock)
    print("Clean pyproject issues:", py_issues_ok)
    print("Clean lockfile issues :", lock_issues_ok)

    broken_pyproject = """
[project]
name = "broken-ml-app"
version = "0.1.0"
dependencies = [
    "fastapi",
    "pydantic~=2.9.0",
    "pytest>=8.0.0",
]
"""
    broken_lock = {
        "fastapi": {"version": "0.116.0", "sha256": "short"},
        "pydantic": {"version": "2.10.0", "sha256": "d" * 64},
    }
    py_issues_bad = verify_pyproject(broken_pyproject)
    lock_issues_bad = detect_lock_conflicts(
        ["fastapi>=0.115.0,<0.116.0", "pydantic~=2.9.0", "uvicorn==0.32.0"],
        broken_lock,
    )
    print("\nBroken pyproject issues:", py_issues_bad)
    print("Broken lockfile issues :", lock_issues_bad)

    assert py_issues_ok == [] and lock_issues_ok == []
    assert satisfies("2.9.2", "~=2.9.0") is True
    assert satisfies("2.10.0", "~=2.9.0") is False
    assert len(py_issues_bad) == 3
    assert len(lock_issues_bad) == 4
    print("\nAll Python environment & packaging checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
