#!/usr/bin/env python3
"""Module 01 Engineering Tool: Python environment, uv tooling, and .env hygiene validator.

Checks:
1. Python runtime version (>= 3.11 recommended), active virtualenv isolation, and CLI tools (uv, git, pip).
2. Strict `.env` file validation against a committed `.env.example` schema:
   - Missing required keys declared in `.env.example`
   - Malformed lines (missing '=', invalid identifier, unbalanced quotes, unquoted whitespace)
   - Unreplaced placeholder values (`YOUR_API_KEY`, `CHANGE_ME`, `REPLACE_ME`, `<...>`)
   - Accidental live secret token leaks (`sk-...`, `ghp_...`, `hf_...`, `AKIA...`)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import re
import shutil
import sys
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

VALID_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

PLACEHOLDER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^your[_-]", re.IGNORECASE),
    re.compile(r"(?:^|[_-])(?:placeholder|change[_-]?me|replace[_-]?me|todo|dummy|insert[_-]?here)(?:$|[_-])", re.IGNORECASE),
    re.compile(r"^<[^<>]+>$"),
    re.compile(r"^sk-(?:your|test|dummy|placeholder)[A-Za-z0-9_-]*$", re.IGNORECASE),
    re.compile(r"^x{4,}$", re.IGNORECASE),
)

SECRET_TOKEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_or_anthropic_key", re.compile(r"^sk-(?:proj-|ant-|live-|svcacct-)?[A-Za-z0-9_-]{16,}$")),
    ("github_pat", re.compile(r"^(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}$")),
    ("github_fine_grained_pat", re.compile(r"^github_pat_[A-Za-z0-9_]{20,}$")),
    ("huggingface_token", re.compile(r"^hf_[A-Za-z0-9]{20,}$")),
    ("aws_access_key", re.compile(r"^AKIA[0-9A-Z]{16}$")),
)


@dataclass(frozen=True)
class EnvValidationResult:
    """Structured result for `.env` syntax, schema parity, placeholder, and secret-leak checks."""

    env_path: str
    ok: bool
    parsed_keys: tuple[str, ...]
    missing_keys: tuple[str, ...]
    malformed_lines: tuple[str, ...]
    placeholder_keys: tuple[str, ...]
    secret_leak_keys: tuple[str, ...]
    issues: tuple[str, ...]


def in_virtualenv() -> bool:
    """Return True when running inside a venv, uv virtualenv, or conda environment."""
    return sys.prefix != getattr(sys, "base_prefix", sys.prefix)


def check_packages(names: Iterable[str]) -> dict[str, bool]:
    """Check whether specified Python packages are importable in the current interpreter."""
    return {name: importlib.util.find_spec(name) is not None for name in names}


def detect_cli_tools(tools: Iterable[str] = ("uv", "git", "python3", "pip")) -> dict[str, str | None]:
    """Return resolved executable paths for core developer CLI tools."""
    return {tool: shutil.which(tool) for tool in tools}


def _strip_matching_quotes(raw_value: str) -> tuple[str | None, str | None]:
    """Validate and unwrap optional single/double quotes around a `.env` value.

    Returns (unwrapped_value, error_reason).
    """
    value = raw_value.strip()
    if not value:
        return "", None

    if value[0] in {"'", '"'}:
        quote = value[0]
        if len(value) < 2 or value[-1] != quote:
            return None, f"unbalanced {quote} quote"
        inner = value[1:-1]
        if quote == '"' and re.search(r'(?<!\\)"', inner):
            return None, "unescaped inner double quote"
        if quote == "'" and "'" in inner:
            return None, "unescaped inner single quote"
        return inner, None

    if value[-1] in {"'", '"'}:
        return None, f"unbalanced trailing {value[-1]} quote"

    # Reject unquoted values containing raw whitespace (common .env parsing bug)
    if any(ch.isspace() for ch in value):
        return None, "unquoted whitespace in value (wrap value in double quotes)"

    return value, None


def _parse_env_lines(path: Path) -> tuple[dict[str, str], list[str]]:
    """Parse a `.env` file strictly, returning (key_to_value, malformed_line_errors)."""
    parsed: dict[str, str] = {}
    malformed: list[str] = []

    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()

        if "=" not in stripped:
            malformed.append(f"line {line_no}: missing '=' separator ({stripped!r})")
            continue

        key_raw, val_raw = stripped.split("=", 1)
        key = key_raw.strip()
        if not VALID_ENV_KEY_RE.fullmatch(key):
            malformed.append(f"line {line_no}: invalid environment variable name {key!r}")
            continue

        unwrapped, err = _strip_matching_quotes(val_raw)
        if err is not None or unwrapped is None:
            malformed.append(f"line {line_no} ({key}): {err}")
            continue

        parsed[key] = unwrapped

    return parsed, malformed


def is_placeholder_value(value: str) -> bool:
    """Return True if a value looks like an unreplaced template placeholder."""
    val = value.strip()
    if not val:
        return False
    return any(pat.search(val) for pat in PLACEHOLDER_PATTERNS)


def detect_secret_leak_kind(value: str) -> str | None:
    """Return the matched credential type if value matches a live API token pattern."""
    val = value.strip()
    if not val or is_placeholder_value(val):
        return None
    for kind, pat in SECRET_TOKEN_PATTERNS:
        if pat.fullmatch(val):
            return kind
    return None


def validate_env_file(
    env_path: Path,
    example_path: Path | None = None,
    *,
    allow_live_secrets: bool = False,
) -> EnvValidationResult:
    """Validate a `.env` file against syntax rules, optional `.env.example` schema, placeholders, and secret leaks.

    Args:
        env_path: Path to the `.env` (or `.env.example`) file to inspect.
        example_path: Optional path to the committed `.env.example` template defining required keys.
        allow_live_secrets: Set True only when validating a local, git-ignored `.env` that legitimately
            holds developer secrets. Leave False (default) for CI/template/repo leak checks.
    """
    issues: list[str] = []
    if not env_path.is_file():
        issues.append(f"Environment file not found: {env_path}")
        return EnvValidationResult(
            env_path=str(env_path),
            ok=False,
            parsed_keys=(),
            missing_keys=(),
            malformed_lines=(),
            placeholder_keys=(),
            secret_leak_keys=(),
            issues=tuple(issues),
        )

    parsed, malformed = _parse_env_lines(env_path)
    issues.extend(f"malformed: {m}" for m in malformed)

    missing_keys: list[str] = []
    if example_path is not None:
        if not example_path.is_file():
            issues.append(f"Example template file not found: {example_path}")
        else:
            example_parsed, example_malformed = _parse_env_lines(example_path)
            for em in example_malformed:
                issues.append(f"template malformed: {em}")
            for req_key, default_val in example_parsed.items():
                if req_key not in parsed:
                    missing_keys.append(req_key)
                    issues.append(f"missing key declared in {example_path.name}: {req_key}")
                elif default_val and not parsed[req_key].strip():
                    missing_keys.append(req_key)
                    issues.append(f"required non-empty key is blank: {req_key}")

    placeholder_keys: list[str] = []
    secret_leak_keys: list[str] = []
    for key, val in parsed.items():
        if is_placeholder_value(val):
            placeholder_keys.append(key)
            issues.append(f"unreplaced placeholder value for {key}={val!r}")
        else:
            leak_kind = detect_secret_leak_kind(val)
            if leak_kind is not None and not allow_live_secrets:
                secret_leak_keys.append(key)
                issues.append(
                    f"accidental secret leak detected in {key} (pattern={leak_kind}); "
                    "never commit live API tokens to tracked files"
                )

    return EnvValidationResult(
        env_path=str(env_path),
        ok=len(issues) == 0,
        parsed_keys=tuple(parsed.keys()),
        missing_keys=tuple(dict.fromkeys(missing_keys)),
        malformed_lines=tuple(malformed),
        placeholder_keys=tuple(placeholder_keys),
        secret_leak_keys=tuple(secret_leak_keys),
        issues=tuple(issues),
    )


def collect_environment_report(
    env_path: Path | None = None,
    example_path: Path | None = None,
    *,
    allow_live_secrets: bool = False,
) -> dict[str, object]:
    """Collect full structured runtime, tooling, package, and optional `.env` diagnostics."""
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    report: dict[str, object] = {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python_version": py_ver,
        "python_supported": sys.version_info >= (3, 11),
        "python_executable": sys.executable,
        "isolated_env": in_virtualenv(),
        "cli_tools": detect_cli_tools(),
        "packages": check_packages(("yaml", "numpy", "pandas", "matplotlib", "pydantic", "httpx", "pytest")),
    }
    if env_path is not None:
        report["env_validation"] = asdict(
            validate_env_file(env_path, example_path, allow_live_secrets=allow_live_secrets)
        )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect Python/uv environment health and validate .env hygiene."
    )
    parser.add_argument(
        "--env",
        type=Path,
        default=None,
        help="Path to a .env file to validate (defaults to auditing bundled sample.env.example).",
    )
    parser.add_argument(
        "--example",
        type=Path,
        default=None,
        help="Optional .env.example template defining required keys.",
    )
    parser.add_argument(
        "--allow-live-secrets",
        action="store_true",
        help="Permit live API token formats when validating a local, git-ignored .env file.",
    )
    parser.add_argument(
        "--strict-venv",
        action="store_true",
        help="Exit non-zero if running outside an isolated virtualenv (.venv).",
    )
    parser.add_argument("--json", action="store_true", help="Emit diagnostics as JSON.")
    args = parser.parse_args(argv)

    default_example = Path(__file__).with_name("sample.env.example")
    target_env = args.env if args.env is not None else default_example
    target_example = args.example if args.example is not None else (default_example if args.env is not None else None)

    report = collect_environment_report(
        env_path=target_env,
        example_path=target_example,
        allow_live_secrets=args.allow_live_secrets,
    )

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print("=== SDC Environment & .env Health Check ===")
        print(f"OS / Platform     : {report['os']}")
        print(f"Python Version    : {report['python_version']}")
        print(f"Python Executable : {report['python_executable']}")
        iso = "YES (isolated virtualenv active)" if report["isolated_env"] else "NO (system/global Python)"
        print(f"Isolated Env      : {iso}")

        print("\nCLI Tools:")
        for tool, path in report["cli_tools"].items():  # type: ignore[union-attr]
            print(f"  - {tool:<8}: {path or 'not found'}")

        print("\nCommon AI/Data Packages:")
        for pkg, installed in report["packages"].items():  # type: ignore[union-attr]
            print(f"  - {pkg:<12}: {'installed' if installed else 'not installed'}")

        env_res = report["env_validation"]
        assert isinstance(env_res, dict)
        print(f"\n.env Hygiene Check ({env_res['env_path']}):")
        print(f"  - Status        : {'PASS' if env_res['ok'] else 'FAIL'}")
        print(f"  - Parsed keys   : {', '.join(env_res['parsed_keys']) or '(none)'}")
        for issue in env_res["issues"]:
            print(f"  - ISSUE         : {issue}")

    ok = bool(report["python_supported"]) and bool(report["env_validation"]["ok"])  # type: ignore[index]
    if args.strict_venv and not report["isolated_env"]:
        ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
