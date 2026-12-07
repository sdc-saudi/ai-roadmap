#!/usr/bin/env python3
"""Station 01 Example: Linux deployment CLI diagnostic toolkit (env, ports, paths, logs, exit policy)."""

from __future__ import annotations

import re
from dataclasses import dataclass

SECRET_KEY_RE = re.compile(r"(KEY|SECRET|TOKEN|PASSWORD)", re.IGNORECASE)
ALLOWED_ENVS = {"dev", "staging", "prod"}


@dataclass(frozen=True)
class ProcessRecord:
    pid: int
    command: str
    port: int | None


@dataclass(frozen=True)
class PathMeta:
    path: str
    exists: bool
    readable: bool
    size_bytes: int


@dataclass(frozen=True)
class HostSnapshot:
    name: str
    env: dict[str, str]
    processes: list[ProcessRecord]
    paths: dict[str, PathMeta]
    logs: list[str]
    startup_script: list[str]


def redact_env_value(key: str, value: str) -> str:
    """Mask sensitive environment variables before printing diagnostics."""
    if SECRET_KEY_RE.search(key):
        return "***REDACTED***"
    return value


def validate_env(env: dict[str, str], required: tuple[str, ...]) -> list[str]:
    issues: list[str] = []
    for key in required:
        if not env.get(key, "").strip():
            issues.append(f"Missing required env var: {key}")

    model_env = env.get("MODEL_ENV", "").strip()
    if model_env and model_env not in ALLOWED_ENVS:
        issues.append(f"Invalid MODEL_ENV={model_env!r}; expected one of {sorted(ALLOWED_ENVS)}")

    port_raw = env.get("PORT", "").strip()
    if port_raw:
        if not port_raw.isdigit() or not (1024 <= int(port_raw) <= 65535):
            issues.append(f"PORT must be an integer in [1024, 65535], got {port_raw!r}")
    return issues


def check_ports_and_paths(snapshot: HostSnapshot, target_port: int, model_path: str) -> list[str]:
    issues: list[str] = []
    for proc in snapshot.processes:
        if proc.port == target_port:
            issues.append(f"Port {target_port} already bound by pid={proc.pid} ({proc.command})")

    meta = snapshot.paths.get(model_path)
    if meta is None or not meta.exists:
        issues.append(f"Model artifact path missing: {model_path}")
    elif not meta.readable:
        issues.append(f"Model artifact lacks read permission: {model_path}")
    elif meta.size_bytes <= 0:
        issues.append(f"Model artifact is empty (0 bytes): {model_path}")
    return issues


def filter_logs(logs: list[str], levels: tuple[str, ...] = ("ERROR", "WARN")) -> list[str]:
    return [line for line in logs if any(f"[{lvl}]" in line for lvl in levels)]


def check_exit_policy(script_lines: list[str]) -> list[str]:
    issues: list[str] = []
    joined = "\n".join(line.strip() for line in script_lines)
    if "set -euo pipefail" not in joined:
        issues.append("Startup script must enable 'set -euo pipefail' to fail fast.")
    for idx, line in enumerate(script_lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "|| true" in stripped:
            issues.append(f"Line {idx} suppresses non-zero exit code with '|| true': {stripped}")
    return issues


def run_diagnostic(snapshot: HostSnapshot) -> tuple[int, list[str], dict[str, int]]:
    issues: list[str] = []
    issues.extend(validate_env(snapshot.env, ("MODEL_ENV", "PORT", "MODEL_PATH")))

    port_val = int(snapshot.env["PORT"]) if snapshot.env.get("PORT", "").isdigit() else 8000
    model_path = snapshot.env.get("MODEL_PATH", "/opt/models/model.bin")
    issues.extend(check_ports_and_paths(snapshot, port_val, model_path))
    issues.extend(check_exit_policy(snapshot.startup_script))

    flagged_logs = filter_logs(snapshot.logs)
    summary = {
        "errors": sum(1 for ln in flagged_logs if "[ERROR]" in ln),
        "warnings": sum(1 for ln in flagged_logs if "[WARN]" in ln),
        "issues": len(issues),
    }
    exit_code = 0 if not issues else 1
    return exit_code, issues, summary


def main() -> int:
    healthy_host = HostSnapshot(
        name="prod-node-01",
        env={
            "MODEL_ENV": "prod",
            "PORT": "8000",
            "MODEL_PATH": "/opt/models/churn_v2.bin",
            "REGISTRY_API_TOKEN": "tok_live_987654",
        },
        processes=[ProcessRecord(101, "systemd-journald", None), ProcessRecord(412, "nginx", 443)],
        paths={"/opt/models/churn_v2.bin": PathMeta("/opt/models/churn_v2.bin", True, True, 4_250_000)},
        logs=[
            "2026-01-10T10:00:01Z [INFO] Boot check started",
            "2026-01-10T10:00:02Z [INFO] Model weights verified",
        ],
        startup_script=[
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            "python3 -m app.server --port \"$PORT\"",
        ],
    )

    broken_host = HostSnapshot(
        name="staging-broken-02",
        env={"MODEL_ENV": "staging", "PORT": "8000", "MODEL_PATH": "/opt/models/missing.bin"},
        processes=[ProcessRecord(991, "python3 old_server.py", 8000)],
        paths={},
        logs=[
            "2026-01-10T10:01:00Z [INFO] Starting container",
            "2026-01-10T10:01:02Z [WARN] Slow NFS mount detected",
            "2026-01-10T10:01:03Z [ERROR] Address 0.0.0.0:8000 already in use",
        ],
        startup_script=[
            "#!/usr/bin/env bash",
            "pytest -q || true",
            "python3 -m app.server",
        ],
    )

    for snap in (healthy_host, broken_host):
        safe_env = {k: redact_env_value(k, v) for k, v in snap.env.items()}
        code, issues, summary = run_diagnostic(snap)
        print(f"=== Host: {snap.name} | exit_code={code} | summary={summary} ===")
        print("  Sanitized env:", safe_env)
        for iss in issues:
            print("  [ISSUE]", iss)

    code_ok, issues_ok, _ = run_diagnostic(healthy_host)
    code_bad, issues_bad, sum_bad = run_diagnostic(broken_host)
    assert code_ok == 0 and issues_ok == []
    assert redact_env_value("REGISTRY_API_TOKEN", "secret123") == "***REDACTED***"
    assert code_bad == 1 and len(issues_bad) >= 4
    assert sum_bad["errors"] == 1 and sum_bad["warnings"] == 1
    print("\nAll Linux deployment CLI diagnostic checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
