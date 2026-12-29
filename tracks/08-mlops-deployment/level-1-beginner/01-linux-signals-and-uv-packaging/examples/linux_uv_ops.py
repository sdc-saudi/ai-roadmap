#!/usr/bin/env python3
"""Station 01 Lab: Linux OS Diagnostics, POSIX SIGTERM Graceful Drain & uv/PEP 440 Packaging.

Demonstrates real production deployment primitives with zero fake simulators:
1. Real disk usage inspection (`shutil.disk_usage`) & environment secret masking.
2. Real ephemeral OS socket binding (`socket.bind(("127.0.0.1", 0))`) and port collision probes.
3. Real `subprocess.run` pre-flight command execution and shell strict-mode (`set -euo pipefail`) audit.
4. Real POSIX `SIGTERM` signal handling & thread-safe in-flight request draining (zero `time.sleep`).
5. Real `pyproject.toml` validation via `tomllib` (hatchling, PEP 735 `[dependency-groups]`, uv CPU/CUDA indexes).
6. Real SHA-256 lockfile manifest verification on bundled files.
7. Real PEP 440 (`packaging.version.Version` & `SpecifierSet`) vs strict SemVer 2.0 comparison.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import tomllib
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from packaging.requirements import InvalidRequirement, Requirement
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version
from pydantic import BaseModel, ConfigDict

SENSITIVE_ENV_TOKENS = ("KEY", "SECRET", "TOKEN", "PASSWORD", "CREDENTIAL", "PRIVATE")
DEV_ONLY_PACKAGES = {"pytest", "pytest-xdist", "pytest-asyncio", "ruff", "black", "mypy", "flake8", "isort"}
STRICT_SEMVER_RE = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?$"
)


class ServiceDrainingError(RuntimeError):
    """Raised when a new request arrives after POSIX SIGTERM triggered graceful draining."""


class DiskUsageReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    total_gb: float
    used_gb: float
    free_gb: float
    used_pct: float
    healthy: bool


class EnvAuditReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    missing_keys: list[str]
    sanitized_env: dict[str, str]
    redacted_keys: list[str]
    ok: bool


class SubprocessResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    command: list[str]
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    ok: bool


class PyprojectAuditReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_name: str
    requires_python: str | None
    build_backend: str | None
    uses_hatchling: bool
    dependency_groups: list[str]
    uv_indexes: list[str]
    issues: list[str]
    ok: bool


class LockIntegrityReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    manifest_path: str
    verified_files: list[str]
    missing_files: list[str]
    mismatched_files: list[str]
    ok: bool


class Pep440ResolutionItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requirement: str
    package: str
    installed_version: str | None
    satisfied: bool
    is_prerelease: bool = False
    is_postrelease: bool = False
    is_devrelease: bool = False
    epoch: int = 0
    strict_semver_compatible: bool = False
    reason: str = ""


class ShutdownSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    draining: bool
    received_signals: list[int]
    in_flight: int
    completed_requests: int
    rejected_requests: int


# ---------------------------------------------------------------------------
# 1. Real OS Disk, Env Secret Masking, Socket Port Probing & Subprocess Audit
# ---------------------------------------------------------------------------


def inspect_disk_usage(
    path: Path | str = ".",
    *,
    min_free_gb: float = 0.05,
    max_used_pct: float = 98.0,
) -> DiskUsageReport:
    """Measure real filesystem capacity using `shutil.disk_usage`."""
    target = Path(path).resolve()
    usage = shutil.disk_usage(target)
    gib = float(1024**3)
    total_gb = round(usage.total / gib, 3)
    used_gb = round(usage.used / gib, 3)
    free_gb = round(usage.free / gib, 3)
    used_pct = round((usage.used / usage.total) * 100.0, 2) if usage.total > 0 else 100.0
    healthy = free_gb >= min_free_gb and used_pct <= max_used_pct
    return DiskUsageReport(
        path=str(target),
        total_gb=total_gb,
        used_gb=used_gb,
        free_gb=free_gb,
        used_pct=used_pct,
        healthy=healthy,
    )


def inspect_env_safely(
    env: Mapping[str, str],
    required_keys: Sequence[str],
) -> EnvAuditReport:
    """Validate required environment keys while masking secrets before logging."""
    missing = [k for k in required_keys if not str(env.get(k, "")).strip()]
    sanitized: dict[str, str] = {}
    redacted: list[str] = []
    for k in sorted(env):
        upper_k = k.upper()
        if any(tok in upper_k for tok in SENSITIVE_ENV_TOKENS):
            sanitized[k] = "***REDACTED***"
            redacted.append(k)
        else:
            sanitized[k] = str(env[k])
    return EnvAuditReport(
        missing_keys=missing,
        sanitized_env=sanitized,
        redacted_keys=redacted,
        ok=len(missing) == 0,
    )


def allocate_ephemeral_port(host: str = "127.0.0.1") -> int:
    """Bind a real OS ephemeral TCP socket on port 0 and return an available port number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def is_port_available(port: int, host: str = "127.0.0.1") -> bool:
    """Probe real TCP port availability on the host OS via socket bind."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


def run_preflight_command(
    argv: Sequence[str],
    *,
    cwd: Path | str | None = None,
    timeout_s: float = 10.0,
) -> SubprocessResult:
    """Execute a real command via `subprocess.run` and capture exit status and streams."""
    cmd = list(argv)
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return SubprocessResult(
            command=cmd,
            exit_code=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            timed_out=False,
            ok=proc.returncode == 0,
        )
    except subprocess.TimeoutExpired as exc:
        return SubprocessResult(
            command=cmd,
            exit_code=124,
            stdout=str(exc.stdout or ""),
            stderr=str(exc.stderr or ""),
            timed_out=True,
            ok=False,
        )


def audit_shell_script_safety(script_text: str) -> list[str]:
    """Verify shell deployment scripts enforce strict mode and avoid silent error masking."""
    issues: list[str] = []
    lines = [ln.strip() for ln in script_text.splitlines() if ln.strip()]
    has_strict = False
    for ln in lines:
        if ln.startswith("set "):
            tokens = ln.split()[1:]
            short_flags = "".join(tok[1:] for tok in tokens if tok.startswith("-") and not tok.startswith("--"))
            has_e = "e" in short_flags
            has_u = "u" in short_flags
            has_pipefail = "pipefail" in tokens
            if has_e and has_u and has_pipefail:
                has_strict = True
                break
    if not has_strict:
        issues.append("Missing strict Bash header: set -euo pipefail")
    for idx, ln in enumerate(lines, start=1):
        if ln.startswith("#"):
            continue
        if "|| true" in ln or "|| :" in ln:
            issues.append(f"Line {idx}: silent exit-code masking detected ({ln!r})")
    return issues


# ---------------------------------------------------------------------------
# 2. Real POSIX SIGTERM Graceful Shutdown & In-Flight Request Draining
# ---------------------------------------------------------------------------


class GracefulShutdownController:
    """POSIX SIGTERM controller that stops new admissions and drains in-flight requests cleanly."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._draining = False
        self._in_flight = 0
        self._completed = 0
        self._rejected = 0
        self._received_signals: list[int] = []
        self._prev_handlers: dict[int, Any] = {}

    def handle_signal(self, signum: int, _frame: Any = None) -> None:
        """POSIX signal handler transitioning the service into draining state."""
        with self._cond:
            self._received_signals.append(int(signum))
            self._draining = True
            self._cond.notify_all()

    @contextlib.contextmanager
    def install_posix_handlers(
        self, signals_to_catch: Sequence[int] = (signal.SIGTERM,)
    ) -> Iterator[GracefulShutdownController]:
        """Register real POSIX signal handlers and guarantee restoration on exit."""
        previous: dict[int, Any] = {}
        for sig in signals_to_catch:
            previous[sig] = signal.getsignal(sig)
            signal.signal(sig, self.handle_signal)
        self._prev_handlers = previous
        try:
            yield self
        finally:
            for sig, prev in previous.items():
                signal.signal(sig, prev)
            self._prev_handlers = {}

    @contextlib.contextmanager
    def track_request(self) -> Iterator[None]:
        """Admit a request if healthy, or reject immediately with `ServiceDrainingError` once SIGTERM arrived."""
        with self._cond:
            if self._draining:
                self._rejected += 1
                raise ServiceDrainingError("Service is draining after SIGTERM; rejecting new request.")
            self._in_flight += 1
        try:
            yield
        finally:
            with self._cond:
                self._in_flight -= 1
                self._completed += 1
                if self._in_flight == 0:
                    self._cond.notify_all()

    def wait_for_drain(self, timeout_s: float = 5.0) -> bool:
        """Block via `threading.Condition` until all in-flight requests complete after shutdown trigger."""
        with self._cond:
            return self._cond.wait_for(lambda: self._draining and self._in_flight == 0, timeout=timeout_s)

    def snapshot(self) -> ShutdownSnapshot:
        with self._cond:
            return ShutdownSnapshot(
                draining=self._draining,
                received_signals=list(self._received_signals),
                in_flight=self._in_flight,
                completed_requests=self._completed,
                rejected_requests=self._rejected,
            )


# ---------------------------------------------------------------------------
# 3. Real `pyproject.toml` (PEP 735 + hatchling + uv indexes) & SHA-256 Lock Audit
# ---------------------------------------------------------------------------


def validate_pyproject_toml(pyproject_path: Path | str) -> PyprojectAuditReport:
    """Parse and audit an on-disk `pyproject.toml` via stdlib `tomllib`."""
    path = Path(pyproject_path)
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    issues: list[str] = []

    build_sys = data.get("build-system", {})
    build_backend = build_sys.get("build-backend")
    uses_hatchling = build_backend == "hatchling.build"
    if not uses_hatchling:
        issues.append(f"Expected hatchling.build backend, got {build_backend!r}")

    project = data.get("project", {})
    project_name = str(project.get("name", ""))
    if not project_name:
        issues.append("Missing [project].name")

    requires_python = project.get("requires-python")
    if not requires_python:
        issues.append("Missing [project].requires-python constraint")
    else:
        try:
            SpecifierSet(str(requires_python))
        except InvalidSpecifier as exc:
            issues.append(f"Invalid requires-python specifier {requires_python!r}: {exc}")

    runtime_deps = project.get("dependencies", [])
    if not runtime_deps:
        issues.append("Missing pinned runtime [project].dependencies")
    for raw_dep in runtime_deps:
        try:
            req = Requirement(str(raw_dep))
        except InvalidRequirement as exc:
            issues.append(f"Malformed dependency {raw_dep!r}: {exc}")
            continue
        if req.name.lower() in DEV_ONLY_PACKAGES:
            issues.append(f"Dev/test package {req.name!r} leaked into runtime [project].dependencies")
        if not str(req.specifier).strip():
            issues.append(f"Unpinned runtime dependency (missing PEP 440 specifier): {raw_dep!r}")

    dep_groups_raw = data.get("dependency-groups", {})
    dependency_groups = sorted(dep_groups_raw.keys()) if isinstance(dep_groups_raw, dict) else []
    if not dependency_groups:
        issues.append("Missing PEP 735 [dependency-groups] table (e.g. dev / ci)")

    uv_cfg = data.get("tool", {}).get("uv", {})
    raw_indexes = uv_cfg.get("index", []) if isinstance(uv_cfg, dict) else []
    uv_indexes: list[str] = []
    explicit_accelerator_index = False
    for idx in raw_indexes:
        if isinstance(idx, dict):
            name = str(idx.get("name", ""))
            url = str(idx.get("url", ""))
            if name:
                uv_indexes.append(name)
            if idx.get("explicit") is True and ("cpu" in url.lower() or "cu" in url.lower()):
                explicit_accelerator_index = True
    if not explicit_accelerator_index:
        issues.append("Missing explicit [[tool.uv.index]] CPU/CUDA wheel index pinning (explicit = true)")

    return PyprojectAuditReport(
        project_name=project_name,
        requires_python=requires_python,
        build_backend=build_backend,
        uses_hatchling=uses_hatchling,
        dependency_groups=dependency_groups,
        uv_indexes=uv_indexes,
        issues=issues,
        ok=len(issues) == 0,
    )


def compute_file_sha256(file_path: Path | str) -> str:
    """Compute hex SHA-256 digest of a file using chunked reads."""
    hasher = hashlib.sha256()
    with Path(file_path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_lock_manifest(manifest_path: Path | str, base_dir: Path | str | None = None) -> LockIntegrityReport:
    """Verify SHA-256 hashes of every artifact recorded in a lock manifest JSON file."""
    mpath = Path(manifest_path).resolve()
    root = Path(base_dir).resolve() if base_dir is not None else mpath.parent
    payload = json.loads(mpath.read_text(encoding="utf-8"))
    files_map: dict[str, str] = payload.get("files", {})

    verified: list[str] = []
    missing: list[str] = []
    mismatched: list[str] = []

    for rel_path, expected_sha in sorted(files_map.items()):
        target = root / rel_path
        if not target.is_file():
            missing.append(rel_path)
            continue
        actual_sha = compute_file_sha256(target)
        if actual_sha != expected_sha:
            mismatched.append(f"{rel_path} (expected {expected_sha[:12]}..., got {actual_sha[:12]}...)")
        else:
            verified.append(rel_path)

    return LockIntegrityReport(
        manifest_path=str(mpath),
        verified_files=verified,
        missing_files=missing,
        mismatched_files=mismatched,
        ok=not missing and not mismatched and len(verified) > 0,
    )


# ---------------------------------------------------------------------------
# 4. Real PEP 440 (`packaging`) vs Strict SemVer 2.0 Resolution
# ---------------------------------------------------------------------------


def evaluate_pep440_constraint(
    version_str: str,
    specifier_str: str,
    *,
    prereleases: bool | None = None,
) -> dict[str, Any]:
    """Evaluate a PEP 440 version string against a PEP 440 SpecifierSet and contrast with strict SemVer."""
    try:
        ver = Version(version_str)
    except InvalidVersion as exc:
        raise ValueError(f"Invalid PEP 440 version {version_str!r}: {exc}") from exc
    try:
        spec = SpecifierSet(specifier_str)
    except InvalidSpecifier as exc:
        raise ValueError(f"Invalid PEP 440 specifier {specifier_str!r}: {exc}") from exc

    matched = spec.contains(ver, prereleases=prereleases)
    semver_valid = bool(STRICT_SEMVER_RE.fullmatch(version_str))
    return {
        "version": str(ver),
        "specifier": str(spec),
        "satisfied": matched,
        "epoch": ver.epoch,
        "is_prerelease": ver.is_prerelease,
        "is_postrelease": ver.is_postrelease,
        "is_devrelease": ver.is_devrelease,
        "strict_semver_compatible": semver_valid,
    }


def resolve_package_constraints(
    requirements: Sequence[str],
    installed: Mapping[str, str],
    *,
    allow_prereleases: bool | None = None,
) -> list[Pep440ResolutionItem]:
    """Resolve PEP 440 requirements against an installed package map using `packaging`."""
    normalized_installed = {k.lower().replace("_", "-"): v for k, v in installed.items()}
    results: list[Pep440ResolutionItem] = []

    for raw_req in requirements:
        req = Requirement(raw_req)
        pkg_key = req.name.lower().replace("_", "-")
        inst_ver_str = normalized_installed.get(pkg_key)
        if inst_ver_str is None:
            results.append(
                Pep440ResolutionItem(
                    requirement=raw_req,
                    package=req.name,
                    installed_version=None,
                    satisfied=False,
                    reason="Package not installed",
                )
            )
            continue

        ver = Version(inst_ver_str)
        ok = req.specifier.contains(ver, prereleases=allow_prereleases)
        results.append(
            Pep440ResolutionItem(
                requirement=raw_req,
                package=req.name,
                installed_version=str(ver),
                satisfied=ok,
                is_prerelease=ver.is_prerelease,
                is_postrelease=ver.is_postrelease,
                is_devrelease=ver.is_devrelease,
                epoch=ver.epoch,
                strict_semver_compatible=bool(STRICT_SEMVER_RE.fullmatch(inst_ver_str)),
                reason="ok" if ok else f"{ver} does not satisfy {req.specifier}",
            )
        )
    return results


def main() -> int:
    """Run an end-to-end deterministic verification of OS, SIGTERM, uv, lockfile, and PEP 440 checks."""
    here = Path(__file__).resolve().parent
    sample_dir = here / "sample_service"

    disk = inspect_disk_usage(here)
    env_audit = inspect_env_safely(
        {"MODEL_ENV": "prod", "PORT": "8000", "MODEL_API_KEY": "sk-demo-not-real-123"},
        required_keys=["MODEL_ENV", "PORT"],
    )
    port = allocate_ephemeral_port()
    proc_res = run_preflight_command([sys.executable, "-c", "print('preflight-ok')"])
    pyproject_audit = validate_pyproject_toml(sample_dir / "pyproject.toml")
    lock_audit = verify_lock_manifest(sample_dir / "uv_lock_manifest.json", base_dir=sample_dir)

    # Real POSIX SIGTERM round-trip in-process
    controller = GracefulShutdownController()
    drained_flag = False
    with controller.install_posix_handlers((signal.SIGTERM,)):
        with controller.track_request():
            os.kill(os.getpid(), signal.SIGTERM)
        drained_flag = controller.wait_for_drain(timeout_s=2.0)
    snap = controller.snapshot()

    # PEP 440 showcase (epochs, post, rc, dev)
    epoch_cmp = Version("1!2.0.0") > Version("2026.1.0")
    pep440_items = resolve_package_constraints(
        [
            "fastapi>=0.115,<1",
            "onnxruntime>=1.20.0.post1,<2",
            "internal-pkg>=1!2.0,<1!3.0",
        ],
        {
            "fastapi": "0.115.6",
            "onnxruntime": "1.20.1.post1",
            "internal-pkg": "1!2.1.0",
        },
    )

    print(f"Disk healthy       : {disk.healthy} ({disk.free_gb} GiB free / {disk.used_pct}% used)")
    print(f"Env audit ok       : {env_audit.ok} (redacted={env_audit.redacted_keys})")
    print(f"Ephemeral port     : {port} (available={is_port_available(port)})")
    print(f"Preflight cmd ok   : {proc_res.ok} (exit={proc_res.exit_code})")
    print(f"SIGTERM drained    : {drained_flag} (signals={snap.received_signals}, completed={snap.completed_requests})")
    print(f"pyproject.toml ok  : {pyproject_audit.ok} (groups={pyproject_audit.dependency_groups}, indexes={pyproject_audit.uv_indexes})")
    print(f"Lock manifest ok   : {lock_audit.ok} (verified={lock_audit.verified_files})")
    print(f"PEP 440 epoch > cal: {epoch_cmp} | resolved={sum(i.satisfied for i in pep440_items)}/{len(pep440_items)}")

    assert disk.healthy
    assert env_audit.ok and env_audit.sanitized_env["MODEL_API_KEY"] == "***REDACTED***"
    assert proc_res.ok
    assert drained_flag and signal.SIGTERM in snap.received_signals
    assert pyproject_audit.ok
    assert lock_audit.ok
    assert epoch_cmp and all(i.satisfied for i in pep440_items)
    print("All Station 01 OS, SIGTERM, uv, and PEP 440 checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
