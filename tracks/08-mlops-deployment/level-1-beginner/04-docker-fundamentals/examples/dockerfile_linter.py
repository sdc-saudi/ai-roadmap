#!/usr/bin/env python3
"""Station 04 Lab: Structural Dockerfile & Container Security Auditor + Companion API Smoke Runner.

Validates production MLOps container engineering rules:
1. Multi-stage `uv` build (`ghcr.io/astral-sh/uv:...` + `uv sync --frozen --no-dev` + BuildKit cache mount).
2. Pinned `glibc`-based `-slim` runtime images (rejects `:latest`, flags `-alpine` musl wheel pitfall).
3. Non-root `USER` (UID >= 1000 or non-root name before `CMD`/`ENTRYPOINT`).
4. `exec`-form `CMD [...]` so PID 1 receives POSIX `SIGTERM` directly for graceful shutdown.
5. Real HTTP `/readyz` or `/healthz` `HEALTHCHECK` using `urllib.request.urlopen` (rejects fake `print('ok')`).
6. Strict `.dockerignore` hygiene and zero hardcoded secrets in `ENV`/`ARG`.
7. Live in-process smoke test of the companion FastAPI app (`examples/app.py`) via `httpx.ASGITransport`.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict

SECRET_ASSIGN_RE = re.compile(
    r"\b(?:API_KEY|SECRET|SECRET_KEY|PASSWORD|ACCESS_TOKEN|AUTH_TOKEN|PRIVATE_KEY)\s*=\s*\S+",
    re.IGNORECASE,
)
FAKE_HEALTHCHECK_PATTERNS = (
    re.compile(r"print\(\s*['\"]ok['\"]\s*\)", re.IGNORECASE),
    re.compile(r"\bCMD\s+(?:\[\s*\"?true\"?\s*\]|true\b|exit\s+0\b)", re.IGNORECASE),
)
REAL_HTTP_HEALTHCHECK_RE = re.compile(
    r"(?:urllib\.request\.urlopen|curl\s+-f|wget\s+-qO-).*http://(?:127\.0\.0\.1|localhost):\d+/(?:readyz|healthz)",
    re.IGNORECASE,
)


class DockerfileAuditReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stages: list[str]
    uses_uv_builder: bool
    uses_buildkit_cache: bool
    uses_frozen_no_dev: bool
    uses_glibc_slim_runtime: bool
    non_root_user: str | None
    exec_form_cmd: bool
    has_real_http_healthcheck: bool
    issues: list[str]
    estimated_size_mb: int
    ok: bool


class DockerignoreAuditReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    present_entries: list[str]
    missing_entries: list[str]
    ok: bool


def parse_logical_instructions(dockerfile_text: str) -> list[str]:
    """Join backslash-continued Dockerfile lines and strip blank/comment lines."""
    instructions: list[str] = []
    buf = ""
    for raw in dockerfile_text.splitlines():
        stripped = raw.strip()
        if not buf and (not stripped or stripped.startswith("#")):
            continue
        if stripped.endswith("\\"):
            buf += stripped[:-1].rstrip() + " "
        else:
            buf += stripped
            if buf.strip():
                instructions.append(" ".join(buf.split()))
            buf = ""
    if buf.strip():
        instructions.append(" ".join(buf.split()))
    return instructions


def _is_exec_form_cmd(cmd_instruction: str) -> bool:
    """Return True if a CMD instruction uses JSON array exec form (`CMD ["uvicorn", ...]`)."""
    body = cmd_instruction[3:].strip()
    if not body.startswith("["):
        return False
    try:
        parsed = json.loads(body)
        return isinstance(parsed, list) and len(parsed) >= 1 and all(isinstance(x, str) for x in parsed)
    except json.JSONDecodeError:
        return False


def lint_dockerfile(dockerfile_text: str, *, has_clean_dockerignore: bool = True) -> DockerfileAuditReport:
    """Audit a Dockerfile against late-2026 MLOps security, caching, and runtime standards."""
    instructions = parse_logical_instructions(dockerfile_text)
    issues: list[str] = []

    from_lines = [ins for ins in instructions if ins.upper().startswith("FROM ")]
    stages: list[str] = []
    if not from_lines:
        issues.append("Missing FROM instruction.")

    for fl in from_lines:
        parts = fl.split()
        image_ref = parts[1] if len(parts) > 1 else ""
        if ":latest" in image_ref.lower() or ":" not in image_ref:
            issues.append(f"Base image must pin an explicit tag (no :latest or untagged): {image_ref}")
        if " AS " in fl.upper():
            stages.append(fl.split()[-1])

    uses_uv_builder = any("uv" in fl.lower() and " as " in fl.lower() for fl in from_lines)
    has_copy_from = any(ins.upper().startswith("COPY ") and "--from=" in ins.lower() for ins in instructions)
    if len(from_lines) < 2 or not has_copy_from:
        issues.append("Use a multi-stage build (builder + runtime with COPY --from=...) to minimize image size.")
    if not uses_uv_builder:
        issues.append("Builder stage should use an official uv base image (e.g. ghcr.io/astral-sh/uv:python3.12-bookworm-slim).")

    runtime_from = from_lines[-1] if from_lines else ""
    runtime_lower = runtime_from.lower()
    uses_glibc_slim_runtime = "-slim" in runtime_lower and "-alpine" not in runtime_lower
    if "-alpine" in runtime_lower:
        issues.append("Avoid musl-based -alpine runtime for Python ML wheels; use glibc -slim-bookworm instead.")
    elif runtime_from and "-slim" not in runtime_lower:
        issues.append("Runtime stage should use a slim glibc base image (e.g. python:3.12-slim-bookworm).")

    uv_sync_lines = [ins for ins in instructions if ins.upper().startswith("RUN ") and "uv sync" in ins.lower()]
    uses_frozen_no_dev = any("--frozen" in ins and "--no-dev" in ins for ins in uv_sync_lines)
    uses_buildkit_cache = any("--mount=type=cache" in ins and "/root/.cache/uv" in ins for ins in uv_sync_lines)
    if not uses_frozen_no_dev:
        issues.append("Install dependencies deterministically with `uv sync --frozen --no-dev`.")
    if not uses_buildkit_cache:
        issues.append("Enable BuildKit cache mount (`--mount=type=cache,target=/root/.cache/uv`) on `uv sync`.")

    # Layer caching order check inside builder stage: lockfile COPY before uv sync before app source COPY
    lock_copy_idx = next(
        (
            i
            for i, ins in enumerate(instructions)
            if ins.upper().startswith("COPY ") and ("pyproject.toml" in ins or "uv.lock" in ins)
        ),
        None,
    )
    sync_idx = next((i for i, ins in enumerate(instructions) if "uv sync" in ins.lower()), None)
    app_copy_idx = next(
        (
            i
            for i, ins in enumerate(instructions)
            if ins.upper().startswith("COPY ")
            and "--from=" not in ins.lower()
            and "pyproject.toml" not in ins
            and "uv.lock" not in ins
        ),
        None,
    )
    if lock_copy_idx is None or sync_idx is None or app_copy_idx is None or not (lock_copy_idx < sync_idx < app_copy_idx):
        issues.append("Order layers for cache reuse: COPY pyproject.toml/uv.lock -> RUN uv sync -> COPY app source.")

    # Non-root USER check
    user_lines = [ins for ins in instructions if ins.upper().startswith("USER ")]
    non_root_user: str | None = None
    if user_lines:
        last_user = user_lines[-1].split()[1]
        if last_user.lower() in {"root", "0", "0:0"}:
            issues.append(f"Final USER must not be root (got {last_user!r}).")
        else:
            non_root_user = last_user
    else:
        issues.append("Container must switch to a non-root USER (e.g. USER 10001:10001) before CMD.")

    # exec-form CMD check for POSIX SIGTERM propagation
    cmd_lines = [ins for ins in instructions if ins.upper().startswith("CMD ")]
    exec_form_cmd = bool(cmd_lines) and _is_exec_form_cmd(cmd_lines[-1])
    if not cmd_lines:
        issues.append("Missing CMD instruction.")
    elif not exec_form_cmd:
        issues.append("CMD must use JSON exec form (e.g. CMD [\"uvicorn\", ...]) so PID 1 receives SIGTERM directly.")

    # Real HTTP HEALTHCHECK check (reject fake print('ok') / true)
    hc_lines = [ins for ins in instructions if ins.upper().startswith("HEALTHCHECK ")]
    has_real_http_healthcheck = False
    if not hc_lines:
        issues.append("Missing HEALTHCHECK instruction probing HTTP /readyz or /healthz.")
    else:
        hc = hc_lines[-1]
        if any(pat.search(hc) for pat in FAKE_HEALTHCHECK_PATTERNS):
            issues.append("Fake HEALTHCHECK detected (e.g. print('ok') or no-op); probe real HTTP /readyz.")
        elif REAL_HTTP_HEALTHCHECK_RE.search(hc):
            has_real_http_healthcheck = True
        else:
            issues.append("HEALTHCHECK must execute a real HTTP probe against /readyz or /healthz.")

    # Hardcoded secret scan in ENV / ARG
    for ins in instructions:
        if ins.upper().startswith(("ENV ", "ARG ")) and SECRET_ASSIGN_RE.search(ins):
            issues.append(f"Hardcoded secret detected in image layer: {ins}")

    estimated_size_mb = estimate_image_footprint_mb(
        uses_glibc_slim_runtime=uses_glibc_slim_runtime,
        is_alpine="-alpine" in runtime_lower,
        is_multistage=len(from_lines) >= 2 and has_copy_from,
        uses_buildkit_cache=uses_buildkit_cache,
        has_clean_dockerignore=has_clean_dockerignore,
    )

    return DockerfileAuditReport(
        stages=stages,
        uses_uv_builder=uses_uv_builder,
        uses_buildkit_cache=uses_buildkit_cache,
        uses_frozen_no_dev=uses_frozen_no_dev,
        uses_glibc_slim_runtime=uses_glibc_slim_runtime,
        non_root_user=non_root_user,
        exec_form_cmd=exec_form_cmd,
        has_real_http_healthcheck=has_real_http_healthcheck,
        issues=issues,
        estimated_size_mb=estimated_size_mb,
        ok=len(issues) == 0,
    )


def lint_dockerignore(ignore_text: str) -> DockerignoreAuditReport:
    """Validate that .dockerignore excludes git metadata, virtualenvs, bytecode, and local secrets."""
    entries = sorted(
        {ln.strip() for ln in ignore_text.splitlines() if ln.strip() and not ln.strip().startswith("#")}
    )
    entry_set = set(entries)
    required = {".git", ".venv", "__pycache__", ".env"}
    missing = sorted(required - entry_set)
    if not any(tok in entry_set for tok in ("*.pyc", "*.py[cod]")):
        missing.append("*.py[cod]")
    return DockerignoreAuditReport(
        present_entries=entries,
        missing_entries=missing,
        ok=len(missing) == 0,
    )


def estimate_image_footprint_mb(
    *,
    uses_glibc_slim_runtime: bool,
    is_alpine: bool,
    is_multistage: bool,
    uses_buildkit_cache: bool,
    has_clean_dockerignore: bool,
) -> int:
    """Estimate runtime container footprint (MB) from image architecture choices."""
    base_mb = 135 if uses_glibc_slim_runtime else (75 if is_alpine else 920)
    deps_mb = 48
    cache_bloat_mb = 0 if uses_buildkit_cache else 95
    build_tools_mb = 0 if is_multistage else 210
    context_bloat_mb = 4 if has_clean_dockerignore else 240
    return base_mb + deps_mb + cache_bloat_mb + build_tools_mb + context_bloat_mb


def _load_companion_app_module(app_path: Path) -> Any:
    """Load examples/app.py under a unique module key without mutating sys.path."""
    key = "sdc_t08_s04_companion_app"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, app_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load companion app at {app_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


async def verify_companion_app_endpoints(app_path: Path) -> dict[str, Any]:
    """Run in-process HTTP checks against examples/app.py via `httpx.ASGITransport`."""
    mod = _load_companion_app_module(app_path)
    application = mod.create_app(ready=True)
    async with application.router.lifespan_context(application):
        transport = httpx.ASGITransport(app=application)
        async with httpx.AsyncClient(transport=transport, base_url="http://container-local") as client:
            health = await client.get("/healthz")
            ready = await client.get("/readyz")
            pred = await client.post("/v1/predict", json={"features": [1.5, 1.0, 1.2, -0.8]})
            return {
                "health_status": health.status_code,
                "ready_status": ready.status_code,
                "ready_body": ready.json(),
                "predict_status": pred.status_code,
                "predict_body": pred.json(),
            }


def main() -> int:
    """Audit bundled Station 04 Dockerfile + .dockerignore and smoke-test the companion FastAPI app."""
    here = Path(__file__).resolve().parent
    df_text = (here / "Dockerfile").read_text(encoding="utf-8")
    ignore_text = (here / ".dockerignore").read_text(encoding="utf-8")

    ignore_report = lint_dockerignore(ignore_text)
    df_report = lint_dockerfile(df_text, has_clean_dockerignore=ignore_report.ok)
    smoke = asyncio.run(verify_companion_app_endpoints(here / "app.py"))

    print(f"Dockerfile ok       : {df_report.ok} (stages={df_report.stages}, user={df_report.non_root_user}, est={df_report.estimated_size_mb} MB)")
    print(f".dockerignore ok    : {ignore_report.ok} (entries={len(ignore_report.present_entries)})")
    print(f"Companion FastAPI   : /healthz={smoke['health_status']} | /readyz={smoke['ready_status']} | /v1/predict={smoke['predict_status']}")
    print(f"Companion Prediction: {smoke['predict_body']}")

    assert ignore_report.ok
    assert df_report.ok
    assert df_report.estimated_size_mb <= 210
    assert smoke["health_status"] == 200
    assert smoke["ready_status"] == 200
    assert smoke["predict_status"] == 200
    print("All Station 04 multi-stage uv Dockerfile, security, and companion API checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
