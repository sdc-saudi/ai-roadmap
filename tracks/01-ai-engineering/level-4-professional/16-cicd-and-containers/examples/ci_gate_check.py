#!/usr/bin/env python3
"""Station 16: Programmatic AI Application Eval CI & uv Container Release-Gate CLI.

Audits:
1. Multi-stage Astral `uv` Dockerfile security, layer caching, non-root USER, and real HTTP HEALTHCHECK.
2. `.dockerignore` hygiene covering secrets, local venvs, notebooks, tests, and audit artifacts.
3. GitHub Actions CI workflow schema (`PyYAML`) verifying lint-and-secrets -> eval-regression-gate -> docker-build-smoke.
4. Secret hygiene across hyphenated & prefixed tokens (`sk-...`, `sk-proj-...`, `sk-ant-...`, `ghp_...`, `hf_...`).
5. Golden-set AI evaluation regression floors (accuracy, citation grounding, max negative delta, p95 latency budget).
6. Runnable FastAPI container entrypoint (`/health`, `/ready`, `/v1/infer`) via `httpx.ASGITransport`.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import re
import sys
from pathlib import Path

import httpx
import yaml
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

EXAMPLES_DIR = Path(__file__).resolve().parent
DEFAULT_DOCKERFILE = EXAMPLES_DIR / "Dockerfile"
DEFAULT_DOCKERIGNORE = EXAMPLES_DIR / ".dockerignore"
DEFAULT_WORKFLOW = EXAMPLES_DIR / "ai-eval-ci.reference.yml"
DEFAULT_EVAL_FIXTURE = EXAMPLES_DIR / "fixtures" / "eval_gate_runs.json"
DEFAULT_APP_FILE = EXAMPLES_DIR / "app.py"

REQUIRED_DOCKERIGNORE_ENTRIES: tuple[str, ...] = (
    ".git",
    ".venv",
    ".env",
    ".env.*",
    "__pycache__",
    "tests",
    "*.ipynb",
    "_forensic_audit",
)

REQUIRED_WORKFLOW_JOBS: tuple[str, ...] = (
    "lint-and-secrets",
    "eval-regression-gate",
    "docker-build-smoke",
)

# Hyphenated and prefixed secret detectors (explicitly catches sk-..., sk-proj-..., sk-ant-..., ghp_..., hf_...)
SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_proj_key", re.compile(r"\bsk-proj-[A-Za-z0-9_-]{8,}\b")),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{8,}\b")),
    ("openai_secret_key", re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b")),
    ("github_pat", re.compile(r"\bghp_[A-Za-z0-9]{10,}\b")),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{10,}\b")),
    (
        "hardcoded_env_secret",
        re.compile(r"\b(?:OPENAI_API_KEY|ANTHROPIC_API_KEY|API_KEY|SECRET_KEY|PASSWORD)\s*=\s*['\"]?[^\s'\"]{6,}", re.I),
    ),
)

FAKE_HEALTHCHECK_RE = re.compile(
    r"HEALTHCHECK[^\n]*python3?\s+-c\s+['\"]print\(['\"]ok['\"]\)['\"]",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Pydantic v2 Contracts
# ---------------------------------------------------------------------------


class EvalMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    prompt_version: str
    sample_count: int = Field(..., ge=1)
    accuracy: float = Field(..., ge=0.0, le=1.0)
    citation_rate: float = Field(..., ge=0.0, le=1.0)
    p95_latency_ms: float = Field(..., gt=0.0)


class EvalGatePolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_accuracy: float = Field(default=0.86, ge=0.0, le=1.0)
    max_accuracy_drop: float = Field(default=0.02, ge=0.0, le=1.0)
    min_citation_rate: float = Field(default=0.90, ge=0.0, le=1.0)
    max_citation_drop: float = Field(default=0.02, ge=0.0, le=1.0)
    max_p95_latency_ms: float = Field(default=450.0, gt=0.0)


class EvalGateDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: bool
    accuracy_delta: float
    citation_delta: float
    p95_latency_ms: float
    violations: list[str]


class ReleaseGateReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: bool
    dockerfile_issues: list[str]
    dockerignore_issues: list[str]
    workflow_issues: list[str]
    secret_findings: list[str]
    eval_decision: EvalGateDecision | None = None
    asgi_smoke_passed: bool = True


# ---------------------------------------------------------------------------
# Secret, Dockerfile, .dockerignore & GitHub Actions Auditors
# ---------------------------------------------------------------------------


def scan_secrets(text: str, source_label: str = "input") -> list[str]:
    """Detect hardcoded API keys & tokens including hyphenated `sk-...`, `sk-proj-...`, `sk-ant-...`, `ghp_...`, `hf_...`."""
    findings: list[str] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        for label, pattern in SECRET_PATTERNS:
            if pattern.search(line):
                findings.append(f"{source_label}:{line_no}: matched secret pattern '{label}'")
                break
    return findings


def audit_dockerfile(dockerfile_text: str) -> list[str]:
    """Audit a Dockerfile for multi-stage uv build, pinned tags, non-root USER, layer caching, real HEALTHCHECK, and zero secrets."""
    issues: list[str] = []
    # Join backslash-continued instructions for accurate multi-line inspection
    joined_lines: list[str] = []
    buf = ""
    for raw in dockerfile_text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.endswith("\\"):
            buf += stripped[:-1].rstrip() + " "
        else:
            joined_lines.append((buf + stripped).strip())
            buf = ""
    if buf.strip():
        joined_lines.append(buf.strip())

    from_lines = [ln for ln in joined_lines if ln.upper().startswith("FROM ")]
    if len(from_lines) < 2:
        issues.append("Dockerfile must use a multi-stage build (>= 2 FROM stages, e.g. builder + runtime).")
    for fl in from_lines:
        parts = fl.split()
        image_ref = parts[1].lower() if len(parts) >= 2 else ""
        if ":latest" in image_ref or (":" not in image_ref and "@" not in image_ref):
            issues.append(f"Base image must pin a specific version tag (avoid :latest or untagged): {fl}")

    if not any(ln.upper().startswith("COPY ") and "--from=" in ln.lower() for ln in joined_lines):
        issues.append("Multi-stage Dockerfile must copy build artifacts via `COPY --from=<stage>`.")

    if not any("uv sync" in ln.lower() and "--frozen" in ln.lower() and "--no-dev" in ln.lower() for ln in joined_lines):
        issues.append("Builder stage must install dependencies deterministically with `uv sync --frozen --no-dev`.")

    if not any("PYTHONUNBUFFERED=1" in ln for ln in joined_lines):
        issues.append("Dockerfile must pin `ENV PYTHONUNBUFFERED=1` for unbuffered container logs.")

    if not any(ln.upper().startswith("USER ") and "root" not in ln.lower() for ln in joined_lines):
        issues.append("Runtime stage must switch to a dedicated non-root USER before CMD/ENTRYPOINT.")

    # Layer-caching check: pyproject.toml / lockfile copied before app source
    manifest_copy_idx = next(
        (i for i, ln in enumerate(joined_lines) if ln.upper().startswith("COPY ") and "pyproject.toml" in ln),
        -1,
    )
    app_copy_idx = next(
        (
            i
            for i, ln in enumerate(joined_lines)
            if ln.upper().startswith("COPY ")
            and "--from=" not in ln.lower()
            and ("app.py" in ln or " ./ " in f"{ln} " or ln.endswith(" ."))
            and "pyproject.toml" not in ln
        ),
        -1,
    )
    if manifest_copy_idx == -1 or (app_copy_idx != -1 and manifest_copy_idx > app_copy_idx):
        issues.append("Copy `pyproject.toml` (and lockfile) before application code to preserve Docker layer cache.")

    # Real HEALTHCHECK validation
    hc_lines = [ln for ln in joined_lines if ln.upper().startswith("HEALTHCHECK ")]
    if not hc_lines:
        issues.append("Dockerfile must define a real HTTP HEALTHCHECK probing /health.")
    else:
        hc = hc_lines[0]
        if FAKE_HEALTHCHECK_RE.search(hc):
            issues.append("Fake HEALTHCHECK (`print('ok')`) is banned; probe /health via urllib or httpx.")
        elif not (("/health" in hc) and ("urllib.request.urlopen" in hc or "httpx" in hc)):
            issues.append("HEALTHCHECK must actively probe `/health` using `urllib.request.urlopen` or `httpx`.")

    secret_hits = scan_secrets(dockerfile_text, source_label="Dockerfile")
    for hit in secret_hits:
        issues.append(f"Hardcoded secret detected: {hit}")

    return issues


def audit_dockerignore(dockerignore_text: str) -> list[str]:
    """Verify `.dockerignore` excludes VCS, venvs, secret env files, bytecode, notebooks, tests, and audit directories."""
    entries = {
        ln.strip().rstrip("/")
        for ln in dockerignore_text.splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    }
    issues: list[str] = []
    for required in REQUIRED_DOCKERIGNORE_ENTRIES:
        if required not in entries:
            issues.append(f".dockerignore missing required exclusion: '{required}'")
    return issues


def audit_github_actions_workflow(workflow_yaml: str) -> list[str]:
    """Validate GitHub Actions AI Eval CI workflow structure with PyYAML."""
    issues: list[str] = []
    try:
        parsed = yaml.safe_load(workflow_yaml)
    except yaml.YAMLError as exc:
        return [f"Invalid YAML syntax in CI workflow: {exc}"]

    if not isinstance(parsed, dict):
        return ["Workflow YAML root must be a mapping."]

    # PyYAML 1.1 parses unquoted `on:` as boolean True
    triggers = parsed.get("on", parsed.get(True))
    if not triggers:
        issues.append("CI workflow must define `on:` triggers (e.g. pull_request / push).")
    elif isinstance(triggers, dict) and "pull_request" not in triggers:
        issues.append("CI workflow `on:` block should gate `pull_request` events.")

    jobs = parsed.get("jobs")
    if not isinstance(jobs, dict):
        issues.append("CI workflow must define a `jobs:` mapping.")
        return issues

    for req_job in REQUIRED_WORKFLOW_JOBS:
        if req_job not in jobs:
            issues.append(f"CI workflow missing required job '{req_job}'.")

    if "eval-regression-gate" in jobs:
        needs = jobs["eval-regression-gate"].get("needs", [])
        needs_list = [needs] if isinstance(needs, str) else list(needs)
        if "lint-and-secrets" not in needs_list:
            issues.append("Job 'eval-regression-gate' must depend on 'lint-and-secrets' via `needs`.")

    if "docker-build-smoke" in jobs:
        needs = jobs["docker-build-smoke"].get("needs", [])
        needs_list = [needs] if isinstance(needs, str) else list(needs)
        if "eval-regression-gate" not in needs_list:
            issues.append("Job 'docker-build-smoke' must depend on 'eval-regression-gate' via `needs`.")

    for hit in scan_secrets(workflow_yaml, source_label="workflow.yml"):
        issues.append(f"Hardcoded secret detected in CI workflow: {hit}")

    return issues


# ---------------------------------------------------------------------------
# Golden-Set Evaluation Regression Gate & ASGI Smoke Test
# ---------------------------------------------------------------------------


def evaluate_regression_gate(
    baseline: EvalMetrics,
    candidate: EvalMetrics,
    policy: EvalGatePolicy,
) -> EvalGateDecision:
    """Enforce golden-set accuracy, citation grounding, max negative delta, and p95 latency floors."""
    acc_delta = round(candidate.accuracy - baseline.accuracy, 4)
    cit_delta = round(candidate.citation_rate - baseline.citation_rate, 4)
    violations: list[str] = []

    if candidate.accuracy < policy.min_accuracy:
        violations.append(
            f"Candidate accuracy {candidate.accuracy:.3f} fell below floor {policy.min_accuracy:.3f}."
        )
    if acc_delta < -policy.max_accuracy_drop:
        violations.append(
            f"Candidate accuracy regressed by {acc_delta:+.3f} (max allowed drop -{policy.max_accuracy_drop:.3f})."
        )
    if candidate.citation_rate < policy.min_citation_rate:
        violations.append(
            f"Candidate citation_rate {candidate.citation_rate:.3f} fell below floor {policy.min_citation_rate:.3f}."
        )
    if cit_delta < -policy.max_citation_drop:
        violations.append(
            f"Candidate citation_rate regressed by {cit_delta:+.3f} (max allowed drop -{policy.max_citation_drop:.3f})."
        )
    if candidate.p95_latency_ms > policy.max_p95_latency_ms:
        violations.append(
            f"Candidate p95 latency {candidate.p95_latency_ms:.1f}ms exceeded budget {policy.max_p95_latency_ms:.1f}ms."
        )

    return EvalGateDecision(
        passed=len(violations) == 0,
        accuracy_delta=acc_delta,
        citation_delta=cit_delta,
        p95_latency_ms=candidate.p95_latency_ms,
        violations=violations,
    )


def _load_fastapi_app(app_path: Path = DEFAULT_APP_FILE) -> FastAPI:
    module_name = "sdc_t01_s16_container_app_internal"
    if module_name in sys.modules:
        mod = sys.modules[module_name]
    else:
        spec = importlib.util.spec_from_file_location(module_name, app_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load FastAPI app from {app_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = mod
        spec.loader.exec_module(mod)
    app_obj = mod.app
    if not isinstance(app_obj, FastAPI):
        raise TypeError("Loaded `app` is not a FastAPI instance.")
    return app_obj


async def smoke_test_fastapi_app(application: FastAPI | None = None) -> bool:
    """Exercise /health, /ready, and /v1/infer on the container entrypoint over httpx.ASGITransport."""
    target_app = application or _load_fastapi_app()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=target_app), base_url="http://container-smoke") as client:
        r_health = await client.get("/health")
        r_ready = await client.get("/ready")
        r_infer = await client.post(
            "/v1/infer",
            json={"query": "Verify container health and prompt version header.", "tenant_id": "ci-smoke"},
        )
    return (
        r_health.status_code == 200
        and r_health.json().get("status") == "ok"
        and r_ready.status_code == 200
        and r_ready.json().get("ready") is True
        and r_infer.status_code == 200
        and "x-prompt-version" in r_infer.headers
    )


def run_release_gate(
    *,
    dockerfile_path: Path = DEFAULT_DOCKERFILE,
    dockerignore_path: Path = DEFAULT_DOCKERIGNORE,
    workflow_path: Path = DEFAULT_WORKFLOW,
    eval_fixture_path: Path = DEFAULT_EVAL_FIXTURE,
    candidate_name: str = "passing_candidate",
    check_hygiene_only: bool = False,
) -> ReleaseGateReport:
    """Execute the full programmatic AI Application CI release gate."""
    df_text = dockerfile_path.read_text(encoding="utf-8")
    di_text = dockerignore_path.read_text(encoding="utf-8")
    wf_text = workflow_path.read_text(encoding="utf-8")
    app_text = DEFAULT_APP_FILE.read_text(encoding="utf-8")

    df_issues = audit_dockerfile(df_text)
    di_issues = audit_dockerignore(di_text)
    wf_issues = audit_github_actions_workflow(wf_text)
    secret_findings = (
        scan_secrets(df_text, "Dockerfile")
        + scan_secrets(wf_text, "ai-eval-ci.reference.yml")
        + scan_secrets(app_text, "app.py")
    )

    eval_decision: EvalGateDecision | None = None
    asgi_ok = True
    if not check_hygiene_only:
        fixture = json.loads(eval_fixture_path.read_text(encoding="utf-8"))
        policy = EvalGatePolicy(**fixture["policy"])
        baseline = EvalMetrics(**fixture["baseline"])
        candidate = EvalMetrics(**fixture["candidates"][candidate_name])
        eval_decision = evaluate_regression_gate(baseline, candidate, policy)
        asgi_ok = asyncio.run(smoke_test_fastapi_app())

    overall_passed = (
        not df_issues
        and not di_issues
        and not wf_issues
        and not secret_findings
        and asgi_ok
        and (eval_decision.passed if eval_decision is not None else True)
    )
    return ReleaseGateReport(
        passed=overall_passed,
        dockerfile_issues=df_issues,
        dockerignore_issues=di_issues,
        workflow_issues=wf_issues,
        secret_findings=secret_findings,
        eval_decision=eval_decision,
        asgi_smoke_passed=asgi_ok,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SDC Station 16 AI Application Eval CI & Container Release Gate.")
    parser.add_argument("--candidate", default="passing_candidate", help="Candidate run key in eval_gate_runs.json.")
    parser.add_argument("--check-hygiene-only", action="store_true", help="Audit Dockerfile, .dockerignore, YAML & secrets only.")
    args = parser.parse_args(argv)

    report = run_release_gate(candidate_name=args.candidate, check_hygiene_only=args.check_hygiene_only)
    print(json.dumps(report.model_dump(), indent=2))
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
