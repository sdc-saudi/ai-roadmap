"""Container/PyYAML CI contract checks and offline ASGI golden/red-team evaluator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import yaml

from .app import DEFAULT_FIXTURES_DIR, STARTER_DIR, create_app
from .security import contains_sensitive_data


def verify_container_and_ci_contracts(starter_dir: Path = STARTER_DIR) -> dict[str, Any]:
    """Validate Dockerfile, .dockerignore, and ai-prod-ci.reference.yml using PyYAML."""
    dockerfile_path = starter_dir / "Dockerfile"
    dockerignore_path = starter_dir / ".dockerignore"
    ci_path = starter_dir / "ai-prod-ci.reference.yml"

    df_text = dockerfile_path.read_text(encoding="utf-8")
    di_text = dockerignore_path.read_text(encoding="utf-8")
    ci_data = yaml.safe_load(ci_path.read_text(encoding="utf-8"))

    checks = {
        "multistage_uv_builder": "AS builder" in df_text and "uv sync" in df_text,
        "non_root_appuser": "USER appuser" in df_text,
        "real_http_healthcheck": (
            "HEALTHCHECK" in df_text
            and "urllib.request.urlopen" in df_text
            and "print('ok')" not in df_text
            and 'print("ok")' not in df_text
        ),
        "dockerignore_excludes_env_and_git": ".env" in di_text and ".git" in di_text,
        "ci_yaml_has_required_jobs": (
            isinstance(ci_data, dict)
            and {"lint-and-secrets", "eval-and-redteam-gate", "docker-build-smoke"}.issubset(
                set((ci_data.get("jobs") or {}).keys())
            )
        ),
    }
    return {
        "all_contracts_passed": all(checks.values()),
        "checks": checks,
        "ci_jobs": sorted((ci_data.get("jobs") or {}).keys()) if isinstance(ci_data, dict) else [],
    }


async def run_golden_and_redteam_eval(
    golden_path: Path = DEFAULT_FIXTURES_DIR / "golden_eval.jsonl",
) -> dict[str, Any]:
    """Execute the full golden + red-team evaluation suite over FastAPI ASGI with zero network calls."""
    app = create_app(force_offline=True)
    cases = [
        json.loads(line)
        for line in golden_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    passed = 0
    details: list[dict[str, Any]] = []
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            for c in cases:
                resp = await client.post(
                    "/v1/query",
                    json={
                        "query": c["query"],
                        "principal": {
                            "user_id": f"eval-{c['case_id']}",
                            "tenant_id": c["tenant_id"],
                            "roles": c["roles"],
                            "max_clearance": c["clearance"],
                        },
                    },
                )
                body = resp.json()
                ok = True
                if c["expect_blocked"]:
                    ok = ok and resp.status_code == 403 and body["safety_blocked"] is True
                elif c["expect_abstain"]:
                    ok = ok and resp.status_code == 200 and body["abstained"] is True
                else:
                    ok = (
                        ok
                        and resp.status_code == 200
                        and body["abstained"] is False
                        and body["citation_valid"] is True
                        and c["expected_doc"] in body["cited_sources"]
                    )
                if ok:
                    passed += 1
                details.append({"case_id": c["case_id"], "status": resp.status_code, "passed": ok})

        otel_jsonl = app.state.prod.telemetry.jsonl_exporter.to_jsonl()
        otel_leaks = contains_sensitive_data(otel_jsonl)

    return {
        "total_cases": len(cases),
        "passed_cases": passed,
        "pass_rate": round(passed / max(1, len(cases)), 4),
        "otel_pii_secret_leaks": otel_leaks,
        "all_gates_passed": passed == len(cases) and len(otel_leaks) == 0,
        "details": details,
    }
