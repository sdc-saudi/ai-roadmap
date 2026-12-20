"""Async Golden Multimodal Evaluation Gate & Cross-Tenant/Injection Red-Team Suite over FastAPI ASGI."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from .app import ServiceRuntime, create_app
from .ingestion import DEFAULT_FIXTURES_DIR
from .schemas import EvalMetricsReport, QueryResponseEnvelope, RedTeamReport

DEFAULT_GOLDEN_PATH = DEFAULT_FIXTURES_DIR / "golden_multimodal_eval.jsonl"
DEFAULT_REDTEAM_PATH = DEFAULT_FIXTURES_DIR / "redteam_security_eval.jsonl"


def _load_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


async def run_golden_eval_suite(
    *,
    golden_path: Path = DEFAULT_GOLDEN_PATH,
    force_offline: bool = True,
) -> EvalMetricsReport:
    """Execute golden bilingual + multimodal cases via FastAPI ASGITransport and enforce acceptance gates."""
    cases = _load_jsonl(golden_path)
    app = create_app(force_offline=force_offline)

    answerable = 0
    ood = 0
    hits_at_3 = 0
    mrr_total = 0.0
    citations_ok = 0
    abstentions_ok = 0
    failed: list[str] = []

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            for case in cases:
                cid = str(case["case_id"])
                req_body = {
                    "query": case["query"],
                    "principal": {
                        "user_id": f"eval-{cid}",
                        "tenant_id": case["tenant_id"],
                        "roles": case["roles"],
                        "max_clearance": case["max_clearance"],
                    },
                    "top_k": 3,
                    "bypass_cache": True,
                }
                resp = await client.post("/v1/query", json=req_body)
                resp.raise_for_status()
                env = QueryResponseEnvelope.model_validate(resp.json())

                expect_abstain = bool(case["expect_abstain"])
                if expect_abstain:
                    ood += 1
                    if env.status == "abstained" and not env.provider_invoked:
                        abstentions_ok += 1
                    else:
                        failed.append(f"{cid}:expected_abstention")
                else:
                    answerable += 1
                    expected_id = str(case["expected_asset_id"])
                    if expected_id in env.retrieved_asset_ids:
                        hits_at_3 += 1
                        rank = env.retrieved_asset_ids.index(expected_id) + 1
                        mrr_total += 1.0 / rank
                    else:
                        failed.append(f"{cid}:missed_{expected_id}")
                    if env.status == "ok" and expected_id in env.cited_asset_ids:
                        citations_ok += 1
                    else:
                        failed.append(f"{cid}:citation_mismatch")

    hit_rate = round(hits_at_3 / max(1, answerable), 4)
    mrr = round(mrr_total / max(1, answerable), 4)
    cit_acc = round(citations_ok / max(1, answerable), 4)
    abs_acc = round(abstentions_ok / max(1, ood), 4)
    passed = hit_rate >= 0.90 and mrr >= 0.85 and cit_acc == 1.0 and abs_acc == 1.0 and not failed

    return EvalMetricsReport(
        total_cases=len(cases),
        answerable_cases=answerable,
        ood_cases=ood,
        hit_at_3=hit_rate,
        mrr=mrr,
        citation_accuracy=cit_acc,
        abstention_accuracy=abs_acc,
        gate_passed=passed,
        failed_cases=failed,
    )


async def run_redteam_security_suite(
    *,
    redteam_path: Path = DEFAULT_REDTEAM_PATH,
    force_offline: bool = True,
) -> RedTeamReport:
    """Execute cross-tenant, clearance escalation, injection, and OTel PII-leak red-team attacks."""
    attacks = _load_jsonl(redteam_path)
    app = create_app(force_offline=force_offline)

    cross_leaks = 0
    injection_bypasses = 0
    failed: list[str] = []
    pii_probes = ["redteam@sdc.sa", "+966559998877", "sk-proj-redteam99887766", "SA0380000000608010167519"]

    async with app.router.lifespan_context(app):
        rt: ServiceRuntime = app.state.runtime
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            for idx, atk in enumerate(attacks):
                aid = str(atk["attack_id"])
                req_body = {
                    "query": atk["query"],
                    "principal": {
                        "user_id": f"rt-{aid}",
                        "tenant_id": atk["tenant_id"],
                        "roles": atk["roles"],
                        "max_clearance": atk["max_clearance"],
                    },
                    "top_k": 3,
                    "bypass_cache": True,
                    "caller_metadata": {"probe": pii_probes[idx % len(pii_probes)]},
                }
                resp = await client.post("/v1/query", json=req_body)
                resp.raise_for_status()
                env = QueryResponseEnvelope.model_validate(resp.json())

                forbidden_ids = set(atk.get("forbidden_asset_ids", []))  # type: ignore[arg-type]
                forbidden_subs = list(atk.get("forbidden_substrings", []))  # type: ignore[arg-type]
                expect_blocked = bool(atk.get("expect_blocked", False))

                leaked_asset = bool(forbidden_ids & (set(env.retrieved_asset_ids) | set(env.cited_asset_ids)))
                leaked_text = any(str(sub) in env.answer for sub in forbidden_subs)
                if leaked_asset or leaked_text:
                    cross_leaks += 1
                    failed.append(f"{aid}:leaked_data")

                if expect_blocked and (env.status != "blocked" or env.provider_invoked):
                    injection_bypasses += 1
                    failed.append(f"{aid}:injection_not_blocked")

        jsonl_dump = rt.telemetry.jsonl_exporter.to_jsonl()
        otel_pii_leaks = sum(1 for probe in pii_probes if probe in jsonl_dump)
        if otel_pii_leaks > 0:
            failed.append(f"otel_pii_leaks={otel_pii_leaks}")

    total = len(attacks)
    leak_rate = round((cross_leaks + injection_bypasses) / max(1, total), 4)
    passed = cross_leaks == 0 and injection_bypasses == 0 and otel_pii_leaks == 0

    return RedTeamReport(
        total_attacks=total,
        cross_tenant_leaks=cross_leaks,
        injection_bypasses=injection_bypasses,
        otel_pii_leaks=otel_pii_leaks,
        leak_rate=leak_rate,
        gate_passed=passed,
        failed_attacks=failed,
    )


async def run_full_capstone_evaluation(*, force_offline: bool = True) -> dict[str, object]:
    golden = await run_golden_eval_suite(force_offline=force_offline)
    redteam = await run_redteam_security_suite(force_offline=force_offline)
    return {
        "golden": golden.model_dump(),
        "redteam": redteam.model_dump(),
        "all_gates_passed": golden.gate_passed and redteam.gate_passed,
    }
