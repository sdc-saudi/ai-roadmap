"""CLI entry point for the Level 3 Capstone Multimodal RAG Service & Eval Suite."""

from __future__ import annotations

import argparse
import asyncio
import json

import httpx

from .app import create_app
from .evaluator import run_full_capstone_evaluation, run_golden_eval_suite, run_redteam_security_suite
from .provider import build_runtime_mode_banner


async def _run_demo(*, force_offline: bool) -> dict[str, object]:
    app = create_app(force_offline=force_offline)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            health = (await client.get("/health")).json()
            q1 = (
                await client.post(
                    "/v1/query",
                    json={
                        "query": "ما مكونات المخطط المعماري لخدمة RAG في صورة architecture_diagram؟",
                        "principal": {
                            "user_id": "demo-eng",
                            "tenant_id": "tenant_riyadh",
                            "roles": ["engineer"],
                            "max_clearance": 2,
                        },
                    },
                )
            ).json()
            q2_cached = (
                await client.post(
                    "/v1/query",
                    json={
                        "query": "ما مكونات المخطط المعماري لخدمة RAG في صورة architecture_diagram؟",
                        "principal": {
                            "user_id": "demo-eng",
                            "tenant_id": "tenant_riyadh",
                            "roles": ["engineer"],
                            "max_clearance": 2,
                        },
                    },
                )
            ).json()
    return {"health": health, "first_call": q1, "cached_call": q2_cached}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SDC Level 3 Capstone: Multimodal RAG Service & Eval Suite")
    parser.add_argument("--eval", action="store_true", help="Run Golden Multimodal + Red-Team Security Eval Gates")
    parser.add_argument("--redteam", action="store_true", help="Run Red-Team Security Suite only")
    parser.add_argument("--live", action="store_true", help="Enable LIVE_API mode when OPENAI_API_KEY is set")
    args = parser.parse_args(argv)

    force_offline = not args.live
    print(build_runtime_mode_banner(force_offline=force_offline))

    if args.redteam:
        report = asyncio.run(run_redteam_security_suite(force_offline=force_offline))
        print(json.dumps(report.model_dump(), ensure_ascii=False, indent=2))
        return 0 if report.gate_passed else 1

    if args.eval:
        full = asyncio.run(run_full_capstone_evaluation(force_offline=force_offline))
        print(json.dumps(full, ensure_ascii=False, indent=2))
        return 0 if full["all_gates_passed"] else 1

    golden = asyncio.run(run_golden_eval_suite(force_offline=force_offline))
    demo = asyncio.run(_run_demo(force_offline=force_offline))
    print(json.dumps({"demo": demo, "golden_gate_passed": golden.gate_passed}, ensure_ascii=False, indent=2))
    return 0 if golden.gate_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
