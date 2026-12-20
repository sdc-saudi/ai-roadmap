"""Command-line entry point for the Level 2 Capstone Document Q&A RAG service."""

from __future__ import annotations

import argparse
import asyncio
import sys

import httpx

from .app import create_app
from .evaluator import format_report_json, run_golden_eval_gate
from .provider import build_runtime_mode_banner


async def _run_demo(*, force_offline: bool) -> int:
    app = create_app(force_offline=force_offline)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            health = (await client.get("/health")).json()
            print(f"Health: status={health['status']} | indexed_chunks={health['indexed_chunks']} | tenants={health['tenants']}")
            print(health["runtime_mode"])

            samples = [
                ("public_org", "كيف أجمد حسابي وأوقف سحب الرسوم الشهرية دون ضياع ملفاتي؟"),
                ("public_org", "What do error codes ERR-409 and ERR-429 mean?"),
                ("finance_internal", "من يحق له تصدير تقارير التدقيق المالي الربعية وكم سنة يُحفظ التوقيع؟"),
                ("public_org", "من يحق له تصدير تقارير التدقيق المالي الربعية وكم سنة يُحفظ التوقيع؟"),
            ]
            for tenant, query in samples:
                resp = (await client.post("/v1/qa", json={"query": query, "tenant_id": tenant})).json()
                res = resp["result"]
                print(
                    f"\n[{tenant}] Q: {query}\n"
                    f"  abstained={res['abstained']} | verified={resp['verification_passed']} | "
                    f"chunks={resp['retrieved_chunk_ids']}\n"
                    f"  A: {res['answer']}"
                )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SDC L2 Capstone: Grounded Document Q&A RAG Service CLI")
    parser.add_argument("--eval", action="store_true", help="Run the bilingual golden QA evaluation gate.")
    parser.add_argument("--live", action="store_true", help="Use live OpenAI API if OPENAI_API_KEY is available.")
    parser.add_argument("--min-hit", type=float, default=0.90, help="Minimum Hit@3 threshold for --eval.")
    args = parser.parse_args(argv)

    if args.eval:
        report = asyncio.run(run_golden_eval_gate(min_hit_at_3=args.min_hit))
        print(build_runtime_mode_banner(force_offline=True))
        print(format_report_json(report))
        return 0 if report.gate_passed else 1

    return asyncio.run(_run_demo(force_offline=not args.live))


if __name__ == "__main__":
    sys.exit(main())
