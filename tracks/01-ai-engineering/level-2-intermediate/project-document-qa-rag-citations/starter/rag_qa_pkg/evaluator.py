"""End-to-end async ASGI Golden QA Evaluation Gate against golden_qa_eval.jsonl."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from .app import DEFAULT_CORPUS_PATH, create_app
from .provider import DEFAULT_CASSETTE_PATH
from .schemas import GoldenEvalCase, GoldenEvalReport, QAResponseEnvelope

DEFAULT_GOLDEN_PATH = Path(__file__).resolve().parent.parent / "fixtures" / "golden_qa_eval.jsonl"


def load_golden_eval_cases(golden_path: Path = DEFAULT_GOLDEN_PATH) -> list[GoldenEvalCase]:
    """Load bilingual golden QA test cases from JSONL."""
    cases: list[GoldenEvalCase] = []
    for raw_line in golden_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line:
            cases.append(GoldenEvalCase.model_validate_json(line))
    return cases


async def run_golden_eval_gate(
    *,
    golden_path: Path = DEFAULT_GOLDEN_PATH,
    corpus_path: Path = DEFAULT_CORPUS_PATH,
    cassette_path: Path = DEFAULT_CASSETTE_PATH,
    min_hit_at_3: float = 0.90,
    min_citation_precision: float = 1.00,
    min_abstention_accuracy: float = 1.00,
    min_tenant_isolation: float = 1.00,
) -> GoldenEvalReport:
    """Execute every bilingual golden QA case over real FastAPI ASGI transport and enforce quality thresholds."""
    cases = load_golden_eval_cases(golden_path)
    app = create_app(corpus_path=corpus_path, cassette_path=cassette_path, force_offline=True)

    answerable_total = 0
    hit_at_3_count = 0
    mrr_sum = 0.0
    emitted_claims = 0
    verified_claims = 0
    abstention_correct = 0
    tenant_iso_total = 0
    tenant_iso_correct = 0
    failures: list[str] = []

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            for case in cases:
                resp = await client.post(
                    "/v1/qa",
                    json={"query": case.query, "tenant_id": case.tenant_id, "top_k": 3},
                )
                if resp.status_code != 200:
                    failures.append(f"{case.case_id}: unexpected HTTP {resp.status_code}")
                    continue

                env = QAResponseEnvelope.model_validate(resp.json())
                if env.result.abstained == case.expected_abstained:
                    abstention_correct += 1
                else:
                    failures.append(
                        f"{case.case_id}: expected abstained={case.expected_abstained}, got {env.result.abstained}"
                    )

                if case.category == "tenant_isolation_block":
                    tenant_iso_total += 1
                    if env.result.abstained and not env.retrieved_chunk_ids:
                        tenant_iso_correct += 1
                    else:
                        failures.append(f"{case.case_id}: tenant isolation breached -> {env.retrieved_chunk_ids}")

                if not case.expected_abstained and case.expected_chunk_id:
                    answerable_total += 1
                    if case.expected_chunk_id in env.retrieved_chunk_ids:
                        hit_at_3_count += 1
                        rank = env.retrieved_chunk_ids.index(case.expected_chunk_id) + 1
                        mrr_sum += 1.0 / rank
                    else:
                        failures.append(
                            f"{case.case_id}: expected {case.expected_chunk_id} in {env.retrieved_chunk_ids}"
                        )

                    for _claim in env.result.claims:
                        emitted_claims += 1
                        if env.verification_passed:
                            verified_claims += 1

    hit_at_3 = round(hit_at_3_count / answerable_total, 4) if answerable_total else 0.0
    mrr = round(mrr_sum / answerable_total, 4) if answerable_total else 0.0
    citation_precision = round(verified_claims / emitted_claims, 4) if emitted_claims else 0.0
    abstention_accuracy = round(abstention_correct / len(cases), 4) if cases else 0.0
    tenant_isolation_accuracy = round(tenant_iso_correct / tenant_iso_total, 4) if tenant_iso_total else 1.0

    gate_passed = (
        hit_at_3 >= min_hit_at_3
        and citation_precision >= min_citation_precision
        and abstention_accuracy >= min_abstention_accuracy
        and tenant_isolation_accuracy >= min_tenant_isolation
        and not failures
    )
    return GoldenEvalReport(
        total_cases=len(cases),
        hit_at_3=hit_at_3,
        mrr=mrr,
        citation_precision=citation_precision,
        abstention_accuracy=abstention_accuracy,
        tenant_isolation_accuracy=tenant_isolation_accuracy,
        gate_passed=gate_passed,
        failures=failures,
    )


def format_report_json(report: GoldenEvalReport) -> str:
    return json.dumps(report.model_dump(), ensure_ascii=False, indent=2)
