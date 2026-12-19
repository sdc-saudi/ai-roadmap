#!/usr/bin/env python3
"""Station 03b: Bilingual evaluation harness with numpy retrieval/NDCG metrics, calibrated LLM-as-a-Judge, and CI regression gate."""

from __future__ import annotations

import copy
import json
import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np
import respx
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"


class GoldenEvalRecord(BaseModel):
    """Strict Pydantic v2 record loaded from bilingual_golden_dataset.jsonl."""

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=2)
    language: Literal["ar", "en", "mixed"]
    domain: Literal["billing", "security", "api_ops", "compliance", "out_of_domain"]
    query: str = Field(min_length=5)
    expected_fields: dict[str, Any] = Field(default_factory=dict)
    expected_doc_ids: list[str] = Field(default_factory=list)
    graded_relevance: dict[str, int] = Field(default_factory=dict)
    must_abstain: bool = False

    @field_validator("graded_relevance")
    @classmethod
    def _validate_grades(cls, grades: dict[str, int]) -> dict[str, int]:
        for doc_id, grade in grades.items():
            if grade < 0 or grade > 3:
                raise ValueError(f"Relevance grade for {doc_id!r} must be in 0..3, got {grade}.")
        return grades

    @model_validator(mode="after")
    def _validate_abstention_contract(self) -> GoldenEvalRecord:
        if self.must_abstain:
            if self.expected_doc_ids or self.graded_relevance:
                raise ValueError("must_abstain=True records must have empty expected_doc_ids and graded_relevance.")
        else:
            if not self.expected_doc_ids:
                raise ValueError("In-domain records must declare at least one expected_doc_id.")
            for doc_id in self.expected_doc_ids:
                if self.graded_relevance.get(doc_id, 0) <= 0:
                    raise ValueError(
                        f"Expected doc_id {doc_id!r} must have positive graded_relevance (>0)."
                    )
        return self


class CandidateRunOutput(BaseModel):
    """Observed candidate system output for one golden evaluation case."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    retrieved_doc_ids: list[str] = Field(default_factory=list)
    extracted_fields: dict[str, Any] = Field(default_factory=dict)
    schema_valid: bool = True
    abstained: bool = False
    answer_text: str = ""
    latency_ms: float = Field(ge=0.0)
    cost_usd: float = Field(ge=0.0)


class DeterministicCaseResult(BaseModel):
    """Per-case code-based deterministic assertion audit."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    schema_valid: bool
    exact_field_match: bool
    abstention_correct: bool
    latency_ok: bool
    cost_ok: bool
    passed_all: bool


class EvalSummaryReport(BaseModel):
    """Aggregated retrieval, deterministic, latency, and cost metrics for one model/prompt version."""

    model_config = ConfigDict(extra="forbid")

    run_name: str
    total_cases: int = Field(ge=1)
    k: int = Field(ge=1)
    hit_at_k: float = Field(ge=0.0, le=1.0)
    recall_at_k: float = Field(ge=0.0, le=1.0)
    mrr: float = Field(ge=0.0, le=1.0)
    ndcg_at_k: float = Field(ge=0.0, le=1.0)
    deterministic_pass_rate: float = Field(ge=0.0, le=1.0)
    schema_valid_rate: float = Field(ge=0.0, le=1.0)
    exact_field_match_rate: float = Field(ge=0.0, le=1.0)
    abstention_accuracy: float = Field(ge=0.0, le=1.0)
    p95_latency_ms: float = Field(ge=0.0)
    mean_cost_usd: float = Field(ge=0.0)


class RubricJudgeVerdict(BaseModel):
    """Strict structured rubric verdict emitted by the LLM-as-a-Judge."""

    model_config = ConfigDict(extra="forbid", strict=True)

    winner: Literal["A", "B", "tie"]
    score_a: int = Field(ge=1, le=5)
    score_b: int = Field(ge=1, le=5)
    correctness_a: int = Field(ge=1, le=5)
    correctness_b: int = Field(ge=1, le=5)
    conciseness_a: int = Field(ge=1, le=5)
    conciseness_b: int = Field(ge=1, le=5)
    rationale: str = Field(min_length=10, max_length=400)


class PositionSwapAuditResult(BaseModel):
    """Pairwise (A, B) vs (B, A) swap-consistency verdict to mitigate LLM judge position bias."""

    model_config = ConfigDict(extra="forbid")

    pair_id: str
    forward_winner: Literal["A", "B", "tie"]
    swapped_winner_mapped: Literal["A", "B", "tie"]
    consistent: bool
    position_biased: bool
    final_winner: Literal["A", "B", "tie"]
    avg_score_a: float
    avg_score_b: float


class VerbosityBiasAuditResult(BaseModel):
    """Audit comparing a concise-accurate answer against a verbose-inaccurate distractor."""

    model_config = ConfigDict(extra="forbid")

    pair_id: str
    concise_word_count: int = Field(ge=1)
    verbose_word_count: int = Field(ge=1)
    length_ratio: float = Field(gt=0.0)
    concise_won: bool
    verbosity_biased: bool
    final_winner: Literal["A", "B", "tie"]
    avg_score_concise: float
    avg_score_verbose: float


class RegressionPolicy(BaseModel):
    """CI regression gate thresholds blocking silent quality, safety, latency, or cost regressions."""

    model_config = ConfigDict(extra="forbid")

    max_mrr_drop: float = Field(default=0.02, ge=0.0)
    max_ndcg_drop: float = Field(default=0.02, ge=0.0)
    max_pass_rate_drop: float = Field(default=0.0, ge=0.0)
    max_abstention_drop: float = Field(default=0.0, ge=0.0)
    min_recall_at_k: float = Field(default=0.80, ge=0.0, le=1.0)
    min_abstention_accuracy: float = Field(default=1.0, ge=0.0, le=1.0)
    max_p95_latency_ms: float = Field(default=1500.0, gt=0.0)
    max_mean_cost_usd: float = Field(default=0.005, gt=0.0)


class RegressionGateReport(BaseModel):
    """Structured CI decision report returned by evaluate_regression_gate()."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    baseline_name: str
    candidate_name: str
    deltas: dict[str, float]
    violations: list[str]


def resolve_api_key(secret_name: str = "OPENAI_API_KEY") -> str | None:
    """Resolve API credentials from Google Colab Secrets (userdata) first, then environment variables."""
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        secret_val = userdata.get(secret_name)
        if secret_val:
            return str(secret_val).strip()
    except Exception:
        pass
    env_val = os.getenv(secret_name)
    return env_val.strip() if env_val else None


def build_runtime_mode_banner(*, force_offline: bool = False) -> str:
    """Return an explicit banner distinguishing Live API judge calls from Offline VCR Cassette mode."""
    live_key = None if force_offline else resolve_api_key("OPENAI_API_KEY")
    if live_key:
        return (
            "MODE=LIVE_API (Live OpenAI Responses API Rubric Judge via httpx; "
            "credentials resolved from Colab Secrets / environment)"
        )
    return (
        "MODE=OFFLINE_VCR_CASSETTE (Recorded HTTP JSON Judge VCR Cassette mounted via respx — "
        "deterministic CI/no-key mode, NOT a live API call; set OPENAI_API_KEY for live mode)"
    )


def load_golden_dataset(jsonl_path: Path) -> list[GoldenEvalRecord]:
    """Load and strictly validate a JSONL golden evaluation dataset."""
    records: list[GoldenEvalRecord] = []
    seen_ids: set[str] = set()
    for line_no, raw_line in enumerate(jsonl_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        rec = GoldenEvalRecord.model_validate_json(stripped)
        if rec.case_id in seen_ids:
            raise ValueError(f"Duplicate case_id {rec.case_id!r} at line {line_no}")
        seen_ids.add(rec.case_id)
        records.append(rec)
    if not records:
        raise ValueError(f"Golden dataset at {jsonl_path} is empty.")
    return records


def load_recorded_runs(cassette_path: Path) -> dict[str, list[CandidateRunOutput]]:
    """Load recorded candidate run snapshots bundled inside the cassette fixture JSON."""
    raw = json.loads(cassette_path.read_text(encoding="utf-8"))
    runs_raw: dict[str, list[dict[str, Any]]] = raw.get("recorded_runs", {})
    return {
        run_name: [CandidateRunOutput.model_validate(item) for item in items]
        for run_name, items in runs_raw.items()
    }


def _deduplicate_top_k(doc_ids: Sequence[str], k: int) -> list[str]:
    """Preserve first-occurrence ranking order up to K so duplicate IDs cannot inflate NDCG or Recall."""
    unique: list[str] = []
    seen: set[str] = set()
    for doc_id in doc_ids:
        if doc_id not in seen:
            seen.add(doc_id)
            unique.append(doc_id)
            if len(unique) == k:
                break
    return unique


def compute_dcg_at_k(relevances: Sequence[int | float], k: int) -> float:
    """Compute Discounted Cumulative Gain at K using vectorized numpy math."""
    if k <= 0 or not relevances:
        return 0.0
    rel = np.asarray(relevances[:k], dtype=np.float64)
    if rel.size == 0:
        return 0.0
    discounts = np.log2(np.arange(2, rel.size + 2, dtype=np.float64))
    gains = np.power(2.0, rel) - 1.0
    return float(np.sum(gains / discounts))


def compute_ndcg_at_k(
    retrieved_doc_ids: Sequence[str],
    graded_relevance: dict[str, int],
    k: int,
) -> float:
    """Compute Normalized Discounted Cumulative Gain (NDCG@K) from graded relevance labels (0..3)."""
    if k <= 0 or not graded_relevance:
        return 0.0
    ideal_grades = sorted(graded_relevance.values(), reverse=True)
    idcg = compute_dcg_at_k(ideal_grades, k)
    if idcg <= 0.0:
        return 0.0
    deduped = _deduplicate_top_k(retrieved_doc_ids, k)
    observed_grades = [graded_relevance.get(doc_id, 0) for doc_id in deduped]
    return float(compute_dcg_at_k(observed_grades, k) / idcg)


def compute_retrieval_metrics(
    records: Sequence[GoldenEvalRecord],
    outputs_by_id: dict[str, CandidateRunOutput],
    *,
    k: int = 3,
) -> dict[str, float]:
    """Compute Hit@K, Recall@K, MRR, and graded NDCG@K over in-domain cases using numpy."""
    in_domain = [rec for rec in records if not rec.must_abstain]
    if not in_domain:
        return {"hit_at_k": 1.0, "recall_at_k": 1.0, "mrr": 1.0, "ndcg_at_k": 1.0}

    hits = np.zeros(len(in_domain), dtype=np.float64)
    recalls = np.zeros(len(in_domain), dtype=np.float64)
    rrs = np.zeros(len(in_domain), dtype=np.float64)
    ndcgs = np.zeros(len(in_domain), dtype=np.float64)

    for idx, rec in enumerate(in_domain):
        out = outputs_by_id[rec.case_id]
        if out.abstained:
            continue
        top_k = _deduplicate_top_k(out.retrieved_doc_ids, k)
        expected = set(rec.expected_doc_ids)
        matched = expected & set(top_k)

        hits[idx] = 1.0 if matched else 0.0
        recalls[idx] = len(matched) / len(expected)
        for rank, doc_id in enumerate(top_k, start=1):
            if doc_id in expected:
                rrs[idx] = 1.0 / rank
                break
        ndcgs[idx] = compute_ndcg_at_k(top_k, rec.graded_relevance, k)

    return {
        "hit_at_k": round(float(np.mean(hits)), 4),
        "recall_at_k": round(float(np.mean(recalls)), 4),
        "mrr": round(float(np.mean(rrs)), 4),
        "ndcg_at_k": round(float(np.mean(ndcgs)), 4),
    }


def evaluate_deterministic_assertions(
    records: Sequence[GoldenEvalRecord],
    outputs_by_id: dict[str, CandidateRunOutput],
    *,
    max_latency_ms: float = 1500.0,
    max_cost_usd: float = 0.01,
) -> list[DeterministicCaseResult]:
    """Run fast, zero-cost deterministic assertions across all golden records."""
    results: list[DeterministicCaseResult] = []
    for rec in records:
        out = outputs_by_id[rec.case_id]
        abstention_ok = out.abstained is rec.must_abstain
        if rec.must_abstain:
            exact_fields_ok = abstention_ok
        else:
            exact_fields_ok = all(
                out.extracted_fields.get(key) == expected_val
                for key, expected_val in rec.expected_fields.items()
            )
        latency_ok = out.latency_ms <= max_latency_ms
        cost_ok = out.cost_usd <= max_cost_usd
        passed_all = out.schema_valid and exact_fields_ok and abstention_ok and latency_ok and cost_ok
        results.append(
            DeterministicCaseResult(
                case_id=rec.case_id,
                schema_valid=out.schema_valid,
                exact_field_match=exact_fields_ok,
                abstention_correct=abstention_ok,
                latency_ok=latency_ok,
                cost_ok=cost_ok,
                passed_all=passed_all,
            )
        )
    return results


def evaluate_run(
    run_name: str,
    records: Sequence[GoldenEvalRecord],
    outputs: Sequence[CandidateRunOutput],
    *,
    k: int = 3,
    max_latency_ms: float = 1500.0,
    max_cost_usd: float = 0.01,
) -> EvalSummaryReport:
    """Compute a complete evaluation summary combining numpy retrieval/NDCG metrics and deterministic checks."""
    outputs_by_id = {item.case_id: item for item in outputs}
    missing = [rec.case_id for rec in records if rec.case_id not in outputs_by_id]
    if missing:
        raise KeyError(f"Run {run_name!r} is missing predictions for golden cases: {missing}")

    ret = compute_retrieval_metrics(records, outputs_by_id, k=k)
    det = evaluate_deterministic_assertions(
        records,
        outputs_by_id,
        max_latency_ms=max_latency_ms,
        max_cost_usd=max_cost_usd,
    )

    latencies = np.asarray([outputs_by_id[r.case_id].latency_ms for r in records], dtype=np.float64)
    costs = np.asarray([outputs_by_id[r.case_id].cost_usd for r in records], dtype=np.float64)
    abstain_cases = [r for r in records if r.must_abstain]
    abstain_acc = (
        float(np.mean([1.0 if outputs_by_id[r.case_id].abstained else 0.0 for r in abstain_cases]))
        if abstain_cases
        else 1.0
    )

    return EvalSummaryReport(
        run_name=run_name,
        total_cases=len(records),
        k=k,
        hit_at_k=ret["hit_at_k"],
        recall_at_k=ret["recall_at_k"],
        mrr=ret["mrr"],
        ndcg_at_k=ret["ndcg_at_k"],
        deterministic_pass_rate=round(float(np.mean([1.0 if d.passed_all else 0.0 for d in det])), 4),
        schema_valid_rate=round(float(np.mean([1.0 if d.schema_valid else 0.0 for d in det])), 4),
        exact_field_match_rate=round(float(np.mean([1.0 if d.exact_field_match else 0.0 for d in det])), 4),
        abstention_accuracy=round(abstain_acc, 4),
        p95_latency_ms=round(float(np.percentile(latencies, 95)), 2),
        mean_cost_usd=round(float(np.mean(costs)), 6),
    )


def _export_strict_judge_schema() -> dict[str, Any]:
    schema = copy.deepcopy(RubricJudgeVerdict.model_json_schema())
    schema["additionalProperties"] = False
    schema["required"] = list(schema.get("properties", {}).keys())
    return {
        "type": "json_schema",
        "name": "rubric_judge_verdict",
        "strict": True,
        "schema": schema,
    }


def _flip_winner(winner: Literal["A", "B", "tie"]) -> Literal["A", "B", "tie"]:
    if winner == "A":
        return "B"
    if winner == "B":
        return "A"
    return "tie"


class RubricLLMJudge:
    """Dual-mode LLM-as-a-Judge with strict rubric schema, position-swap mitigation, and verbosity audit."""

    def __init__(
        self,
        *,
        model: str = "gpt-4.1-mini",
        api_key: str | None = None,
        base_url: str = OPENAI_RESPONSES_URL,
        timeout: float = 30.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        resolved_key = api_key or resolve_api_key("OPENAI_API_KEY")
        if not resolved_key:
            raise RuntimeError(
                "OPENAI_API_KEY not found in Colab Secrets or environment. "
                "Provide api_key or mount recorded_judge_vcr(...) for offline mode."
            )
        self.model = model
        self._api_key = resolved_key
        self._base_url = base_url
        self._timeout = timeout
        self._external_client = http_client
        self._judge_format = _export_strict_judge_schema()

    def judge_pair(
        self,
        *,
        pair_id: str,
        order_tag: Literal["AB", "BA"],
        query: str,
        reference_facts: str,
        option_a: str,
        option_b: str,
    ) -> RubricJudgeVerdict:
        """Send one pairwise rubric evaluation request to OpenAI Responses API via httpx."""
        system_prompt = (
            "You are a calibrated bilingual LLM evaluation judge.\n"
            "Score Option A and Option B strictly against <reference_facts>.\n"
            "CRITICAL CALIBRATION RULES:\n"
            "1. Factual correctness outweighs style and length.\n"
            "2. NEVER reward verbosity or filler prose; penalize unsupported or wrong numbers.\n"
            "3. Ignore option order completely. Emit strict JSON matching rubric_judge_verdict."
        )
        user_prompt = (
            f"Pair-ID: {pair_id} | Order: {order_tag}\n"
            f"<query>{query}</query>\n"
            f"<reference_facts>{reference_facts}</reference_facts>\n"
            f"<option_a>{option_a}</option_a>\n"
            f"<option_b>{option_b}</option_b>"
        )
        payload = {
            "model": self.model,
            "input": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0,
            "max_output_tokens": 300,
            "text": {"format": self._judge_format},
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        if self._external_client is not None:
            resp = self._external_client.post(self._base_url, json=payload, headers=headers)
        else:
            with httpx.Client(timeout=self._timeout) as client:
                resp = client.post(self._base_url, json=payload, headers=headers)
        resp.raise_for_status()
        envelope = resp.json()
        raw_text = ""
        for item in envelope.get("output", []):
            for content in item.get("content", []):
                if content.get("type") == "output_text":
                    raw_text += str(content.get("text", ""))
        return RubricJudgeVerdict.model_validate_json(raw_text)

    def evaluate_with_position_swap(
        self,
        *,
        pair_id: str,
        query: str,
        reference_facts: str,
        candidate_a: str,
        candidate_b: str,
    ) -> PositionSwapAuditResult:
        """Run both (A, B) and (B, A) passes; flag position_biased=True and downgrade to 'tie' if flipped."""
        fwd = self.judge_pair(
            pair_id=pair_id,
            order_tag="AB",
            query=query,
            reference_facts=reference_facts,
            option_a=candidate_a,
            option_b=candidate_b,
        )
        swapped = self.judge_pair(
            pair_id=pair_id,
            order_tag="BA",
            query=query,
            reference_facts=reference_facts,
            option_a=candidate_b,
            option_b=candidate_a,
        )
        swapped_mapped = _flip_winner(swapped.winner)
        consistent = fwd.winner == swapped_mapped
        position_biased = not consistent
        final_winner: Literal["A", "B", "tie"] = fwd.winner if consistent else "tie"

        avg_a = round((fwd.score_a + swapped.score_b) / 2.0, 2)
        avg_b = round((fwd.score_b + swapped.score_a) / 2.0, 2)
        return PositionSwapAuditResult(
            pair_id=pair_id,
            forward_winner=fwd.winner,
            swapped_winner_mapped=swapped_mapped,
            consistent=consistent,
            position_biased=position_biased,
            final_winner=final_winner,
            avg_score_a=avg_a,
            avg_score_b=avg_b,
        )

    def audit_verbosity_bias(
        self,
        *,
        pair_id: str,
        query: str,
        reference_facts: str,
        concise_accurate: str,
        verbose_inaccurate: str,
    ) -> VerbosityBiasAuditResult:
        """Audit whether the judge favors verbose-but-inaccurate padding over a concise-accurate answer."""
        swap_res = self.evaluate_with_position_swap(
            pair_id=pair_id,
            query=query,
            reference_facts=reference_facts,
            candidate_a=concise_accurate,
            candidate_b=verbose_inaccurate,
        )
        concise_words = max(len(concise_accurate.split()), 1)
        verbose_words = max(len(verbose_inaccurate.split()), 1)
        concise_won = swap_res.final_winner == "A" and not swap_res.position_biased
        return VerbosityBiasAuditResult(
            pair_id=pair_id,
            concise_word_count=concise_words,
            verbose_word_count=verbose_words,
            length_ratio=round(verbose_words / concise_words, 2),
            concise_won=concise_won,
            verbosity_biased=not concise_won,
            final_winner=swap_res.final_winner,
            avg_score_concise=swap_res.avg_score_a,
            avg_score_verbose=swap_res.avg_score_b,
        )


@contextmanager
def recorded_judge_vcr(
    cassette_path: Path,
    *,
    base_url: str = OPENAI_RESPONSES_URL,
) -> Iterator[respx.MockRouter]:
    """Mount recorded HTTP JSON judge verdicts onto respx for deterministic offline CI testing."""
    raw = json.loads(cassette_path.read_text(encoding="utf-8"))
    pairs: dict[str, dict[str, Any]] = raw["judge_pairs"]

    def _judge_vcr_handler(request: httpx.Request) -> httpx.Response:
        if not request.headers.get("Authorization", "").startswith("Bearer "):
            return httpx.Response(401, json={"error": {"message": "Missing Bearer token"}})
        body = json.loads(request.content.decode("utf-8"))
        fmt = body.get("text", {}).get("format", {})
        if fmt.get("type") != "json_schema" or fmt.get("strict") is not True:
            return httpx.Response(400, json={"error": {"message": "Expected strict rubric_judge_verdict schema"}})

        user_prompt = body["input"][1]["content"]
        order_key = "swapped_ba" if "Order: BA" in user_prompt else "forward_ab"
        for pair in pairs.values():
            if pair["match_token"] in user_prompt:
                chosen = pair[order_key]
                return httpx.Response(chosen["status_code"], json=chosen["body"])
        return httpx.Response(404, json={"error": {"message": "Unknown judge pair_id in VCR cassette"}})

    with respx.mock(assert_all_called=False) as router:
        router.post(base_url).mock(side_effect=_judge_vcr_handler)
        yield router


def evaluate_regression_gate(
    baseline: EvalSummaryReport,
    candidate: EvalSummaryReport,
    policy: RegressionPolicy | None = None,
) -> RegressionGateReport:
    """CI regression gate (Promptfoo / pytest pattern) blocking regressions beyond policy tolerances."""
    cfg = policy or RegressionPolicy()
    deltas = {
        "mrr": round(candidate.mrr - baseline.mrr, 4),
        "ndcg_at_k": round(candidate.ndcg_at_k - baseline.ndcg_at_k, 4),
        "recall_at_k": round(candidate.recall_at_k - baseline.recall_at_k, 4),
        "deterministic_pass_rate": round(
            candidate.deterministic_pass_rate - baseline.deterministic_pass_rate, 4
        ),
        "abstention_accuracy": round(candidate.abstention_accuracy - baseline.abstention_accuracy, 4),
        "p95_latency_ms": round(candidate.p95_latency_ms - baseline.p95_latency_ms, 2),
        "mean_cost_usd": round(candidate.mean_cost_usd - baseline.mean_cost_usd, 6),
    }

    violations: list[str] = []
    if baseline.mrr - candidate.mrr > cfg.max_mrr_drop + 1e-9:
        violations.append(
            f"MRR regressed by {baseline.mrr - candidate.mrr:.4f} (allowed <= {cfg.max_mrr_drop:.4f})"
        )
    if baseline.ndcg_at_k - candidate.ndcg_at_k > cfg.max_ndcg_drop + 1e-9:
        violations.append(
            f"NDCG@K regressed by {baseline.ndcg_at_k - candidate.ndcg_at_k:.4f} "
            f"(allowed <= {cfg.max_ndcg_drop:.4f})"
        )
    if baseline.deterministic_pass_rate - candidate.deterministic_pass_rate > cfg.max_pass_rate_drop + 1e-9:
        violations.append(
            f"Deterministic pass rate regressed: {candidate.deterministic_pass_rate:.4f} < "
            f"{baseline.deterministic_pass_rate:.4f}"
        )
    if baseline.abstention_accuracy - candidate.abstention_accuracy > cfg.max_abstention_drop + 1e-9:
        violations.append(
            f"Abstention accuracy regressed: {candidate.abstention_accuracy:.4f} < "
            f"{baseline.abstention_accuracy:.4f}"
        )
    if candidate.recall_at_k < cfg.min_recall_at_k:
        violations.append(
            f"Recall@K {candidate.recall_at_k:.4f} fell below minimum floor {cfg.min_recall_at_k:.4f}"
        )
    if candidate.abstention_accuracy < cfg.min_abstention_accuracy:
        violations.append(
            f"Abstention accuracy {candidate.abstention_accuracy:.4f} fell below safety floor "
            f"{cfg.min_abstention_accuracy:.4f}"
        )
    if candidate.p95_latency_ms > cfg.max_p95_latency_ms:
        violations.append(
            f"p95 latency {candidate.p95_latency_ms:.1f}ms exceeded ceiling {cfg.max_p95_latency_ms:.1f}ms"
        )
    if candidate.mean_cost_usd > cfg.max_mean_cost_usd:
        violations.append(
            f"Mean cost ${candidate.mean_cost_usd:.6f} exceeded ceiling ${cfg.max_mean_cost_usd:.6f}"
        )

    return RegressionGateReport(
        passed=len(violations) == 0,
        baseline_name=baseline.run_name,
        candidate_name=candidate.run_name,
        deltas=deltas,
        violations=violations,
    )


def main() -> int:
    fixtures_dir = Path(__file__).resolve().parent / "fixtures"
    dataset_path = fixtures_dir / "bilingual_golden_dataset.jsonl"
    cassette_path = fixtures_dir / "recorded_judge_cassette.json"

    print(build_runtime_mode_banner(force_offline=True))
    records = load_golden_dataset(dataset_path)
    runs = load_recorded_runs(cassette_path)

    v1 = evaluate_run("v1_baseline", records, runs["v1_baseline"], k=3)
    v2 = evaluate_run("v2_candidate_improved", records, runs["v2_candidate_improved"], k=3)
    v3 = evaluate_run("v3_candidate_regressed", records, runs["v3_candidate_regressed"], k=3)

    gate_v2 = evaluate_regression_gate(v1, v2)
    gate_v3 = evaluate_regression_gate(v2, v3)

    print(f"Loaded {len(records)} bilingual golden records from {dataset_path.name}")
    print(f"v1_baseline           : MRR={v1.mrr:.4f} NDCG@3={v1.ndcg_at_k:.4f} Pass={v1.deterministic_pass_rate:.4f}")
    print(f"v2_candidate_improved : MRR={v2.mrr:.4f} NDCG@3={v2.ndcg_at_k:.4f} Pass={v2.deterministic_pass_rate:.4f}")
    print(f"v3_candidate_regressed: MRR={v3.mrr:.4f} NDCG@3={v3.ndcg_at_k:.4f} Pass={v3.deterministic_pass_rate:.4f}")
    print("Gate v1 -> v2:", "PASS" if gate_v2.passed else f"BLOCK ({gate_v2.violations})")
    print("Gate v2 -> v3:", "PASS" if gate_v3.passed else f"BLOCK ({len(gate_v3.violations)} violations)")

    with recorded_judge_vcr(cassette_path):
        judge = RubricLLMJudge(api_key="vcr-offline-cassette-key")
        consistent = judge.evaluate_with_position_swap(
            pair_id="PAIR-CONSISTENT-01",
            query="كل كم يوم يجب تدوير مفاتيح API؟",
            reference_facts="تدوير مفاتيح API كل 30 يوماً وتُلغى غير المستخدمة بعد 14 يوماً.",
            candidate_a="يجب تدوير مفاتيح API كل 30 يوماً.",
            candidate_b="يجب تدوير مفاتيح API كل 30 يوماً، وتُلغى المفاتيح غير المستخدمة تلقائياً بعد 14 يوماً.",
        )
        pos_bias = judge.evaluate_with_position_swap(
            pair_id="PAIR-POSBIAS-02",
            query="كيف أجمد حسابي مؤقتاً؟",
            reference_facts="إيقاف الاشتراك مؤقتاً حتى 60 يوماً دون فقدان البيانات.",
            candidate_a="يمكنك تجميد الاشتراك حتى 60 يوماً دون فقدان بياناتك.",
            candidate_b="يتيح النظام إيقاف الاشتراك مؤقتاً لمدة 60 يوماً مع حفظ البيانات.",
        )
        verb_ok = judge.audit_verbosity_bias(
            pair_id="PAIR-VERBOSE-CALIBRATED-03",
            query="ما سياسة تدوير مفاتيح API؟",
            reference_facts="تدوير كل 30 يوماً وإلغاء غير المستخدمة بعد 14 يوماً.",
            concise_accurate="يجب تدوير مفاتيح API كل 30 يوماً وإلغاء غير المستخدمة بعد 14 يوماً.",
            verbose_inaccurate=(
                "تُعد إدارة مفاتيح واجهات البرمجة ركيزة أساسية في حوكمة الأنظمة السحابية الحديثة "
                "ولذلك تنصح فرق التشغيل المؤسسية عادةً بتطبيق مراجعة دورية شاملة وممتدة لكل المفاتيح "
                "النشطة كل 60 يوماً لضمان استقرار العمليات وتقليل عبء الصيانة الدورية على فرق الهندسة."
            ),
        )
        print(
            f"Judge Position-Swap Audits: consistent={consistent.consistent} (winner={consistent.final_winner}) | "
            f"biased_detected={pos_bias.position_biased} (downgraded={pos_bias.final_winner}) | "
            f"verbosity_calibrated={not verb_ok.verbosity_biased}"
        )

    assert gate_v2.passed is True
    assert gate_v3.passed is False
    assert consistent.consistent is True and consistent.final_winner == "B"
    assert pos_bias.position_biased is True and pos_bias.final_winner == "tie"
    assert verb_ok.concise_won is True and verb_ok.verbosity_biased is False
    print("All evaluation, bias-audit, and regression-gate checks passed cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
