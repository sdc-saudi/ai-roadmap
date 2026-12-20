#!/usr/bin/env python3
"""Station 01b: Anthropic's 5 Canonical Composable Agentic Workflow Patterns.

Implements all 5 patterns asynchronously via httpx.AsyncClient + respx VCR cassettes
+ strict Pydantic v2 contracts + recursive enforce_openai_strict_schema():
1. Prompt Chaining with programmatic validation gates (fail-fast or bounded 1-shot repair)
2. Routing to specialized handlers and model tiers (tier_fast vs tier_reasoning)
3. Parallelization (asyncio.gather) covering BOTH Sectioning and Voting quorum
4. Orchestrator-Workers dynamic task decomposition and synthesis
5. Evaluator-Optimizer iterative refinement loop with convergence threshold + max_iterations breaker
"""

from __future__ import annotations

import asyncio
import copy
import json
import os
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import httpx
import respx
from pydantic import BaseModel, ConfigDict, Field, model_validator

OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
TIER_MODELS: dict[str, str] = {
    "tier_fast": "gpt-4.1-mini",
    "tier_reasoning": "o4-mini",
}

PRIVATE_IP_RE = re.compile(r"\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")
SECRET_PREFIX_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{6,}\b")


# ---------------------------------------------------------------------------
# Strict Pydantic v2 Contracts for All 5 Patterns
# ---------------------------------------------------------------------------


class AdvisoryDraft(BaseModel):
    """Pattern 1 (Step 1): Raw bilingual customer incident advisory draft."""

    model_config = ConfigDict(extra="forbid", strict=True)

    incident_id: str = Field(min_length=4, max_length=32)
    headline_ar: str = Field(min_length=8, max_length=200)
    body_ar: str = Field(min_length=20, max_length=600)
    action_items: list[str] = Field(min_length=1, max_length=5)


class PublishedAdvisory(BaseModel):
    """Pattern 1 (Step 2): Final executive advisory emitted only after gate validation."""

    model_config = ConfigDict(extra="forbid", strict=True)

    incident_id: str = Field(min_length=4, max_length=32)
    channel: Literal["status_page_and_email", "internal_only"]
    executive_summary_ar: str = Field(min_length=15, max_length=400)
    checklist_count: int = Field(ge=1, le=5)
    approved_for_broadcast: bool


class PromptChainResult(BaseModel):
    """Combined outcome of Pattern 1 (Prompt Chaining + Programmatic Gate)."""

    model_config = ConfigDict(extra="forbid")

    draft: AdvisoryDraft
    published: PublishedAdvisory
    gate_repairs_used: int = Field(ge=0)
    gate_violations_caught: list[str] = Field(default_factory=list)
    total_server_latency_ms: float = Field(gt=0.0)


class ChainGateFailedError(RuntimeError):
    """Raised when Pattern 1 programmatic validation gate fails and repair is disabled or exhausted."""

    def __init__(self, violations: list[str], attempts: int) -> None:
        self.violations = violations
        self.attempts = attempts
        super().__init__(
            f"Prompt chain validation gate failed after {attempts} attempt(s): {'; '.join(violations)}"
        )


RouteName = Literal["billing_faq", "sre_incident", "security_escalation"]
ModelTier = Literal["tier_fast", "tier_reasoning"]


class RouteClassification(BaseModel):
    """Pattern 2 (Classifier): Strict routing decision enforcing tier safety invariants."""

    model_config = ConfigDict(extra="forbid", strict=True)

    route: RouteName
    model_tier: ModelTier
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(min_length=10, max_length=240)

    @model_validator(mode="after")
    def _enforce_tier_escalation_policy(self) -> RouteClassification:
        if self.route in {"security_escalation", "sre_incident"} and self.model_tier != "tier_reasoning":
            raise ValueError(
                f"route={self.route!r} cannot be downgraded to 'tier_fast'; must use 'tier_reasoning'."
            )
        return self


class SpecializedHandlerOutput(BaseModel):
    """Pattern 2 (Specialist): Output emitted by the selected domain handler."""

    model_config = ConfigDict(extra="forbid", strict=True)

    route: RouteName
    model_used: str = Field(min_length=3, max_length=64)
    resolution_ar: str = Field(min_length=15, max_length=400)
    escalation_required: bool


class RoutedWorkflowResult(BaseModel):
    """Combined outcome of Pattern 2 (Routing)."""

    model_config = ConfigDict(extra="forbid")

    classification: RouteClassification
    handler_output: SpecializedHandlerOutput
    total_server_latency_ms: float = Field(gt=0.0)


class SectionAssessment(BaseModel):
    """Pattern 3A (Sectioning): Independent assessment from one parallel specialist."""

    model_config = ConfigDict(extra="forbid", strict=True)

    section_name: Literal["pdpl_compliance", "security_posture", "arabic_ux_clarity"]
    status: Literal["pass", "warn", "fail"]
    score: float = Field(ge=0.0, le=1.0)
    findings: list[str] = Field(min_length=1, max_length=5)


class SectionedReviewReport(BaseModel):
    """Combined outcome of Pattern 3A (Parallel Sectioning via asyncio.gather)."""

    model_config = ConfigDict(extra="forbid")

    sections: list[SectionAssessment]
    mean_score: float = Field(ge=0.0, le=1.0)
    overall_status: Literal["pass", "warn", "fail"]
    sequential_latency_ms: float = Field(gt=0.0)
    parallel_critical_path_ms: float = Field(gt=0.0)
    speedup_factor: float = Field(ge=1.0)


class VoteBallot(BaseModel):
    """Pattern 3B (Voting): One independent safety evaluator ballot."""

    model_config = ConfigDict(extra="forbid", strict=True)

    voter_id: str = Field(min_length=3, max_length=48)
    approve: bool
    risk_score: int = Field(ge=0, le=100)
    rationale: str = Field(min_length=10, max_length=240)


class VotingDecision(BaseModel):
    """Combined outcome of Pattern 3B (Parallel Quorum Voting via asyncio.gather)."""

    model_config = ConfigDict(extra="forbid")

    approved: bool
    votes_for: int = Field(ge=0)
    votes_against: int = Field(ge=0)
    quorum_required: int = Field(ge=1)
    agreement_ratio: float = Field(ge=0.0, le=1.0)
    ballots: list[VoteBallot]
    dissent_rationales: list[str] = Field(default_factory=list)


class WorkerTaskSpec(BaseModel):
    """Pattern 4 (Subtask): Dynamically planned unit of work assigned to a worker."""

    model_config = ConfigDict(extra="forbid", strict=True)

    worker_id: str = Field(min_length=3, max_length=48)
    focus_area: str = Field(min_length=3, max_length=64)
    instructions: str = Field(min_length=10, max_length=240)


class OrchestratorPlan(BaseModel):
    """Pattern 4 (Orchestrator): Dynamic list of worker subtasks."""

    model_config = ConfigDict(extra="forbid", strict=True)

    objective: str = Field(min_length=10, max_length=240)
    subtasks: list[WorkerTaskSpec] = Field(min_length=2, max_length=5)


class WorkerContribution(BaseModel):
    """Pattern 4 (Worker): Output produced concurrently by one dynamic worker."""

    model_config = ConfigDict(extra="forbid", strict=True)

    worker_id: str = Field(min_length=3, max_length=48)
    focus_area: str = Field(min_length=3, max_length=64)
    key_finding: str = Field(min_length=10, max_length=300)
    risk_level: Literal["low", "medium", "high"]


class SynthesizedReport(BaseModel):
    """Pattern 4 (Synthesizer): Unified deliverable integrating all worker outputs."""

    model_config = ConfigDict(extra="forbid", strict=True)

    executive_summary_ar: str = Field(min_length=20, max_length=500)
    integrated_findings: list[str] = Field(min_length=2, max_length=6)
    worker_ids_used: list[str] = Field(min_length=2, max_length=5)
    overall_readiness: Literal["ready", "ready_with_monitoring", "blocked"]


class OrchestratorWorkersResult(BaseModel):
    """Combined outcome of Pattern 4 (Orchestrator-Workers)."""

    model_config = ConfigDict(extra="forbid")

    plan: OrchestratorPlan
    worker_outputs: list[WorkerContribution]
    synthesized: SynthesizedReport


class PolicyDraftRevision(BaseModel):
    """Pattern 5 (Optimizer): Policy text generated or refined on iteration k."""

    model_config = ConfigDict(extra="forbid", strict=True)

    revision: int = Field(ge=1, le=10)
    policy_text_ar: str = Field(min_length=20, max_length=600)


class EvaluationVerdict(BaseModel):
    """Pattern 5 (Evaluator): Rubric score and actionable revision guidance."""

    model_config = ConfigDict(extra="forbid", strict=True)

    score: float = Field(ge=0.0, le=1.0)
    passed: bool
    actionable_feedback: list[str] = Field(default_factory=list, max_length=5)


class EvaluatorOptimizerResult(BaseModel):
    """Combined outcome of Pattern 5 (Evaluator-Optimizer with hard circuit breaker)."""

    model_config = ConfigDict(extra="forbid")

    converged: bool
    stopped_by_circuit_breaker: bool
    iterations_used: int = Field(ge=1)
    final_score: float = Field(ge=0.0, le=1.0)
    final_draft: PolicyDraftRevision
    score_history: list[float]


# ---------------------------------------------------------------------------
# Dual-Mode Credentials, Runtime Banner & Strict JSON Schema Export
# ---------------------------------------------------------------------------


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
    """Return an explicit runtime banner separating Live API calls from Offline VCR Cassette playback."""
    live_key = None if force_offline else resolve_api_key("OPENAI_API_KEY")
    if live_key:
        return (
            "MODE=LIVE_API (Async OpenAI Responses API via httpx.AsyncClient + Pydantic v2; "
            "credentials resolved from Colab Secrets / environment)"
        )
    return (
        "MODE=OFFLINE_VCR_CASSETTE (Recorded HTTP JSON VCR Cassette mounted via respx — "
        "deterministic CI/no-key mode, NOT a live API call; set OPENAI_API_KEY for live mode)"
    )


def _enforce_strict_node(node: Any) -> Any:
    """Recursively enforce OpenAI Structured Outputs strict JSON Schema constraints."""
    if isinstance(node, list):
        return [_enforce_strict_node(item) for item in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        return {"$ref": node["$ref"]}

    out: dict[str, Any] = {}
    for key, value in node.items():
        if key == "default":
            continue
        out[key] = _enforce_strict_node(value)

    if out.get("type") == "object" or "properties" in out:
        props = out.get("properties", {})
        out["type"] = "object"
        out["additionalProperties"] = False
        out["required"] = list(props.keys())
    return out


def enforce_openai_strict_schema(model_cls: type[BaseModel], *, name: str) -> dict[str, Any]:
    """Export a Pydantic v2 model into an OpenAI Responses API text.format strict json_schema payload."""
    raw_schema = copy.deepcopy(model_cls.model_json_schema())
    strict_schema = _enforce_strict_node(raw_schema)
    return {
        "type": "json_schema",
        "name": name,
        "strict": True,
        "schema": strict_schema,
    }


# ---------------------------------------------------------------------------
# Async OpenAI Responses API Client & VCR Cassette
# ---------------------------------------------------------------------------


class AsyncResponsesWorkflowClient:
    """Dual-mode async HTTP client for OpenAI Responses API with strict JSON Schema validation."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = OPENAI_RESPONSES_URL,
        timeout: float = 30.0,
    ) -> None:
        resolved = api_key or resolve_api_key("OPENAI_API_KEY")
        if not resolved:
            raise RuntimeError(
                "OPENAI_API_KEY not found in Colab Secrets or environment. "
                "Provide api_key or mount recorded_patterns_vcr(...) for offline mode."
            )
        self._api_key = resolved
        self._base_url = base_url
        self._timeout = timeout

    async def post_structured(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        response_model: type[BaseModel],
        schema_name: str,
        scenario_key: str,
    ) -> tuple[Any, float]:
        """POST strict structured request asynchronously and return (validated_model, server_latency_ms)."""
        strict_fmt = enforce_openai_strict_schema(response_model, name=schema_name)
        payload = {
            "model": model,
            "input": messages,
            "temperature": 0,
            "text": {"format": strict_fmt},
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "X-Pattern-Scenario": scenario_key,
        }
        started = time.perf_counter()
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(self._base_url, json=payload, headers=headers)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        resp.raise_for_status()

        envelope = resp.json()
        raw_text = ""
        for item in envelope.get("output", []):
            for content in item.get("content", []):
                if content.get("type") == "output_text":
                    raw_text += str(content.get("text", ""))

        parsed = response_model.model_validate_json(raw_text)
        header_ms = resp.headers.get("x-openai-processing-ms")
        latency_ms = float(header_ms) if header_ms is not None else max(elapsed_ms, 1.0)
        return parsed, latency_ms


@contextmanager
def recorded_patterns_vcr(
    cassette_path: Path,
    *,
    base_url: str = OPENAI_RESPONSES_URL,
) -> Iterator[respx.MockRouter]:
    """Mount recorded HTTP Responses API fixtures for all 5 workflow patterns via respx."""
    raw = json.loads(cassette_path.read_text(encoding="utf-8"))
    patterns_map: dict[str, dict[str, Any]] = raw["patterns"]

    def _vcr_handler(request: httpx.Request) -> httpx.Response:
        if not request.headers.get("Authorization", "").startswith("Bearer "):
            return httpx.Response(401, json={"error": {"message": "Missing Bearer token"}})
        body = json.loads(request.content.decode("utf-8"))
        fmt = body.get("text", {}).get("format", {})
        if fmt.get("type") != "json_schema" or fmt.get("strict") is not True:
            return httpx.Response(400, json={"error": {"message": "Expected strict json_schema format"}})

        key = request.headers.get("X-Pattern-Scenario", "")
        entry = patterns_map.get(key)
        if entry is None:
            return httpx.Response(404, json={"error": {"message": f"Unknown pattern VCR scenario: {key}"}})

        envelope = {
            "id": entry["response_id"],
            "object": "response",
            "status": "completed",
            "model": body.get("model", TIER_MODELS["tier_fast"]),
            "output": [
                {
                    "id": f"msg_{entry['response_id']}",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {
                            "type": "output_text",
                            "text": json.dumps(entry["output_json"], ensure_ascii=False),
                        }
                    ],
                }
            ],
        }
        return httpx.Response(
            200,
            json=envelope,
            headers={"x-openai-processing-ms": str(entry["processing_ms"])},
        )

    with respx.mock(assert_all_called=False) as router:
        router.post(base_url).mock(side_effect=_vcr_handler)
        yield router


# ---------------------------------------------------------------------------
# Pattern 1: Prompt Chaining + Programmatic Validation Gate
# ---------------------------------------------------------------------------


def validate_chain_gate(draft: AdvisoryDraft, *, expected_incident_id: str) -> list[str]:
    """Programmatic safety and completeness gate enforced between Step 1 and Step 2."""
    violations: list[str] = []
    combined = f"{draft.headline_ar} {draft.body_ar} {' '.join(draft.action_items)}"
    if expected_incident_id not in draft.body_ar:
        violations.append(f"Body must explicitly cite incident_id '{expected_incident_id}'.")
    if PRIVATE_IP_RE.search(combined):
        violations.append("Draft leaks internal private IPv4 address (10.x.x.x).")
    if SECRET_PREFIX_RE.search(combined):
        violations.append("Draft leaks API credential prefix ('sk-...').")
    if len(draft.body_ar.split()) > 120:
        violations.append("Draft body exceeds 120-word customer clarity budget.")
    return violations


async def run_prompt_chain(
    client: AsyncResponsesWorkflowClient,
    *,
    incident_id: str,
    raw_incident_brief: str,
    step1_scenario_prefix: str = "chain_step1_clean",
    step2_scenario: str = "chain_step2_publish",
    allow_repair: bool = True,
    max_repairs: int = 1,
) -> PromptChainResult:
    """Pattern 1: Chain Step 1 (Draft) -> Programmatic Gate -> Step 2 (Publish) with bounded repair."""
    total_latency = 0.0
    caught_violations: list[str] = []
    repairs_used = 0
    draft: AdvisoryDraft | None = None

    max_attempts = (max_repairs + 1) if allow_repair else 1
    feedback: str | None = None

    for attempt in range(max_attempts):
        scenario_key = (
            step1_scenario_prefix
            if step1_scenario_prefix == "chain_step1_clean"
            else f"{step1_scenario_prefix}_attempt{attempt}"
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "Draft a clear Arabic customer incident advisory citing the exact incident_id "
                    "without leaking internal IPs or secret tokens."
                ),
            },
            {"role": "user", "content": f"Incident {incident_id}: {raw_incident_brief}"},
        ]
        if feedback:
            messages.append({"role": "user", "content": f"Fix these gate violations: {feedback}"})

        candidate, lat_ms = await client.post_structured(
            model=TIER_MODELS["tier_fast"],
            messages=messages,
            response_model=AdvisoryDraft,
            schema_name="advisory_draft",
            scenario_key=scenario_key,
        )
        total_latency += lat_ms
        violations = validate_chain_gate(candidate, expected_incident_id=incident_id)
        if not violations:
            draft = candidate
            break
        caught_violations.extend(violations)
        feedback = "; ".join(violations)
        if attempt + 1 < max_attempts:
            repairs_used += 1
        else:
            raise ChainGateFailedError(violations=violations, attempts=attempt + 1)

    assert draft is not None
    published, pub_lat_ms = await client.post_structured(
        model=TIER_MODELS["tier_fast"],
        messages=[
            {
                "role": "system",
                "content": "Format the validated customer advisory into an executive broadcast record.",
            },
            {"role": "user", "content": draft.model_dump_json()},
        ],
        response_model=PublishedAdvisory,
        schema_name="published_advisory",
        scenario_key=step2_scenario,
    )
    total_latency += pub_lat_ms
    return PromptChainResult(
        draft=draft,
        published=published,
        gate_repairs_used=repairs_used,
        gate_violations_caught=caught_violations,
        total_server_latency_ms=round(total_latency, 2),
    )


# ---------------------------------------------------------------------------
# Pattern 2: Routing (Typed Classification -> Specialized Handler & Model Tier)
# ---------------------------------------------------------------------------


async def run_routed_workflow(
    client: AsyncResponsesWorkflowClient,
    *,
    request_text: str,
    classify_scenario: str,
    handler_scenario: str,
) -> RoutedWorkflowResult:
    """Pattern 2: Classify incoming request and dispatch to the matching specialized model tier."""
    classification, cls_lat = await client.post_structured(
        model=TIER_MODELS["tier_fast"],
        messages=[
            {
                "role": "system",
                "content": (
                    "Classify the operations request into billing_faq, sre_incident, or security_escalation. "
                    "Escalate security_escalation and sre_incident to tier_reasoning."
                ),
            },
            {"role": "user", "content": request_text},
        ],
        response_model=RouteClassification,
        schema_name="route_classification",
        scenario_key=classify_scenario,
    )

    selected_model = TIER_MODELS[classification.model_tier]
    handler_prompt_by_route = {
        "billing_faq": "You are a concise Arabic billing FAQ specialist.",
        "sre_incident": "You are a senior SRE incident commander producing containment steps.",
        "security_escalation": "You are a cloud security incident responder enforcing immediate key rotation.",
    }
    handler_out, hdl_lat = await client.post_structured(
        model=selected_model,
        messages=[
            {"role": "system", "content": handler_prompt_by_route[classification.route]},
            {"role": "user", "content": request_text},
        ],
        response_model=SpecializedHandlerOutput,
        schema_name="specialized_handler_output",
        scenario_key=handler_scenario,
    )
    return RoutedWorkflowResult(
        classification=classification,
        handler_output=handler_out,
        total_server_latency_ms=round(cls_lat + hdl_lat, 2),
    )


# ---------------------------------------------------------------------------
# Pattern 3A & 3B: Parallelization (Sectioning AND Quorum Voting via asyncio.gather)
# ---------------------------------------------------------------------------


async def run_parallel_sectioning(
    client: AsyncResponsesWorkflowClient,
    *,
    launch_brief: str,
) -> SectionedReviewReport:
    """Pattern 3A: Execute 3 independent launch reviews concurrently with asyncio.gather and merge."""
    specs = [
        ("pdpl_compliance", "Audit PDPL data residency and Arabic user consent.", "parallel_section_pdpl"),
        ("security_posture", "Audit OAuth 2.1 PKCE and OTP rate-limiting controls.", "parallel_section_security"),
        ("arabic_ux_clarity", "Audit Arabic RTL layout and error-recovery clarity.", "parallel_section_ux"),
    ]

    async def _run_section(name: str, instruction: str, scenario: str) -> tuple[SectionAssessment, float]:
        return await client.post_structured(
            model=TIER_MODELS["tier_fast"],
            messages=[
                {"role": "system", "content": f"Specialist reviewer ({name}): {instruction}"},
                {"role": "user", "content": launch_brief},
            ],
            response_model=SectionAssessment,
            schema_name=f"section_{name}",
            scenario_key=scenario,
        )

    results = await asyncio.gather(*(_run_section(n, instr, sc) for n, instr, sc in specs))
    assessments = [res[0] for res in results]
    latencies = [res[1] for res in results]

    seq_ms = round(sum(latencies), 2)
    par_ms = round(max(latencies), 2)
    mean_score = round(sum(a.score for a in assessments) / len(assessments), 4)
    if any(a.status == "fail" for a in assessments):
        overall: Literal["pass", "warn", "fail"] = "fail"
    elif any(a.status == "warn" for a in assessments):
        overall = "warn"
    else:
        overall = "pass"

    return SectionedReviewReport(
        sections=assessments,
        mean_score=mean_score,
        overall_status=overall,
        sequential_latency_ms=seq_ms,
        parallel_critical_path_ms=par_ms,
        speedup_factor=round(seq_ms / par_ms, 2),
    )


async def run_parallel_voting(
    client: AsyncResponsesWorkflowClient,
    *,
    change_request: str,
    scenario_prefix: str = "parallel_vote_approve",
    num_voters: int = 3,
) -> VotingDecision:
    """Pattern 3B: Run independent safety voters concurrently via asyncio.gather with strict majority quorum."""
    if num_voters < 3 or num_voters % 2 == 0:
        raise ValueError("num_voters must be an odd integer >= 3 to guarantee unambiguous majority quorum.")

    async def _cast_vote(idx: int) -> VoteBallot:
        ballot, _ = await client.post_structured(
            model=TIER_MODELS["tier_fast"],
            messages=[
                {
                    "role": "system",
                    "content": f"You are independent deployment safety auditor #{idx + 1}. Vote approve or reject.",
                },
                {"role": "user", "content": change_request},
            ],
            response_model=VoteBallot,
            schema_name=f"vote_ballot_{idx}",
            scenario_key=f"{scenario_prefix}_{idx}",
        )
        return ballot

    ballots = list(await asyncio.gather(*(_cast_vote(i) for i in range(num_voters))))
    quorum = (num_voters // 2) + 1
    votes_for = sum(1 for b in ballots if b.approve)
    votes_against = num_voters - votes_for
    approved = votes_for >= quorum
    majority_count = max(votes_for, votes_against)
    dissents = [f"{b.voter_id}: {b.rationale}" for b in ballots if b.approve != approved]

    return VotingDecision(
        approved=approved,
        votes_for=votes_for,
        votes_against=votes_against,
        quorum_required=quorum,
        agreement_ratio=round(majority_count / num_voters, 4),
        ballots=ballots,
        dissent_rationales=dissents,
    )


# ---------------------------------------------------------------------------
# Pattern 4: Orchestrator-Workers (Dynamic Planning -> Parallel Workers -> Synthesis)
# ---------------------------------------------------------------------------


async def run_orchestrator_workers(
    client: AsyncResponsesWorkflowClient,
    *,
    objective_prompt: str,
) -> OrchestratorWorkersResult:
    """Pattern 4: Dynamically plan subtasks, execute workers concurrently, and synthesize one deliverable."""
    plan, _ = await client.post_structured(
        model=TIER_MODELS["tier_reasoning"],
        messages=[
            {
                "role": "system",
                "content": "Decompose the migration objective into 2-5 independent specialist worker subtasks.",
            },
            {"role": "user", "content": objective_prompt},
        ],
        response_model=OrchestratorPlan,
        schema_name="orchestrator_plan",
        scenario_key="orch_plan",
    )

    async def _run_worker(spec: WorkerTaskSpec) -> WorkerContribution:
        contribution, _ = await client.post_structured(
            model=TIER_MODELS["tier_fast"],
            messages=[
                {
                    "role": "system",
                    "content": f"Worker {spec.worker_id} focused on {spec.focus_area}: {spec.instructions}",
                },
                {"role": "user", "content": objective_prompt},
            ],
            response_model=WorkerContribution,
            schema_name=f"worker_{spec.worker_id}",
            scenario_key=f"orch_worker_{spec.worker_id}",
        )
        return contribution

    worker_outputs = list(await asyncio.gather(*(_run_worker(st) for st in plan.subtasks)))

    synthesized, _ = await client.post_structured(
        model=TIER_MODELS["tier_reasoning"],
        messages=[
            {
                "role": "system",
                "content": "Synthesize all worker findings into an executive Arabic migration readiness report.",
            },
            {
                "role": "user",
                "content": json.dumps([w.model_dump() for w in worker_outputs], ensure_ascii=False),
            },
        ],
        response_model=SynthesizedReport,
        schema_name="synthesized_report",
        scenario_key="orch_synth",
    )
    return OrchestratorWorkersResult(plan=plan, worker_outputs=worker_outputs, synthesized=synthesized)


# ---------------------------------------------------------------------------
# Pattern 5: Evaluator-Optimizer (Convergence Threshold + max_iterations Circuit Breaker)
# ---------------------------------------------------------------------------


async def run_evaluator_optimizer(
    client: AsyncResponsesWorkflowClient,
    *,
    policy_prompt: str,
    scenario_prefix: str = "converge",
    target_score: float = 0.85,
    max_iterations: int = 3,
) -> EvaluatorOptimizerResult:
    """Pattern 5: Iteratively refine a draft against a strict rubric with a hard max_iterations circuit breaker."""
    if max_iterations < 1:
        raise ValueError("max_iterations must be >= 1.")
    if not (0.0 < target_score <= 1.0):
        raise ValueError("target_score must be in (0.0, 1.0].")

    feedback_history: list[str] = []
    score_history: list[float] = []
    latest_draft: PolicyDraftRevision | None = None

    for iteration in range(max_iterations):
        gen_messages = [
            {
                "role": "system",
                "content": "Draft or refine an Arabic PDPL-compliant log retention policy.",
            },
            {"role": "user", "content": policy_prompt},
        ]
        if feedback_history:
            gen_messages.append(
                {
                    "role": "user",
                    "content": f"Incorporate evaluator feedback: {'; '.join(feedback_history)}",
                }
            )

        draft, _ = await client.post_structured(
            model=TIER_MODELS["tier_fast"],
            messages=gen_messages,
            response_model=PolicyDraftRevision,
            schema_name="policy_draft_revision",
            scenario_key=f"evalopt_gen_{scenario_prefix}_{iteration}",
        )
        latest_draft = draft

        verdict, _ = await client.post_structured(
            model=TIER_MODELS["tier_reasoning"],
            messages=[
                {
                    "role": "system",
                    "content": (
                        f"Evaluate the Arabic policy draft on [0, 1]. Pass only if score >= {target_score} "
                        "with exact retention years, encryption standards, and PDPL deletion SLA."
                    ),
                },
                {"role": "user", "content": draft.policy_text_ar},
            ],
            response_model=EvaluationVerdict,
            schema_name="evaluation_verdict",
            scenario_key=f"evalopt_eval_{scenario_prefix}_{iteration}",
        )
        score_history.append(verdict.score)

        if verdict.passed and verdict.score >= target_score:
            return EvaluatorOptimizerResult(
                converged=True,
                stopped_by_circuit_breaker=False,
                iterations_used=iteration + 1,
                final_score=verdict.score,
                final_draft=draft,
                score_history=score_history,
            )
        feedback_history = list(verdict.actionable_feedback)

    assert latest_draft is not None
    return EvaluatorOptimizerResult(
        converged=False,
        stopped_by_circuit_breaker=True,
        iterations_used=max_iterations,
        final_score=score_history[-1],
        final_draft=latest_draft,
        score_history=score_history,
    )


async def run_all_five_patterns_demo(cassette_path: Path) -> dict[str, Any]:
    """Execute all 5 composable patterns end-to-end against the offline VCR cassette."""
    with recorded_patterns_vcr(cassette_path):
        client = AsyncResponsesWorkflowClient(api_key="vcr-offline-cassette-key")

        p1_repaired = await run_prompt_chain(
            client,
            incident_id="INC-2026-502",
            raw_incident_brief="تأخر مؤقت في إرسال إشعارات الرسائل الفورية.",
            step1_scenario_prefix="chain_step1_leaky",
            step2_scenario="chain_step2_publish_502",
            allow_repair=True,
            max_repairs=1,
        )
        p2_billing = await run_routed_workflow(
            client,
            request_text="كيف أحمل فاتورة ضريبة القيمة المضافة الشهرية؟",
            classify_scenario="route_classify_billing",
            handler_scenario="route_handle_billing",
        )
        p2_security = await run_routed_workflow(
            client,
            request_text="تم رصد مفتاح API إنتاجي في مستودع عام.",
            classify_scenario="route_classify_security",
            handler_scenario="route_handle_security",
        )
        p3a_sectioning = await run_parallel_sectioning(
            client,
            launch_brief="Saudi fintech instant-transfer v2 launch readiness brief.",
        )
        p3b_voting = await run_parallel_voting(
            client,
            change_request="Canary 5% rollout of payment-router v4.3 with automatic rollback.",
            scenario_prefix="parallel_vote_approve",
            num_voters=3,
        )
        p4_orch = await run_orchestrator_workers(
            client,
            objective_prompt="Prepare Saudi Cloud Migration Readiness Brief for Payment Gateway v3.",
        )
        p5_converged = await run_evaluator_optimizer(
            client,
            policy_prompt="اكتب سياسة الاحتفاظ بسجلات التدقيق المالي وفق نظام PDPL.",
            scenario_prefix="converge",
            target_score=0.85,
            max_iterations=3,
        )
        p5_breaker = await run_evaluator_optimizer(
            client,
            policy_prompt="اكتب مسودة سياسة امتثال غير مكتملة.",
            scenario_prefix="stalled",
            target_score=0.85,
            max_iterations=2,
        )

    return {
        "prompt_chaining": p1_repaired,
        "routing_billing": p2_billing,
        "routing_security": p2_security,
        "parallel_sectioning": p3a_sectioning,
        "parallel_voting": p3b_voting,
        "orchestrator_workers": p4_orch,
        "evaluator_optimizer_converged": p5_converged,
        "evaluator_optimizer_breaker": p5_breaker,
    }


def main() -> int:
    cassette_path = Path(__file__).resolve().parent / "fixtures" / "recorded_patterns_cassette.json"
    print(build_runtime_mode_banner(force_offline=True))

    results = asyncio.run(run_all_five_patterns_demo(cassette_path))
    p1 = results["prompt_chaining"]
    p2b = results["routing_billing"]
    p2s = results["routing_security"]
    p3a = results["parallel_sectioning"]
    p3b = results["parallel_voting"]
    p4 = results["orchestrator_workers"]
    p5_ok = results["evaluator_optimizer_converged"]
    p5_brk = results["evaluator_optimizer_breaker"]

    print(
        f"\n1. Prompt Chaining     : repairs={p1.gate_repairs_used}, "
        f"violations_caught={len(p1.gate_violations_caught)}, broadcast={p1.published.approved_for_broadcast}"
    )
    print(
        f"2. Routing             : billing->{p2b.classification.model_tier} ({p2b.handler_output.model_used}) | "
        f"security->{p2s.classification.model_tier} ({p2s.handler_output.model_used})"
    )
    print(
        f"3A. Parallel Sectioning: sections={len(p3a.sections)}, mean_score={p3a.mean_score:.2f}, "
        f"seq={p3a.sequential_latency_ms}ms vs par={p3a.parallel_critical_path_ms}ms ({p3a.speedup_factor}x)"
    )
    print(
        f"3B. Parallel Voting    : approved={p3b.approved} ({p3b.votes_for}/{len(p3b.ballots)}, "
        f"quorum={p3b.quorum_required}, dissents={len(p3b.dissent_rationales)})"
    )
    print(
        f"4. Orchestrator-Workers: planned={len(p4.plan.subtasks)} workers -> "
        f"synthesized={len(p4.synthesized.worker_ids_used)} ({p4.synthesized.overall_readiness})"
    )
    print(
        f"5. Evaluator-Optimizer : converged={p5_ok.converged} (iters={p5_ok.iterations_used}, "
        f"scores={p5_ok.score_history}) | breaker={p5_brk.stopped_by_circuit_breaker} "
        f"(iters={p5_brk.iterations_used}, scores={p5_brk.score_history})"
    )

    assert p1.gate_repairs_used == 1
    assert p2b.classification.model_tier == "tier_fast"
    assert p2s.classification.model_tier == "tier_reasoning"
    assert p3a.speedup_factor > 2.0
    assert p3b.approved is True and p3b.votes_for == 2
    assert len(p4.worker_outputs) == 3
    assert p5_ok.converged is True and p5_ok.final_score >= 0.85
    assert p5_brk.converged is False and p5_brk.stopped_by_circuit_breaker is True

    print("\nStation 01b verified: All 5 Anthropic composable workflow patterns executed cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
