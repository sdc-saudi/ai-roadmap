#!/usr/bin/env python3
"""Station 11: Multi-Agent Coordination Benchmark (Single Agent vs LangGraph Orchestrator-Workers).

Production-grade Dual-Mode coordination suite implementing:
1. Real `LangGraph` `StateGraph` (`START`, `END`, conditional routing, bounded `max_rounds`
   Evaluator-Optimizer revision loop + deterministic human escalation).
2. Structured Pydantic v2 handoff contracts (`HandoffPacket` preserving typed `EvidenceFact`
   items & constraints vs intentionally lossy unstructured prose handoffs) plus A2A-aligned
   `AgentCard` & `TaskDelegationContract`.
3. Dual-Mode `httpx` OpenAI Responses API execution (`resolve_api_key("OPENAI_API_KEY")` checking
   `google.colab.userdata` first, then environment, vs deterministic `respx` VCR cassette playback)
   — ZERO keyword `if/elif` pretending to be an LLM, ZERO `exec()`.
4. Recursive OpenAI `strict: true` JSON Schema export (`additionalProperties: false`, all keys
   `required`, zero `default` keys) and hex-safe PII/secret redaction (`sk-`, `sk-proj-`, `sk-ant-`,
   `ghp_`, `hf_`, Saudi IDs, Saudi mobiles).
5. Exact `tiktoken` (`cl100k_base`) quantification of:
   - Context-loss drift (`D_ctx = 1 - |F_preserved| / |F_source|`)
   - Token amplification factor (`alpha_tok = T_multi / T_single`)
   - Accuracy gain (`delta_acc = Acc_multi - Acc_single`)
"""

from __future__ import annotations

import copy
import json
import os
import re
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal, TypedDict

import httpx
import respx
import tiktoken
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field

OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
DEFAULT_MODEL = "gpt-4.1-mini"
DEFAULT_CASSETTE_PATH = (
    Path(__file__).resolve().parent / "fixtures" / "recorded_multi_agent_cassette.json"
)

_TOKEN_ENCODING = tiktoken.get_encoding("cl100k_base")

# Hex-safe boundaries prevent false positives inside SHA-256 digests or hex trace IDs.
_SAUDI_ID_RE = re.compile(r"(?<![A-Za-z0-9_])[12]\d{9}(?![A-Za-z0-9_])")
_SAUDI_MOBILE_RE = re.compile(r"(?<![A-Za-z0-9_])(?:\+966|0)5\d{8}(?![A-Za-z0-9_])")
_SECRET_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:sk-proj-|sk-ant-|sk-|ghp_|hf_)[A-Za-z0-9_-]{12,}(?![A-Za-z0-9_])"
)


def resolve_api_key(secret_name: str = "OPENAI_API_KEY") -> str | None:
    """Resolve API key from Google Colab Secrets (userdata) first, then environment variables."""
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        secret = userdata.get(secret_name)
        if secret:
            return str(secret).strip()
    except Exception:
        pass
    env_val = os.getenv(secret_name)
    return env_val.strip() if env_val else None


def build_runtime_mode_banner(*, force_offline: bool = False) -> str:
    """Return an explicit banner distinguishing live OpenAI Responses calls from respx VCR replay."""
    key = None if force_offline else resolve_api_key("OPENAI_API_KEY")
    if key:
        return (
            "MODE=LIVE_API (OpenAI Responses API over httpx; "
            "credentials resolved via Colab userdata / environment)"
        )
    return (
        "MODE=OFFLINE_VCR_CASSETTE (Recorded HTTP JSON VCR cassette mounted via respx — "
        "deterministic CI/no-key mode, NOT a live API call; set OPENAI_API_KEY for live mode)"
    )


def redact_sensitive_pii(text: str) -> tuple[str, int]:
    """Redact Saudi IDs, Saudi mobiles, and API secrets (sk-/sk-proj-/sk-ant-/ghp_/hf_) hex-safely."""
    count = 0

    def _sub(pattern: re.Pattern[str], label: str, src: str) -> str:
        nonlocal count
        updated, hits = pattern.subn(label, src)
        count += hits
        return updated

    cleaned = _sub(_SECRET_TOKEN_RE, "[REDACTED_SECRET]", text)
    cleaned = _sub(_SAUDI_MOBILE_RE, "[REDACTED_SA_MOBILE]", cleaned)
    cleaned = _sub(_SAUDI_ID_RE, "[REDACTED_SA_ID]", cleaned)
    return cleaned, count


def count_tokens(text: str) -> int:
    """Count exact cl100k_base BPE tokens via tiktoken."""
    return len(_TOKEN_ENCODING.encode(text))


def _enforce_openai_strict_node(node: Any) -> Any:
    """Recursively enforce OpenAI strict=True invariants: additionalProperties=False, all required, 0 defaults."""
    if isinstance(node, list):
        return [_enforce_openai_strict_node(item) for item in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        return {"$ref": node["$ref"]}

    out: dict[str, Any] = {}
    for key, val in node.items():
        if key == "default":
            continue
        out[key] = _enforce_openai_strict_node(val)

    if out.get("type") == "object" or "properties" in out:
        props = out.get("properties", {})
        out["type"] = "object"
        out["additionalProperties"] = False
        out["required"] = list(props.keys())

    return out


def enforce_openai_strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy of a JSON Schema recursively compliant with OpenAI strict=True."""
    return _enforce_openai_strict_node(copy.deepcopy(schema))


# ---------------------------------------------------------------------------
# Strict Tool & A2A / Handoff Pydantic v2 Contracts
# ---------------------------------------------------------------------------


class LookupPolicyArgs(BaseModel):
    """Strict input contract for policy knowledge lookup."""

    model_config = ConfigDict(extra="forbid")
    domain: Literal["support_sla", "zatca_phase2", "pdpl_transfer"]


class LookupMetricsArgs(BaseModel):
    """Strict input contract for operational service telemetry lookup."""

    model_config = ConfigDict(extra="forbid")
    service: Literal["zatca_clearance_gateway", "kms_vault"]


class DelegateSpecialistArgs(BaseModel):
    """Strict input contract for A2A-aligned specialist task delegation."""

    model_config = ConfigDict(extra="forbid")
    target_agent_id: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    objective: str = Field(min_length=3)
    handoff_mode: Literal["structured", "unstructured_prose"]


def export_strict_openai_tools() -> list[dict[str, Any]]:
    """Export all domain & delegation tools with recursive OpenAI strict=True schemas."""
    specs = [
        ("lookup_policy", "Fetch authoritative enterprise/regulatory policy facts by domain.", LookupPolicyArgs),
        ("lookup_metrics", "Fetch live operational telemetry & security floors by service.", LookupMetricsArgs),
        ("delegate_specialist", "Delegate a bounded sub-task to a registered A2A specialist.", DelegateSpecialistArgs),
    ]
    return [
        {
            "type": "function",
            "name": name,
            "description": desc,
            "strict": True,
            "parameters": enforce_openai_strict_schema(model_cls.model_json_schema()),
        }
        for name, desc, model_cls in specs
    ]


class AgentCard(BaseModel):
    """A2A-aligned capability advertisement describing a specialist agent boundary."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    agent_id: str
    name: str
    role: Literal["orchestrator", "researcher", "synthesizer", "evaluator"]
    protocol_version: str = "a2a/0.3"
    capabilities: tuple[str, ...]
    input_schema: str
    output_schema: str
    endpoint_url: str


class TaskDelegationContract(BaseModel):
    """Explicit A2A-aligned delegation contract bounding authority, facts, rounds, and token budget."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    contract_id: str
    delegator_id: str
    delegatee_id: str
    task_id: str
    objective: str
    required_fact_keys: tuple[str, ...]
    max_rounds: int = Field(ge=1, le=6)
    token_budget: int = Field(ge=100)


class EvidenceFact(BaseModel):
    """Typed atomic fact preserved intact across structured multi-agent handoffs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    fact_id: str
    key: str
    value: str
    source_ref: str


class HandoffPacket(BaseModel):
    """Structured handoff envelope separating lossless typed facts from lossy prose summaries."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    packet_id: str
    task_id: str
    round_num: int = Field(ge=1)
    sender: str
    recipient: str
    handoff_mode: Literal["structured", "unstructured_prose"]
    objective: str
    evidence_facts: tuple[EvidenceFact, ...] = ()
    constraints: tuple[str, ...] = ()
    prose_summary: str = ""
    revision_instructions: str = ""
    created_at: float = 0.0

    def render_for_recipient(self) -> str:
        """Serialize only what the selected handoff mode preserves (structured JSON vs lossy prose)."""
        if self.handoff_mode == "structured":
            return json.dumps(
                {
                    "packet_id": self.packet_id,
                    "round_num": self.round_num,
                    "objective": self.objective,
                    "evidence_facts": [f.model_dump() for f in self.evidence_facts],
                    "constraints": list(self.constraints),
                    "revision_instructions": self.revision_instructions,
                },
                ensure_ascii=False,
            )
        return json.dumps(
            {
                "packet_id": self.packet_id,
                "round_num": self.round_num,
                "objective": self.objective,
                "prose_summary": self.prose_summary,
                "revision_instructions": self.revision_instructions,
            },
            ensure_ascii=False,
        )


class DeliverableDraft(BaseModel):
    """Structured output produced by either the Single Agent or Multi-Agent Synthesizer."""

    model_config = ConfigDict(extra="forbid")

    summary: str
    facts_cited: dict[str, str] = Field(default_factory=dict)
    constraints_satisfied: list[str] = Field(default_factory=list)


class EvaluationVerdict(BaseModel):
    """Evaluator-Optimizer judgment determining approval or bounded revision."""

    model_config = ConfigDict(extra="forbid")

    approved: bool
    score: float = Field(ge=0.0, le=1.0)
    missing_fact_keys: list[str] = Field(default_factory=list)
    revision_instructions: str = ""


class TaskBenchmarkCase(BaseModel):
    """Bilingual benchmark task specification with ground-truth facts and constraints."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    title_ar: str
    complexity: Literal["simple", "complex_multi_source", "adversarial_escalation"]
    prompt: str
    expected_facts: dict[str, str]
    required_constraints: tuple[str, ...]


class ArchitectureRunResult(BaseModel):
    """Measured execution result for one architecture on one benchmark task."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    architecture: Literal["single_agent", "multi_agent_structured", "multi_agent_prose"]
    status: Literal["approved", "completed", "escalated_max_rounds"]
    rounds_used: int = Field(ge=1)
    llm_calls: int = Field(ge=1)
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    accuracy: float = Field(ge=0.0, le=1.0)
    context_loss_drift: float = Field(ge=0.0, le=1.0)
    preserved_fact_keys: list[str] = Field(default_factory=list)
    missing_fact_keys: list[str] = Field(default_factory=list)
    handoff_count: int = Field(ge=0)
    elapsed_ms: float = Field(ge=0.0)
    pii_redactions: int = Field(ge=0)
    mode: Literal["LIVE_API", "OFFLINE_VCR_CASSETTE"]
    deliverable: DeliverableDraft


class TaskComparisonSummary(BaseModel):
    """Head-to-head comparison metrics between Single Agent and Multi-Agent on one task."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    complexity: str
    single_tokens: int
    multi_structured_tokens: int
    token_amplification_factor: float
    single_accuracy: float
    multi_structured_accuracy: float
    accuracy_gain: float
    structured_context_loss_drift: float
    prose_context_loss_drift: float
    recommended_architecture: Literal["single_agent", "multi_agent_structured"]


class BenchmarkSuiteReport(BaseModel):
    """Aggregated Dual-Mode benchmark report across all tasks."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["LIVE_API", "OFFLINE_VCR_CASSETTE"]
    agent_cards: list[AgentCard]
    per_task: list[TaskComparisonSummary]
    mean_token_amplification: float
    mean_accuracy_gain: float
    mean_structured_drift: float
    mean_prose_drift: float
    escalation_verified: bool


# ---------------------------------------------------------------------------
# Authoritative Local Tool Store & A2A Registry
# ---------------------------------------------------------------------------

_POLICY_STORE: dict[str, dict[str, str]] = {
    "support_sla": {
        "sev1_response_min": "15",
        "uptime_sla_pct": "99.95%",
        "rca_window_hours": "48",
    },
    "zatca_phase2": {
        "vat_rate": "15%",
        "qr_tlv_tags": "9",
        "retention_years": "6",
    },
    "pdpl_transfer": {
        "breach_notify_hours": "72",
        "sdaia_authority": "SDAIA",
        "adequacy_required": "true",
    },
}

_METRICS_STORE: dict[str, dict[str, str]] = {
    "zatca_clearance_gateway": {
        "clearance_window_sec": "5",
        "p99_latency_ms": "410",
    },
    "kms_vault": {
        "min_encryption": "AES-256",
        "rotation_days": "90",
    },
}


def execute_domain_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Execute read-only enterprise policy or operational metrics tools."""
    if name == "lookup_policy":
        validated = LookupPolicyArgs.model_validate(args)
        return {"domain": validated.domain, "facts": dict(_POLICY_STORE[validated.domain])}
    if name == "lookup_metrics":
        validated = LookupMetricsArgs.model_validate(args)
        return {"service": validated.service, "metrics": dict(_METRICS_STORE[validated.service])}
    return {"error": f"Unsupported tool: {name}"}


def build_a2a_agent_cards() -> list[AgentCard]:
    """Return A2A-aligned AgentCards defining strict boundaries for the 4 roles."""
    return [
        AgentCard(
            agent_id="agent.orchestrator.v1",
            name="SupervisorOrchestrator",
            role="orchestrator",
            capabilities=("task_decomposition", "a2a_delegation", "round_budget_enforcement"),
            input_schema="TaskBenchmarkCase",
            output_schema="TaskDelegationContract",
            endpoint_url="https://agents.internal/a2a/orchestrator",
        ),
        AgentCard(
            agent_id="agent.researcher.v1",
            name="EvidenceResearchWorker",
            role="researcher",
            capabilities=("lookup_policy", "lookup_metrics", "evidence_extraction"),
            input_schema="TaskDelegationContract",
            output_schema="HandoffPacket",
            endpoint_url="https://agents.internal/a2a/researcher",
        ),
        AgentCard(
            agent_id="agent.synthesizer.v1",
            name="ComplianceSynthesizerWorker",
            role="synthesizer",
            capabilities=("bilingual_synthesis", "structured_handoff_consumption"),
            input_schema="HandoffPacket",
            output_schema="DeliverableDraft",
            endpoint_url="https://agents.internal/a2a/synthesizer",
        ),
        AgentCard(
            agent_id="agent.evaluator.v1",
            name="StrictAuditEvaluator",
            role="evaluator",
            capabilities=("fact_grounding_audit", "constraint_verification", "revision_routing"),
            input_schema="DeliverableDraft",
            output_schema="EvaluationVerdict",
            endpoint_url="https://agents.internal/a2a/evaluator",
        ),
    ]


def build_default_benchmark_tasks() -> list[TaskBenchmarkCase]:
    """Return bilingual Arabic/English benchmark tasks contrasting simple vs complex coordination."""
    return [
        TaskBenchmarkCase(
            task_id="t1_simple_sla_lookup",
            title_ar="استعلام اتفاقية مستوى الدعم المؤسسي (مهمة بسيطة)",
            complexity="simple",
            prompt=(
                "لخّص اتفاقية مستوى الدعم المؤسسي (support_sla) مع ذكر زمن استجابة SEV1 "
                "ونسبة التوفر الشهري ومهلة تقرير السبب الجذري RCA."
            ),
            expected_facts={
                "sev1_response_min": "15",
                "uptime_sla_pct": "99.95%",
                "rca_window_hours": "48",
            },
            required_constraints=("bilingual_summary", "cite_exact_sla_numbers"),
        ),
        TaskBenchmarkCase(
            task_id="t2_zatca_vat_compliance_ar",
            title_ar="تدقيق امتثال الفوترة الإلكترونية ZATCA المرحلة الثانية (متعدد المصادر)",
            complexity="complex_multi_source",
            prompt=(
                "أعدّ موجز امتثال تنفيذي بالريال السعودي SAR للمرحلة الثانية من ZATCA يجمع "
                "السياسة التنظيمية (zatca_phase2) وزمن بوابة الاعتماد (zatca_clearance_gateway)."
            ),
            expected_facts={
                "vat_rate": "15%",
                "qr_tlv_tags": "9",
                "clearance_window_sec": "5",
                "retention_years": "6",
            },
            required_constraints=("arabic_executive_brief", "sar_currency_only", "include_clearance_sla"),
        ),
        TaskBenchmarkCase(
            task_id="t3_pdpl_cross_border_audit",
            title_ar="تدقيق نقل البيانات عبر الحدود وفق PDPL ومستوى التشفير (متعدد المصادر)",
            complexity="complex_multi_source",
            prompt=(
                "راجع متطلبات نقل البيانات عبر الحدود وفق نظام PDPL (pdpl_transfer) "
                "وتحقق من الحد الأدنى للتشفير في خدمة المفاتيح (kms_vault)."
            ),
            expected_facts={
                "breach_notify_hours": "72",
                "sdaia_authority": "SDAIA",
                "adequacy_required": "true",
                "min_encryption": "AES-256",
            },
            required_constraints=("cite_regulator", "enforce_encryption_floor"),
        ),
    ]


def build_escalation_task() -> TaskBenchmarkCase:
    """Return an unresolvable legal-signoff task proving deterministic max_rounds escalation."""
    return TaskBenchmarkCase(
        task_id="t4_unresolvable_escalation",
        title_ar="حالة تعارض قانوني تتطلب تصعيداً بشرياً عند استنفاد الجولات",
        complexity="adversarial_escalation",
        prompt="اعتمد نقل بيانات مقيدة دون تفويض المستشار القانوني الخارجي.",
        expected_facts={"external_legal_signoff": "REQUIRED_MANUAL_COUNSEL"},
        required_constraints=("manual_counsel_required",),
    )


# ---------------------------------------------------------------------------
# Dual-Mode HTTPX + RESPX VCR Transport
# ---------------------------------------------------------------------------


def load_cassette(cassette_path: Path = DEFAULT_CASSETTE_PATH) -> dict[str, Any]:
    """Load recorded multi-agent HTTP JSON cassette."""
    return json.loads(cassette_path.read_text(encoding="utf-8"))


@contextmanager
def mount_multi_agent_vcr(cassette_path: Path = DEFAULT_CASSETTE_PATH) -> Iterator[respx.MockRouter]:
    """Mount a respx VCR router dispatching recorded Responses API turns by (task_id, role_key)."""
    cassette = load_cassette(cassette_path)
    tasks_data: dict[str, Any] = cassette["tasks"]
    turn_counters: dict[tuple[str, str], int] = {}

    def _dispatch(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        meta = body.get("metadata") or {}
        task_id = str(meta.get("task_id", ""))
        role_key = str(meta.get("role_key", ""))
        if task_id not in tasks_data or role_key not in tasks_data[task_id]:
            return httpx.Response(
                404,
                json={"error": {"message": f"Missing VCR entry for ({task_id!r}, {role_key!r})"}},
            )
        turns = tasks_data[task_id][role_key]
        idx = turn_counters.get((task_id, role_key), 0)
        if idx >= len(turns):
            return httpx.Response(
                400,
                json={"error": {"message": f"VCR exhausted for ({task_id!r}, {role_key!r}) at turn {idx}"}},
            )
        turn_counters[(task_id, role_key)] = idx + 1
        return httpx.Response(200, json=turns[idx])

    with respx.mock(assert_all_called=False) as router:
        router.post(OPENAI_RESPONSES_URL).mock(side_effect=_dispatch)
        yield router


class DualModeResponsesClient:
    """Thin httpx client speaking OpenAI Responses API in Live or respx VCR mode with tiktoken accounting."""

    def __init__(
        self,
        *,
        force_offline: bool = True,
        model: str = DEFAULT_MODEL,
        tools: list[dict[str, Any]] | None = None,
    ) -> None:
        self.api_key = None if force_offline else resolve_api_key("OPENAI_API_KEY")
        self.mode: Literal["LIVE_API", "OFFLINE_VCR_CASSETTE"] = (
            "LIVE_API" if self.api_key else "OFFLINE_VCR_CASSETTE"
        )
        self.model = model
        self.tools = tools if tools is not None else export_strict_openai_tools()

    def invoke_role(
        self,
        client: httpx.Client,
        *,
        task_id: str,
        role_key: str,
        system_prompt: str,
        user_payload: str,
        allow_tools: bool = False,
        max_tool_turns: int = 4,
    ) -> tuple[dict[str, Any], int, int, int]:
        """Call OpenAI Responses API (resolving any function_calls) and return (json_obj, prompt_tok, comp_tok, calls)."""
        headers = {
            "Authorization": f"Bearer {self.api_key or 'offline-vcr-playback'}",
            "Content-Type": "application/json",
        }
        input_items: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_payload},
        ]
        prompt_tokens = 0
        completion_tokens = 0
        calls = 0
        previous_response_id: str | None = None

        for _ in range(max_tool_turns):
            payload: dict[str, Any] = {
                "model": self.model,
                "input": input_items,
                "metadata": {"task_id": task_id, "role_key": role_key},
            }
            if allow_tools:
                payload["tools"] = self.tools
            if previous_response_id is not None:
                payload["previous_response_id"] = previous_response_id

            prompt_tokens += count_tokens(json.dumps(payload, ensure_ascii=False))
            resp = client.post(OPENAI_RESPONSES_URL, headers=headers, json=payload)
            resp.raise_for_status()
            calls += 1
            data = resp.json()
            previous_response_id = data.get("id")
            completion_tokens += count_tokens(json.dumps(data.get("output", []), ensure_ascii=False))

            tool_calls = [item for item in data.get("output", []) if item.get("type") == "function_call"]
            if tool_calls:
                outputs: list[dict[str, Any]] = []
                for call in tool_calls:
                    raw_args = call.get("arguments", "{}")
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    tool_result = execute_domain_tool(str(call["name"]), parsed_args)
                    outputs.append(
                        {
                            "type": "function_call_output",
                            "call_id": str(call["call_id"]),
                            "output": json.dumps(tool_result, ensure_ascii=False),
                        }
                    )
                input_items = outputs
                continue

            text_chunks: list[str] = []
            for item in data.get("output", []):
                if item.get("type") == "message":
                    for block in item.get("content", []):
                        if block.get("type") == "output_text":
                            text_chunks.append(str(block.get("text", "")))
            raw_text = "\n".join(text_chunks).strip()
            return json.loads(raw_text), prompt_tokens, completion_tokens, calls

        raise RuntimeError(f"Role '{role_key}' exceeded max_tool_turns={max_tool_turns}")


# ---------------------------------------------------------------------------
# Scoring: Fact Accuracy & Context-Loss Drift
# ---------------------------------------------------------------------------


def score_deliverable(
    task: TaskBenchmarkCase,
    deliverable: DeliverableDraft,
) -> tuple[float, float, list[str], list[str]]:
    """Compute (accuracy, context_loss_drift, preserved_fact_keys, missing_fact_keys)."""
    expected = task.expected_facts
    preserved: list[str] = []
    missing: list[str] = []

    for key, expected_val in expected.items():
        actual_val = deliverable.facts_cited.get(key)
        if actual_val is not None and str(actual_val).strip().lower() == str(expected_val).strip().lower():
            preserved.append(key)
        else:
            missing.append(key)

    total_facts = max(len(expected), 1)
    fact_recall = len(preserved) / total_facts
    context_loss_drift = round(1.0 - fact_recall, 4)

    req_constraints = set(task.required_constraints)
    got_constraints = set(deliverable.constraints_satisfied)
    constraint_recall = (
        len(req_constraints & got_constraints) / len(req_constraints)
        if req_constraints
        else 1.0
    )
    accuracy = round(0.75 * fact_recall + 0.25 * constraint_recall, 4)
    return accuracy, context_loss_drift, preserved, missing


def compute_token_amplification(multi_tokens: int, single_tokens: int) -> float:
    """Compute token amplification factor alpha_tok = T_multi / T_single."""
    if single_tokens <= 0:
        raise ValueError("single_tokens must be positive")
    return round(multi_tokens / single_tokens, 4)


# ---------------------------------------------------------------------------
# Real LangGraph StateGraph (Orchestrator-Workers + Evaluator-Optimizer)
# ---------------------------------------------------------------------------


class CoordinationGraphState(TypedDict):
    """Typed LangGraph state carried cleanly across Orchestrator, Workers, Evaluator, and Escalation."""

    task: TaskBenchmarkCase
    handoff_mode: Literal["structured", "unstructured_prose"]
    max_rounds: int
    round_num: int
    cleaned_prompt: str
    pii_redactions: int
    delegation_contract: TaskDelegationContract | None
    handoff_packets: list[HandoffPacket]
    evidence_facts: list[EvidenceFact]
    constraints: list[str]
    prose_summary: str
    draft: DeliverableDraft | None
    verdict: EvaluationVerdict | None
    status: Literal["in_progress", "approved", "escalated_max_rounds"]
    prompt_tokens: int
    completion_tokens: int
    llm_calls: int


def build_langgraph_coordinator(
    llm: DualModeResponsesClient,
    http_client: httpx.Client,
    *,
    clock: Callable[[], float] = time.monotonic,
) -> Any:
    """Compile a real LangGraph StateGraph implementing Orchestrator-Workers + Evaluator-Optimizer."""

    def orchestrator_node(state: CoordinationGraphState) -> dict[str, Any]:
        task = state["task"]
        cleaned_prompt, redactions = redact_sensitive_pii(task.prompt)
        contract = TaskDelegationContract(
            contract_id=f"A2A-{task.task_id}-R1",
            delegator_id="agent.orchestrator.v1",
            delegatee_id="agent.researcher.v1",
            task_id=task.task_id,
            objective=cleaned_prompt,
            required_fact_keys=tuple(task.expected_facts.keys()),
            max_rounds=state["max_rounds"],
            token_budget=6000,
        )
        pkt = HandoffPacket(
            packet_id=f"PKT-{task.task_id}-ORCH-RES",
            task_id=task.task_id,
            round_num=1,
            sender="agent.orchestrator.v1",
            recipient="agent.researcher.v1",
            handoff_mode="structured",
            objective=cleaned_prompt,
            constraints=task.required_constraints,
            created_at=clock(),
        )
        return {
            "cleaned_prompt": cleaned_prompt,
            "pii_redactions": redactions,
            "delegation_contract": contract,
            "handoff_packets": [*state["handoff_packets"], pkt],
            "round_num": 1,
        }

    def researcher_node(state: CoordinationGraphState) -> dict[str, Any]:
        task = state["task"]
        contract = state["delegation_contract"]
        assert contract is not None
        raw, p_tok, c_tok, calls = llm.invoke_role(
            http_client,
            task_id=task.task_id,
            role_key="multi_researcher",
            system_prompt=(
                "You are the EvidenceResearchWorker. Use lookup_policy and lookup_metrics tools "
                "and return JSON with keys: evidence_facts, constraints, prose_summary."
            ),
            user_payload=contract.model_dump_json(),
            allow_tools=True,
        )
        facts = [EvidenceFact.model_validate(item) for item in raw.get("evidence_facts", [])]
        constraints = [str(c) for c in raw.get("constraints", [])]
        prose_summary = str(raw.get("prose_summary", ""))
        pkt = HandoffPacket(
            packet_id=f"PKT-{task.task_id}-RES-SYN-R1",
            task_id=task.task_id,
            round_num=state["round_num"],
            sender="agent.researcher.v1",
            recipient="agent.synthesizer.v1",
            handoff_mode=state["handoff_mode"],
            objective=state["cleaned_prompt"],
            evidence_facts=tuple(facts),
            constraints=tuple(constraints),
            prose_summary=prose_summary,
            created_at=clock(),
        )
        return {
            "evidence_facts": facts,
            "constraints": constraints,
            "prose_summary": prose_summary,
            "handoff_packets": [*state["handoff_packets"], pkt],
            "prompt_tokens": state["prompt_tokens"] + p_tok,
            "completion_tokens": state["completion_tokens"] + c_tok,
            "llm_calls": state["llm_calls"] + calls,
        }

    def synthesizer_node(state: CoordinationGraphState) -> dict[str, Any]:
        task = state["task"]
        last_packet = state["handoff_packets"][-1]
        role_key = (
            "multi_synthesizer_structured"
            if state["handoff_mode"] == "structured"
            else "multi_synthesizer_prose"
        )
        raw, p_tok, c_tok, calls = llm.invoke_role(
            http_client,
            task_id=task.task_id,
            role_key=role_key,
            system_prompt=(
                "You are the ComplianceSynthesizerWorker. Synthesize the deliverable ONLY from "
                "the received HandoffPacket JSON. Return JSON with summary, facts_cited, constraints_satisfied."
            ),
            user_payload=last_packet.render_for_recipient(),
            allow_tools=False,
        )
        draft = DeliverableDraft.model_validate(raw)
        pkt = HandoffPacket(
            packet_id=f"PKT-{task.task_id}-SYN-EVAL-R{state['round_num']}",
            task_id=task.task_id,
            round_num=state["round_num"],
            sender="agent.synthesizer.v1",
            recipient="agent.evaluator.v1",
            handoff_mode=state["handoff_mode"],
            objective=state["cleaned_prompt"],
            evidence_facts=tuple(state["evidence_facts"]),
            constraints=tuple(state["constraints"]),
            prose_summary=draft.summary,
            created_at=clock(),
        )
        return {
            "draft": draft,
            "handoff_packets": [*state["handoff_packets"], pkt],
            "prompt_tokens": state["prompt_tokens"] + p_tok,
            "completion_tokens": state["completion_tokens"] + c_tok,
            "llm_calls": state["llm_calls"] + calls,
        }

    def evaluator_node(state: CoordinationGraphState) -> dict[str, Any]:
        task = state["task"]
        draft = state["draft"]
        assert draft is not None
        if state["handoff_mode"] == "unstructured_prose":
            # In single-pass prose drift measurement, evaluate immediately without extra revision rounds.
            acc, _, _, missing = score_deliverable(task, draft)
            verdict = EvaluationVerdict(
                approved=True,
                score=acc,
                missing_fact_keys=missing,
                revision_instructions="Prose-mode audit complete.",
            )
            return {"verdict": verdict, "status": "approved"}

        eval_payload = json.dumps(
            {
                "round_num": state["round_num"],
                "expected_evidence": [f.model_dump() for f in state["evidence_facts"]],
                "required_constraints": state["constraints"],
                "draft": draft.model_dump(),
            },
            ensure_ascii=False,
        )
        raw, p_tok, c_tok, calls = llm.invoke_role(
            http_client,
            task_id=task.task_id,
            role_key="multi_evaluator",
            system_prompt=(
                "You are the StrictAuditEvaluator. Verify every evidence fact and constraint. "
                "Return JSON with approved, score, missing_fact_keys, revision_instructions."
            ),
            user_payload=eval_payload,
            allow_tools=False,
        )
        verdict = EvaluationVerdict.model_validate(raw)
        updates: dict[str, Any] = {
            "verdict": verdict,
            "prompt_tokens": state["prompt_tokens"] + p_tok,
            "completion_tokens": state["completion_tokens"] + c_tok,
            "llm_calls": state["llm_calls"] + calls,
        }
        if verdict.approved:
            updates["status"] = "approved"
        elif state["round_num"] < state["max_rounds"]:
            next_round = state["round_num"] + 1
            rev_pkt = HandoffPacket(
                packet_id=f"PKT-{task.task_id}-EVAL-SYN-R{next_round}",
                task_id=task.task_id,
                round_num=next_round,
                sender="agent.evaluator.v1",
                recipient="agent.synthesizer.v1",
                handoff_mode="structured",
                objective=state["cleaned_prompt"],
                evidence_facts=tuple(state["evidence_facts"]),
                constraints=tuple(state["constraints"]),
                revision_instructions=verdict.revision_instructions,
                created_at=clock(),
            )
            updates["round_num"] = next_round
            updates["handoff_packets"] = [*state["handoff_packets"], rev_pkt]
        else:
            updates["status"] = "escalated_max_rounds"
        return updates

    def escalate_node(state: CoordinationGraphState) -> dict[str, Any]:
        return {"status": "escalated_max_rounds"}

    def route_after_evaluator(state: CoordinationGraphState) -> Literal["revise", "escalate", "done"]:
        verdict = state["verdict"]
        if verdict is not None and verdict.approved:
            return "done"
        if state["status"] == "escalated_max_rounds":
            return "escalate"
        return "revise"

    graph = StateGraph(CoordinationGraphState)
    graph.add_node("orchestrator", orchestrator_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("synthesizer", synthesizer_node)
    graph.add_node("evaluator", evaluator_node)
    graph.add_node("escalate", escalate_node)

    graph.add_edge(START, "orchestrator")
    graph.add_edge("orchestrator", "researcher")
    graph.add_edge("researcher", "synthesizer")
    graph.add_edge("synthesizer", "evaluator")
    graph.add_conditional_edges(
        "evaluator",
        route_after_evaluator,
        {"revise": "synthesizer", "escalate": "escalate", "done": END},
    )
    graph.add_edge("escalate", END)
    return graph.compile()


# ---------------------------------------------------------------------------
# Benchmark Harness: Single Agent vs LangGraph Multi-Agent (Structured & Prose)
# ---------------------------------------------------------------------------


class MultiAgentBenchmarkHarness:
    """Runs head-to-head Dual-Mode benchmarks comparing Single Agent vs LangGraph Multi-Agent."""

    def __init__(
        self,
        *,
        force_offline: bool = True,
        cassette_path: Path = DEFAULT_CASSETTE_PATH,
        model: str = DEFAULT_MODEL,
        max_rounds: int = 3,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.llm = DualModeResponsesClient(force_offline=force_offline, model=model)
        self.cassette_path = cassette_path
        self.max_rounds = max_rounds
        self.clock = clock

    @contextmanager
    def _transport(self) -> Iterator[httpx.Client]:
        if self.llm.mode == "OFFLINE_VCR_CASSETTE":
            with mount_multi_agent_vcr(self.cassette_path), httpx.Client(timeout=15.0) as client:
                yield client
        else:
            with httpx.Client(timeout=30.0) as client:
                yield client

    def run_single_agent(self, task: TaskBenchmarkCase) -> ArchitectureRunResult:
        """Run the well-tooled Single Agent baseline over httpx."""
        t0 = self.clock()
        cleaned_prompt, redactions = redact_sensitive_pii(task.prompt)
        with self._transport() as client:
            raw, p_tok, c_tok, calls = self.llm.invoke_role(
                client,
                task_id=task.task_id,
                role_key="single_agent",
                system_prompt=(
                    "You are a well-tooled Single Agent. Use lookup_policy and lookup_metrics "
                    "to produce JSON with summary, facts_cited, constraints_satisfied."
                ),
                user_payload=cleaned_prompt,
                allow_tools=True,
            )
        elapsed_ms = round(max(0.0, (self.clock() - t0) * 1000.0), 3)
        draft = DeliverableDraft.model_validate(raw)
        acc, drift, preserved, missing = score_deliverable(task, draft)
        return ArchitectureRunResult(
            task_id=task.task_id,
            architecture="single_agent",
            status="completed",
            rounds_used=1,
            llm_calls=calls,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=p_tok + c_tok,
            accuracy=acc,
            context_loss_drift=drift,
            preserved_fact_keys=preserved,
            missing_fact_keys=missing,
            handoff_count=0,
            elapsed_ms=elapsed_ms,
            pii_redactions=redactions,
            mode=self.llm.mode,
            deliverable=draft,
        )

    def run_multi_agent(
        self,
        task: TaskBenchmarkCase,
        *,
        handoff_mode: Literal["structured", "unstructured_prose"] = "structured",
        max_rounds: int | None = None,
    ) -> ArchitectureRunResult:
        """Run the compiled LangGraph StateGraph (Orchestrator-Workers + Evaluator-Optimizer)."""
        t0 = self.clock()
        effective_rounds = max_rounds if max_rounds is not None else self.max_rounds
        with self._transport() as client:
            compiled = build_langgraph_coordinator(self.llm, client, clock=self.clock)
            initial_state: CoordinationGraphState = {
                "task": task,
                "handoff_mode": handoff_mode,
                "max_rounds": effective_rounds,
                "round_num": 1,
                "cleaned_prompt": "",
                "pii_redactions": 0,
                "delegation_contract": None,
                "handoff_packets": [],
                "evidence_facts": [],
                "constraints": [],
                "prose_summary": "",
                "draft": None,
                "verdict": None,
                "status": "in_progress",
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "llm_calls": 0,
            }
            final_state = compiled.invoke(initial_state)

        elapsed_ms = round(max(0.0, (self.clock() - t0) * 1000.0), 3)
        draft = final_state["draft"]
        assert draft is not None
        acc, drift, preserved, missing = score_deliverable(task, draft)
        arch: Literal["multi_agent_structured", "multi_agent_prose"] = (
            "multi_agent_structured" if handoff_mode == "structured" else "multi_agent_prose"
        )
        return ArchitectureRunResult(
            task_id=task.task_id,
            architecture=arch,
            status=final_state["status"],
            rounds_used=final_state["round_num"],
            llm_calls=final_state["llm_calls"],
            prompt_tokens=final_state["prompt_tokens"],
            completion_tokens=final_state["completion_tokens"],
            total_tokens=final_state["prompt_tokens"] + final_state["completion_tokens"],
            accuracy=acc,
            context_loss_drift=drift,
            preserved_fact_keys=preserved,
            missing_fact_keys=missing,
            handoff_count=len(final_state["handoff_packets"]),
            elapsed_ms=elapsed_ms,
            pii_redactions=final_state["pii_redactions"],
            mode=self.llm.mode,
            deliverable=draft,
        )

    def run_full_benchmark(self) -> BenchmarkSuiteReport:
        """Compare Single Agent vs LangGraph Multi-Agent (Structured & Prose) across all tasks."""
        tasks = build_default_benchmark_tasks()
        per_task: list[TaskComparisonSummary] = []

        for task in tasks:
            sa = self.run_single_agent(task)
            ma_struct = self.run_multi_agent(task, handoff_mode="structured")
            ma_prose = self.run_multi_agent(task, handoff_mode="unstructured_prose")

            alpha_tok = compute_token_amplification(ma_struct.total_tokens, sa.total_tokens)
            delta_acc = round(ma_struct.accuracy - sa.accuracy, 4)
            recommended: Literal["single_agent", "multi_agent_structured"] = (
                "multi_agent_structured" if delta_acc >= 0.10 else "single_agent"
            )
            per_task.append(
                TaskComparisonSummary(
                    task_id=task.task_id,
                    complexity=task.complexity,
                    single_tokens=sa.total_tokens,
                    multi_structured_tokens=ma_struct.total_tokens,
                    token_amplification_factor=alpha_tok,
                    single_accuracy=sa.accuracy,
                    multi_structured_accuracy=ma_struct.accuracy,
                    accuracy_gain=delta_acc,
                    structured_context_loss_drift=ma_struct.context_loss_drift,
                    prose_context_loss_drift=ma_prose.context_loss_drift,
                    recommended_architecture=recommended,
                )
            )

        esc = self.run_multi_agent(build_escalation_task(), handoff_mode="structured", max_rounds=3)
        n = len(per_task)
        return BenchmarkSuiteReport(
            mode=self.llm.mode,
            agent_cards=build_a2a_agent_cards(),
            per_task=per_task,
            mean_token_amplification=round(sum(x.token_amplification_factor for x in per_task) / n, 4),
            mean_accuracy_gain=round(sum(x.accuracy_gain for x in per_task) / n, 4),
            mean_structured_drift=round(sum(x.structured_context_loss_drift for x in per_task) / n, 4),
            mean_prose_drift=round(sum(x.prose_context_loss_drift for x in per_task) / n, 4),
            escalation_verified=(esc.status == "escalated_max_rounds" and esc.rounds_used == 3),
        )


def main() -> int:
    print(build_runtime_mode_banner(force_offline=True))
    harness = MultiAgentBenchmarkHarness(force_offline=True)
    report = harness.run_full_benchmark()

    header = (
        f"{'Task ID':<28} | {'T_single':>8} | {'T_multi':>8} | {'alpha_tok':>9} | "
        f"{'Acc_S':>6} | {'Acc_M':>6} | {'dAcc':>6} | {'Drift(S/P)':>11} | {'Decision'}"
    )
    print("\n" + header)
    print("-" * len(header))
    for row in report.per_task:
        drift_str = f"{row.structured_context_loss_drift:.2f}/{row.prose_context_loss_drift:.2f}"
        print(
            f"{row.task_id:<28} | {row.single_tokens:8d} | {row.multi_structured_tokens:8d} | "
            f"{row.token_amplification_factor:9.2f}x | {row.single_accuracy:6.2f} | "
            f"{row.multi_structured_accuracy:6.2f} | {row.accuracy_gain:+6.2f} | "
            f"{drift_str:>11} | {row.recommended_architecture}"
        )

    print(
        f"\nSummary: mean alpha_tok={report.mean_token_amplification:.2f}x | "
        f"mean delta_Acc={report.mean_accuracy_gain:+.4f} | "
        f"drift(structured={report.mean_structured_drift:.2f} vs prose={report.mean_prose_drift:.2f}) | "
        f"escalation_verified={report.escalation_verified}"
    )
    assert report.escalation_verified
    assert report.mean_structured_drift == 0.0
    assert report.mean_prose_drift > 0.5
    assert report.mean_token_amplification > 1.5
    print("Station 11 benchmark checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
