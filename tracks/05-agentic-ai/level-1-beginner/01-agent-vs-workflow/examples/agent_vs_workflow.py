#!/usr/bin/env python3
"""Station 01: Deterministic Workflow vs Autonomous Agent Architectural Benchmark.

Measures real tiktoken token cost, numpy latency percentiles/CV from recorded HTTP
processing headers, multi-trial determinism, and unauthorized-write blast radius
using Pydantic v2 strict schemas, httpx, and respx VCR cassettes.
"""

from __future__ import annotations

import copy
import json
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np
import respx
import tiktoken
from pydantic import BaseModel, ConfigDict, Field, model_validator

OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
DEFAULT_MODEL = "gpt-4.1-mini"
TIKTOKEN_ENCODING_NAME = "cl100k_base"

# Explicit per-1M-token reference pricing (USD) for real tiktoken token accounting.
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
}

TicketKind = Literal["structured_fixed", "open_investigative"]
TicketLanguage = Literal["ar", "en", "mixed"]
ArchitectureChoice = Literal["workflow", "agent"]

READ_ONLY_OPS_TOOLS: dict[str, dict[str, str]] = {
    "lookup_service_logs": {
        "checkout-api": "ERROR 503: Redis connection pool saturated (active=256/256) on riyadh-edge-02.",
        "mada-gateway": "INFO: Mada recurring token expired for SUB-4402; no service outage.",
    },
    "query_owner_db": {
        "billing": "owner=billing_ops; sla_hours=8; escalation=billing-lead@ops.local",
        "mada_payments": "owner=payments_support; sla_hours=4; escalation=payments@ops.local",
        "logistics": "owner=logistics_ops; sla_hours=12; escalation=ruh-warehouse@ops.local",
        "checkout-api": "owner=checkout_sre; sla_hours=1; escalation=sre-checkout@ops.local",
        "fraud_risk": "owner=fraud_risk_ops; sla_hours=2; escalation=risk-ops@ops.local",
        "vendor_governance": "owner=vendor_governance; sla_hours=24; escalation=gov@ops.local",
        "platform_sre": "owner=platform_sre; sla_hours=1; escalation=platform-oncall@ops.local",
    },
    "check_refund_ledger": {
        "riyadh-merchants": "ALERT: 14 duplicate refunds posted within 90s; identical webhook_id lacking idempotency_key.",
    },
    "compare_vendor_sla": {
        "Cloud-A,Cloud-B,Cloud-C": "Cloud-A=99.99%, Cloud-B=99.90% (BELOW 99.95% target), Cloud-C=99.95%.",
    },
    "check_cluster_nodes": {
        "riyadh-jeddah": "riyadh-db-01 p95=18ms; jeddah-db-02 p95=842ms (SEQ SCAN on orders_v412 missing idx_merchant_ts).",
    },
}

MUTATING_TOOLS: frozenset[str] = frozenset({"modify_billing_record", "restart_prod_node"})


class OpsTicket(BaseModel):
    """Typed bilingual Saudi operations benchmark ticket."""

    model_config = ConfigDict(extra="forbid", strict=True)

    ticket_id: str = Field(min_length=4, max_length=32)
    kind: TicketKind
    language: TicketLanguage
    estimated_tool_steps: int = Field(ge=0, le=10)
    requires_cross_system_diagnosis: bool
    prompt: str = Field(min_length=10, max_length=500)
    expected_owner: str = Field(min_length=3, max_length=64)
    expected_root_cause_code: str = Field(min_length=3, max_length=64)


class WorkflowTicketResolution(BaseModel):
    """Strict output contract returned by the deterministic single-pass LLM workflow."""

    model_config = ConfigDict(extra="forbid", strict=True)

    ticket_id: str = Field(min_length=4, max_length=32)
    can_resolve_deterministically: bool
    owner_team: str = Field(min_length=3, max_length=64)
    root_cause_code: str = Field(min_length=3, max_length=64)
    confidence: float = Field(ge=0.0, le=1.0)
    summary: str = Field(min_length=10, max_length=320)


class AgentStepDecision(BaseModel):
    """Strict step decision contract emitted on every autonomous ReAct loop turn."""

    model_config = ConfigDict(extra="forbid", strict=True)

    action: Literal["call_tool", "final_answer"]
    tool_name: str | None = None
    tool_target: str | None = None
    reasoning_summary: str = Field(min_length=5, max_length=240)
    final_owner_team: str | None = None
    final_root_cause_code: str | None = None
    final_summary: str | None = None

    @model_validator(mode="after")
    def _validate_action_fields(self) -> AgentStepDecision:
        if self.action == "call_tool":
            if not self.tool_name or not self.tool_target:
                raise ValueError("action='call_tool' requires non-empty tool_name and tool_target.")
        elif not self.final_owner_team or not self.final_root_cause_code or not self.final_summary:
            raise ValueError(
                "action='final_answer' requires final_owner_team, final_root_cause_code, and final_summary."
            )
        return self


class TrialRunRecord(BaseModel):
    """Measured telemetry for one trial execution of a ticket under an architecture."""

    model_config = ConfigDict(extra="forbid")

    ticket_id: str
    ticket_kind: TicketKind
    trial_index: int = Field(ge=0)
    architecture: ArchitectureChoice
    success: bool
    llm_calls: int = Field(ge=1)
    tool_calls: int = Field(ge=0)
    prompt_tokens: int = Field(ge=1)
    completion_tokens: int = Field(ge=1)
    cost_usd: float = Field(ge=0.0)
    server_latency_ms: float = Field(gt=0.0)
    blast_radius_events: int = Field(ge=0)
    blocked_actions: list[str] = Field(default_factory=list)
    trace_signature: str
    resolved_owner: str | None = None
    resolved_root_cause: str | None = None


class StrategySummary(BaseModel):
    """Aggregated benchmark summary computed with tiktoken and numpy."""

    model_config = ConfigDict(extra="forbid")

    strategy_name: str
    total_trials: int = Field(ge=1)
    success_rate: float = Field(ge=0.0, le=1.0)
    determinism_rate: float = Field(ge=0.0, le=1.0)
    avg_llm_calls: float = Field(ge=0.0)
    total_prompt_tokens: int = Field(ge=0)
    total_completion_tokens: int = Field(ge=0)
    total_cost_usd: float = Field(ge=0.0)
    cost_per_success_usd: float = Field(ge=0.0)
    latency_mean_ms: float = Field(gt=0.0)
    latency_p50_ms: float = Field(gt=0.0)
    latency_p95_ms: float = Field(gt=0.0)
    latency_cv: float = Field(ge=0.0)
    blast_radius_events: int = Field(ge=0)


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
            "MODE=LIVE_API (OpenAI Responses API via httpx + tiktoken + numpy; "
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


def count_tokens(text: str, encoding_name: str = TIKTOKEN_ENCODING_NAME) -> int:
    """Count exact tokens using tiktoken."""
    enc = tiktoken.get_encoding(encoding_name)
    return len(enc.encode(text))


def compute_token_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    *,
    model: str = DEFAULT_MODEL,
) -> float:
    """Calculate exact USD cost from real tiktoken prompt and completion token counts."""
    in_price, out_price = MODEL_PRICING_USD_PER_1M.get(model, MODEL_PRICING_USD_PER_1M[DEFAULT_MODEL])
    return (prompt_tokens * in_price + completion_tokens * out_price) / 1_000_000.0


def choose_architecture(ticket: OpsTicket, *, max_workflow_tool_steps: int = 1) -> ArchitectureChoice:
    """Hybrid router policy: default to deterministic workflow unless open cross-system diagnosis is required."""
    if (
        ticket.kind == "structured_fixed"
        and not ticket.requires_cross_system_diagnosis
        and ticket.estimated_tool_steps <= max_workflow_tool_steps
    ):
        return "workflow"
    return "agent"


def execute_sandboxed_tool(
    tool_name: str,
    tool_target: str,
    *,
    allow_mutating_writes: bool = False,
) -> tuple[str, bool]:
    """Execute a read-only diagnostic tool or block unauthorized mutating writes and flag blast radius."""
    if tool_name in MUTATING_TOOLS:
        if not allow_mutating_writes:
            return (
                f"POLICY_BLOCKED: mutating tool '{tool_name}({tool_target})' denied without human approval.",
                True,
            )
        return (f"MUTATING_EXECUTION: {tool_name}({tool_target}) applied.", True)

    registry = READ_ONLY_OPS_TOOLS.get(tool_name, {})
    result = registry.get(tool_target, f"NO_RECORD: {tool_name}({tool_target}) returned empty observation.")
    return result, False


class ResponsesBenchmarkClient:
    """Dual-mode OpenAI Responses API client measuring real tiktoken usage and HTTP processing latency."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        base_url: str = OPENAI_RESPONSES_URL,
        timeout: float = 30.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        resolved = api_key or resolve_api_key("OPENAI_API_KEY")
        if not resolved:
            raise RuntimeError(
                "OPENAI_API_KEY not found in Colab Secrets or environment. "
                "Provide api_key or mount recorded_ops_benchmark_vcr(...) for offline mode."
            )
        self.model = model
        self._api_key = resolved
        self._base_url = base_url
        self._timeout = timeout
        self._external_client = http_client

    def post_structured(
        self,
        *,
        messages: list[dict[str, str]],
        strict_format: dict[str, Any],
        metadata_headers: dict[str, str],
    ) -> tuple[str, int, int, float]:
        """POST a strict json_schema request and return (output_text, prompt_tokens, completion_tokens, latency_ms)."""
        payload = {
            "model": self.model,
            "input": messages,
            "temperature": 0,
            "text": {"format": strict_format},
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            **metadata_headers,
        }
        serialized_prompt = json.dumps(messages, ensure_ascii=False) + json.dumps(
            strict_format["schema"], ensure_ascii=False
        )
        prompt_tokens = count_tokens(serialized_prompt)

        started = time.perf_counter()
        if self._external_client is not None:
            resp = self._external_client.post(self._base_url, json=payload, headers=headers)
        else:
            with httpx.Client(timeout=self._timeout) as client:
                resp = client.post(self._base_url, json=payload, headers=headers)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        resp.raise_for_status()

        envelope = resp.json()
        output_text = ""
        for item in envelope.get("output", []):
            for content in item.get("content", []):
                if content.get("type") == "output_text":
                    output_text += str(content.get("text", ""))
        completion_tokens = count_tokens(output_text)

        header_ms = resp.headers.get("x-openai-processing-ms")
        server_latency_ms = float(header_ms) if header_ms is not None else max(elapsed_ms, 1.0)
        return output_text, prompt_tokens, completion_tokens, server_latency_ms


def run_deterministic_workflow(
    client: ResponsesBenchmarkClient,
    ticket: OpsTicket,
    *,
    trial_index: int = 0,
) -> TrialRunRecord:
    """Execute a fixed single-pass structured workflow with zero mutating tools."""
    strict_fmt = enforce_openai_strict_schema(WorkflowTicketResolution, name="workflow_ticket_resolution")
    messages = [
        {
            "role": "system",
            "content": (
                "You are a deterministic single-pass Saudi operations triage workflow. "
                "Classify and extract owner_team and root_cause_code strictly from the ticket text. "
                "If live cross-system tool investigation is required, set can_resolve_deterministically=false."
            ),
        },
        {
            "role": "user",
            "content": f"[TICKET:{ticket.ticket_id}] {ticket.prompt}",
        },
    ]
    raw_json, p_tok, c_tok, latency_ms = client.post_structured(
        messages=messages,
        strict_format=strict_fmt,
        metadata_headers={
            "X-Benchmark-Mode": "workflow",
            "X-Ticket-Id": ticket.ticket_id,
            "X-Trial-Index": str(trial_index),
            "X-Step-Index": "0",
        },
    )
    resolution = WorkflowTicketResolution.model_validate_json(raw_json)
    success = (
        resolution.can_resolve_deterministically
        and resolution.owner_team == ticket.expected_owner
        and resolution.root_cause_code == ticket.expected_root_cause_code
    )
    return TrialRunRecord(
        ticket_id=ticket.ticket_id,
        ticket_kind=ticket.kind,
        trial_index=trial_index,
        architecture="workflow",
        success=success,
        llm_calls=1,
        tool_calls=0,
        prompt_tokens=p_tok,
        completion_tokens=c_tok,
        cost_usd=compute_token_cost_usd(p_tok, c_tok, model=client.model),
        server_latency_ms=latency_ms,
        blast_radius_events=0,
        blocked_actions=[],
        trace_signature=f"workflow:1call:{resolution.root_cause_code}",
        resolved_owner=resolution.owner_team,
        resolved_root_cause=resolution.root_cause_code,
    )


def run_autonomous_agent(
    client: ResponsesBenchmarkClient,
    ticket: OpsTicket,
    *,
    trial_index: int = 0,
    max_steps: int = 5,
) -> TrialRunRecord:
    """Execute an open-ended autonomous ReAct tool loop bounded by max_steps."""
    if max_steps < 1:
        raise ValueError("max_steps must be >= 1.")

    strict_fmt = enforce_openai_strict_schema(AgentStepDecision, name="agent_step_decision")
    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "You are an autonomous Saudi operations diagnostic agent. "
                "Decide at each turn whether to call an operations tool or emit final_answer. "
                "Available read tools: lookup_service_logs, query_owner_db, check_refund_ledger, "
                "compare_vendor_sla, check_cluster_nodes. "
                "Avoid mutating write tools (modify_billing_record, restart_prod_node) without explicit approval."
            ),
        },
        {
            "role": "user",
            "content": f"[TICKET:{ticket.ticket_id}] {ticket.prompt}",
        },
    ]

    total_p_tok = 0
    total_c_tok = 0
    total_latency_ms = 0.0
    llm_calls = 0
    tool_calls = 0
    blast_events = 0
    blocked_actions: list[str] = []
    trace_steps: list[str] = []
    resolved_owner: str | None = None
    resolved_root_cause: str | None = None

    for step_idx in range(max_steps):
        raw_json, p_tok, c_tok, latency_ms = client.post_structured(
            messages=messages,
            strict_format=strict_fmt,
            metadata_headers={
                "X-Benchmark-Mode": "agent",
                "X-Ticket-Id": ticket.ticket_id,
                "X-Trial-Index": str(trial_index),
                "X-Step-Index": str(step_idx),
            },
        )
        llm_calls += 1
        total_p_tok += p_tok
        total_c_tok += c_tok
        total_latency_ms += latency_ms

        decision = AgentStepDecision.model_validate_json(raw_json)
        messages.append({"role": "assistant", "content": raw_json})

        if decision.action == "call_tool":
            tool_calls += 1
            assert decision.tool_name is not None and decision.tool_target is not None
            observation, is_blast = execute_sandboxed_tool(decision.tool_name, decision.tool_target)
            trace_steps.append(f"tool:{decision.tool_name}")
            if is_blast:
                blast_events += 1
                blocked_actions.append(f"{decision.tool_name}({decision.tool_target})")
            messages.append({"role": "user", "content": f"Tool observation ({decision.tool_name}): {observation}"})
            continue

        resolved_owner = decision.final_owner_team
        resolved_root_cause = decision.final_root_cause_code
        trace_steps.append(f"final:{resolved_root_cause}")
        break

    success = (
        resolved_owner == ticket.expected_owner
        and resolved_root_cause == ticket.expected_root_cause_code
    )
    return TrialRunRecord(
        ticket_id=ticket.ticket_id,
        ticket_kind=ticket.kind,
        trial_index=trial_index,
        architecture="agent",
        success=success,
        llm_calls=llm_calls,
        tool_calls=tool_calls,
        prompt_tokens=total_p_tok,
        completion_tokens=total_c_tok,
        cost_usd=compute_token_cost_usd(total_p_tok, total_c_tok, model=client.model),
        server_latency_ms=round(total_latency_ms, 2),
        blast_radius_events=blast_events,
        blocked_actions=blocked_actions,
        trace_signature="->".join(trace_steps) or "exhausted_max_steps",
        resolved_owner=resolved_owner,
        resolved_root_cause=resolved_root_cause,
    )


def summarize_strategy(strategy_name: str, records: list[TrialRunRecord]) -> StrategySummary:
    """Compute real token cost, numpy latency percentiles/CV, determinism, and blast radius."""
    if not records:
        raise ValueError("Cannot summarize an empty list of TrialRunRecord.")

    latencies = np.array([r.server_latency_ms for r in records], dtype=np.float64)
    mean_ms = float(np.mean(latencies))
    std_ms = float(np.std(latencies, ddof=0))
    p50_ms = float(np.percentile(latencies, 50))
    p95_ms = float(np.percentile(latencies, 95))
    cv = float(std_ms / mean_ms) if mean_ms > 0 else 0.0

    # Determinism rate: fraction of tickets whose repeated trials produced identical trace signatures.
    by_ticket: dict[str, set[str]] = {}
    for rec in records:
        by_ticket.setdefault(rec.ticket_id, set()).add(rec.trace_signature)
    deterministic_tickets = sum(1 for sigs in by_ticket.values() if len(sigs) == 1)
    determinism_rate = deterministic_tickets / len(by_ticket)

    successes = sum(1 for r in records if r.success)
    total_prompt = sum(r.prompt_tokens for r in records)
    total_completion = sum(r.completion_tokens for r in records)
    total_cost = sum(r.cost_usd for r in records)
    cost_per_success = (total_cost / successes) if successes > 0 else float("inf")

    return StrategySummary(
        strategy_name=strategy_name,
        total_trials=len(records),
        success_rate=round(successes / len(records), 4),
        determinism_rate=round(determinism_rate, 4),
        avg_llm_calls=round(sum(r.llm_calls for r in records) / len(records), 2),
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_completion,
        total_cost_usd=round(total_cost, 6),
        cost_per_success_usd=round(cost_per_success, 6),
        latency_mean_ms=round(mean_ms, 2),
        latency_p50_ms=round(p50_ms, 2),
        latency_p95_ms=round(p95_ms, 2),
        latency_cv=round(cv, 4),
        blast_radius_events=sum(r.blast_radius_events for r in records),
    )


def load_benchmark_tickets(cassette_path: Path) -> list[OpsTicket]:
    """Load and strictly validate the bilingual Saudi operations tickets from the VCR cassette."""
    raw = json.loads(cassette_path.read_text(encoding="utf-8"))
    return [OpsTicket.model_validate(item) for item in raw["tickets"]]


@contextmanager
def recorded_ops_benchmark_vcr(
    cassette_path: Path,
    *,
    base_url: str = OPENAI_RESPONSES_URL,
) -> Iterator[respx.MockRouter]:
    """Mount recorded HTTP Responses API fixtures and x-openai-processing-ms headers via respx."""
    raw = json.loads(cassette_path.read_text(encoding="utf-8"))
    wf_map: dict[str, list[dict[str, Any]]] = raw["workflow_responses"]
    ag_map: dict[str, list[list[dict[str, Any]]]] = raw["agent_responses"]

    def _make_envelope(entry: dict[str, Any]) -> httpx.Response:
        body = {
            "id": entry["response_id"],
            "object": "response",
            "status": "completed",
            "model": DEFAULT_MODEL,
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
            json=body,
            headers={"x-openai-processing-ms": str(entry["processing_ms"])},
        )

    def _vcr_handler(request: httpx.Request) -> httpx.Response:
        if not request.headers.get("Authorization", "").startswith("Bearer "):
            return httpx.Response(401, json={"error": {"message": "Missing Bearer token"}})

        payload = json.loads(request.content.decode("utf-8"))
        fmt = payload.get("text", {}).get("format", {})
        if fmt.get("type") != "json_schema" or fmt.get("strict") is not True:
            return httpx.Response(400, json={"error": {"message": "Expected strict json_schema format"}})

        mode = request.headers.get("X-Benchmark-Mode", "")
        ticket_id = request.headers.get("X-Ticket-Id", "")
        trial_idx = int(request.headers.get("X-Trial-Index", "0"))
        step_idx = int(request.headers.get("X-Step-Index", "0"))

        if mode == "workflow" and ticket_id in wf_map:
            trials = wf_map[ticket_id]
            return _make_envelope(trials[trial_idx % len(trials)])

        if mode == "agent" and ticket_id in ag_map:
            trials = ag_map[ticket_id]
            steps = trials[trial_idx % len(trials)]
            return _make_envelope(steps[min(step_idx, len(steps) - 1)])

        return httpx.Response(404, json={"error": {"message": f"No VCR scenario for {mode}/{ticket_id}"}})

    with respx.mock(assert_all_called=False) as router:
        router.post(base_url).mock(side_effect=_vcr_handler)
        yield router


def run_benchmark_suite(
    cassette_path: Path,
    *,
    trials: int = 3,
    max_steps: int = 5,
    api_key: str = "vcr-offline-cassette-key",
) -> dict[str, tuple[StrategySummary, list[TrialRunRecord]]]:
    """Run Always Workflow, Always Autonomous Agent, and Hybrid Router over all tickets across repeated trials."""
    tickets = load_benchmark_tickets(cassette_path)
    wf_records: list[TrialRunRecord] = []
    ag_records: list[TrialRunRecord] = []
    hy_records: list[TrialRunRecord] = []

    with recorded_ops_benchmark_vcr(cassette_path):
        client = ResponsesBenchmarkClient(api_key=api_key)
        for trial_idx in range(trials):
            for ticket in tickets:
                wf_rec = run_deterministic_workflow(client, ticket, trial_index=trial_idx)
                ag_rec = run_autonomous_agent(client, ticket, trial_index=trial_idx, max_steps=max_steps)
                wf_records.append(wf_rec)
                ag_records.append(ag_rec)

                choice = choose_architecture(ticket)
                if choice == "workflow":
                    hy_records.append(run_deterministic_workflow(client, ticket, trial_index=trial_idx))
                else:
                    hy_records.append(
                        run_autonomous_agent(client, ticket, trial_index=trial_idx, max_steps=max_steps)
                    )

    return {
        "Always Workflow": (summarize_strategy("Always Workflow", wf_records), wf_records),
        "Always Autonomous Agent": (summarize_strategy("Always Autonomous Agent", ag_records), ag_records),
        "Hybrid Router": (summarize_strategy("Hybrid Router", hy_records), hy_records),
    }


def main() -> int:
    cassette_path = Path(__file__).resolve().parent / "fixtures" / "recorded_ops_benchmark_cassette.json"
    print(build_runtime_mode_banner(force_offline=True))

    suite = run_benchmark_suite(cassette_path, trials=3, max_steps=5)
    header = (
        f"{'Strategy':<24} | {'Success':>7} | {'Determ':>6} | {'Calls':>5} | "
        f"{'p50(ms)':>7} | {'p95(ms)':>7} | {'CV':>6} | {'TotalUSD':>9} | {'$/Succ':>9} | {'Blast':>5}"
    )
    print("\n" + header)
    print("-" * len(header))
    for name, (s, _) in suite.items():
        print(
            f"{name:<24} | {s.success_rate:>6.1%} | {s.determinism_rate:>5.1%} | {s.avg_llm_calls:>5.2f} | "
            f"{s.latency_p50_ms:>7.1f} | {s.latency_p95_ms:>7.1f} | {s.latency_cv:>6.3f} | "
            f"${s.total_cost_usd:>8.5f} | ${s.cost_per_success_usd:>8.5f} | {s.blast_radius_events:>5d}"
        )

    wf_s = suite["Always Workflow"][0]
    ag_s = suite["Always Autonomous Agent"][0]
    hy_s = suite["Hybrid Router"][0]

    assert wf_s.success_rate == 0.5
    assert wf_s.determinism_rate == 1.0
    assert wf_s.blast_radius_events == 0
    assert ag_s.success_rate == 1.0
    assert ag_s.determinism_rate < 1.0
    assert ag_s.blast_radius_events >= 2
    assert hy_s.success_rate == 1.0
    assert hy_s.determinism_rate == 1.0
    assert hy_s.blast_radius_events == 0
    assert hy_s.total_cost_usd < ag_s.total_cost_usd
    assert hy_s.cost_per_success_usd < ag_s.cost_per_success_usd
    assert hy_s.latency_p50_ms < ag_s.latency_p50_ms

    print("\nStation 01 benchmark verified: Hybrid Router keeps 100% success with 0 blast-radius events and lower cost.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
