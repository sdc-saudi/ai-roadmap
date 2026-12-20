#!/usr/bin/env python3
"""Station 06: Kahn's DAG Planner, Asyncio Concurrent Waves & LangGraph Dynamic Replanning."""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
import os
from collections import deque
from collections.abc import Awaitable, Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypedDict

import httpx
import respx
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field, StrictInt

OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
DEFAULT_MODEL = "gpt-4.1-mini"
DEFAULT_CASSETTE_PATH = (
    Path(__file__).resolve().parent / "fixtures" / "recorded_replan_cassette.json"
)

TaskRunner = Callable[[dict[str, str]], Awaitable[str] | str]

StopReason = Literal[
    "COMPLETED",
    "COMPLETED_AFTER_REPLAN",
    "FAILED_WITH_PROPAGATION",
    "REPLAN_EXHAUSTED",
    "REPLAN_ABORTED",
    "REPLAN_CYCLE_REJECTED",
]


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
    """Return an explicit runtime banner distinguishing Live OpenAI API calls from Offline VCR playback."""
    live_key = None if force_offline else resolve_api_key("OPENAI_API_KEY")
    if live_key:
        return (
            "MODE=LIVE_API (LangGraph DAG Orchestrator + OpenAI Responses API structured replanner via httpx; "
            "credentials resolved from Colab Secrets / environment)"
        )
    return (
        "MODE=OFFLINE_VCR_CASSETTE (Recorded OpenAI Responses API replanning VCR cassette mounted via respx — "
        "deterministic CI/no-key mode, NOT a live API call; set OPENAI_API_KEY for live mode)"
    )


def _enforce_openai_strict_node(node: Any) -> Any:
    """Recursively enforce OpenAI strict=True JSON Schema invariants."""
    if isinstance(node, list):
        return [_enforce_openai_strict_node(item) for item in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        return {"$ref": node["$ref"]}

    cleaned: dict[str, Any] = {}
    for key, value in node.items():
        if key == "default":
            continue
        cleaned[key] = _enforce_openai_strict_node(value)

    if cleaned.get("type") == "object" or "properties" in cleaned:
        props = cleaned.get("properties", {})
        cleaned["type"] = "object"
        cleaned["additionalProperties"] = False
        cleaned["required"] = list(props.keys())

    return cleaned


def enforce_openai_strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy of a JSON Schema recursively complying with OpenAI strict=True rules."""
    return _enforce_openai_strict_node(copy.deepcopy(schema))


@dataclass(frozen=True)
class TaskNode:
    """Immutable DAG task node declaring explicit upstream dependencies."""

    task_id: str
    description: str
    depends_on: tuple[str, ...] = ()
    estimated_ms: int = 100


@dataclass
class ExecutionPlan:
    """Directed Acyclic Graph (DAG) of tasks validated by Kahn's topological sort."""

    goal: str
    nodes: dict[str, TaskNode]

    def topological_waves(self) -> list[list[str]]:
        """Group DAG tasks into parallelizable execution waves via Kahn's algorithm."""
        in_degree: dict[str, int] = {tid: 0 for tid in self.nodes}
        children: dict[str, list[str]] = {tid: [] for tid in self.nodes}

        for tid, node in self.nodes.items():
            for dep in node.depends_on:
                if dep not in self.nodes:
                    raise ValueError(f"Task '{tid}' depends on unknown task '{dep}'")
                if dep == tid:
                    raise ValueError(f"Cyclic self-dependency detected on task '{tid}'")
                in_degree[tid] += 1
                children[dep].append(tid)

        queue = deque(sorted(tid for tid, deg in in_degree.items() if deg == 0))
        waves: list[list[str]] = []
        visited = 0

        while queue:
            wave = list(queue)
            queue.clear()
            waves.append(wave)
            next_ready: list[str] = []
            for tid in wave:
                visited += 1
                for child in children[tid]:
                    in_degree[child] -= 1
                    if in_degree[child] == 0:
                        next_ready.append(child)
            queue.extend(sorted(next_ready))

        if visited != len(self.nodes):
            cyclic_nodes = sorted(tid for tid, deg in in_degree.items() if deg > 0)
            raise ValueError(f"Cyclic dependency detected in task DAG: {cyclic_nodes}")
        return waves

    def critical_path_metrics(self, durations_ms: Mapping[str, float] | None = None) -> dict[str, float]:
        """Compute serial time, parallel wave time, and theoretical speedup ratio."""
        waves = self.topological_waves()
        cost_map = {
            tid: float(durations_ms[tid]) if durations_ms and tid in durations_ms else float(node.estimated_ms)
            for tid, node in self.nodes.items()
        }
        t_serial = sum(cost_map.values())
        t_parallel = sum(max(cost_map[tid] for tid in wave) for wave in waves) if waves else 0.0
        speedup = round(t_serial / t_parallel, 4) if t_parallel > 0 else 1.0
        return {
            "serial_ms": round(t_serial, 2),
            "parallel_ms": round(t_parallel, 2),
            "speedup": speedup,
            "wave_count": float(len(waves)),
        }


def decompose_incident_goal(goal: str, include_billing_check: bool = True) -> ExecutionPlan:
    """Decompose an incident RCA goal into a 3-wave dependency DAG."""
    nodes: dict[str, TaskNode] = {
        "fetch_logs": TaskNode("fetch_logs", f"Collect service logs for: {goal}", estimated_ms=420),
        "fetch_deploy": TaskNode("fetch_deploy", "Check recent deployment revisions", estimated_ms=360),
        "correlate_root_cause": TaskNode(
            "correlate_root_cause",
            "Correlate errors with deployment timeline",
            depends_on=("fetch_logs", "fetch_deploy"),
            estimated_ms=280,
        ),
        "draft_report": TaskNode(
            "draft_report",
            "Write Arabic/English RCA summary",
            depends_on=("correlate_root_cause", "check_sla_impact")
            if include_billing_check
            else ("correlate_root_cause",),
            estimated_ms=220,
        ),
    }
    if include_billing_check:
        nodes["check_sla_impact"] = TaskNode(
            "check_sla_impact",
            "Estimate affected SLA credits",
            depends_on=("fetch_logs",),
            estimated_ms=250,
        )
    return ExecutionPlan(goal=goal, nodes=nodes)


@dataclass
class OrchestrationResult:
    """Outcome of executing a validated DAG plan wave-by-wave."""

    waves: list[list[str]]
    statuses: dict[str, str]
    outputs: dict[str, str] = field(default_factory=dict)
    wave_concurrency: list[int] = field(default_factory=list)


async def _invoke_runner(runner: TaskRunner, dep_ctx: dict[str, str]) -> str:
    """Execute either an async coroutine runner or a plain sync callable."""
    result = runner(dep_ctx)
    if inspect.isawaitable(result):
        return str(await result)
    return str(result)


async def _execute_single_wave_async(
    plan: ExecutionPlan,
    wave: list[str],
    runners: Mapping[str, TaskRunner],
    statuses: dict[str, str],
    outputs: dict[str, str],
) -> tuple[list[str], int]:
    """Run all ready tasks in one topological wave concurrently via asyncio.gather."""
    ready_ids: list[str] = []
    failed_in_wave: list[str] = []

    for tid in wave:
        if statuses.get(tid) == "completed":
            continue
        node = plan.nodes[tid]
        failed_deps = [d for d in node.depends_on if statuses.get(d) != "completed"]
        if failed_deps:
            statuses[tid] = "skipped_upstream_failed"
            outputs[tid] = f"Blocked by failed dependencies: {failed_deps}"
            continue
        if tid not in runners:
            statuses[tid] = "failed"
            outputs[tid] = f"Error: No runner registered for task '{tid}'"
            failed_in_wave.append(tid)
            continue
        ready_ids.append(tid)

    if not ready_ids:
        return failed_in_wave, 0

    coros = [
        _invoke_runner(runners[tid], {d: outputs[d] for d in plan.nodes[tid].depends_on})
        for tid in ready_ids
    ]
    results = await asyncio.gather(*coros, return_exceptions=True)

    for tid, outcome in zip(ready_ids, results, strict=True):
        if isinstance(outcome, BaseException):
            statuses[tid] = "failed"
            outputs[tid] = f"Error: {outcome}"
            failed_in_wave.append(tid)
        else:
            statuses[tid] = "completed"
            outputs[tid] = outcome

    return failed_in_wave, len(ready_ids)


async def orchestrate_plan_async(
    plan: ExecutionPlan,
    runners: Mapping[str, TaskRunner],
) -> OrchestrationResult:
    """Execute a validated DAG plan with true asyncio.gather concurrency inside each wave."""
    waves = plan.topological_waves()
    statuses: dict[str, str] = {}
    outputs: dict[str, str] = {}
    wave_concurrency: list[int] = []

    for wave in waves:
        _, launched = await _execute_single_wave_async(plan, wave, runners, statuses, outputs)
        wave_concurrency.append(launched)

    return OrchestrationResult(
        waves=waves,
        statuses=statuses,
        outputs=outputs,
        wave_concurrency=wave_concurrency,
    )


def _run_coro_sync(coro: Awaitable[Any]) -> Any:
    """Run an async coroutine from sync code safely, even inside an active Jupyter event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def orchestrate_plan(
    plan: ExecutionPlan,
    runners: Mapping[str, TaskRunner],
) -> OrchestrationResult:
    """Synchronous wrapper around orchestrate_plan_async."""
    return _run_coro_sync(orchestrate_plan_async(plan, runners))


class ReplanNodeSpec(BaseModel):
    """Pydantic v2 schema for a replacement or rewired DAG node returned by the replanner."""

    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(min_length=2, max_length=64, pattern=r"^[a-z][a-z0-9_]*$")
    description: str = Field(min_length=5, max_length=240)
    depends_on: list[str] = Field(default_factory=list)


class ReplanDecision(BaseModel):
    """Structured OpenAI strict=True replanning decision produced after an upstream failure."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["substitute_and_retry", "abort"]
    rationale: str = Field(min_length=10, max_length=500)
    replacement_nodes: list[ReplanNodeSpec] = Field(default_factory=list)


class GraphRunReport(BaseModel):
    """Final typed report produced by the LangGraph dynamic DAG orchestrator."""

    model_config = ConfigDict(extra="forbid")

    goal: str
    stop_reason: StopReason
    mode: Literal["LIVE_API", "OFFLINE_VCR_CASSETTE"]
    waves: list[list[str]]
    statuses: dict[str, str]
    outputs: dict[str, str]
    replan_count: StrictInt = Field(ge=0)
    replan_history: list[dict[str, Any]] = Field(default_factory=list)
    final_summary: str


def load_recorded_replan_cassette(cassette_path: Path = DEFAULT_CASSETTE_PATH) -> dict[str, Any]:
    """Load recorded OpenAI Responses API replanning cassette JSON."""
    return json.loads(cassette_path.read_text(encoding="utf-8"))


@contextmanager
def mount_recorded_replan_vcr(
    cassette_path: Path = DEFAULT_CASSETTE_PATH,
) -> Iterator[respx.MockRouter]:
    """Mount a deterministic respx VCR router replaying recorded structured replanning turns."""
    cassette = load_recorded_replan_cassette(cassette_path)
    scenarios: dict[str, Any] = cassette["scenarios"]
    turn_counters: dict[str, int] = {}

    def _handle_request(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        metadata = body.get("metadata") or {}
        scenario_id = str(metadata.get("scenario_id", ""))
        if scenario_id not in scenarios:
            return httpx.Response(
                404,
                json={"error": {"message": f"Unknown replan VCR scenario_id '{scenario_id}'"}},
            )
        turns = scenarios[scenario_id]["turns"]
        idx = turn_counters.get(scenario_id, 0)
        if idx >= len(turns):
            return httpx.Response(
                400,
                json={"error": {"message": f"VCR scenario '{scenario_id}' exhausted after {len(turns)} turn(s)"}},
            )
        turn_counters[scenario_id] = idx + 1
        return httpx.Response(200, json=turns[idx])

    with respx.mock(assert_all_called=False) as router:
        router.post(OPENAI_RESPONSES_URL).mock(side_effect=_handle_request)
        yield router


class DualModeReplanClient:
    """Calls OpenAI Responses API with strict=True JSON Schema (live or respx VCR) to repair failed DAGs."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        force_offline: bool = False,
        timeout_seconds: float = 20.0,
    ) -> None:
        self.model = model
        self.force_offline = force_offline
        self.timeout_seconds = timeout_seconds

    def build_request_payload(
        self,
        *,
        goal: str,
        failed_tasks: list[str],
        completed_tasks: dict[str, str],
        available_runners: list[str],
        scenario_id: str,
    ) -> dict[str, Any]:
        """Build an OpenAI Responses API payload enforcing strict=True ReplanDecision schema."""
        strict_schema = enforce_openai_strict_schema(ReplanDecision.model_json_schema())
        prompt = (
            f"Incident goal: {goal}\n"
            f"Failed tasks: {failed_tasks}\n"
            f"Completed upstream tasks: {sorted(completed_tasks)}\n"
            f"Available fallback runners: {sorted(available_runners)}\n"
            "Return a valid acyclic ReplanDecision substituting failed tasks with available fallback runners."
        )
        return {
            "model": self.model,
            "instructions": (
                "You are a production DAG orchestrator replanner. Propose an acyclic replacement subgraph "
                "using only available runners so incident RCA completes safely."
            ),
            "input": [{"role": "user", "content": prompt}],
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "replan_decision",
                    "strict": True,
                    "schema": strict_schema,
                }
            },
            "metadata": {"scenario_id": scenario_id},
        }

    def request_replan(
        self,
        *,
        goal: str,
        failed_tasks: list[str],
        completed_tasks: dict[str, str],
        available_runners: list[str],
        scenario_id: str,
        client: httpx.Client | None = None,
    ) -> tuple[ReplanDecision, Literal["LIVE_API", "OFFLINE_VCR_CASSETTE"]]:
        """Request a structured ReplanDecision over httpx (live OpenAI API or respx VCR)."""
        api_key = None if self.force_offline else resolve_api_key("OPENAI_API_KEY")
        mode: Literal["LIVE_API", "OFFLINE_VCR_CASSETTE"] = (
            "LIVE_API" if api_key else "OFFLINE_VCR_CASSETTE"
        )
        payload = self.build_request_payload(
            goal=goal,
            failed_tasks=failed_tasks,
            completed_tasks=completed_tasks,
            available_runners=available_runners,
            scenario_id=scenario_id,
        )
        headers = {
            "Authorization": f"Bearer {api_key or 'offline-vcr-placeholder'}",
            "Content-Type": "application/json",
        }

        owns_client = client is None
        http = client or httpx.Client(timeout=self.timeout_seconds)
        try:
            resp = http.post(OPENAI_RESPONSES_URL, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        finally:
            if owns_client:
                http.close()

        text_chunks: list[str] = []
        for item in data.get("output", []):
            if item.get("type") == "message":
                for block in item.get("content", []):
                    if block.get("type") == "output_text" and block.get("text"):
                        text_chunks.append(str(block["text"]))
        raw_json = "\n".join(text_chunks).strip()
        decision = ReplanDecision.model_validate_json(raw_json)
        return decision, mode


class OrchestratorState(TypedDict):
    """Typed LangGraph state carried across validate -> execute_wave -> replan -> finalize nodes."""

    goal: str
    plan: ExecutionPlan
    waves: list[list[str]]
    current_wave_idx: int
    statuses: dict[str, str]
    outputs: dict[str, str]
    failed_in_last_wave: list[str]
    replan_count: int
    max_replans: int
    enable_replan: bool
    scenario_id: str
    replan_history: list[dict[str, Any]]
    stop_reason: str
    mode: Literal["LIVE_API", "OFFLINE_VCR_CASSETTE"]


def build_incident_orchestrator_graph(
    runners: Mapping[str, TaskRunner],
    *,
    replan_client: DualModeReplanClient | None = None,
    http_client: httpx.Client | None = None,
) -> Any:
    """Compile a typed LangGraph StateGraph orchestrating async DAG waves with structured replanning."""
    planner_client = replan_client or DualModeReplanClient(force_offline=True)

    def validate_plan(state: OrchestratorState) -> dict[str, Any]:
        waves = state["plan"].topological_waves()
        return {
            "waves": waves,
            "current_wave_idx": 0,
            "failed_in_last_wave": [],
        }

    def execute_wave(state: OrchestratorState) -> dict[str, Any]:
        idx = state["current_wave_idx"]
        waves = state["waves"]
        if idx >= len(waves):
            return {"failed_in_last_wave": []}

        statuses = dict(state["statuses"])
        outputs = dict(state["outputs"])
        failed_in_wave, _ = _run_coro_sync(
            _execute_single_wave_async(state["plan"], waves[idx], runners, statuses, outputs)
        )
        return {
            "statuses": statuses,
            "outputs": outputs,
            "failed_in_last_wave": failed_in_wave,
            "current_wave_idx": idx + 1,
        }

    def replan_node(state: OrchestratorState) -> dict[str, Any]:
        failed = list(state["failed_in_last_wave"])
        completed = {
            tid: out for tid, out in state["outputs"].items() if state["statuses"].get(tid) == "completed"
        }
        decision, mode = planner_client.request_replan(
            goal=state["goal"],
            failed_tasks=failed,
            completed_tasks=completed,
            available_runners=sorted(runners),
            scenario_id=state["scenario_id"],
            client=http_client,
        )
        history = list(state["replan_history"])
        replan_count = state["replan_count"] + 1

        if decision.action == "abort" or not decision.replacement_nodes:
            history.append(
                {
                    "attempt": replan_count,
                    "failed_tasks": failed,
                    "action": decision.action,
                    "rationale": decision.rationale,
                    "accepted": False,
                }
            )
            return {
                "replan_count": replan_count,
                "replan_history": history,
                "stop_reason": "REPLAN_ABORTED",
                "mode": mode,
                "failed_in_last_wave": [],
            }

        # Preserve already-completed upstream nodes and merge replacement/rewired nodes.
        updated_nodes: dict[str, TaskNode] = {
            tid: node
            for tid, node in state["plan"].nodes.items()
            if state["statuses"].get(tid) == "completed"
        }
        for spec in decision.replacement_nodes:
            updated_nodes[spec.task_id] = TaskNode(
                task_id=spec.task_id,
                description=spec.description,
                depends_on=tuple(spec.depends_on),
            )

        candidate_plan = ExecutionPlan(goal=state["goal"], nodes=updated_nodes)
        try:
            new_waves = candidate_plan.topological_waves()
        except ValueError as exc:
            history.append(
                {
                    "attempt": replan_count,
                    "failed_tasks": failed,
                    "action": decision.action,
                    "rationale": decision.rationale,
                    "accepted": False,
                    "rejection_error": str(exc),
                }
            )
            return {
                "replan_count": replan_count,
                "replan_history": history,
                "stop_reason": "REPLAN_CYCLE_REJECTED",
                "mode": mode,
                "failed_in_last_wave": [],
            }

        statuses = {
            tid: st for tid, st in state["statuses"].items() if tid in updated_nodes and st == "completed"
        }
        outputs = {
            tid: out for tid, out in state["outputs"].items() if tid in statuses
        }
        history.append(
            {
                "attempt": replan_count,
                "failed_tasks": failed,
                "action": decision.action,
                "rationale": decision.rationale,
                "accepted": True,
                "new_waves": new_waves,
            }
        )
        return {
            "plan": candidate_plan,
            "waves": new_waves,
            "current_wave_idx": 0,
            "statuses": statuses,
            "outputs": outputs,
            "failed_in_last_wave": [],
            "replan_count": replan_count,
            "replan_history": history,
            "mode": mode,
        }

    def finalize_report(state: OrchestratorState) -> dict[str, Any]:
        if state["stop_reason"]:
            return {}
        all_completed = all(state["statuses"].get(tid) == "completed" for tid in state["plan"].nodes)
        if all_completed:
            reason: StopReason = "COMPLETED_AFTER_REPLAN" if state["replan_count"] > 0 else "COMPLETED"
        elif state["enable_replan"] and state["replan_count"] >= state["max_replans"]:
            reason = "REPLAN_EXHAUSTED"
        else:
            reason = "FAILED_WITH_PROPAGATION"
        return {"stop_reason": reason}

    def route_after_wave(state: OrchestratorState) -> Literal["replan_node", "execute_wave", "finalize_report"]:
        if state["failed_in_last_wave"] and state["enable_replan"] and state["replan_count"] < state["max_replans"]:
            return "replan_node"
        if state["current_wave_idx"] < len(state["waves"]):
            return "execute_wave"
        return "finalize_report"

    def route_after_replan(state: OrchestratorState) -> Literal["execute_wave", "finalize_report"]:
        if state["stop_reason"] in {"REPLAN_ABORTED", "REPLAN_CYCLE_REJECTED"}:
            return "finalize_report"
        if state["current_wave_idx"] < len(state["waves"]):
            return "execute_wave"
        return "finalize_report"

    graph = StateGraph(OrchestratorState)
    graph.add_node("validate_plan", validate_plan)
    graph.add_node("execute_wave", execute_wave)
    graph.add_node("replan_node", replan_node)
    graph.add_node("finalize_report", finalize_report)

    graph.add_edge(START, "validate_plan")
    graph.add_edge("validate_plan", "execute_wave")
    graph.add_conditional_edges(
        "execute_wave",
        route_after_wave,
        {
            "replan_node": "replan_node",
            "execute_wave": "execute_wave",
            "finalize_report": "finalize_report",
        },
    )
    graph.add_conditional_edges(
        "replan_node",
        route_after_replan,
        {
            "execute_wave": "execute_wave",
            "finalize_report": "finalize_report",
        },
    )
    graph.add_edge("finalize_report", END)
    return graph.compile()


def run_langgraph_orchestration(
    plan: ExecutionPlan,
    runners: Mapping[str, TaskRunner],
    *,
    enable_replan: bool = True,
    max_replans: int = 1,
    scenario_id: str = "incident_replan_backup_metrics",
    force_offline: bool = False,
    http_client: httpx.Client | None = None,
) -> GraphRunReport:
    """Execute a DAG plan inside the compiled LangGraph StateGraph with optional dynamic replanning."""
    if max_replans < 0:
        raise ValueError("max_replans must be >= 0")

    api_key = None if force_offline else resolve_api_key("OPENAI_API_KEY")
    initial_mode: Literal["LIVE_API", "OFFLINE_VCR_CASSETTE"] = (
        "LIVE_API" if api_key else "OFFLINE_VCR_CASSETTE"
    )
    replan_client = DualModeReplanClient(force_offline=force_offline)
    compiled = build_incident_orchestrator_graph(
        runners,
        replan_client=replan_client,
        http_client=http_client,
    )
    initial_state: OrchestratorState = {
        "goal": plan.goal,
        "plan": plan,
        "waves": [],
        "current_wave_idx": 0,
        "statuses": {},
        "outputs": {},
        "failed_in_last_wave": [],
        "replan_count": 0,
        "max_replans": max_replans,
        "enable_replan": enable_replan,
        "scenario_id": scenario_id,
        "replan_history": [],
        "stop_reason": "",
        "mode": initial_mode,
    }
    final_state: OrchestratorState = compiled.invoke(initial_state)

    final_output = final_state["outputs"].get("draft_report") or (
        f"Orchestration ended with stop_reason={final_state['stop_reason']}; "
        f"completed={sorted(k for k, v in final_state['statuses'].items() if v == 'completed')}"
    )
    return GraphRunReport(
        goal=final_state["goal"],
        stop_reason=final_state["stop_reason"],  # type: ignore[arg-type]
        mode=final_state["mode"],
        waves=final_state["waves"],
        statuses=final_state["statuses"],
        outputs=final_state["outputs"],
        replan_count=final_state["replan_count"],
        replan_history=final_state["replan_history"],
        final_summary=final_output,
    )


def build_default_incident_runners(*, fail_primary_logs: bool = False) -> dict[str, TaskRunner]:
    """Construct async task runners for the Riyadh 503 incident RCA workflow."""

    async def fetch_logs(_ctx: dict[str, str]) -> str:
        if fail_primary_logs:
            raise RuntimeError("Primary log store unreachable (HTTP 503)")
        return "142 timeouts on payments-svc (Riyadh-Region-1)"

    async def fetch_backup_metrics(_ctx: dict[str, str]) -> str:
        return "Prometheus backup: 145 HTTP-503 spikes on payments-svc (p99=4.8s)"

    async def fetch_deploy(_ctx: dict[str, str]) -> str:
        return "rev-2026.12.01 deployed 8m before spike"

    async def check_sla_impact(ctx: dict[str, str]) -> str:
        telemetry = ctx.get("fetch_logs") or ctx.get("fetch_backup_metrics", "unknown")
        return f"SLA credit impact from ({telemetry}): 450 SAR"

    async def correlate_root_cause(ctx: dict[str, str]) -> str:
        telemetry = ctx.get("fetch_logs") or ctx.get("fetch_backup_metrics", "unknown")
        return f"Matched {ctx['fetch_deploy']} with {telemetry}"

    async def draft_report(ctx: dict[str, str]) -> str:
        return f"FINAL RCA => {ctx['correlate_root_cause']} | {ctx['check_sla_impact']}"

    return {
        "fetch_logs": fetch_logs,
        "fetch_backup_metrics": fetch_backup_metrics,
        "fetch_deploy": fetch_deploy,
        "check_sla_impact": check_sla_impact,
        "correlate_root_cause": correlate_root_cause,
        "draft_report": draft_report,
    }


def main() -> int:
    """Run deterministic offline demonstration of Kahn DAG waves, failure propagation, and LangGraph replanning."""
    print(build_runtime_mode_banner(force_offline=True))

    plan = decompose_incident_goal("Checkout 503 spike in Riyadh region")
    metrics = plan.critical_path_metrics()
    print(
        f"Critical-path estimate: serial={metrics['serial_ms']}ms | "
        f"parallel={metrics['parallel_ms']}ms | speedup={metrics['speedup']}x"
    )

    # 1. Happy path with true asyncio.gather waves
    ok_res = orchestrate_plan(plan, build_default_incident_runners(fail_primary_logs=False))
    print("Execution Waves (Kahn):", ok_res.waves, "| wave_concurrency:", ok_res.wave_concurrency)
    assert ok_res.waves[0] == ["fetch_deploy", "fetch_logs"]
    assert all(st == "completed" for st in ok_res.statuses.values())

    # 2. Failure propagation when replanning is disabled
    fail_report = run_langgraph_orchestration(
        plan,
        build_default_incident_runners(fail_primary_logs=True),
        enable_replan=False,
        force_offline=True,
    )
    print("Without replanning:", fail_report.stop_reason, fail_report.statuses)
    assert fail_report.stop_reason == "FAILED_WITH_PROPAGATION"
    assert fail_report.statuses["correlate_root_cause"] == "skipped_upstream_failed"
    assert fail_report.statuses["draft_report"] == "skipped_upstream_failed"

    # 3. Dynamic LangGraph replanning recovery via respx VCR
    with mount_recorded_replan_vcr(DEFAULT_CASSETTE_PATH):
        recovered = run_langgraph_orchestration(
            plan,
            build_default_incident_runners(fail_primary_logs=True),
            enable_replan=True,
            max_replans=1,
            scenario_id="incident_replan_backup_metrics",
            force_offline=True,
        )
    print("With LangGraph replanning:", recovered.stop_reason, "| replans:", recovered.replan_count)
    print("Recovered summary:", recovered.final_summary)
    assert recovered.stop_reason == "COMPLETED_AFTER_REPLAN"
    assert recovered.statuses["fetch_backup_metrics"] == "completed"
    assert recovered.statuses["draft_report"] == "completed"

    # 4. Cycle rejection via Kahn's algorithm
    cyclic = ExecutionPlan(
        goal="Invalid cyclic DAG",
        nodes={
            "a": TaskNode("a", "step A", depends_on=("b",)),
            "b": TaskNode("b", "step B", depends_on=("a",)),
        },
    )
    try:
        cyclic.topological_waves()
        raise AssertionError("Expected ValueError on cyclic DAG")
    except ValueError as err:
        print("Cycle rejected cleanly:", err)

    print("Station 06 checks passed: Kahn waves, asyncio.gather concurrency, failure propagation & LangGraph replanning.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
