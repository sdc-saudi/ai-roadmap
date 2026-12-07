#!/usr/bin/env python3
"""Station 01: Deterministic Workflow vs Dynamic ReAct Agent Router Comparison."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class TaskCase:
    task_id: str
    kind: str  # "structured_fixed" | "open_investigative"
    prompt: str
    required_hops: int


@dataclass(frozen=True)
class RunMetrics:
    task_id: str
    architecture: str
    success: bool
    steps: int
    latency_ms: float
    cost_usd: float
    trace: list[str] = field(default_factory=list)


def run_deterministic_workflow(task: TaskCase) -> RunMetrics:
    """Fixed single-pass structured pipeline (Classify -> Extract -> Route, 1 LLM call)."""
    trace = ["stage1:classify_intent", "stage2:extract_fields", "stage3:fixed_route"]
    # Fixed workflows excel on predictable tasks (<= 2 hops) but fail when >2 dynamic hops are needed.
    success = task.kind == "structured_fixed" and task.required_hops <= 2
    return RunMetrics(
        task_id=task.task_id,
        architecture="DeterministicWorkflow",
        success=success,
        steps=1,
        latency_ms=140.0,
        cost_usd=0.0008,
        trace=trace,
    )


def run_react_agent(task: TaskCase, max_steps: int = 5) -> RunMetrics:
    """Dynamic ReAct agent loop deciding tools iteratively up to max_steps."""
    trace: list[str] = []
    hops_done = 0
    steps = 0
    while steps < max_steps:
        steps += 1
        if hops_done < task.required_hops:
            hops_done += 1
            trace.append(f"step{steps}:think->act(tool_hop_{hops_done})->observe")
        else:
            trace.append(f"step{steps}:think->final_answer")
            break

    # Dynamic agents solve open investigative tasks but pay higher latency/cost and tiny loop risk.
    success = hops_done >= task.required_hops and steps <= max_steps
    latency_ms = round(140.0 + steps * 210.0, 1)
    cost_usd = round(0.0009 * steps, 4)
    return RunMetrics(
        task_id=task.task_id,
        architecture="ReActAgent",
        success=success,
        steps=steps,
        latency_ms=latency_ms,
        cost_usd=cost_usd,
        trace=trace,
    )


def choose_architecture(task: TaskCase) -> str:
    """Router policy: choose simplest reliable architecture first."""
    if task.kind == "structured_fixed" and task.required_hops <= 2:
        return "workflow"
    return "agent"


def summarize(results: list[RunMetrics]) -> dict[str, float]:
    total = len(results)
    successes = sum(1 for r in results if r.success)
    total_cost = sum(r.cost_usd for r in results)
    avg_latency = sum(r.latency_ms for r in results) / total
    avg_steps = sum(r.steps for r in results) / total
    cost_per_success = total_cost / successes if successes else float("inf")
    return {
        "success_rate": round(successes / total, 3),
        "avg_steps": round(avg_steps, 2),
        "avg_latency_ms": round(avg_latency, 1),
        "total_cost_usd": round(total_cost, 4),
        "cost_per_success_usd": round(cost_per_success, 4),
    }


def main() -> int:
    dataset = [
        TaskCase("T-01", "structured_fixed", "Extract invoice number and total SAR", 1),
        TaskCase("T-02", "structured_fixed", "Classify bilingual support ticket", 1),
        TaskCase("T-03", "structured_fixed", "Validate shipment ID format", 2),
        TaskCase("T-04", "structured_fixed", "Generate weekly CSV status summary", 2),
        TaskCase("T-05", "open_investigative", "Trace 503 error across logs and owner DB", 3),
        TaskCase("T-06", "open_investigative", "Investigate suspicious refund pattern", 4),
        TaskCase("T-07", "open_investigative", "Compare 3 vendor docs and flag SLA gaps", 3),
        TaskCase("T-08", "open_investigative", "Diagnose deployment regression across nodes", 4),
    ]

    wf_runs = [run_deterministic_workflow(t) for t in dataset]
    ag_runs = [run_react_agent(t) for t in dataset]
    hybrid_runs = [
        run_deterministic_workflow(t) if choose_architecture(t) == "workflow" else run_react_agent(t)
        for t in dataset
    ]

    print(f"{'Mode':<22} | {'Success':>7} | {'Steps':>5} | {'Latency':>9} | {'TotalCost':>9} | {'$/Success':>9}")
    print("-" * 76)
    for name, runs in [
        ("Always Workflow", wf_runs),
        ("Always ReAct Agent", ag_runs),
        ("Hybrid Router", hybrid_runs),
    ]:
        s = summarize(runs)
        print(
            f"{name:<22} | {s['success_rate']:>6.1%} | {s['avg_steps']:>5.2f} | "
            f"{s['avg_latency_ms']:>7.1f}ms | ${s['total_cost_usd']:>8.4f} | ${s['cost_per_success_usd']:>8.4f}"
        )

    wf_stats = summarize(wf_runs)
    ag_stats = summarize(ag_runs)
    hy_stats = summarize(hybrid_runs)

    assert wf_stats["success_rate"] == 0.5
    assert ag_stats["success_rate"] == 1.0
    assert hy_stats["success_rate"] == 1.0
    assert hy_stats["total_cost_usd"] < ag_stats["total_cost_usd"]
    assert hy_stats["avg_latency_ms"] < ag_stats["avg_latency_ms"]
    assert hy_stats["avg_steps"] < ag_stats["avg_steps"]
    print("\nStation 01 checks passed: Hybrid router keeps 100% success at lower cost & latency.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
