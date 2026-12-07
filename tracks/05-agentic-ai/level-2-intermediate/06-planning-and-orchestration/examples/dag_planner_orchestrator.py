#!/usr/bin/env python3
"""Station 06: Goal Decomposer, Dependency DAG Planner & Topological Orchestrator."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable


@dataclass(frozen=True)
class TaskNode:
    task_id: str
    description: str
    depends_on: tuple[str, ...] = ()


@dataclass
class ExecutionPlan:
    goal: str
    nodes: dict[str, TaskNode]

    def topological_waves(self) -> list[list[str]]:
        """Group DAG tasks into parallelizable execution waves; raise ValueError on cycle."""
        in_degree: dict[str, int] = {tid: 0 for tid in self.nodes}
        children: dict[str, list[str]] = {tid: [] for tid in self.nodes}
        for tid, node in self.nodes.items():
            for dep in node.depends_on:
                if dep not in self.nodes:
                    raise ValueError(f"Task '{tid}' depends on unknown task '{dep}'")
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
                for ch in children[tid]:
                    in_degree[ch] -= 1
                    if in_degree[ch] == 0:
                        next_ready.append(ch)
            queue.extend(sorted(next_ready))

        if visited != len(self.nodes):
            raise ValueError("Cyclic dependency detected in task DAG!")
        return waves


def decompose_incident_goal(goal: str, include_billing_check: bool = True) -> ExecutionPlan:
    nodes = {
        "fetch_logs": TaskNode("fetch_logs", f"Collect service logs for: {goal}"),
        "fetch_deploy": TaskNode("fetch_deploy", "Check recent deployment revisions"),
        "correlate_root_cause": TaskNode(
            "correlate_root_cause",
            "Correlate errors with deployment timeline",
            depends_on=("fetch_logs", "fetch_deploy"),
        ),
        "draft_report": TaskNode(
            "draft_report",
            "Write Arabic/English RCA summary",
            depends_on=("correlate_root_cause", "check_sla_impact") if include_billing_check else ("correlate_root_cause",),
        ),
    }
    if include_billing_check:
        nodes["check_sla_impact"] = TaskNode(
            "check_sla_impact",
            "Estimate affected SLA credits",
            depends_on=("fetch_logs",),
        )
    return ExecutionPlan(goal=goal, nodes=nodes)


@dataclass
class OrchestrationResult:
    waves: list[list[str]]
    statuses: dict[str, str]
    outputs: dict[str, str] = field(default_factory=dict)


def orchestrate_plan(
    plan: ExecutionPlan, runners: dict[str, Callable[[dict[str, str]], str]]
) -> OrchestrationResult:
    waves = plan.topological_waves()
    statuses: dict[str, str] = {}
    outputs: dict[str, str] = {}

    for wave in waves:
        for tid in wave:
            node = plan.nodes[tid]
            failed_deps = [d for d in node.depends_on if statuses.get(d) != "completed"]
            if failed_deps:
                statuses[tid] = "skipped_upstream_failed"
                outputs[tid] = f"Blocked by failed dependencies: {failed_deps}"
                continue
            try:
                dep_ctx = {d: outputs[d] for d in node.depends_on}
                outputs[tid] = runners[tid](dep_ctx)
                statuses[tid] = "completed"
            except Exception as exc:
                statuses[tid] = "failed"
                outputs[tid] = f"Error: {exc}"

    return OrchestrationResult(waves=waves, statuses=statuses, outputs=outputs)


def main() -> int:
    plan = decompose_incident_goal("Checkout 503 spike in Riyadh region")
    runners = {
        "fetch_logs": lambda ctx: "142 timeouts on payments-svc",
        "fetch_deploy": lambda ctx: "rev-2026.12.01 deployed 8m before spike",
        "check_sla_impact": lambda ctx: f"SLA impact from ({ctx['fetch_logs']}): 450 SAR",
        "correlate_root_cause": lambda ctx: f"Matched {ctx['fetch_deploy']} with {ctx['fetch_logs']}",
        "draft_report": lambda ctx: f"FINAL RCA => {ctx['correlate_root_cause']} | {ctx['check_sla_impact']}",
    }

    ok_res = orchestrate_plan(plan, runners)
    print("Execution Waves:", ok_res.waves)
    for tid, st in ok_res.statuses.items():
        print(f"  {tid:<22} -> {st}: {ok_res.outputs[tid]}")

    # Failure propagation test
    failing_runners = dict(runners)
    failing_runners["fetch_logs"] = lambda ctx: (_ for _ in ()).throw(RuntimeError("Log store unreachable"))
    fail_res = orchestrate_plan(plan, failing_runners)
    print("\nWith upstream failure:", fail_res.statuses)

    # Cycle detection test
    cyclic = ExecutionPlan(
        goal="Invalid cycle",
        nodes={
            "a": TaskNode("a", "step A", depends_on=("b",)),
            "b": TaskNode("b", "step B", depends_on=("a",)),
        },
    )
    try:
        cyclic.topological_waves()
        raise AssertionError("Cycle should raise ValueError")
    except ValueError as err:
        print("Cycle rejected cleanly:", err)

    assert ok_res.waves[0] == ["fetch_deploy", "fetch_logs"]
    assert all(v == "completed" for v in ok_res.statuses.values())
    assert fail_res.statuses["fetch_deploy"] == "completed"
    assert fail_res.statuses["correlate_root_cause"] == "skipped_upstream_failed"
    assert fail_res.statuses["draft_report"] == "skipped_upstream_failed"
    print("\nStation 06 checks passed: DAG waves, failure propagation & cycle detection verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
