#!/usr/bin/env python3
"""Station 11 Example: Airflow/Prefect-Style Retraining DAG Orchestrator."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable


@dataclass(frozen=True)
class RetrainingPolicy:
    """Criteria governing automated model retraining triggers."""

    max_staleness_hours: int = 24
    min_new_rows: int = 1000


def should_trigger_retraining(
    hours_since_last_train: float,
    new_labeled_rows: int,
    drift_detected: bool,
    policy: RetrainingPolicy = RetrainingPolicy(),
) -> dict[str, object]:
    """Decide whether to fire a retraining pipeline run and explain why."""
    reasons: list[str] = []
    if drift_detected:
        reasons.append("drift_detected")
    if hours_since_last_train >= policy.max_staleness_hours and new_labeled_rows >= 200:
        reasons.append("scheduled_staleness_with_minimum_samples")
    if new_labeled_rows >= policy.min_new_rows:
        reasons.append("new_data_volume_threshold")
    return {"trigger": bool(reasons), "reasons": reasons}


@dataclass
class TaskSpec:
    """Single executable node inside a retraining DAG."""

    name: str
    deps: tuple[str, ...]
    fn: Callable[[dict[str, object]], object]
    max_retries: int = 1
    sla_ms: float = 500.0


@dataclass
class TaskOutcome:
    """Execution telemetry recorded for a DAG task."""

    name: str
    status: str
    attempts: int
    duration_ms: float
    sla_breached: bool
    output: object = None
    error: str | None = None


class DAGOrchestrator:
    """Topological DAG runner supporting retries, SLA checks, and cascade skipping."""

    def __init__(self, tasks: list[TaskSpec]) -> None:
        self.tasks = {task.name: task for task in tasks}
        if len(self.tasks) != len(tasks):
            raise ValueError("Duplicate task names are not allowed")
        self.order = self._topological_sort()

    def _topological_sort(self) -> list[str]:
        indegree: dict[str, int] = {name: 0 for name in self.tasks}
        children: dict[str, list[str]] = {name: [] for name in self.tasks}
        for name, spec in self.tasks.items():
            for dep in spec.deps:
                if dep not in self.tasks:
                    raise ValueError(f"Task '{name}' depends on unknown task '{dep}'")
                indegree[name] += 1
                children[dep].append(name)

        queue: deque[str] = deque(sorted(n for n, deg in indegree.items() if deg == 0))
        ordered: list[str] = []
        while queue:
            current = queue.popleft()
            ordered.append(current)
            for child in sorted(children[current]):
                indegree[child] -= 1
                if indegree[child] == 0:
                    queue.append(child)

        if len(ordered) != len(self.tasks):
            raise ValueError("Cycle detected in DAG definition")
        return ordered

    def run(self, initial_context: dict[str, object] | None = None) -> dict[str, TaskOutcome]:
        """Execute all tasks in topological order while tracking retries and SLAs."""
        ctx: dict[str, object] = dict(initial_context or {})
        outcomes: dict[str, TaskOutcome] = {}
        clock_ms = 0.0

        for name in self.order:
            spec = self.tasks[name]
            failed_deps = [
                dep for dep in spec.deps if outcomes[dep].status != "SUCCESS"
            ]
            if failed_deps:
                outcomes[name] = TaskOutcome(
                    name=name,
                    status="SKIPPED",
                    attempts=0,
                    duration_ms=0.0,
                    sla_breached=False,
                    error=f"Blocked by upstream: {failed_deps}",
                )
                continue

            attempts = 0
            last_error: str | None = None
            task_ms = 0.0
            output: object = None
            succeeded = False

            while attempts <= spec.max_retries:
                attempts += 1
                try:
                    output = spec.fn(ctx)
                    # Deterministic synthetic duration per attempt for reproducible SLA testing
                    task_ms = round(45.0 * attempts, 2)
                    clock_ms += task_ms
                    ctx[name] = output
                    succeeded = True
                    break
                except RuntimeError as exc:
                    last_error = str(exc)
                    task_ms += 30.0

            status = "SUCCESS" if succeeded else "FAILED"
            outcomes[name] = TaskOutcome(
                name=name,
                status=status,
                attempts=attempts,
                duration_ms=round(task_ms, 2),
                sla_breached=task_ms > spec.sla_ms,
                output=output,
                error=None if succeeded else last_error,
            )
        return outcomes


def build_retraining_dag(simulate_transient_glitch: bool = True) -> DAGOrchestrator:
    """Build a 5-stage production ML retraining DAG."""
    state = {"extract_calls": 0}

    def extract_features(ctx: dict[str, object]) -> dict[str, object]:
        state["extract_calls"] += 1
        if simulate_transient_glitch and state["extract_calls"] == 1:
            raise RuntimeError("Transient warehouse connection timeout")
        return {"rows": int(ctx.get("new_labeled_rows", 1250)), "null_rate": 0.002}

    def validate_schema(ctx: dict[str, object]) -> dict[str, object]:
        extracted = ctx["extract_features"]
        assert isinstance(extracted, dict)
        if float(extracted["null_rate"]) > 0.05:
            raise RuntimeError("Schema null rate exceeded 5%")
        return {"schema_ok": True, "rows": extracted["rows"]}

    def train_candidate(ctx: dict[str, object]) -> dict[str, object]:
        rows = int(ctx["validate_schema"]["rows"])  # type: ignore[index]
        f1 = round(0.84 + min(0.08, rows / 25000.0), 4)
        return {"model_id": "churn-v3.2", "candidate_f1": f1}

    def evaluate_gate(ctx: dict[str, object]) -> dict[str, object]:
        cand = ctx["train_candidate"]
        assert isinstance(cand, dict)
        prod_f1 = float(ctx.get("prod_f1", 0.85))
        promoted = float(cand["candidate_f1"]) >= prod_f1
        return {"promoted": promoted, "delta_f1": round(float(cand["candidate_f1"]) - prod_f1, 4)}

    def register_model(ctx: dict[str, object]) -> dict[str, object]:
        gate = ctx["evaluate_gate"]
        assert isinstance(gate, dict)
        stage = "Production" if gate["promoted"] else "Staging"
        return {"registry_stage": stage, "model_id": ctx["train_candidate"]["model_id"]}  # type: ignore[index]

    return DAGOrchestrator(
        [
            TaskSpec("register_model", ("evaluate_gate",), register_model, max_retries=0, sla_ms=200.0),
            TaskSpec("train_candidate", ("validate_schema",), train_candidate, max_retries=1, sla_ms=300.0),
            TaskSpec("extract_features", (), extract_features, max_retries=2, sla_ms=250.0),
            TaskSpec("evaluate_gate", ("train_candidate",), evaluate_gate, max_retries=0, sla_ms=150.0),
            TaskSpec("validate_schema", ("extract_features",), validate_schema, max_retries=0, sla_ms=150.0),
        ]
    )


def main() -> int:
    decision = should_trigger_retraining(hours_since_last_train=26.0, new_labeled_rows=1250, drift_detected=False)
    print("Trigger Decision:", decision)
    assert decision["trigger"] is True

    dag = build_retraining_dag(simulate_transient_glitch=True)
    print("Topological Order:", dag.order)
    outcomes = dag.run({"new_labeled_rows": 1250, "prod_f1": 0.85})
    for name in dag.order:
        out = outcomes[name]
        print(f"  - {name}: status={out.status} attempts={out.attempts} sla_breached={out.sla_breached}")

    assert outcomes["extract_features"].attempts == 2
    assert outcomes["extract_features"].status == "SUCCESS"
    assert outcomes["register_model"].output == {"registry_stage": "Production", "model_id": "churn-v3.2"}

    # Verify cycle protection
    try:
        DAGOrchestrator([
            TaskSpec("a", ("b",), lambda _: 1),
            TaskSpec("b", ("a",), lambda _: 2),
        ])
        raise AssertionError("Expected cycle detection ValueError")
    except ValueError as exc:
        print("Cycle Detection Verified:", exc)

    print("Station 11 orchestration checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
