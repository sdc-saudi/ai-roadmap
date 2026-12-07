#!/usr/bin/env python3
"""Station 05: Single-Agent ReAct Mini-Workflow with Max-Step & Loop Detector."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class StepTrace:
    step: int
    thought: str
    action: str
    action_input: dict[str, Any]
    observation: str


@dataclass(frozen=True)
class AgentOutcome:
    status: str  # "completed" | "loop_stopped" | "max_steps_reached"
    answer: str
    steps_used: int
    traces: list[StepTrace] = field(default_factory=list)


class MiniToolset:
    def __init__(self) -> None:
        self._kb = {
            "refund": "Refunds under 500 SAR are auto-approved within 24h via portal.",
            "sla": "Enterprise SLA guarantees 99.95% uptime and 15-minute SEV1 response.",
        }
        self._orders = {
            "ORD-778": {"status": "delayed", "hub": "Riyadh-Hub-2", "amount_sar": 320},
            "ORD-990": {"status": "delivered", "hub": "Jeddah-Hub-1", "amount_sar": 140},
        }

    def run(self, name: str, args: dict[str, Any]) -> str:
        handlers: dict[str, Callable[[dict[str, Any]], str]] = {
            "search_policy": lambda a: self._kb.get(a.get("topic", ""), "No matching policy found."),
            "get_order": lambda a: json.dumps(
                self._orders.get(a.get("order_id", ""), {"error": "Order not found"})
            ),
        }
        if name not in handlers:
            return f"Error: unknown tool '{name}'"
        return handlers[name](args)


class DeterministicReActAgent:
    """Think -> Act -> Observe agent with explicit step budget and repeated-call guard."""

    def __init__(self, tools: MiniToolset, max_steps: int = 5, max_repeats: int = 2) -> None:
        self.tools = tools
        self.max_steps = max_steps
        self.max_repeats = max_repeats

    def _plan_next(self, goal: str, history: list[StepTrace], force_stuck: bool = False) -> dict[str, Any]:
        if force_stuck:
            return {
                "thought": "Need order ORD-778 status again.",
                "action": "get_order",
                "arguments": {"order_id": "ORD-778"},
            }
        lower = goal.lower()
        done_tools = [t.action for t in history]
        if "ord-778" in lower and "get_order" not in done_tools:
            return {
                "thought": "Look up ORD-778 status first.",
                "action": "get_order",
                "arguments": {"order_id": "ORD-778"},
            }
        if ("refund" in lower or "استرداد" in goal) and "search_policy" not in done_tools:
            return {
                "thought": "Check refund policy threshold.",
                "action": "search_policy",
                "arguments": {"topic": "refund"},
            }
        summary = " | ".join(f"{t.action}=>{t.observation}" for t in history)
        return {
            "thought": "All required observations collected.",
            "action": "FINAL_ANSWER",
            "answer": f"Completed for '{goal}': {summary}",
        }

    def solve(self, goal: str, force_stuck: bool = False) -> AgentOutcome:
        traces: list[StepTrace] = []
        seen_signatures: dict[str, int] = {}

        for step in range(1, self.max_steps + 1):
            plan = self._plan_next(goal, traces, force_stuck=force_stuck)
            action = plan["action"]
            if action == "FINAL_ANSWER":
                return AgentOutcome("completed", plan["answer"], step - 1, traces)

            args = plan.get("arguments", {})
            sig = f"{action}:{json.dumps(args, sort_keys=True)}"
            seen_signatures[sig] = seen_signatures.get(sig, 0) + 1
            if seen_signatures[sig] > self.max_repeats:
                return AgentOutcome(
                    status="loop_stopped",
                    answer=f"Aborted: repeated tool call '{sig}' exceeded limit ({self.max_repeats}).",
                    steps_used=step - 1,
                    traces=traces,
                )

            obs = self.tools.run(action, args)
            traces.append(StepTrace(step, plan["thought"], action, args, obs))

        return AgentOutcome(
            status="max_steps_reached",
            answer="Stopped cleanly at max_steps ceiling.",
            steps_used=self.max_steps,
            traces=traces,
        )


def main() -> int:
    agent = DeterministicReActAgent(MiniToolset(), max_steps=5, max_repeats=1)

    ok_res = agent.solve("Check order ORD-778 and verify استرداد / refund eligibility")
    stuck_res = agent.solve("Check order ORD-778 forever", force_stuck=True)

    print("Normal run :", ok_res.status, "| steps:", ok_res.steps_used)
    for t in ok_res.traces:
        print(f"  Step {t.step}: {t.action}({t.action_input}) -> {t.observation}")
    print("Stuck run  :", stuck_res.status, "|", stuck_res.answer)

    assert ok_res.status == "completed" and ok_res.steps_used == 2
    assert "320" in ok_res.answer and "500 SAR" in ok_res.answer
    assert stuck_res.status == "loop_stopped" and stuck_res.steps_used == 1
    print("\nStation 05 checks passed: Single-agent ReAct loop & loop detector verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
