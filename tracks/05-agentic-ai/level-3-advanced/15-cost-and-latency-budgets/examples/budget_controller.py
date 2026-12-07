#!/usr/bin/env python3
"""Station 15: Per-Run Token, Cost & Latency Budget Controller with Auto-Downgrade."""

from __future__ import annotations

from dataclasses import dataclass, field


MODEL_PRICING_PER_1K = {
    "pro": {"cost_usd": 0.012, "latency_ms": 620.0},
    "mini": {"cost_usd": 0.0015, "latency_ms": 180.0},
}


@dataclass
class RunBudget:
    max_tokens: int = 3000
    max_cost_usd: float = 0.025
    max_latency_ms: float = 2000.0
    max_steps: int = 8
    soft_downgrade_ratio: float = 0.75

    tokens_used: int = 0
    cost_used_usd: float = 0.0
    latency_used_ms: float = 0.0
    steps_used: int = 0
    current_tier: str = "pro"
    events: list[str] = field(default_factory=list)

    def can_continue(self) -> tuple[bool, str]:
        if self.steps_used >= self.max_steps:
            return False, "max_steps reached"
        if self.tokens_used >= self.max_tokens:
            return False, "max_tokens reached"
        if self.cost_used_usd >= self.max_cost_usd:
            return False, "max_cost_usd reached"
        if self.latency_used_ms >= self.max_latency_ms:
            return False, "max_latency_ms reached"
        return True, "ok"

    def choose_model_tier(self) -> str:
        ratios = [
            self.tokens_used / self.max_tokens,
            self.cost_used_usd / self.max_cost_usd,
            self.latency_used_ms / self.max_latency_ms,
        ]
        if max(ratios) >= self.soft_downgrade_ratio and self.current_tier != "mini":
            self.current_tier = "mini"
            self.events.append(f"DOWNGRADE_TO_MINI at step {self.steps_used}")
        return self.current_tier

    def record_step(self, tokens: int) -> None:
        tier = self.choose_model_tier()
        rate = MODEL_PRICING_PER_1K[tier]
        step_cost = (tokens / 1000.0) * rate["cost_usd"]
        self.steps_used += 1
        self.tokens_used += tokens
        self.cost_used_usd = round(self.cost_used_usd + step_cost, 6)
        self.latency_used_ms = round(self.latency_used_ms + rate["latency_ms"], 1)
        self.events.append(
            f"step={self.steps_used} tier={tier} tok+={tokens} total_cost=${self.cost_used_usd:.5f}"
        )


def run_budgeted_agent(required_steps: int, tokens_per_step: int, budget: RunBudget) -> dict[str, object]:
    completed_steps = 0
    stop_reason = "completed"
    for _ in range(required_steps):
        ok, reason = budget.can_continue()
        if not ok:
            stop_reason = f"graceful_budget_stop:{reason}"
            break
        budget.record_step(tokens_per_step)
        completed_steps += 1
    return {
        "status": stop_reason,
        "completed_steps": completed_steps,
        "final_tier": budget.current_tier,
        "tokens_used": budget.tokens_used,
        "cost_used_usd": budget.cost_used_usd,
        "latency_used_ms": budget.latency_used_ms,
        "events": budget.events,
    }


def main() -> int:
    # Scenario 1: Triggers downgrade to mini at 75% cost/latency and finishes within budget
    b1 = RunBudget(max_tokens=4000, max_cost_usd=0.030, max_latency_ms=2600.0, max_steps=6)
    r1 = run_budgeted_agent(required_steps=5, tokens_per_step=500, budget=b1)

    # Scenario 2: Hard cap stops runaway loop gracefully
    b2 = RunBudget(max_tokens=2000, max_cost_usd=0.025, max_latency_ms=1500.0, max_steps=10)
    r2 = run_budgeted_agent(required_steps=12, tokens_per_step=600, budget=b2)

    print("Run 1 (Downgrade + Finish):", {k: v for k, v in r1.items() if k != "events"})
    print("  Events:", r1["events"])
    print("Run 2 (Hard Cap Stop)     :", {k: v for k, v in r2.items() if k != "events"})

    assert r1["status"] == "completed" and r1["final_tier"] == "mini"
    assert any("DOWNGRADE_TO_MINI" in e for e in r1["events"])
    assert str(r2["status"]).startswith("graceful_budget_stop:")
    assert r2["completed_steps"] < 12
    print("\nStation 15 checks passed: Budget controller auto-downgraded & enforced hard caps.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
