#!/usr/bin/env python3
"""Starter Kit — Level 3 Capstone: Multi-Agent Workflow with Tracing, Checkpoints & Tests."""

from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SpanEvent:
    trace_id: str
    span_id: str
    parent_span_id: str | None
    agent: str
    duration_ms: float
    tokens: int


class MultiAgentTracedSystem:
    """Supervisor + Researcher + Reviewer workflow with SQLite checkpoints, trace spans & budget."""

    def __init__(self, max_tokens: int = 2500) -> None:
        self._live_key = os.getenv("OPENAI_API_KEY")  # Optional live LLM hook
        self.max_tokens = max_tokens
        self.conn = sqlite3.connect(":memory:")
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS ckpt (run_id TEXT, step_key TEXT, val TEXT, PRIMARY KEY(run_id, step_key))"
        )

    def _get_ckpt(self, run_id: str) -> dict[str, Any]:
        rows = self.conn.execute("SELECT step_key, val FROM ckpt WHERE run_id=?", (run_id,)).fetchall()
        return {k: json.loads(v) for k, v in rows}

    def _save_ckpt(self, run_id: str, step_key: str, val: Any) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO ckpt VALUES (?, ?, ?)",
            (run_id, step_key, json.dumps(val, ensure_ascii=False)),
        )
        self.conn.commit()

    def run(self, run_id: str, task: str, crash_after_research: bool = False) -> dict[str, Any]:
        trace_id = f"tr-{run_id}"
        spans: list[SpanEvent] = []
        root_id = "sp-001"
        spans.append(SpanEvent(trace_id, root_id, None, "Supervisor", 12.0, 40))

        state = self._get_ckpt(run_id)
        tokens_used = 40
        seq = 1

        def add_span(agent: str, dur: float, toks: int) -> None:
            nonlocal seq, tokens_used
            seq += 1
            tokens_used += toks
            spans.append(SpanEvent(trace_id, f"sp-{seq:03d}", root_id, agent, dur, toks))

        if "research" not in state:
            if tokens_used + 420 > self.max_tokens:
                return {"status": "budget_stopped", "spans": spans, "tokens": tokens_used}
            research = {"facts": [f"Root cause analysis for: {task}", "Safe mitigation verified"]}
            self._save_ckpt(run_id, "research", research)
            state["research"] = research
            add_span("Researcher", 180.0, 420)
        else:
            add_span("Researcher(resumed_ckpt)", 2.0, 0)

        if crash_after_research:
            raise RuntimeError("Simulated crash before Writer/Reviewer")

        if "draft" not in state:
            if tokens_used + 500 > self.max_tokens:
                return {"status": "budget_stopped", "spans": spans, "tokens": tokens_used}
            draft = {"report": " | ".join(state["research"]["facts"])}
            self._save_ckpt(run_id, "draft", draft)
            state["draft"] = draft
            add_span("Writer", 210.0, 500)

        if "review" not in state:
            review = {"approved": "Root cause" in state["draft"]["report"]}
            self._save_ckpt(run_id, "review", review)
            state["review"] = review
            add_span("Reviewer", 110.0, 180)

        return {
            "status": "completed" if state["review"]["approved"] else "rejected",
            "run_id": run_id,
            "trace_id": trace_id,
            "tokens_used": tokens_used,
            "spans": spans,
            "final_report": state["draft"]["report"],
        }


def run_capstone_tests() -> None:
    sys_ok = MultiAgentTracedSystem(max_tokens=2500)
    res1 = sys_ok.run("JOB-1", "Investigate Redis latency spike")
    assert res1["status"] == "completed"
    assert len(res1["spans"]) == 4
    assert all(sp.parent_span_id == "sp-001" for sp in res1["spans"][1:])

    # Crash & resume test
    sys_rec = MultiAgentTracedSystem(max_tokens=2500)
    try:
        sys_rec.run("JOB-2", "Check TLS cert expiry", crash_after_research=True)
        raise AssertionError("Should have crashed")
    except RuntimeError:
        pass
    res2 = sys_rec.run("JOB-2", "Check TLS cert expiry", crash_after_research=False)
    assert res2["status"] == "completed"
    assert res2["spans"][1].agent == "Researcher(resumed_ckpt)"

    # Budget stop test
    sys_tight = MultiAgentTracedSystem(max_tokens=300)
    res3 = sys_tight.run("JOB-3", "Heavy audit task")
    assert res3["status"] == "budget_stopped"


def main() -> int:
    run_capstone_tests()
    sample = MultiAgentTracedSystem().run("DEMO-1", "Diagnose API 503 spike")
    print(f"Trace {sample['trace_id']} | status={sample['status']} | tokens={sample['tokens_used']}")
    for sp in sample["spans"]:
        print(f"  {sp.span_id} (parent={sp.parent_span_id}) {sp.agent}: {sp.duration_ms}ms, {sp.tokens} tok")
    print("\nLevel 3 Capstone starter & scenario tests passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
