#!/usr/bin/env python3
"""Station 11: Supervisor + Specialist Multi-Agent Coordinator with Structured Handoffs."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class HandoffMessage:
    sender: str
    recipient: str
    task_id: str
    round_num: int
    payload: dict[str, object]


class ResearcherAgent:
    def run(self, msg: HandoffMessage) -> HandoffMessage:
        topic = str(msg.payload.get("goal", ""))
        notes = [
            f"Spec requirement extracted for: {topic}",
            "Constraint: pure Python stdlib and strict input validation",
        ]
        return HandoffMessage(
            sender="Researcher",
            recipient="Supervisor",
            task_id=msg.task_id,
            round_num=msg.round_num,
            payload={"notes": notes},
        )


class CoderAgent:
    def run(self, msg: HandoffMessage) -> HandoffMessage:
        notes = msg.payload.get("notes", [])
        feedback = str(msg.payload.get("review_feedback", ""))
        has_guard = bool(feedback and "validation" in feedback.lower())
        draft_code = (
            "def parse_amount(v):\n"
            "    if not isinstance(v, (int, float)) or v < 0: raise ValueError('bad')\n"
            "    return round(float(v), 2)"
            if has_guard
            else "def parse_amount(v): return float(v)"
        )
        return HandoffMessage(
            sender="Coder",
            recipient="Supervisor",
            task_id=msg.task_id,
            round_num=msg.round_num,
            payload={"code": draft_code, "notes_used": len(notes)},
        )


class ReviewerAgent:
    def run(self, msg: HandoffMessage) -> HandoffMessage:
        code = str(msg.payload.get("code", ""))
        if "ValueError" not in code:
            return HandoffMessage(
                sender="Reviewer",
                recipient="Supervisor",
                task_id=msg.task_id,
                round_num=msg.round_num,
                payload={"approved": False, "feedback": "Missing input validation and ValueError guard."},
            )
        return HandoffMessage(
            sender="Reviewer",
            recipient="Supervisor",
            task_id=msg.task_id,
            round_num=msg.round_num,
            payload={"approved": True, "feedback": "Validation and rounding checks passed."},
        )


@dataclass
class CoordinatorResult:
    status: str  # "approved" | "escalated_max_rounds"
    rounds_used: int
    final_code: str
    handoffs: list[HandoffMessage] = field(default_factory=list)


class SupervisorCoordinator:
    """Routes structured handoffs between Researcher, Coder, and Reviewer with bounded rounds."""

    def __init__(self, max_rounds: int = 3) -> None:
        self.max_rounds = max_rounds
        self.researcher = ResearcherAgent()
        self.coder = CoderAgent()
        self.reviewer = ReviewerAgent()

    def execute(self, task_id: str, goal: str, always_reject: bool = False) -> CoordinatorResult:
        handoffs: list[HandoffMessage] = []

        res_in = HandoffMessage("Supervisor", "Researcher", task_id, 1, {"goal": goal})
        res_out = self.researcher.run(res_in)
        handoffs.extend([res_in, res_out])

        feedback = ""
        final_code = ""
        for rnd in range(1, self.max_rounds + 1):
            coder_in = HandoffMessage(
                "Supervisor",
                "Coder",
                task_id,
                rnd,
                {"notes": res_out.payload["notes"], "review_feedback": "" if always_reject else feedback},
            )
            coder_out = self.coder.run(coder_in)
            final_code = str(coder_out.payload["code"])

            rev_in = HandoffMessage("Supervisor", "Reviewer", task_id, rnd, {"code": final_code})
            rev_out = self.reviewer.run(rev_in)
            handoffs.extend([coder_in, coder_out, rev_in, rev_out])

            if rev_out.payload["approved"]:
                return CoordinatorResult("approved", rnd, final_code, handoffs)
            feedback = str(rev_out.payload["feedback"])

        return CoordinatorResult("escalated_max_rounds", self.max_rounds, final_code, handoffs)


def main() -> int:
    sup = SupervisorCoordinator(max_rounds=3)
    res_ok = sup.execute("TASK-11", "Build safe SAR amount parser")
    res_esc = sup.execute("TASK-12", "Build parser without fixes", always_reject=True)

    print(f"Run 1: status={res_ok.status} | rounds={res_ok.rounds_used} | handoffs={len(res_ok.handoffs)}")
    for h in res_ok.handoffs:
        print(f"  [R{h.round_num}] {h.sender} -> {h.recipient}: keys={sorted(h.payload)}")
    print(f"Run 2: status={res_esc.status} | rounds={res_esc.rounds_used}")

    assert res_ok.status == "approved" and res_ok.rounds_used == 2
    assert "ValueError" in res_ok.final_code
    ns: dict[str, object] = {}
    exec(res_ok.final_code, {}, ns)
    parse_fn = ns["parse_amount"]
    assert callable(parse_fn) and parse_fn(12.345) == 12.35
    try:
        parse_fn(-1)
        raise AssertionError("Expected ValueError for negative input")
    except ValueError:
        pass
    assert res_esc.status == "escalated_max_rounds" and res_esc.rounds_used == 3
    print("\nStation 11 checks passed: Supervisor + Specialists handoffs & bounded revisions verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
