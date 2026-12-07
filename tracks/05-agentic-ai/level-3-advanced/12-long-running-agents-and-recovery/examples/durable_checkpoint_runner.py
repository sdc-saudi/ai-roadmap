#!/usr/bin/env python3
"""Station 12: SQLite Durable Execution Checkpoint Store with Crash & Idempotent Resume."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class StepDef:
    step_key: str
    fn: Callable[[dict[str, str]], str]


class DurableWorkflowRunner:
    """Persists step checkpoints in SQLite so crashed runs resume idempotently."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                status TEXT NOT NULL
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS step_checkpoints (
                run_id TEXT NOT NULL,
                step_key TEXT NOT NULL,
                output_json TEXT NOT NULL,
                PRIMARY KEY (run_id, step_key)
            )
            """
        )
        self.conn.commit()

    def _load_checkpoints(self, run_id: str) -> dict[str, str]:
        rows = self.conn.execute(
            "SELECT step_key, output_json FROM step_checkpoints WHERE run_id = ?",
            (run_id,),
        ).fetchall()
        return {k: json.loads(v) for k, v in rows}

    def run(
        self,
        run_id: str,
        steps: list[StepDef],
        crash_on_step: str | None = None,
    ) -> dict[str, object]:
        self.conn.execute(
            "INSERT OR IGNORE INTO runs(run_id, status) VALUES (?, 'RUNNING')",
            (run_id,),
        )
        self.conn.execute("UPDATE runs SET status = 'RUNNING' WHERE run_id = ?", (run_id,))
        self.conn.commit()

        state = self._load_checkpoints(run_id)
        executed_now: list[str] = []
        skipped_from_ckpt: list[str] = []

        for step in steps:
            if step.step_key in state:
                skipped_from_ckpt.append(step.step_key)
                continue

            if crash_on_step == step.step_key:
                self.conn.execute("UPDATE runs SET status = 'CRASHED' WHERE run_id = ?", (run_id,))
                self.conn.commit()
                raise RuntimeError(f"Simulated worker crash at step '{step.step_key}'")

            out = step.fn(state)
            state[step.step_key] = out
            executed_now.append(step.step_key)
            self.conn.execute(
                "INSERT INTO step_checkpoints(run_id, step_key, output_json) VALUES (?, ?, ?)",
                (run_id, step.step_key, json.dumps(out, ensure_ascii=False)),
            )
            self.conn.commit()

        self.conn.execute("UPDATE runs SET status = 'COMPLETED' WHERE run_id = ?", (run_id,))
        self.conn.commit()
        return {
            "run_id": run_id,
            "status": "COMPLETED",
            "executed_now": executed_now,
            "skipped_from_checkpoint": skipped_from_ckpt,
            "outputs": state,
        }


def main() -> int:
    conn = sqlite3.connect(":memory:")
    runner = DurableWorkflowRunner(conn)
    exec_counts = {"fetch_data": 0, "analyze": 0, "publish_report": 0}

    def mk(key: str, fn: Callable[[dict[str, str]], str]) -> StepDef:
        def wrapped(ctx: dict[str, str]) -> str:
            exec_counts[key] += 1
            return fn(ctx)
        return StepDef(key, wrapped)

    steps = [
        mk("fetch_data", lambda _: "420 records loaded"),
        mk("analyze", lambda ctx: f"Summary of ({ctx['fetch_data']})"),
        mk("publish_report", lambda ctx: f"Published: {ctx['analyze']}"),
    ]

    try:
        runner.run("RUN-700", steps, crash_on_step="publish_report")
    except RuntimeError as err:
        print("First attempt crashed cleanly:", err)

    resumed = runner.run("RUN-700", steps, crash_on_step=None)
    print("Resumed run:", resumed)
    print("Actual execution count per step:", exec_counts)

    assert resumed["status"] == "COMPLETED"
    assert resumed["skipped_from_checkpoint"] == ["fetch_data", "analyze"]
    assert resumed["executed_now"] == ["publish_report"]
    assert all(cnt == 1 for cnt in exec_counts.values())
    print("\nStation 12 checks passed: SQLite checkpoint recovery executed each step once.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
