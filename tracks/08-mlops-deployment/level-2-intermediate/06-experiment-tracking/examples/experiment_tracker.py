#!/usr/bin/env python3
"""Station 06 Example: SQLite-backed MLflow-style experiment tracker (runs, params, metrics, artifacts)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RunSummary:
    run_id: str
    run_name: str
    status: str
    params: dict[str, str]
    metrics: dict[str, float]
    artifact_sha256: str


class ExperimentTracker:
    """Lightweight SQLite experiment tracking store inspired by MLflow."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS experiments (
                exp_id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL
            );
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                exp_id INTEGER NOT NULL,
                run_name TEXT NOT NULL,
                status TEXT NOT NULL,
                FOREIGN KEY (exp_id) REFERENCES experiments(exp_id)
            );
            CREATE TABLE IF NOT EXISTS params (
                run_id TEXT NOT NULL,
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                PRIMARY KEY (run_id, key)
            );
            CREATE TABLE IF NOT EXISTS metrics (
                run_id TEXT NOT NULL,
                key TEXT NOT NULL,
                value REAL NOT NULL,
                PRIMARY KEY (run_id, key)
            );
            CREATE TABLE IF NOT EXISTS artifacts (
                run_id TEXT NOT NULL,
                uri TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                size_bytes INTEGER NOT NULL
            );
            """
        )

    def create_experiment(self, name: str) -> int:
        self.conn.execute("INSERT OR IGNORE INTO experiments(name) VALUES (?)", (name,))
        row = self.conn.execute("SELECT exp_id FROM experiments WHERE name = ?", (name,)).fetchone()
        return int(row["exp_id"])

    def start_run(self, exp_name: str, run_id: str, run_name: str) -> str:
        exp_id = self.create_experiment(exp_name)
        self.conn.execute(
            "INSERT INTO runs(run_id, exp_id, run_name, status) VALUES (?, ?, ?, ?)",
            (run_id, exp_id, run_name, "RUNNING"),
        )
        return run_id

    def log_params(self, run_id: str, params: dict[str, Any]) -> None:
        for k, v in params.items():
            self.conn.execute(
                "INSERT OR REPLACE INTO params(run_id, key, value) VALUES (?, ?, ?)",
                (run_id, k, str(v)),
            )

    def log_metrics(self, run_id: str, metrics: dict[str, float]) -> None:
        for k, v in metrics.items():
            self.conn.execute(
                "INSERT OR REPLACE INTO metrics(run_id, key, value) VALUES (?, ?, ?)",
                (run_id, k, float(v)),
            )

    def log_artifact(self, run_id: str, uri: str, payload: dict[str, Any]) -> str:
        raw = json.dumps(payload, sort_keys=True).encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        self.conn.execute(
            "INSERT INTO artifacts(run_id, uri, sha256, size_bytes) VALUES (?, ?, ?, ?)",
            (run_id, uri, digest, len(raw)),
        )
        return digest

    def finish_run(self, run_id: str, status: str = "FINISHED") -> None:
        self.conn.execute("UPDATE runs SET status = ? WHERE run_id = ?", (status, run_id))
        self.conn.commit()

    def list_runs(self, exp_name: str) -> list[RunSummary]:
        rows = self.conn.execute(
            """
            SELECT r.run_id, r.run_name, r.status
            FROM runs r
            JOIN experiments e ON e.exp_id = r.exp_id
            WHERE e.name = ?
            ORDER BY r.run_id
            """,
            (exp_name,),
        ).fetchall()

        summaries: list[RunSummary] = []
        for row in rows:
            rid = str(row["run_id"])
            p_rows = self.conn.execute("SELECT key, value FROM params WHERE run_id = ?", (rid,)).fetchall()
            m_rows = self.conn.execute("SELECT key, value FROM metrics WHERE run_id = ?", (rid,)).fetchall()
            art = self.conn.execute("SELECT sha256 FROM artifacts WHERE run_id = ? LIMIT 1", (rid,)).fetchone()
            summaries.append(
                RunSummary(
                    run_id=rid,
                    run_name=str(row["run_name"]),
                    status=str(row["status"]),
                    params={str(p["key"]): str(p["value"]) for p in p_rows},
                    metrics={str(m["key"]): float(m["value"]) for m in m_rows},
                    artifact_sha256=str(art["sha256"]) if art else "",
                )
            )
        return summaries

    def best_run(self, exp_name: str, metric: str, maximize: bool = True) -> RunSummary:
        order = "DESC" if maximize else "ASC"
        row = self.conn.execute(
            f"""
            SELECT r.run_id
            FROM runs r
            JOIN experiments e ON e.exp_id = r.exp_id
            JOIN metrics m ON m.run_id = r.run_id
            WHERE e.name = ? AND m.key = ? AND r.status = 'FINISHED'
            ORDER BY m.value {order}
            LIMIT 1
            """,
            (exp_name, metric),
        ).fetchone()
        if row is None:
            raise LookupError(f"No finished runs with metric {metric!r} in {exp_name!r}")
        by_id = {s.run_id: s for s in self.list_runs(exp_name)}
        return by_id[str(row["run_id"])]

    def render_comparison_table(self, exp_name: str, sort_metric: str = "f1_score") -> str:
        runs = sorted(
            self.list_runs(exp_name),
            key=lambda s: s.metrics.get(sort_metric, float("-inf")),
            reverse=True,
        )
        best_val = runs[0].metrics.get(sort_metric, 0.0) if runs else 0.0
        header = f"{'RUN_ID':<8} | {'NAME':<18} | {'MODEL':<10} | {'F1':>6} | {'P95_MS':>7} | {'DELTA_F1':>8} | {'SHA256':<10}"
        lines = [header, "-" * len(header)]
        for s in runs:
            f1 = s.metrics.get("f1_score", 0.0)
            lat = s.metrics.get("p95_latency_ms", 0.0)
            delta = f1 - best_val
            lines.append(
                f"{s.run_id:<8} | {s.run_name:<18} | {s.params.get('model', '-'):<10} | "
                f"{f1:>6.3f} | {lat:>7.1f} | {delta:>+8.3f} | {s.artifact_sha256[:10]}"
            )
        return "\n".join(lines)


def main() -> int:
    tracker = ExperimentTracker(":memory:")
    exp = "fraud-risk-v2"

    runs_spec = [
        ("run-01", "baseline-logreg", {"model": "logreg", "c": 1.0, "seed": 42}, {"f1_score": 0.812, "p95_latency_ms": 4.2}),
        ("run-02", "rf-depth-8", {"model": "rf", "max_depth": 8, "seed": 42}, {"f1_score": 0.864, "p95_latency_ms": 14.5}),
        ("run-03", "gbdt-tuned", {"model": "gbdt", "lr": 0.08, "seed": 42}, {"f1_score": 0.893, "p95_latency_ms": 9.8}),
        ("run-04", "mlp-heavy", {"model": "mlp", "layers": 4, "seed": 42}, {"f1_score": 0.888, "p95_latency_ms": 48.0}),
    ]
    for rid, rname, params, metrics in runs_spec:
        tracker.start_run(exp, rid, rname)
        tracker.log_params(rid, params)
        tracker.log_metrics(rid, metrics)
        tracker.log_artifact(rid, f"models/{rid}/weights.json", {"params": params, "metrics": metrics})
        tracker.finish_run(rid)

    print(tracker.render_comparison_table(exp))
    top_f1 = tracker.best_run(exp, "f1_score", maximize=True)
    fastest = tracker.best_run(exp, "p95_latency_ms", maximize=False)
    print(f"\nBest F1     : {top_f1.run_id} ({top_f1.run_name}) -> f1={top_f1.metrics['f1_score']}")
    print(f"Fastest Run : {fastest.run_id} ({fastest.run_name}) -> p95={fastest.metrics['p95_latency_ms']} ms")

    assert len(tracker.list_runs(exp)) == 4
    assert top_f1.run_id == "run-03"
    assert fastest.run_id == "run-01"
    assert len(top_f1.artifact_sha256) == 64
    print("\nAll SQLite experiment tracking checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
