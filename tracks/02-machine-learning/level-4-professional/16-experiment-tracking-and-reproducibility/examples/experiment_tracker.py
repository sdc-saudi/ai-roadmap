#!/usr/bin/env python3
"""Station 16 Example: Deterministic Experiment Tracking, Dataset Hashing (SHA-256) & JSONL Replay."""

from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
import time
from dataclasses import asdict, dataclass, field


def sha256_canonical(obj: object) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def generate_dataset(seed: int = 42, n: int = 240) -> list[dict[str, float | int]]:
    rng = random.Random(seed)
    rows: list[dict[str, float | int]] = []
    for _ in range(n):
        x1 = round(rng.gauss(0, 1), 6)
        x2 = round(rng.gauss(0, 1), 6)
        y = 1 if (1.7 * x1 - 1.2 * x2 + rng.gauss(0, 0.4)) > 0.0 else 0
        rows.append({"x1": x1, "x2": x2, "y": y})
    return rows


def train_and_eval(rows: list[dict[str, float | int]], lr: float, l2: float, epochs: int, seed: int) -> tuple[dict[str, float], list[float]]:
    rng = random.Random(seed)
    shuffled = list(rows)
    rng.shuffle(shuffled)
    cut = int(0.75 * len(shuffled))
    tr, va = shuffled[:cut], shuffled[cut:]

    w = [0.0, 0.0]
    b = 0.0
    n = len(tr)
    for _ in range(epochs):
        diffs = []
        for r in tr:
            z = max(-30.0, min(30.0, w[0] * r["x1"] + w[1] * r["x2"] + b))
            diffs.append(1.0 / (1.0 + math.exp(-z)) - int(r["y"]))
        w[0] -= lr * (sum(df * tr[i]["x1"] for i, df in enumerate(diffs)) / n + l2 * w[0])
        w[1] -= lr * (sum(df * tr[i]["x2"] for i, df in enumerate(diffs)) / n + l2 * w[1])
        b -= lr * sum(diffs) / n

    probs = [
        round(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, w[0] * r["x1"] + w[1] * r["x2"] + b)))), 8)
        for r in va
    ]
    acc = sum(1 for r, p in zip(va, probs) if (1 if p >= 0.5 else 0) == int(r["y"])) / len(va)
    brier = sum((p - int(r["y"])) ** 2 for r, p in zip(va, probs)) / len(va)
    return {"val_acc": round(acc, 4), "val_brier": round(brier, 5)}, probs


@dataclass
class RunManifest:
    run_id: str
    seed: int
    dataset_sha256: str
    config_sha256: str
    params: dict[str, float | int]
    metrics: dict[str, float]
    duration_ms: float


@dataclass
class JSONLExperimentTracker:
    jsonl_lines: list[str] = field(default_factory=list)

    def log_run(
        self,
        run_id: str,
        seed: int,
        dataset_sha: str,
        params: dict[str, float | int],
        metrics: dict[str, float],
        duration_ms: float,
    ) -> RunManifest:
        manifest = RunManifest(
            run_id=run_id,
            seed=seed,
            dataset_sha256=dataset_sha,
            config_sha256=sha256_canonical({"seed": seed, **params}),
            params=params,
            metrics=metrics,
            duration_ms=round(duration_ms, 2),
        )
        self.jsonl_lines.append(json.dumps(asdict(manifest), ensure_ascii=False))
        return manifest

    def load_runs(self) -> list[dict[str, object]]:
        return [json.loads(line) for line in self.jsonl_lines]

    def best_run(self, metric_key: str = "val_acc") -> dict[str, object]:
        runs = self.load_runs()
        return max(runs, key=lambda r: float(r["metrics"][metric_key]))


def main() -> int:
    rows = generate_dataset(seed=42, n=240)
    ds_hash = sha256_canonical(rows)
    tracker = JSONLExperimentTracker()

    configs = [
        {"lr": 0.05, "l2": 0.5, "epochs": 60},
        {"lr": 0.25, "l2": 0.01, "epochs": 180},
        {"lr": 0.15, "l2": 0.05, "epochs": 120},
    ]

    preds_by_run: dict[str, list[float]] = {}
    for idx, cfg in enumerate(configs, 1):
        t0 = time.perf_counter()
        metrics, probs = train_and_eval(rows, seed=42, **cfg)
        ms = (time.perf_counter() - t0) * 1000
        run_id = f"run-{idx:02d}"
        tracker.log_run(run_id, seed=42, dataset_sha=ds_hash, params=cfg, metrics=metrics, duration_ms=ms)
        preds_by_run[run_id] = probs

    best = tracker.best_run("val_acc")
    best_params = dict(best["params"])
    replay_metrics, replay_probs = train_and_eval(rows, seed=int(best["seed"]), **best_params)

    print(f"Dataset SHA-256 : {ds_hash}")
    print("Tracked JSONL Runs:")
    for line in tracker.jsonl_lines:
        print(" ", line)
    print("Best Run        :", best["run_id"], best["metrics"])
    print("Replay Bit-Exact:", replay_probs == preds_by_run[str(best["run_id"])])

    assert len(tracker.load_runs()) == 3
    assert replay_metrics == best["metrics"]
    assert replay_probs == preds_by_run[str(best["run_id"])]
    print("All experiment tracking and bit-exact reproducibility checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
