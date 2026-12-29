#!/usr/bin/env python3
"""Station 11: Asset-Centric Retraining DAG Orchestrator (DuckDB + Pandera + sklearn/ONNX + MLflow 3.x).

Maps directly to modern asset-centric orchestration patterns (Prefect 3 `@flow`/`@task` retries
and caching; Dagster `@asset` partition materializations and asset checks):
  1. `ingest_partition_duckdb` — partitioned tabular read from DuckDB + dataset SHA-256
  2. `validate_contract_pandera` — strict Pandera DataFrame contract with failure quarantine
  3. `train_and_export_onnx` — real scikit-learn pipeline + skl2onnx export + ONNX Runtime parity
  4. `log_and_register_challenger_mlflow` — isolated SQLite MLflow 3.x run + `@challenger` alias
  5. `evaluate_and_promote_champion` — golden F1 & parity gate promoting `@challenger` -> `@champion`
     while preserving previous `@champion` under `@rollback` (zero deprecated Stages API, zero sleeps).
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import warnings
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import duckdb
import mlflow
import numpy as np
import onnxruntime as ort
import pandas as pd
import pandera.errors
import pandera.pandas as pa
from alembic.runtime.migration import MigrationContext
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, ConfigDict, Field
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sqlalchemy import create_engine, inspect

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message=".*enable_iterative_imputer.*", category=UserWarning)
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

FEATURE_COLUMNS: tuple[str, ...] = (
    "monthly_spend",
    "support_tickets_30d",
    "tenure_months",
    "usage_ratio",
)
LABEL_COLUMN = "churned"
MODEL_NAME = "sdc-churn-retraining-model"


class VirtualClock:
    """Injectable deterministic monotonic clock (milliseconds) — avoids wall-clock sleep delays."""

    def __init__(self, initial_ms: float = 0.0) -> None:
        self._now_ms = float(initial_ms)

    def now_ms(self) -> float:
        return self._now_ms

    def advance(self, delta_ms: float) -> float:
        if delta_ms < 0:
            raise ValueError("Clock cannot move backwards")
        self._now_ms += float(delta_ms)
        return self._now_ms


class TransientOrchestrationError(RuntimeError):
    """Retryable upstream failure (e.g., temporary warehouse timeout)."""


class DataContractQuarantineError(ValueError):
    """Non-retryable contract violation that quarantines the partition."""


class RetrainingPolicy(BaseModel):
    """Criteria governing automated scheduled, volume, and drift retraining triggers."""

    model_config = ConfigDict(extra="forbid")

    max_staleness_hours: float = 24.0
    min_rows_for_staleness: int = 200
    min_new_rows: int = 1000
    psi_trigger_threshold: float = 0.25


class TriggerDecision(BaseModel):
    """Structured retraining trigger evaluation output."""

    model_config = ConfigDict(extra="forbid")

    trigger: bool
    reasons: list[str]
    blocked_by_freeze_window: bool = False


class AssetOutcome(BaseModel):
    """Telemetry recorded for a single DAG asset execution."""

    model_config = ConfigDict(extra="forbid")

    name: str
    partition_key: str
    status: str  # SUCCESS | CACHED_IDEMPOTENT | FAILED | QUARANTINED | SKIPPED
    attempts: int
    duration_ms: float
    backoff_total_ms: float
    sla_breached: bool
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class PartitionRunSummary(BaseModel):
    """End-to-end execution result for a single partition run."""

    model_config = ConfigDict(extra="forbid")

    partition_key: str
    topological_order: list[str]
    outcomes: dict[str, AssetOutcome]
    quarantined: bool
    idempotent_cache_hit: bool
    promoted_version: str | None = None
    champion_version_after: str | None = None
    rollback_version_after: str | None = None
    total_clock_ms: float


def should_trigger_retraining(
    hours_since_last_train: float,
    new_labeled_rows: int,
    psi_score: float,
    *,
    freeze_window: bool = False,
    policy: RetrainingPolicy | None = None,
) -> TriggerDecision:
    """Decide whether to trigger retraining while respecting freeze windows except emergency drift."""
    cfg = policy or RetrainingPolicy()
    emergency_drift = psi_score >= cfg.psi_trigger_threshold
    reasons: list[str] = []

    if emergency_drift:
        reasons.append("emergency_drift_psi_breach")
    if hours_since_last_train >= cfg.max_staleness_hours and new_labeled_rows >= cfg.min_rows_for_staleness:
        reasons.append("scheduled_staleness_with_minimum_samples")
    if new_labeled_rows >= cfg.min_new_rows:
        reasons.append("new_labeled_volume_threshold")

    if freeze_window and not emergency_drift:
        return TriggerDecision(
            trigger=False,
            reasons=[],
            blocked_by_freeze_window=bool(reasons),
        )
    return TriggerDecision(trigger=bool(reasons), reasons=reasons, blocked_by_freeze_window=False)


def build_feature_contract() -> pa.DataFrameSchema:
    """Strict Pandera DataFrame schema enforcing tabular bounds before model training."""
    return pa.DataFrameSchema(
        {
            "partition_key": pa.Column(str, nullable=False),
            "monthly_spend": pa.Column(float, checks=pa.Check.in_range(0.0, 50_000.0), nullable=False),
            "support_tickets_30d": pa.Column(float, checks=pa.Check.in_range(0.0, 100.0), nullable=False),
            "tenure_months": pa.Column(float, checks=pa.Check.in_range(0.0, 600.0), nullable=False),
            "usage_ratio": pa.Column(float, checks=pa.Check.in_range(0.0, 1.0), nullable=False),
            LABEL_COLUMN: pa.Column(int, checks=pa.Check.isin([0, 1]), nullable=False),
        },
        strict=True,
        coerce=False,
    )


def init_warehouse_and_ledger(duckdb_path: Path) -> None:
    """Initialize DuckDB tables for partitioned features, materialization ledger, and quarantine."""
    con = duckdb.connect(str(duckdb_path))
    try:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS raw_churn_partitions (
                partition_key VARCHAR NOT NULL,
                monthly_spend DOUBLE,
                support_tickets_30d DOUBLE,
                tenure_months DOUBLE,
                usage_ratio DOUBLE,
                churned BIGINT
            );
            CREATE TABLE IF NOT EXISTS partition_materializations (
                partition_key VARCHAR NOT NULL,
                asset_name VARCHAR NOT NULL,
                status VARCHAR NOT NULL,
                metadata_json VARCHAR NOT NULL,
                materialized_at_ms DOUBLE NOT NULL,
                PRIMARY KEY (partition_key, asset_name)
            );
            CREATE TABLE IF NOT EXISTS quarantined_partitions (
                partition_key VARCHAR PRIMARY KEY,
                failed_asset VARCHAR NOT NULL,
                reason VARCHAR NOT NULL,
                quarantined_at_ms DOUBLE NOT NULL
            );
            """
        )
    finally:
        con.close()


def _generate_partition_frame(
    partition_key: str,
    n_rows: int,
    seed: int,
    *,
    label_noise: float = 0.04,
    poison_contract: bool = False,
) -> pd.DataFrame:
    """Generate a realistic tabular churn partition (clean, noisy, or contract-poisoned)."""
    rng = np.random.default_rng(seed)
    monthly_spend = np.clip(rng.normal(240.0, 85.0, n_rows), 10.0, 1200.0)
    support_tickets = np.clip(rng.poisson(2.2, n_rows).astype(float), 0.0, 20.0)
    tenure_months = np.clip(rng.normal(22.0, 12.0, n_rows), 1.0, 120.0)
    usage_ratio = np.clip(rng.beta(3.0, 2.5, n_rows), 0.02, 0.99)

    logit = (
        0.55 * support_tickets
        - 0.06 * tenure_months
        - 3.4 * usage_ratio
        + 0.0025 * monthly_spend
        + 0.9
    )
    probs = 1.0 / (1.0 + np.exp(-logit))
    labels = (probs >= 0.5).astype(int)
    if label_noise > 0.0:
        flip_mask = rng.random(n_rows) < label_noise
        labels = np.where(flip_mask, 1 - labels, labels)

    df = pd.DataFrame(
        {
            "partition_key": [partition_key] * n_rows,
            "monthly_spend": monthly_spend.astype(float),
            "support_tickets_30d": support_tickets.astype(float),
            "tenure_months": tenure_months.astype(float),
            "usage_ratio": usage_ratio.astype(float),
            LABEL_COLUMN: labels.astype(int),
        }
    )

    if poison_contract:
        # Inject realistic upstream corruption: negative spend, NaN, and out-of-range usage_ratio
        df.loc[0, "monthly_spend"] = -450.0
        df.loc[1, "usage_ratio"] = 2.75
        df.loc[2, "tenure_months"] = np.nan
    return df


def seed_warehouse_partitions(duckdb_path: Path) -> pd.DataFrame:
    """Populate DuckDB with clean, enriched, degraded, and poisoned partitions; return golden eval set."""
    init_warehouse_and_ledger(duckdb_path)
    frames = [
        _generate_partition_frame("2026-10-01", n_rows=260, seed=101, label_noise=0.12),
        _generate_partition_frame("2026-10-02", n_rows=420, seed=202, label_noise=0.02),
        _generate_partition_frame("2026-10-03-poisoned", n_rows=180, seed=303, poison_contract=True),
        _generate_partition_frame("2026-10-04-noisy", n_rows=240, seed=404, label_noise=0.49),
    ]
    all_rows = pd.concat(frames, ignore_index=True)

    con = duckdb.connect(str(duckdb_path))
    try:
        con.register("seed_df", all_rows)
        con.execute("DELETE FROM raw_churn_partitions")
        con.execute("INSERT INTO raw_churn_partitions SELECT * FROM seed_df")
    finally:
        con.close()

    return _generate_partition_frame("golden-eval", n_rows=240, seed=999, label_noise=0.02)


def create_isolated_mlflow_client(store_dir: Path) -> tuple[MlflowClient, str, Path]:
    """Create a 100% isolated SQLite MLflow 3.x client inside store_dir (zero stray mlruns/)."""
    store_dir.mkdir(parents=True, exist_ok=True)
    db_path = (store_dir / "mlflow.db").resolve()
    artifact_root = (store_dir / "mlflow_artifacts").resolve()
    artifact_root.mkdir(parents=True, exist_ok=True)
    tracking_uri = f"sqlite:///{db_path.as_posix()}"
    client = MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)
    return client, tracking_uri, artifact_root


def inspect_mlflow_sqlite_backend(tracking_uri: str) -> dict[str, Any]:
    """Verify MLflow SQLite schema tables and Alembic migration revision via SQLAlchemy + Alembic."""
    engine = create_engine(tracking_uri)
    try:
        tables = sorted(inspect(engine).get_table_names())
        with engine.connect() as conn:
            alembic_rev = MigrationContext.configure(conn).get_current_revision()
    finally:
        engine.dispose()
    required = {"registered_models", "model_versions", "registered_model_aliases", "runs"}
    return {
        "tables": tables,
        "registry_tables_present": required.issubset(set(tables)),
        "alembic_revision": alembic_rev,
    }


def _get_alias_version(client: MlflowClient, model_name: str, alias: str) -> str | None:
    try:
        mv = client.get_model_version_by_alias(model_name, alias)
        return str(mv.version)
    except MlflowException:
        return None


@dataclass
class AssetNode:
    """Declarative DAG node matching Prefect `@task` / Dagster `@asset` semantics."""

    name: str
    deps: tuple[str, ...]
    fn: Callable[[dict[str, Any]], dict[str, Any]]
    max_retries: int = 0
    base_backoff_ms: float = 100.0
    step_cost_ms: float = 25.0
    sla_ms: float = 500.0


class AssetDAGOrchestrator:
    """Topological asset-centric DAG engine with idempotent backfills, bounded retries, and quarantine."""

    def __init__(
        self,
        nodes: list[AssetNode],
        *,
        duckdb_path: Path,
        clock: VirtualClock | None = None,
    ) -> None:
        self.nodes = {node.name: node for node in nodes}
        if len(self.nodes) != len(nodes):
            raise ValueError("Duplicate asset names are not allowed")
        self.duckdb_path = duckdb_path
        self.clock = clock or VirtualClock()
        self.order = self._topological_sort()

    def _topological_sort(self) -> list[str]:
        indegree: dict[str, int] = {name: 0 for name in self.nodes}
        children: dict[str, list[str]] = {name: [] for name in self.nodes}
        for name, node in self.nodes.items():
            for dep in node.deps:
                if dep not in self.nodes:
                    raise ValueError(f"Asset '{name}' depends on unknown asset '{dep}'")
                indegree[name] += 1
                children[dep].append(name)

        queue: deque[str] = deque(sorted(n for n, deg in indegree.items() if deg == 0))
        ordered: list[str] = []
        while queue:
            cur = queue.popleft()
            ordered.append(cur)
            for child in sorted(children[cur]):
                indegree[child] -= 1
                if indegree[child] == 0:
                    queue.append(child)

        if len(ordered) != len(self.nodes):
            raise ValueError("Cycle detected in asset DAG definition")
        return ordered

    def _load_materialized_metadata(self, partition_key: str, asset_name: str) -> dict[str, Any] | None:
        con = duckdb.connect(str(self.duckdb_path))
        try:
            row = con.execute(
                """
                SELECT metadata_json FROM partition_materializations
                WHERE partition_key = ? AND asset_name = ? AND status = 'SUCCESS'
                """,
                [partition_key, asset_name],
            ).fetchone()
            return json.loads(row[0]) if row else None
        finally:
            con.close()

    def _record_materialization(
        self, partition_key: str, asset_name: str, metadata: dict[str, Any], ts_ms: float
    ) -> None:
        serializable = {
            k: v
            for k, v in metadata.items()
            if isinstance(v, (str, int, float, bool, list, dict)) or v is None
        }
        con = duckdb.connect(str(self.duckdb_path))
        try:
            con.execute(
                """
                INSERT OR REPLACE INTO partition_materializations
                (partition_key, asset_name, status, metadata_json, materialized_at_ms)
                VALUES (?, ?, 'SUCCESS', ?, ?)
                """,
                [partition_key, asset_name, json.dumps(serializable), ts_ms],
            )
        finally:
            con.close()

    def _record_quarantine(self, partition_key: str, failed_asset: str, reason: str, ts_ms: float) -> None:
        con = duckdb.connect(str(self.duckdb_path))
        try:
            con.execute(
                """
                INSERT OR REPLACE INTO quarantined_partitions
                (partition_key, failed_asset, reason, quarantined_at_ms)
                VALUES (?, ?, ?, ?)
                """,
                [partition_key, failed_asset, reason[:500], ts_ms],
            )
        finally:
            con.close()

    def list_quarantined_partitions(self) -> list[dict[str, Any]]:
        con = duckdb.connect(str(self.duckdb_path))
        try:
            rows = con.execute(
                "SELECT partition_key, failed_asset, reason, quarantined_at_ms FROM quarantined_partitions ORDER BY partition_key"
            ).fetchall()
            return [
                {
                    "partition_key": r[0],
                    "failed_asset": r[1],
                    "reason": r[2],
                    "quarantined_at_ms": float(r[3]),
                }
                for r in rows
            ]
        finally:
            con.close()

    def run_partition(
        self,
        partition_key: str,
        context: dict[str, Any] | None = None,
        *,
        force_backfill: bool = False,
    ) -> PartitionRunSummary:
        """Execute the DAG for a partition key with idempotency, retries, SLA checks, and quarantine."""
        ctx: dict[str, Any] = dict(context or {})
        ctx["partition_key"] = partition_key
        outcomes: dict[str, AssetOutcome] = {}
        quarantined = False
        start_clock = self.clock.now_ms()

        for name in self.order:
            node = self.nodes[name]

            # Check upstream dependencies
            blocked_deps = [
                dep
                for dep in node.deps
                if outcomes[dep].status not in {"SUCCESS", "CACHED_IDEMPOTENT"}
            ]
            if blocked_deps:
                outcomes[name] = AssetOutcome(
                    name=name,
                    partition_key=partition_key,
                    status="SKIPPED",
                    attempts=0,
                    duration_ms=0.0,
                    backoff_total_ms=0.0,
                    sla_breached=False,
                    error=f"Blocked by upstream: {blocked_deps}",
                )
                continue

            # Idempotent partition backfill check
            if not force_backfill:
                cached = self._load_materialized_metadata(partition_key, name)
                if cached is not None:
                    ctx[name] = cached
                    outcomes[name] = AssetOutcome(
                        name=name,
                        partition_key=partition_key,
                        status="CACHED_IDEMPOTENT",
                        attempts=0,
                        duration_ms=0.0,
                        backoff_total_ms=0.0,
                        sla_breached=False,
                        metadata=cached,
                    )
                    continue

            attempts = 0
            backoff_total = 0.0
            asset_start_ms = self.clock.now_ms()
            last_error: str | None = None
            status = "FAILED"
            output_meta: dict[str, Any] = {}

            while attempts <= node.max_retries:
                attempts += 1
                self.clock.advance(node.step_cost_ms)
                try:
                    result = node.fn(ctx)
                    ctx[name] = result
                    output_meta = {
                        k: v
                        for k, v in result.items()
                        if isinstance(v, (str, int, float, bool, list, dict)) or v is None
                    }
                    self._record_materialization(partition_key, name, output_meta, self.clock.now_ms())
                    status = "SUCCESS"
                    last_error = None
                    break
                except DataContractQuarantineError as exc:
                    last_error = str(exc)
                    status = "QUARANTINED"
                    quarantined = True
                    self._record_quarantine(partition_key, name, last_error, self.clock.now_ms())
                    break
                except TransientOrchestrationError as exc:
                    last_error = str(exc)
                    if attempts <= node.max_retries:
                        backoff = node.base_backoff_ms * (2 ** (attempts - 1))
                        backoff_total += backoff
                        self.clock.advance(backoff)
                except Exception as exc:
                    last_error = str(exc)
                    status = "FAILED"
                    break

            elapsed_ms = round(self.clock.now_ms() - asset_start_ms, 2)
            outcomes[name] = AssetOutcome(
                name=name,
                partition_key=partition_key,
                status=status,
                attempts=attempts,
                duration_ms=elapsed_ms,
                backoff_total_ms=round(backoff_total, 2),
                sla_breached=elapsed_ms > node.sla_ms,
                error=last_error,
                metadata=output_meta,
            )

        all_cached = all(o.status == "CACHED_IDEMPOTENT" for o in outcomes.values())
        client: MlflowClient | None = ctx.get("mlflow_client")
        model_name = str(ctx.get("model_name", MODEL_NAME))
        champion_after = _get_alias_version(client, model_name, "champion") if client else None
        rollback_after = _get_alias_version(client, model_name, "rollback") if client else None
        promo_meta = outcomes.get("evaluate_and_promote_champion")
        promoted_ver = (
            str(promo_meta.metadata["promoted_version"])
            if promo_meta and promo_meta.metadata.get("promoted")
            else None
        )

        return PartitionRunSummary(
            partition_key=partition_key,
            topological_order=list(self.order),
            outcomes=outcomes,
            quarantined=quarantined,
            idempotent_cache_hit=all_cached,
            promoted_version=promoted_ver,
            champion_version_after=champion_after,
            rollback_version_after=rollback_after,
            total_clock_ms=round(self.clock.now_ms() - start_clock, 2),
        )


def build_retraining_asset_dag(
    *,
    duckdb_path: Path,
    store_dir: Path,
    mlflow_client: MlflowClient,
    artifact_root: Path,
    golden_eval_df: pd.DataFrame,
    clock: VirtualClock | None = None,
    transient_glitch_partitions: set[str] | None = None,
    min_f1_threshold: float = 0.72,
    max_parity_diff: float = 1e-5,
) -> AssetDAGOrchestrator:
    """Build the 5-asset DuckDB -> Pandera -> sklearn/ONNX -> MLflow 3.x retraining DAG."""
    glitch_targets = set(transient_glitch_partitions or set())
    glitch_fired: set[str] = set()
    schema = build_feature_contract()
    model_name = MODEL_NAME

    exp_name = "sdc-station11-retraining"
    exp = mlflow_client.get_experiment_by_name(exp_name)
    experiment_id = (
        exp.experiment_id
        if exp is not None
        else mlflow_client.create_experiment(exp_name, artifact_location=artifact_root.as_uri())
    )
    try:
        mlflow_client.get_registered_model(model_name)
    except MlflowException:
        mlflow_client.create_registered_model(model_name)

    def ingest_partition_duckdb(ctx: dict[str, Any]) -> dict[str, Any]:
        pkey = str(ctx["partition_key"])
        if pkey in glitch_targets and pkey not in glitch_fired:
            glitch_fired.add(pkey)
            raise TransientOrchestrationError(
                f"Transient DuckDB warehouse read lock on partition '{pkey}'"
            )

        con = duckdb.connect(str(duckdb_path), read_only=True)
        try:
            df = con.execute(
                """
                SELECT partition_key, monthly_spend, support_tickets_30d,
                       tenure_months, usage_ratio, churned
                FROM raw_churn_partitions
                WHERE partition_key = ?
                """,
                [pkey],
            ).df()
        finally:
            con.close()

        if df.empty:
            raise DataContractQuarantineError(f"Partition '{pkey}' returned 0 rows from DuckDB")

        csv_bytes = df.to_csv(index=False).encode("utf-8")
        dataset_sha256 = hashlib.sha256(csv_bytes).hexdigest()
        return {
            "df": df,
            "row_count": int(len(df)),
            "dataset_sha256": dataset_sha256,
        }

    def validate_contract_pandera(ctx: dict[str, Any]) -> dict[str, Any]:
        df: pd.DataFrame = ctx["ingest_partition_duckdb"]["df"]
        try:
            validated = schema.validate(df, lazy=True)
        except pandera.errors.SchemaErrors as exc:
            n_failures = int(len(exc.failure_cases))
            raise DataContractQuarantineError(
                f"Pandera data contract violated ({n_failures} failure cases)"
            ) from exc

        return {
            "validated_df": validated,
            "validated_rows": int(len(validated)),
            "contract_passed": True,
        }

    def train_and_export_onnx(ctx: dict[str, Any]) -> dict[str, Any]:
        pkey = str(ctx["partition_key"])
        train_df: pd.DataFrame = ctx["validate_contract_pandera"]["validated_df"]
        x_train = train_df[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
        y_train = train_df[LABEL_COLUMN].to_numpy(dtype=np.int64)

        x_gold = golden_eval_df[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
        y_gold = golden_eval_df[LABEL_COLUMN].to_numpy(dtype=np.int64)

        pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=500, random_state=42)),
            ]
        )
        pipeline.fit(x_train, y_train)
        sk_probs = pipeline.predict_proba(x_gold).astype(np.float32)
        sk_preds = (sk_probs[:, 1] >= 0.5).astype(np.int64)
        golden_f1 = float(f1_score(y_gold, sk_preds, zero_division=0))

        onnx_model = convert_sklearn(
            pipeline,
            initial_types=[("features", FloatTensorType([None, len(FEATURE_COLUMNS)]))],
            options={id(pipeline.named_steps["clf"]): {"zipmap": False}},
        )
        part_dir = store_dir / "exports" / pkey
        part_dir.mkdir(parents=True, exist_ok=True)
        onnx_path = part_dir / "model.onnx"
        onnx_bytes = onnx_model.SerializeToString()
        onnx_path.write_bytes(onnx_bytes)
        onnx_sha256 = hashlib.sha256(onnx_bytes).hexdigest()

        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name
        ort_outputs = session.run(None, {input_name: x_gold})
        ort_probs = np.asarray(ort_outputs[1], dtype=np.float32)
        parity_max_diff = float(np.max(np.abs(sk_probs - ort_probs)))

        sig = infer_signature(golden_eval_df[list(FEATURE_COLUMNS)], sk_probs)
        sig_path = part_dir / "model_signature.json"
        sig_path.write_text(json.dumps(sig.to_dict(), indent=2), encoding="utf-8")

        return {
            "onnx_path": str(onnx_path),
            "signature_path": str(sig_path),
            "onnx_sha256": onnx_sha256,
            "golden_f1": round(golden_f1, 4),
            "parity_max_diff": round(parity_max_diff, 8),
        }

    def log_and_register_challenger_mlflow(ctx: dict[str, Any]) -> dict[str, Any]:
        pkey = str(ctx["partition_key"])
        ingest_meta = ctx["ingest_partition_duckdb"]
        train_meta = ctx["train_and_export_onnx"]

        run = mlflow_client.create_run(
            experiment_id=experiment_id,
            tags={
                "mlflow.runName": f"retrain-{pkey}",
                "partition_key": pkey,
                "dataset_sha256": ingest_meta["dataset_sha256"],
                "onnx_sha256": train_meta["onnx_sha256"],
            },
        )
        run_id = run.info.run_id
        mlflow_client.log_param(run_id, "partition_key", pkey)
        mlflow_client.log_param(run_id, "row_count", str(ingest_meta["row_count"]))
        mlflow_client.log_metric(run_id, "golden_f1", float(train_meta["golden_f1"]))
        mlflow_client.log_metric(run_id, "parity_max_diff", float(train_meta["parity_max_diff"]))
        mlflow_client.log_artifact(run_id, train_meta["onnx_path"], artifact_path="model")
        mlflow_client.log_artifact(run_id, train_meta["signature_path"], artifact_path="model")
        mlflow_client.set_terminated(run_id, status="FINISHED")

        mv = mlflow_client.create_model_version(
            name=model_name,
            source=f"{run.info.artifact_uri}/model",
            run_id=run_id,
            tags={
                "partition_key": pkey,
                "dataset_sha256": ingest_meta["dataset_sha256"],
                "onnx_sha256": train_meta["onnx_sha256"],
                "golden_f1": str(train_meta["golden_f1"]),
                "parity_max_diff": str(train_meta["parity_max_diff"]),
            },
        )
        # Modern MLflow 3.x Alias API (replaces deprecated stage transitions)
        mlflow_client.set_registered_model_alias(model_name, "challenger", mv.version)
        return {
            "run_id": run_id,
            "challenger_version": str(mv.version),
            "golden_f1": float(train_meta["golden_f1"]),
            "parity_max_diff": float(train_meta["parity_max_diff"]),
        }

    def evaluate_and_promote_champion(ctx: dict[str, Any]) -> dict[str, Any]:
        reg_meta = ctx["log_and_register_challenger_mlflow"]
        cand_ver = str(reg_meta["challenger_version"])
        cand_f1 = float(reg_meta["golden_f1"])
        parity_diff = float(reg_meta["parity_max_diff"])

        current_champ_ver = _get_alias_version(mlflow_client, model_name, "champion")
        champ_f1: float | None = None
        if current_champ_ver is not None:
            champ_mv = mlflow_client.get_model_version(model_name, current_champ_ver)
            champ_f1 = float(champ_mv.tags.get("golden_f1", "0.0"))

        parity_ok = parity_diff <= max_parity_diff
        quality_ok = cand_f1 >= min_f1_threshold and (champ_f1 is None or cand_f1 >= champ_f1)

        if not (parity_ok and quality_ok):
            mlflow_client.set_model_version_tag(model_name, cand_ver, "gate_status", "rejected")
            return {
                "promoted": False,
                "promoted_version": None,
                "rejected_version": cand_ver,
                "challenger_f1": cand_f1,
                "champion_f1": champ_f1,
                "reason": "parity_or_f1_regression",
            }

        if current_champ_ver is not None:
            mlflow_client.set_registered_model_alias(model_name, "rollback", current_champ_ver)
        mlflow_client.set_model_version_tag(model_name, cand_ver, "gate_status", "passed")
        mlflow_client.set_registered_model_alias(model_name, "champion", cand_ver)
        return {
            "promoted": True,
            "promoted_version": cand_ver,
            "previous_champion": current_champ_ver,
            "challenger_f1": cand_f1,
            "champion_f1": champ_f1,
            "reason": "promoted_to_champion",
        }

    # Intentionally shuffled registration order to prove Kahn's topological sort resolves dependencies
    nodes = [
        AssetNode(
            "evaluate_and_promote_champion",
            ("log_and_register_challenger_mlflow",),
            evaluate_and_promote_champion,
            max_retries=0,
            step_cost_ms=20.0,
            sla_ms=200.0,
        ),
        AssetNode(
            "train_and_export_onnx",
            ("validate_contract_pandera",),
            train_and_export_onnx,
            max_retries=1,
            base_backoff_ms=50.0,
            step_cost_ms=60.0,
            sla_ms=400.0,
        ),
        AssetNode(
            "ingest_partition_duckdb",
            (),
            ingest_partition_duckdb,
            max_retries=2,
            base_backoff_ms=100.0,
            step_cost_ms=30.0,
            sla_ms=350.0,
        ),
        AssetNode(
            "log_and_register_challenger_mlflow",
            ("train_and_export_onnx", "ingest_partition_duckdb"),
            log_and_register_challenger_mlflow,
            max_retries=0,
            step_cost_ms=25.0,
            sla_ms=250.0,
        ),
        AssetNode(
            "validate_contract_pandera",
            ("ingest_partition_duckdb",),
            validate_contract_pandera,
            max_retries=0,
            step_cost_ms=15.0,
            sla_ms=150.0,
        ),
    ]
    return AssetDAGOrchestrator(nodes, duckdb_path=duckdb_path, clock=clock)


def run_end_to_end_orchestration_demo(store_dir: Path) -> dict[str, Any]:
    """Execute full multi-partition orchestration scenario inside an isolated directory."""
    duckdb_path = store_dir / "warehouse.duckdb"
    golden_eval_df = seed_warehouse_partitions(duckdb_path)
    client, tracking_uri, artifact_root = create_isolated_mlflow_client(store_dir)
    backend_info = inspect_mlflow_sqlite_backend(tracking_uri)
    clock = VirtualClock(initial_ms=1000.0)

    dag = build_retraining_asset_dag(
        duckdb_path=duckdb_path,
        store_dir=store_dir,
        mlflow_client=client,
        artifact_root=artifact_root,
        golden_eval_df=golden_eval_df,
        clock=clock,
        transient_glitch_partitions={"2026-10-01"},
    )
    base_ctx = {"mlflow_client": client, "model_name": MODEL_NAME}

    # 1. Baseline partition (experiences 1 transient glitch -> retries cleanly via VirtualClock -> promotes v1)
    run_p1 = dag.run_partition("2026-10-01", base_ctx)
    # 2. Enriched clean partition -> promotes v2 -> @champion, preserves v1 in @rollback
    run_p2 = dag.run_partition("2026-10-02", base_ctx)
    # 3. Idempotent re-run of 2026-10-02 -> 100% cache hit, 0 duplicate MLflow versions!
    run_p2_replay = dag.run_partition("2026-10-02", base_ctx)
    # 4. Poisoned partition -> quarantined by Pandera, downstream skipped, @champion untouched (v2)
    run_poisoned = dag.run_partition("2026-10-03-poisoned", base_ctx)
    # 5. High-noise partition -> passes schema but fails F1 promotion gate, @champion stays v2
    run_noisy = dag.run_partition("2026-10-04-noisy", base_ctx)

    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    return {
        "backend": backend_info,
        "client": client,
        "dag": dag,
        "duckdb_path": duckdb_path,
        "golden_eval_df": golden_eval_df,
        "model_name": MODEL_NAME,
        "runs": {
            "p1": run_p1,
            "p2": run_p2,
            "p2_replay": run_p2_replay,
            "poisoned": run_poisoned,
            "noisy": run_noisy,
        },
        "quarantined": dag.list_quarantined_partitions(),
        "total_registered_versions": len(versions),
    }


def main() -> int:
    decision = should_trigger_retraining(
        hours_since_last_train=28.0, new_labeled_rows=1250, psi_score=0.08, freeze_window=False
    )
    freeze_blocked = should_trigger_retraining(
        hours_since_last_train=28.0, new_labeled_rows=1250, psi_score=0.08, freeze_window=True
    )
    emergency_override = should_trigger_retraining(
        hours_since_last_train=2.0, new_labeled_rows=50, psi_score=0.34, freeze_window=True
    )
    assert decision.trigger is True
    assert freeze_blocked.trigger is False and freeze_blocked.blocked_by_freeze_window is True
    assert emergency_override.trigger is True

    with tempfile.TemporaryDirectory(prefix="sdc_t08_s11_") as tmp:
        res = run_end_to_end_orchestration_demo(Path(tmp))
        runs = res["runs"]
        print("Topological Order:", runs["p1"].topological_order)
        print(
            f"p1 (retry={runs['p1'].outcomes['ingest_partition_duckdb'].attempts}): "
            f"champion={runs['p1'].champion_version_after}"
        )
        print(
            f"p2: champion={runs['p2'].champion_version_after}, rollback={runs['p2'].rollback_version_after}"
        )
        print(
            f"p2_replay idempotent_hit={runs['p2_replay'].idempotent_cache_hit}, "
            f"total_versions={res['total_registered_versions']}"
        )
        print(
            f"poisoned quarantined={runs['poisoned'].quarantined}, "
            f"champion_after={runs['poisoned'].champion_version_after}"
        )
        print(
            f"noisy promoted={runs['noisy'].promoted_version}, "
            f"champion_after={runs['noisy'].champion_version_after}"
        )

        assert runs["p1"].outcomes["ingest_partition_duckdb"].attempts == 2
        assert runs["p1"].champion_version_after == "1"
        assert runs["p2"].champion_version_after == "2"
        assert runs["p2"].rollback_version_after == "1"
        assert runs["p2_replay"].idempotent_cache_hit is True
        assert runs["poisoned"].quarantined is True
        assert runs["poisoned"].champion_version_after == "2"
        assert runs["noisy"].promoted_version is None
        assert runs["noisy"].champion_version_after == "2"
        assert res["total_registered_versions"] == 3  # v1, v2, and rejected v3 (no duplicate for replay!)
        assert mlflow.__version__  # explicit version check

    print("Station 11 asset-centric retraining orchestration checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
