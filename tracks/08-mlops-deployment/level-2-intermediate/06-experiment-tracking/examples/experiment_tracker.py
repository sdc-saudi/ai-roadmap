#!/usr/bin/env python3
"""Station 06: Production ML Experiment Tracking with MLflow (SQLite + SQLAlchemy + Alembic) & ONNX Artifacts.

Demonstrates real end-to-end experiment tracking without polluting the workspace with stray `mlruns/`:
1. Isolated local SQLite tracking backend (`sqlite:///{work_dir}/mlflow.db`) and isolated artifact store
   (`{work_dir}/artifacts`), verified via `sqlalchemy.inspect` and `alembic.runtime.migration.MigrationContext`.
2. Real iterative `scikit-learn` `SGDClassifier(loss="log_loss")` sweep over regularization hyperparameters
   using `partial_fit` across epochs.
3. Full MLflow logging per run:
   - Hyperparameters (`alpha`, `penalty`, `epochs`, `seed`, `model_family`)
   - Step-wise epoch learning curves (`train_loss`, `val_loss`, `val_f1` with `step=epoch`)
   - Provenance tags (`git_sha`, `dataset_sha256`, `uv_lock_sha256`)
   - Safe non-pickle artifacts: `confusion_matrix.json`, `model_signature.json` (`mlflow.models.infer_signature`),
     and parity-verified `model.onnx` (`skl2onnx` + `onnxruntime`, `atol=1e-5`).
4. Programmatic run-comparison queries (`client.search_runs(..., order_by=["metrics.val_f1 DESC"])`)
   selecting the best candidate run and rendering a reproducible leaderboard table.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import warnings
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
import numpy as np
import onnxruntime as ort
import pandas as pd
from alembic.runtime.migration import MigrationContext
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, ConfigDict, Field
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import confusion_matrix, f1_score, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sqlalchemy import create_engine, inspect

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message=".*enable_iterative_imputer.*", category=UserWarning)
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

FEATURE_NAMES: tuple[str, ...] = (
    "debt_ratio",
    "late_payments",
    "income_norm",
    "credit_utilization",
)
NUM_FEATURES = len(FEATURE_NAMES)


class ExperimentRunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_name: str
    alpha: float = Field(..., gt=0.0)
    penalty: str = "l2"
    epochs: int = Field(default=12, ge=2, le=100)
    seed: int = 42


class ProvenanceTags(BaseModel):
    model_config = ConfigDict(extra="forbid")

    git_sha: str
    dataset_sha256: str
    uv_lock_sha256: str


class TrackedRunSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    run_name: str
    status: str
    params: dict[str, str]
    metrics: dict[str, float]
    tags: dict[str, str]
    artifact_paths: list[str]
    onnx_parity_max_diff: float


class BackendSchemaReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tracking_uri: str
    tables: list[str]
    required_tables_present: bool
    alembic_revision: str | None


def sha256_bytes(payload: bytes) -> str:
    """Compute SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(payload).hexdigest()


def generate_churn_risk_split(
    n_samples: int = 640, seed: int = 42
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray, str]:
    """Generate a deterministic train/validation split and its canonical dataset SHA-256."""
    rng = np.random.default_rng(seed)
    x_raw = np.column_stack(
        [
            rng.uniform(0.05, 1.30, size=n_samples),
            rng.integers(0, 10, size=n_samples).astype(np.float64),
            rng.normal(0.0, 1.0, size=n_samples),
            rng.uniform(0.05, 0.98, size=n_samples),
        ]
    ).astype(np.float32)

    logits = (
        2.5 * x_raw[:, 0]
        + 0.48 * x_raw[:, 1]
        - 1.10 * x_raw[:, 2]
        + 1.75 * x_raw[:, 3]
        - 4.0
        + rng.normal(0.0, 0.45, size=n_samples)
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    y_all = (probs >= 0.5).astype(np.int64)

    df = pd.DataFrame(x_raw, columns=list(FEATURE_NAMES))
    canonical_payload = df.round(5).to_csv(index=False).encode("utf-8") + y_all.tobytes()
    dataset_hash = sha256_bytes(canonical_payload)

    split_idx = int(n_samples * 0.75)
    return (
        df.iloc[:split_idx].reset_index(drop=True),
        y_all[:split_idx],
        df.iloc[split_idx:].reset_index(drop=True),
        y_all[split_idx:],
        dataset_hash,
    )


def create_isolated_mlflow_store(
    work_dir: Path | str,
    experiment_name: str = "credit-risk-sgd-sweep",
) -> tuple[MlflowClient, str, str, Path]:
    """Initialize an isolated SQLite MLflow tracking URI + artifact directory inside `work_dir`."""
    root = Path(work_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    db_path = root / "mlflow.db"
    artifact_dir = root / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)

    tracking_uri = f"sqlite:///{db_path.as_posix()}"
    client = MlflowClient(tracking_uri=tracking_uri)
    existing = client.get_experiment_by_name(experiment_name)
    if existing is None:
        exp_id = client.create_experiment(
            name=experiment_name,
            artifact_location=artifact_dir.as_uri(),
        )
    else:
        exp_id = existing.experiment_id
    return client, tracking_uri, exp_id, artifact_dir


def inspect_sqlite_tracking_backend(tracking_uri: str) -> BackendSchemaReport:
    """Inspect MLflow's SQLite schema using SQLAlchemy and read the active Alembic revision."""
    engine = create_engine(tracking_uri)
    try:
        tables = sorted(inspect(engine).get_table_names())
        with engine.connect() as conn:
            alembic_rev = MigrationContext.configure(conn).get_current_revision()
    finally:
        engine.dispose()

    required = {"experiments", "runs", "params", "metrics", "tags", "alembic_version"}
    return BackendSchemaReport(
        tracking_uri=tracking_uri,
        tables=tables,
        required_tables_present=required.issubset(set(tables)),
        alembic_revision=alembic_rev,
    )


def _export_and_verify_onnx(
    pipeline: Pipeline,
    x_val: pd.DataFrame,
    out_path: Path,
    *,
    graph_name: str,
    atol: float = 1e-5,
) -> float:
    """Export fitted StandardScaler+SGDClassifier pipeline to ONNX and verify ORT parity."""
    clf = pipeline.named_steps["classifier"]
    x_f32 = x_val.to_numpy(dtype=np.float32)
    onnx_model = convert_sklearn(
        pipeline,
        name=graph_name,
        initial_types=[("float_input", FloatTensorType([None, NUM_FEATURES]))],
        target_opset=17,
        options={id(clf): {"zipmap": False}},
    )
    out_path.write_bytes(onnx_model.SerializeToString())

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(out_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )
    _, ort_probs = session.run(None, {"float_input": x_f32})
    sk_probs = pipeline.predict_proba(x_f32).astype(np.float32)
    max_diff = float(np.max(np.abs(sk_probs - np.asarray(ort_probs, dtype=np.float32))))
    if max_diff > atol:
        raise RuntimeError(f"ONNX parity exceeded atol={atol}: max_diff={max_diff:.2e}")
    return max_diff


def run_tracked_training_experiment(
    client: MlflowClient,
    experiment_id: str,
    config: ExperimentRunConfig,
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
    provenance: ProvenanceTags,
    staging_dir: Path,
) -> TrackedRunSummary:
    """Execute one iterative SGD training run and log params, epoch curves, tags, ONNX, and signature."""
    run = client.create_run(
        experiment_id=experiment_id,
        tags={
            "mlflow.runName": config.run_name,
            "git_sha": provenance.git_sha,
            "dataset_sha256": provenance.dataset_sha256,
            "uv_lock_sha256": provenance.uv_lock_sha256,
            "mlflow.version": mlflow.__version__,
        },
    )
    run_id = run.info.run_id

    try:
        client.log_param(run_id, "model_family", "sgd_logistic")
        client.log_param(run_id, "alpha", str(config.alpha))
        client.log_param(run_id, "penalty", config.penalty)
        client.log_param(run_id, "epochs", str(config.epochs))
        client.log_param(run_id, "seed", str(config.seed))

        x_train_np = x_train.to_numpy(dtype=np.float32)
        x_val_np = x_val.to_numpy(dtype=np.float32)
        scaler = StandardScaler().fit(x_train_np)
        x_train_scaled = scaler.transform(x_train_np)
        x_val_scaled = scaler.transform(x_val_np)

        clf = SGDClassifier(
            loss="log_loss",
            penalty=config.penalty,
            alpha=config.alpha,
            learning_rate="optimal",
            random_state=config.seed,
        )
        rng = np.random.default_rng(config.seed)
        classes = np.array([0, 1], dtype=np.int64)

        final_val_loss = 0.0
        final_val_f1 = 0.0
        for epoch in range(1, config.epochs + 1):
            order = rng.permutation(len(x_train_scaled))
            clf.partial_fit(x_train_scaled[order], y_train[order], classes=classes)

            train_probs = np.clip(clf.predict_proba(x_train_scaled), 1e-6, 1.0 - 1e-6)
            val_probs = np.clip(clf.predict_proba(x_val_scaled), 1e-6, 1.0 - 1e-6)
            val_preds = (val_probs[:, 1] >= 0.5).astype(np.int64)

            tr_loss = float(log_loss(y_train, train_probs, labels=[0, 1]))
            vl_loss = float(log_loss(y_val, val_probs, labels=[0, 1]))
            vl_f1 = float(f1_score(y_val, val_preds, zero_division=0))

            client.log_metric(run_id, "train_loss", round(tr_loss, 6), step=epoch)
            client.log_metric(run_id, "val_loss", round(vl_loss, 6), step=epoch)
            client.log_metric(run_id, "val_f1", round(vl_f1, 6), step=epoch)
            final_val_loss = vl_loss
            final_val_f1 = vl_f1

        pipeline = Pipeline([("scaler", scaler), ("classifier", clf)])

        run_stage = staging_dir / run_id
        run_stage.mkdir(parents=True, exist_ok=True)

        # 1. ONNX model artifact (safe non-pickle format) + numerical parity check
        onnx_path = run_stage / "model.onnx"
        max_parity_diff = _export_and_verify_onnx(
            pipeline, x_val, onnx_path, graph_name=f"sgd_{config.run_name}"
        )
        client.log_metric(run_id, "onnx_parity_max_diff", max_parity_diff)
        client.log_artifact(run_id, str(onnx_path), artifact_path="model")

        # 2. Confusion matrix JSON artifact
        final_preds = pipeline.predict(x_val_np)
        cm = confusion_matrix(y_val, final_preds, labels=[0, 1])
        cm_payload = {
            "labels": [0, 1],
            "matrix": cm.tolist(),
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
            "final_val_f1": round(final_val_f1, 6),
            "final_val_loss": round(final_val_loss, 6),
        }
        cm_path = run_stage / "confusion_matrix.json"
        cm_path.write_text(json.dumps(cm_payload, indent=2) + "\n", encoding="utf-8")
        client.log_artifact(run_id, str(cm_path), artifact_path="evaluation")

        # 3. MLflow Model Signature JSON artifact via mlflow.models.infer_signature
        sample_in = x_val.iloc[:8]
        sample_out = pipeline.predict_proba(sample_in.to_numpy(dtype=np.float32)).astype(np.float32)
        sig = infer_signature(sample_in, sample_out)
        sig_path = run_stage / "model_signature.json"
        sig_path.write_text(json.dumps(sig.to_dict(), indent=2) + "\n", encoding="utf-8")
        client.log_artifact(run_id, str(sig_path), artifact_path="metadata")

        client.set_terminated(run_id, status="FINISHED")
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise

    finished = client.get_run(run_id)
    artifact_paths: list[str] = []
    for folder in ("model", "evaluation", "metadata"):
        for item in client.list_artifacts(run_id, path=folder):
            artifact_paths.append(item.path)

    return TrackedRunSummary(
        run_id=run_id,
        run_name=config.run_name,
        status=finished.info.status,
        params=dict(finished.data.params),
        metrics=dict(finished.data.metrics),
        tags={k: v for k, v in finished.data.tags.items() if not k.startswith("mlflow.")},
        artifact_paths=sorted(artifact_paths),
        onnx_parity_max_diff=max_parity_diff,
    )


def run_hyperparameter_sweep(
    work_dir: Path | str,
    *,
    experiment_name: str = "credit-risk-sgd-sweep",
    configs: list[ExperimentRunConfig] | None = None,
) -> tuple[MlflowClient, str, str, list[TrackedRunSummary]]:
    """Run a multi-run hyperparameter sweep inside an isolated SQLite MLflow store."""
    root = Path(work_dir).resolve()
    client, tracking_uri, exp_id, _ = create_isolated_mlflow_store(root, experiment_name=experiment_name)
    x_train, y_train, x_val, y_val, dataset_sha = generate_churn_risk_split(n_samples=640, seed=42)

    provenance = ProvenanceTags(
        git_sha="9f2c8d1a4b6e",
        dataset_sha256=dataset_sha,
        uv_lock_sha256=sha256_bytes(b"sdc-track08-station06-uv-lock-v1"),
    )
    sweep_configs = configs or [
        ExperimentRunConfig(run_name="sgd-l2-alpha-1e-4", alpha=1e-4, penalty="l2", epochs=12, seed=42),
        ExperimentRunConfig(run_name="sgd-l2-alpha-1e-3", alpha=1e-3, penalty="l2", epochs=12, seed=42),
        ExperimentRunConfig(run_name="sgd-l2-alpha-1e-2", alpha=1e-2, penalty="l2", epochs=12, seed=42),
        ExperimentRunConfig(run_name="sgd-elastic-1e-2", alpha=1e-2, penalty="elasticnet", epochs=12, seed=42),
        ExperimentRunConfig(run_name="sgd-l2-overreg-5e-1", alpha=5e-1, penalty="l2", epochs=12, seed=42),
    ]

    staging_dir = root / "staging"
    summaries = [
        run_tracked_training_experiment(
            client=client,
            experiment_id=exp_id,
            config=cfg,
            x_train=x_train,
            y_train=y_train,
            x_val=x_val,
            y_val=y_val,
            provenance=provenance,
            staging_dir=staging_dir,
        )
        for cfg in sweep_configs
    ]
    return client, tracking_uri, exp_id, summaries


def select_best_candidate_run(
    client: MlflowClient,
    experiment_id: str,
    *,
    max_val_loss: float | None = None,
) -> dict[str, Any]:
    """Query MLflow programmatically via `client.search_runs` ordered by `metrics.val_f1 DESC`."""
    filter_parts = ["attributes.status = 'FINISHED'"]
    if max_val_loss is not None:
        filter_parts.append(f"metrics.val_loss <= {max_val_loss}")
    filter_string = " AND ".join(filter_parts)

    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=filter_string,
        order_by=["metrics.val_f1 DESC", "metrics.val_loss ASC"],
    )
    if not runs:
        raise LookupError(f"No finished MLflow runs matched filter: {filter_string!r}")

    best = runs[0]
    return {
        "run_id": best.info.run_id,
        "run_name": best.data.tags.get("mlflow.runName", ""),
        "val_f1": float(best.data.metrics["val_f1"]),
        "val_loss": float(best.data.metrics["val_loss"]),
        "alpha": best.data.params.get("alpha"),
        "penalty": best.data.params.get("penalty"),
        "git_sha": best.data.tags.get("git_sha"),
        "dataset_sha256": best.data.tags.get("dataset_sha256"),
        "total_matched_runs": len(runs),
    }


def render_leaderboard_table(client: MlflowClient, experiment_id: str) -> str:
    """Render a clean tabular comparison of all runs sorted by `metrics.val_f1 DESC`."""
    runs = client.search_runs(
        experiment_ids=[experiment_id],
        order_by=["metrics.val_f1 DESC", "metrics.val_loss ASC"],
    )
    best_f1 = float(runs[0].data.metrics.get("val_f1", 0.0)) if runs else 0.0
    header = (
        f"{'RUN_NAME':<22} | {'PENALTY':<10} | {'ALPHA':>7} | "
        f"{'VAL_F1':>7} | {'VAL_LOSS':>8} | {'DELTA_F1':>8} | {'GIT_SHA':<10}"
    )
    lines = [header, "-" * len(header)]
    for r in runs:
        f1 = float(r.data.metrics.get("val_f1", 0.0))
        loss = float(r.data.metrics.get("val_loss", 0.0))
        lines.append(
            f"{r.data.tags.get('mlflow.runName', ''):<22} | "
            f"{r.data.params.get('penalty', '-'):<10} | "
            f"{r.data.params.get('alpha', '-'):>7} | "
            f"{f1:>7.4f} | {loss:>8.4f} | {f1 - best_f1:>+8.4f} | "
            f"{r.data.tags.get('git_sha', '')[:10]:<10}"
        )
    return "\n".join(lines)


def main() -> int:
    """Run an isolated SQLite MLflow sweep, verify SQLAlchemy/Alembic schema, and select the best run."""
    with tempfile.TemporaryDirectory(prefix="sdc_t08_s06_") as tmp:
        work_dir = Path(tmp)
        client, tracking_uri, exp_id, summaries = run_hyperparameter_sweep(work_dir)
        schema_report = inspect_sqlite_tracking_backend(tracking_uri)
        best = select_best_candidate_run(client, exp_id)
        val_loss_history = client.get_metric_history(best["run_id"], "val_loss")

        print(render_leaderboard_table(client, exp_id))
        print(f"\nSQLite Backend  : tables_ok={schema_report.required_tables_present} | alembic_rev={schema_report.alembic_revision}")
        print(f"Best Candidate  : {best['run_name']} (val_f1={best['val_f1']:.4f}, val_loss={best['val_loss']:.4f}, alpha={best['alpha']})")
        print(f"Epoch History   : {len(val_loss_history)} logged steps (step 1={val_loss_history[0].value:.4f} -> step {val_loss_history[-1].step}={val_loss_history[-1].value:.4f})")
        print(f"Logged Artifacts: {summaries[0].artifact_paths}")

        assert schema_report.required_tables_present is True
        assert schema_report.alembic_revision is not None
        assert len(summaries) == 5
        assert len(val_loss_history) == 12
        assert best["val_f1"] >= 0.80
    print("\nAll Station 06 MLflow SQLite experiment tracking checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
