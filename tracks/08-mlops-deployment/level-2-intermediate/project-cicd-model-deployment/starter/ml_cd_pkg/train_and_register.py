"""Train scikit-learn -> ONNX and register @challenger in isolated SQLite MLflow 3.x Registry."""

from __future__ import annotations

import hashlib
import inspect as py_inspect
import json
import os
import warnings
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
import numpy as np
import onnxruntime as ort
import pandas as pd
from alembic.runtime.migration import MigrationContext
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sqlalchemy import create_engine, inspect

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message=".*enable_iterative_imputer.*", category=UserWarning)
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

from .contracts import FEATURE_NAMES, validate_training_frame
from .schemas import ArtifactProvenance


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def create_isolated_mlflow_client(store_dir: Path) -> tuple[MlflowClient, str, Path]:
    """Create a fully isolated SQLite MLflow tracking & registry client inside store_dir."""
    store_dir.mkdir(parents=True, exist_ok=True)
    db_path = (store_dir / "mlflow.db").resolve()
    artifacts_dir = (store_dir / "artifacts").resolve()
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    tracking_uri = f"sqlite:///{db_path.as_posix()}"
    client = MlflowClient(tracking_uri=tracking_uri)
    return client, tracking_uri, artifacts_dir


def inspect_mlflow_sqlite_backend(tracking_uri: str) -> dict[str, Any]:
    """Verify MLflow SQLite schema tables and Alembic migration revision via SQLAlchemy."""
    engine = create_engine(tracking_uri)
    try:
        tables = sorted(inspect(engine).get_table_names())
        with engine.connect() as conn:
            rev = MigrationContext.configure(conn).get_current_revision()
    finally:
        engine.dispose()
    required = {"experiments", "runs", "registered_models", "model_versions", "registered_model_aliases"}
    return {
        "tracking_uri": tracking_uri,
        "alembic_revision": rev,
        "registry_tables_present": required.issubset(set(tables)),
        "table_count": len(tables),
    }


def _extract_ort_positive_probs(sess: ort.InferenceSession, x_f32: np.ndarray) -> np.ndarray:
    input_name = sess.get_inputs()[0].name
    outputs = sess.run(None, {input_name: x_f32})
    probs_out = outputs[1]
    if isinstance(probs_out, list):
        return np.asarray([float(row[1]) for row in probs_out], dtype=np.float64)
    arr = np.asarray(probs_out, dtype=np.float64)
    return arr[:, 1]


def train_export_and_register_challenger(
    client: MlflowClient,
    artifacts_dir: Path,
    model_name: str,
    train_df: pd.DataFrame,
    golden_df: pd.DataFrame,
    *,
    git_sha: str,
    c_reg: float = 1.0,
    seed: int = 42,
    alias: str = "challenger",
    experiment_name: str = "credit-risk-cd",
) -> ArtifactProvenance:
    """Train Pipeline, export ONNX, verify sklearn/ORT parity, and register with MLflow alias."""
    train_clean = validate_training_frame(train_df)
    golden_clean = validate_training_frame(golden_df)

    x_train = train_clean[list(FEATURE_NAMES)].to_numpy(dtype=np.float32)
    y_train = train_clean["default_risk"].to_numpy(dtype=np.int64)
    x_gold = golden_clean[list(FEATURE_NAMES)].to_numpy(dtype=np.float32)
    y_gold = golden_clean["default_risk"].to_numpy(dtype=np.int64)

    lr_kwargs: dict[str, Any] = {"random_state": seed, "max_iter": 300}
    if "alpha" in py_inspect.signature(LogisticRegression).parameters:
        lr_kwargs["alpha"] = 1.0 / c_reg
    else:
        lr_kwargs["C"] = c_reg

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(**lr_kwargs)),
        ]
    )
    pipe.fit(x_train, y_train)

    sk_probs = pipe.predict_proba(x_gold)[:, 1]
    val_f1 = float(f1_score(y_gold, (sk_probs >= 0.5).astype(int)))

    # Export to ONNX and verify strict parity against sklearn
    initial_type = [("features", FloatTensorType([None, len(FEATURE_NAMES)]))]
    onnx_model = convert_sklearn(
        pipe,
        initial_types=initial_type,
        options={id(pipe.named_steps["clf"]): {"zipmap": False}},
    )
    onnx_bytes = onnx_model.SerializeToString()
    onnx_sha = sha256_bytes(onnx_bytes)
    dataset_sha = sha256_bytes(train_clean.to_csv(index=False).encode("utf-8"))

    # Inference signature via mlflow.models.infer_signature
    sig = infer_signature(golden_clean[list(FEATURE_NAMES)], sk_probs)
    sig_dict = sig.to_dict()
    sig_inputs = [col["name"] for col in json.loads(sig_dict["inputs"])]

    # Run parity check via ONNX Runtime
    sess = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    ort_probs = _extract_ort_positive_probs(sess, x_gold)
    parity_max_diff = float(np.max(np.abs(sk_probs - ort_probs)))
    if parity_max_diff > 1e-5:
        raise RuntimeError(f"ONNX parity check failed: max_diff={parity_max_diff:.2e}")

    # Ensure experiment & registered model exist
    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        exp_id = client.create_experiment(
            experiment_name, artifact_location=(artifacts_dir / "mlruns").as_uri()
        )
    else:
        exp_id = exp.experiment_id

    run = client.create_run(
        experiment_id=exp_id,
        tags={"git_sha": git_sha, "dataset_sha256": dataset_sha, "onnx_sha256": onnx_sha},
    )
    run_id = run.info.run_id

    run_bundle_dir = artifacts_dir / "bundles" / run_id
    run_bundle_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = run_bundle_dir / "model.onnx"
    onnx_path.write_bytes(onnx_bytes)
    sig_path = run_bundle_dir / "model_signature.json"
    sig_path.write_text(json.dumps(sig_dict, indent=2), encoding="utf-8")

    client.log_param(run_id, "c_reg", str(c_reg))
    client.log_param(run_id, "seed", str(seed))
    client.log_metric(run_id, "val_f1", val_f1)
    client.log_metric(run_id, "parity_max_diff", parity_max_diff)
    client.log_artifact(run_id, str(onnx_path), artifact_path="model")
    client.log_artifact(run_id, str(sig_path), artifact_path="model")
    client.set_terminated(run_id, status="FINISHED")

    try:
        client.get_registered_model(model_name)
    except MlflowException:
        client.create_registered_model(model_name)

    mv = client.create_model_version(
        name=model_name,
        source=str(onnx_path.resolve()),
        run_id=run_id,
        tags={
            "git_sha": git_sha,
            "dataset_sha256": dataset_sha,
            "onnx_sha256": onnx_sha,
            "signature_inputs": json.dumps(sig_inputs),
            "val_f1": f"{val_f1:.6f}",
            "gate_status": "pending",
        },
    )
    client.set_registered_model_alias(model_name, alias, mv.version)

    # Touch mlflow top-level version attribute so mlflow-skinny is genuinely used cleanly
    _ = mlflow.__version__

    return ArtifactProvenance(
        model_name=model_name,
        version=str(mv.version),
        alias=alias,
        run_id=run_id,
        git_sha=git_sha,
        dataset_sha256=dataset_sha,
        onnx_sha256=onnx_sha,
        onnx_path=str(onnx_path.resolve()),
        signature_inputs=sig_inputs,
        val_f1=round(val_f1, 6),
        parity_max_diff=parity_max_diff,
    )
