#!/usr/bin/env python3
"""Station 09: MLflow 3.x Model Registry Aliases & Automated Promotion/Rollback Pipeline.

Replaces deprecated MLflow Registry Stages (`Staging`/`Production`/`Archived` — deprecated in
MLflow 2.9+ and removed from modern workflows) with production MLflow 3.x Aliases (`@champion`,
`@challenger`, `@rollback`), enforced Model Signatures (`infer_signature`), immutable provenance
tags, and an automated multi-step promotion & instant alias-rollback pipeline over isolated SQLite:

  train_export_onnx
    -> register_challenger (@challenger + immutable tags)
    -> signature_and_skew_parity_gate (signature schema + sklearn/ONNX parity + golden F1 vs @champion)
    -> promote_to_champion_saving_rollback (@champion -> @rollback, @challenger -> @champion)
    -> instant_alias_rollback (@rollback -> @champion on production error spike)
"""

from __future__ import annotations

import hashlib
import inspect as py_inspect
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
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, ConfigDict
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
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
REQUIRED_PROVENANCE_TAGS: tuple[str, ...] = ("git_sha", "dataset_sha256", "onnx_sha256")


class RegistryBackendReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tracking_uri: str
    tables: list[str]
    registry_tables_present: bool
    alembic_revision: str | None


class TrainedOnnxArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    run_name: str
    artifact_uri: str
    onnx_sha256: str
    dataset_sha256: str
    git_sha: str
    val_f1: float
    signature_inputs: list[str]


class GateValidationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_name: str
    version: str
    passed: bool
    signature_valid: bool
    tags_valid: bool
    parity_max_diff: float
    challenger_f1: float
    champion_f1: float | None
    detail: str


class PromotionReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_name: str
    promoted_version: str
    previous_champion_version: str | None
    rollback_alias_version: str | None
    approved_by: str
    ticket_id: str


class RollbackReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_name: str
    triggered: bool
    observed_error_rate: float
    max_error_rate: float
    from_version: str
    to_version: str
    incident_id: str


def sha256_bytes(data: bytes) -> str:
    """Compute SHA-256 hex digest."""
    return hashlib.sha256(data).hexdigest()


def generate_registry_dataset(
    n_samples: int = 640, seed: int = 42
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray, str]:
    """Generate deterministic train/golden validation splits and dataset SHA-256."""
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
        - 1.12 * x_raw[:, 2]
        + 1.75 * x_raw[:, 3]
        - 4.0
        + rng.normal(0.0, 0.42, size=n_samples)
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    y_all = (probs >= 0.5).astype(np.int64)

    df = pd.DataFrame(x_raw, columns=list(FEATURE_NAMES))
    dataset_sha = sha256_bytes(df.round(5).to_csv(index=False).encode("utf-8") + y_all.tobytes())
    split_idx = int(n_samples * 0.75)
    return (
        df.iloc[:split_idx].reset_index(drop=True),
        y_all[:split_idx],
        df.iloc[split_idx:].reset_index(drop=True),
        y_all[split_idx:],
        dataset_sha,
    )


def create_isolated_registry_client(
    work_dir: Path | str,
    experiment_name: str = "credit-risk-registry-pipeline",
) -> tuple[MlflowClient, str, str, Path]:
    """Create an isolated SQLite MLflow client for Tracking + Model Registry inside `work_dir`."""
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


def inspect_registry_backend(tracking_uri: str) -> RegistryBackendReport:
    """Verify MLflow Model Registry SQLite tables via SQLAlchemy and Alembic revision."""
    engine = create_engine(tracking_uri)
    try:
        tables = sorted(inspect(engine).get_table_names())
        with engine.connect() as conn:
            alembic_rev = MigrationContext.configure(conn).get_current_revision()
    finally:
        engine.dispose()

    required = {
        "registered_models",
        "model_versions",
        "registered_model_aliases",
        "model_version_tags",
        "alembic_version",
    }
    return RegistryBackendReport(
        tracking_uri=tracking_uri,
        tables=tables,
        registry_tables_present=required.issubset(set(tables)),
        alembic_revision=alembic_rev,
    )


def _create_ort_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def _build_logistic_regression(alpha: float) -> LogisticRegression:
    """Create LogisticRegression compatible with both scikit-learn >=1.10 (`alpha`) and 1.6-1.9 (`C`)."""
    if "alpha" in py_inspect.signature(LogisticRegression.__init__).parameters:
        return LogisticRegression(alpha=alpha, max_iter=300, random_state=42)
    return LogisticRegression(C=1.0 / alpha, max_iter=300, random_state=42)


def train_export_onnx(
    client: MlflowClient,
    experiment_id: str,
    *,
    run_name: str,
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
    dataset_sha256: str,
    git_sha: str,
    staging_dir: Path,
    c_reg: float = 1.0,
    degrade_labels: bool = False,
) -> tuple[TrainedOnnxArtifact, Pipeline]:
    """Step 1: Train sklearn pipeline, export to ONNX, infer MLflow Model Signature, and log run."""
    y_fit = y_train.copy()
    if degrade_labels:
        rng = np.random.default_rng(777)
        flip = rng.random(len(y_fit)) < 0.35
        y_fit[flip] = 1 - y_fit[flip]

    clf = _build_logistic_regression(alpha=1.0 / c_reg)
    pipeline = Pipeline([("scaler", StandardScaler()), ("classifier", clf)])
    x_train_np = x_train.to_numpy(dtype=np.float32)
    x_val_np = x_val.to_numpy(dtype=np.float32)
    pipeline.fit(x_train_np, y_fit)

    val_preds = pipeline.predict(x_val_np)
    val_f1 = float(f1_score(y_val, val_preds, zero_division=0))

    run = client.create_run(
        experiment_id=experiment_id,
        tags={
            "mlflow.runName": run_name,
            "git_sha": git_sha,
            "dataset_sha256": dataset_sha256,
            "mlflow.version": mlflow.__version__,
        },
    )
    run_id = run.info.run_id
    try:
        client.log_param(run_id, "c_reg", str(c_reg))
        client.log_param(run_id, "degrade_labels", str(degrade_labels))
        client.log_metric(run_id, "val_f1", round(val_f1, 6))

        run_stage = staging_dir / run_id
        run_stage.mkdir(parents=True, exist_ok=True)

        onnx_model = convert_sklearn(
            pipeline,
            name=f"registry_{run_name}",
            initial_types=[("float_input", FloatTensorType([None, NUM_FEATURES]))],
            target_opset=17,
            options={id(clf): {"zipmap": False}},
        )
        onnx_bytes = onnx_model.SerializeToString()
        onnx_sha = sha256_bytes(onnx_bytes)
        onnx_path = run_stage / "model.onnx"
        onnx_path.write_bytes(onnx_bytes)
        client.log_artifact(run_id, str(onnx_path), artifact_path="model")

        sample_in = x_val.iloc[:8]
        sample_out = pipeline.predict_proba(sample_in.to_numpy(dtype=np.float32)).astype(np.float32)
        sig = infer_signature(sample_in, sample_out)
        sig_dict = sig.to_dict()
        sig_path = run_stage / "model_signature.json"
        sig_path.write_text(json.dumps(sig_dict, indent=2) + "\n", encoding="utf-8")
        client.log_artifact(run_id, str(sig_path), artifact_path="metadata")

        client.set_terminated(run_id, status="FINISHED")
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise

    finished = client.get_run(run_id)
    artifact_uri = f"{finished.info.artifact_uri}/model"
    sig_inputs = [col["name"] for col in json.loads(sig_dict["inputs"])]
    artifact = TrainedOnnxArtifact(
        run_id=run_id,
        run_name=run_name,
        artifact_uri=artifact_uri,
        onnx_sha256=onnx_sha,
        dataset_sha256=dataset_sha256,
        git_sha=git_sha,
        val_f1=round(val_f1, 6),
        signature_inputs=sig_inputs,
    )
    return artifact, pipeline


def register_challenger(
    client: MlflowClient,
    model_name: str,
    artifact: TrainedOnnxArtifact,
) -> str:
    """Step 2: Register an immutable model version with provenance tags and bind `@challenger` alias."""
    try:
        client.get_registered_model(model_name)
    except MlflowException:
        client.create_registered_model(
            name=model_name,
            description="Credit risk ONNX model governed via MLflow 3.x aliases (@champion/@challenger/@rollback).",
        )

    mv = client.create_model_version(
        name=model_name,
        source=artifact.artifact_uri,
        run_id=artifact.run_id,
        tags={
            "git_sha": artifact.git_sha,
            "dataset_sha256": artifact.dataset_sha256,
            "onnx_sha256": artifact.onnx_sha256,
            "val_f1": f"{artifact.val_f1:.6f}",
            "gate_status": "pending",
        },
    )
    client.set_registered_model_alias(model_name, "challenger", mv.version)
    return str(mv.version)


def _get_version_by_alias_or_none(client: MlflowClient, model_name: str, alias: str) -> Any | None:
    try:
        return client.get_model_version_by_alias(model_name, alias)
    except MlflowException:
        return None


def signature_and_skew_parity_gate(
    client: MlflowClient,
    model_name: str,
    x_golden: pd.DataFrame,
    y_golden: np.ndarray,
    reference_pipeline: Pipeline,
    download_dir: Path,
    *,
    max_parity_diff: float = 1e-5,
    max_f1_drop: float = 0.01,
    min_abs_f1: float = 0.80,
) -> GateValidationReport:
    """Step 3: Validate `@challenger` provenance tags, MLflow signature, ONNX skew parity & golden F1."""
    challenger_mv = client.get_model_version_by_alias(model_name, "challenger")
    version = str(challenger_mv.version)
    tags = dict(challenger_mv.tags or {})
    tags_valid = all(bool(tags.get(k, "").strip()) for k in REQUIRED_PROVENANCE_TAGS)

    dl_root = download_dir / f"v{version}"
    dl_root.mkdir(parents=True, exist_ok=True)
    onnx_local = Path(
        client.download_artifacts(challenger_mv.run_id, "model/model.onnx", dst_path=str(dl_root))
    )
    sig_local = Path(
        client.download_artifacts(challenger_mv.run_id, "metadata/model_signature.json", dst_path=str(dl_root))
    )

    # Verify artifact hash matches immutable onnx_sha256 tag
    actual_onnx_sha = sha256_bytes(onnx_local.read_bytes())
    if actual_onnx_sha != tags.get("onnx_sha256"):
        tags_valid = False

    # Validate MLflow Model Signature against golden feature schema
    sig_payload = json.loads(sig_local.read_text(encoding="utf-8"))
    sig_inputs = json.loads(sig_payload.get("inputs", "[]"))
    sig_col_names = [item.get("name") for item in sig_inputs]
    signature_valid = sig_col_names == list(x_golden.columns) and bool(sig_payload.get("outputs"))

    # Train-vs-serving skew & ONNX Runtime parity check
    x_f32 = x_golden.to_numpy(dtype=np.float32)
    session = _create_ort_session(onnx_local)
    _, ort_probs = session.run(None, {"float_input": x_f32})
    ort_probs_arr = np.asarray(ort_probs, dtype=np.float32)
    sk_probs = reference_pipeline.predict_proba(x_f32).astype(np.float32)
    parity_max_diff = float(np.max(np.abs(sk_probs - ort_probs_arr)))

    challenger_preds = (ort_probs_arr[:, 1] >= 0.5).astype(np.int64)
    challenger_f1 = float(f1_score(y_golden, challenger_preds, zero_division=0))

    # Compare against current @champion if already deployed
    champion_mv = _get_version_by_alias_or_none(client, model_name, "champion")
    champion_f1: float | None = None
    if champion_mv is not None:
        champ_dl = download_dir / f"champ_v{champion_mv.version}"
        champ_dl.mkdir(parents=True, exist_ok=True)
        champ_onnx = Path(
            client.download_artifacts(champion_mv.run_id, "model/model.onnx", dst_path=str(champ_dl))
        )
        champ_sess = _create_ort_session(champ_onnx)
        _, champ_probs = champ_sess.run(None, {"float_input": x_f32})
        champ_preds = (np.asarray(champ_probs)[:, 1] >= 0.5).astype(np.int64)
        champion_f1 = float(f1_score(y_golden, champ_preds, zero_division=0))

    reasons: list[str] = []
    if not tags_valid:
        reasons.append("missing or mismatched provenance tags (git_sha/dataset_sha256/onnx_sha256)")
    if not signature_valid:
        reasons.append(f"signature columns {sig_col_names} != expected {list(x_golden.columns)}")
    if parity_max_diff > max_parity_diff:
        reasons.append(f"sklearn/ONNX skew parity {parity_max_diff:.2e} > {max_parity_diff:.2e}")
    if challenger_f1 < min_abs_f1:
        reasons.append(f"challenger F1={challenger_f1:.4f} < absolute floor {min_abs_f1:.4f}")
    if champion_f1 is not None and challenger_f1 < (champion_f1 - max_f1_drop):
        reasons.append(
            f"challenger F1={challenger_f1:.4f} regressed below @champion F1={champion_f1:.4f} - {max_f1_drop:.4f}"
        )

    passed = not reasons
    client.set_model_version_tag(model_name, version, "gate_status", "passed" if passed else "rejected")
    client.set_model_version_tag(model_name, version, "parity_max_diff", f"{parity_max_diff:.8f}")
    client.set_model_version_tag(model_name, version, "golden_f1", f"{challenger_f1:.6f}")

    detail = (
        f"v{version} passed signature, provenance, parity ({parity_max_diff:.2e}), and golden F1={challenger_f1:.4f}"
        if passed
        else "; ".join(reasons)
    )
    return GateValidationReport(
        model_name=model_name,
        version=version,
        passed=passed,
        signature_valid=signature_valid,
        tags_valid=tags_valid,
        parity_max_diff=parity_max_diff,
        challenger_f1=round(challenger_f1, 6),
        champion_f1=round(champion_f1, 6) if champion_f1 is not None else None,
        detail=detail,
    )


def promote_to_champion_saving_rollback(
    client: MlflowClient,
    model_name: str,
    *,
    approved_by: str,
    ticket_id: str,
) -> PromotionReport:
    """Step 4: Save current `@champion` as `@rollback` and atomically promote `@challenger` to `@champion`."""
    if not approved_by.strip() or not ticket_id.strip():
        raise PermissionError("Promotion requires non-empty approved_by and ticket_id metadata.")

    challenger_mv = client.get_model_version_by_alias(model_name, "challenger")
    gate_status = (challenger_mv.tags or {}).get("gate_status")
    if gate_status != "passed":
        raise PermissionError(
            f"Cannot promote {model_name} v{challenger_mv.version}: gate_status={gate_status!r} (expected 'passed')."
        )

    prev_champ = _get_version_by_alias_or_none(client, model_name, "champion")
    prev_version: str | None = None
    if prev_champ is not None and str(prev_champ.version) != str(challenger_mv.version):
        prev_version = str(prev_champ.version)
        client.set_registered_model_alias(model_name, "rollback", prev_version)

    promoted_version = str(challenger_mv.version)
    client.set_registered_model_alias(model_name, "champion", promoted_version)
    client.set_model_version_tag(model_name, promoted_version, "approved_by", approved_by)
    client.set_model_version_tag(model_name, promoted_version, "ticket_id", ticket_id)

    rollback_mv = _get_version_by_alias_or_none(client, model_name, "rollback")
    return PromotionReport(
        model_name=model_name,
        promoted_version=promoted_version,
        previous_champion_version=prev_version,
        rollback_alias_version=str(rollback_mv.version) if rollback_mv is not None else None,
        approved_by=approved_by,
        ticket_id=ticket_id,
    )


def instant_alias_rollback(
    client: MlflowClient,
    model_name: str,
    *,
    observed_error_rate: float,
    max_error_rate: float = 0.03,
    incident_id: str = "INC-AUTO-RB-01",
) -> RollbackReport:
    """Step 5: Instantly repoint `@champion` back to `@rollback` when production error rate breaches SLO."""
    champ_mv = client.get_model_version_by_alias(model_name, "champion")
    from_ver = str(champ_mv.version)

    if observed_error_rate <= max_error_rate:
        return RollbackReport(
            model_name=model_name,
            triggered=False,
            observed_error_rate=observed_error_rate,
            max_error_rate=max_error_rate,
            from_version=from_ver,
            to_version=from_ver,
            incident_id=incident_id,
        )

    rollback_mv = _get_version_by_alias_or_none(client, model_name, "rollback")
    if rollback_mv is None:
        raise RuntimeError(f"No @rollback alias configured for model {model_name!r}.")

    to_ver = str(rollback_mv.version)
    client.set_registered_model_alias(model_name, "champion", to_ver)
    client.set_model_version_tag(model_name, from_ver, "incident_status", "rolled_back")
    client.set_model_version_tag(model_name, from_ver, "incident_id", incident_id)

    return RollbackReport(
        model_name=model_name,
        triggered=True,
        observed_error_rate=observed_error_rate,
        max_error_rate=max_error_rate,
        from_version=from_ver,
        to_version=to_ver,
        incident_id=incident_id,
    )


def run_automated_registry_pipeline(
    work_dir: Path | str,
    *,
    model_name: str = "credit-risk-onnx",
) -> dict[str, Any]:
    """Execute full end-to-end automated registry pipeline: v1 promote, v2 promote, v3 block, rollback."""
    root = Path(work_dir).resolve()
    client, tracking_uri, exp_id, _ = create_isolated_registry_client(root)
    backend_report = inspect_registry_backend(tracking_uri)
    x_train, y_train, x_val, y_val, dataset_sha = generate_registry_dataset(n_samples=640, seed=42)
    staging_dir = root / "staging"
    download_dir = root / "downloads"

    # 1. Train, register, gate, and promote v1 -> @champion
    art_v1, pipe_v1 = train_export_onnx(
        client,
        exp_id,
        run_name="v1-baseline-lr",
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        dataset_sha256=dataset_sha,
        git_sha="1111aaaa2222",
        staging_dir=staging_dir,
        c_reg=0.8,
    )
    v1_ver = register_challenger(client, model_name, art_v1)
    gate_v1 = signature_and_skew_parity_gate(client, model_name, x_val, y_val, pipe_v1, download_dir)
    promo_v1 = promote_to_champion_saving_rollback(
        client, model_name, approved_by="mlops-release-bot", ticket_id="CHG-201"
    )

    # 2. Train, register, gate, and promote v2 -> @champion (saving v1 as @rollback)
    art_v2, pipe_v2 = train_export_onnx(
        client,
        exp_id,
        run_name="v2-tuned-lr",
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        dataset_sha256=dataset_sha,
        git_sha="3333bbbb4444",
        staging_dir=staging_dir,
        c_reg=1.6,
    )
    v2_ver = register_challenger(client, model_name, art_v2)
    gate_v2 = signature_and_skew_parity_gate(client, model_name, x_val, y_val, pipe_v2, download_dir)
    promo_v2 = promote_to_champion_saving_rollback(
        client, model_name, approved_by="mlops-release-bot", ticket_id="CHG-202"
    )

    # 3. Train degraded v3 -> blocked at gate, leaving @champion=v2 intact
    art_v3, pipe_v3 = train_export_onnx(
        client,
        exp_id,
        run_name="v3-degraded-lr",
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        dataset_sha256=dataset_sha,
        git_sha="5555cccc6666",
        staging_dir=staging_dir,
        c_reg=1.0,
        degrade_labels=True,
    )
    v3_ver = register_challenger(client, model_name, art_v3)
    gate_v3 = signature_and_skew_parity_gate(client, model_name, x_val, y_val, pipe_v3, download_dir)

    # 4. Simulated production error spike triggers instant alias rollback (@champion -> v1)
    rollback_report = instant_alias_rollback(
        client, model_name, observed_error_rate=0.068, max_error_rate=0.03, incident_id="INC-2026-091"
    )

    return {
        "client": client,
        "tracking_uri": tracking_uri,
        "model_name": model_name,
        "backend": backend_report,
        "versions": {"v1": v1_ver, "v2": v2_ver, "v3": v3_ver},
        "gates": {"v1": gate_v1, "v2": gate_v2, "v3": gate_v3},
        "promotions": {"v1": promo_v1, "v2": promo_v2},
        "rollback": rollback_report,
    }


def main() -> int:
    """Run the isolated MLflow 3.x Aliases Model Registry & Automated Promotion/Rollback Pipeline."""
    with tempfile.TemporaryDirectory(prefix="sdc_t08_s09_") as tmp:
        result = run_automated_registry_pipeline(Path(tmp))
        client: MlflowClient = result["client"]
        model_name: str = result["model_name"]
        backend: RegistryBackendReport = result["backend"]
        champ_final = client.get_model_version_by_alias(model_name, "champion")
        rollback_alias = client.get_model_version_by_alias(model_name, "rollback")
        challenger_alias = client.get_model_version_by_alias(model_name, "challenger")

        print(f"SQLite Registry Backend : tables_ok={backend.registry_tables_present} | alembic_rev={backend.alembic_revision}")
        print(f"Gate v1 (baseline)      : passed={result['gates']['v1'].passed} | {result['gates']['v1'].detail}")
        print(f"Gate v2 (tuned)         : passed={result['gates']['v2'].passed} | {result['gates']['v2'].detail}")
        print(f"Gate v3 (degraded)      : passed={result['gates']['v3'].passed} | {result['gates']['v3'].detail}")
        print(
            f"Instant Alias Rollback  : triggered={result['rollback'].triggered} | "
            f"v{result['rollback'].from_version} -> v{result['rollback'].to_version} "
            f"(err={result['rollback'].observed_error_rate:.3f})"
        )
        print(
            f"Final Active Aliases    : @champion=v{champ_final.version} | "
            f"@rollback=v{rollback_alias.version} | @challenger=v{challenger_alias.version}"
        )

        assert backend.registry_tables_present is True
        assert result["gates"]["v1"].passed is True
        assert result["gates"]["v2"].passed is True
        assert result["gates"]["v3"].passed is False
        assert result["rollback"].triggered is True
        assert str(champ_final.version) == result["versions"]["v1"]
    print("\nAll Station 09 MLflow 3.x Model Registry Aliases & Automated Pipeline checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
