"""Automated Retraining Pipeline: Pandera Gate -> sklearn -> skl2onnx + ORT Parity -> Isolated MLflow 3.x Aliases."""

from __future__ import annotations

import hashlib
import json
import os
import warnings
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import alembic
import numpy as np
import onnxruntime as ort
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sqlalchemy import create_engine, text

with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

from .schemas import FEATURE_COLUMNS, TARGET_COLUMN, RetrainTriggerResponse, validate_batch_dataframe


def build_credit_dataset(
    n_rows: int = 320, *, seed: int = 42, label_noise: float = 0.03
) -> pd.DataFrame:
    """Generate a deterministic credit-risk dataset matching the strict Pandera contract."""
    rng = np.random.default_rng(seed)
    income_k = np.clip(rng.normal(68.0, 22.0, size=n_rows), 12.0, 240.0)
    debt_ratio = np.clip(rng.beta(2.4, 3.8, size=n_rows), 0.02, 1.25)
    credit_age_yr = np.clip(rng.normal(9.5, 4.5, size=n_rows), 0.5, 35.0)
    missed_payments = np.clip(rng.poisson(1.1, size=n_rows).astype(np.float64), 0.0, 12.0)

    logits = (
        -0.035 * (income_k - 60.0)
        + 3.6 * (debt_ratio - 0.35)
        - 0.14 * (credit_age_yr - 8.0)
        + 0.72 * missed_payments
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (probs >= 0.5).astype(int)
    if label_noise > 0.0:
        flip = rng.random(n_rows) < label_noise
        y = np.where(flip, 1 - y, y)

    return pd.DataFrame(
        {
            "income_k": np.round(income_k, 4),
            "debt_ratio": np.round(debt_ratio, 4),
            "credit_age_yr": np.round(credit_age_yr, 4),
            "missed_payments": np.round(missed_payments, 4),
            "default_flag": y.astype(int),
        }
    )


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class IsolatedMLflowRetrainer:
    """100% tmp_path-isolated retraining & MLflow 3.x @challenger/@champion/@rollback registry."""

    def __init__(self, work_dir: Path) -> None:
        self.work_dir = work_dir.resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.work_dir / "mlflow_l3_registry.db"
        self.artifacts_dir = self.work_dir / "mlflow_artifacts"
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.quarantine_path = self.work_dir / "quarantine_batches.jsonl"

        self.tracking_uri = f"sqlite:///{self.db_path.as_posix()}"
        # Verify SQLAlchemy engine & Alembic migration runtime cleanly
        engine = create_engine(self.tracking_uri)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        engine.dispose()
        self.alembic_version = alembic.__version__

        self.client = MlflowClient(tracking_uri=self.tracking_uri)
        exp = self.client.get_experiment_by_name("l3-drift-retraining")
        if exp is None:
            self.experiment_id = self.client.create_experiment(
                "l3-drift-retraining",
                artifact_location=self.artifacts_dir.as_uri(),
            )
        else:
            self.experiment_id = exp.experiment_id

        self.golden_df = build_credit_dataset(n_rows=200, seed=999, label_noise=0.0)
        self._onnx_paths_by_version: dict[tuple[str, str], Path] = {}

    def get_alias_version(self, model_name: str, alias: str) -> str | None:
        try:
            mv = self.client.get_model_version_by_alias(model_name, alias)
            return str(mv.version)
        except Exception:
            return None

    def _export_onnx_and_verify_parity(
        self, pipeline: Pipeline, sample_x: np.ndarray, out_path: Path
    ) -> tuple[float, str]:
        initial_type = [("float_input", FloatTensorType([None, sample_x.shape[1]]))]
        onnx_model = convert_sklearn(
            pipeline,
            initial_types=initial_type,
            options={id(pipeline.named_steps["clf"]): {"zipmap": False}},
            target_opset=15,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(onnx_model.SerializeToString())

        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        input_name = sess.get_inputs()[0].name
        ort_outputs = sess.run(None, {input_name: sample_x.astype(np.float32)})
        ort_probs = np.asarray(ort_outputs[1], dtype=np.float64)
        sk_probs = pipeline.predict_proba(sample_x)
        max_diff = float(np.max(np.abs(sk_probs - ort_probs)))
        return round(max_diff, 8), compute_sha256(out_path)

    def run_retraining(
        self,
        model_name: str,
        train_df: pd.DataFrame,
        *,
        reason: str = "critical_drift",
        min_f1: float = 0.78,
        max_f1_drop: float = 0.02,
        c_reg: float = 1.0,
    ) -> RetrainTriggerResponse:
        """Execute Pandera gate -> sklearn fit -> ONNX parity -> MLflow 3.x @challenger/@champion/@rollback."""
        ok, failures = validate_batch_dataframe(train_df)
        if not ok:
            with self.quarantine_path.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {"model_name": model_name, "reason": reason, "failures": failures, "rows": len(train_df)},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            return RetrainTriggerResponse(
                status="quarantined",
                model_name=model_name,
                champion_version=self.get_alias_version(model_name, "champion"),
                rollback_version=self.get_alias_version(model_name, "rollback"),
                quarantine_reasons=failures,
                gate_reason="pandera_contract_violation",
            )

        x_train = train_df[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
        y_train = train_df[TARGET_COLUMN].to_numpy(dtype=int)
        x_gold = self.golden_df[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
        y_gold = self.golden_df[TARGET_COLUMN].to_numpy(dtype=int)

        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=500, random_state=42)),
            ]
        )
        pipe.fit(x_train, y_train)
        gold_preds = pipe.predict(x_gold)
        gold_probs = pipe.predict_proba(x_gold)
        cand_f1 = round(float(f1_score(y_gold, gold_preds)), 6)
        signature = infer_signature(self.golden_df[list(FEATURE_COLUMNS)], gold_probs)

        run = self.client.create_run(
            experiment_id=self.experiment_id,
            tags={"trigger_reason": reason, "alembic_version": self.alembic_version},
        )
        run_id = run.info.run_id
        onnx_file = self.artifacts_dir / run_id / f"{model_name}.onnx"
        parity_diff, onnx_sha = self._export_onnx_and_verify_parity(pipe, x_gold[:32], onnx_file)

        sig_path = self.artifacts_dir / run_id / "signature.json"
        sig_path.write_text(json.dumps(signature.to_dict(), indent=2), encoding="utf-8")

        self.client.log_param(run_id, "reason", reason)
        self.client.log_param(run_id, "c_reg", str(c_reg))
        self.client.log_param(run_id, "onnx_sha256", onnx_sha)
        self.client.log_metric(run_id, "golden_f1", cand_f1)
        self.client.log_metric(run_id, "onnx_parity_max_diff", parity_diff)
        self.client.log_artifact(run_id, str(onnx_file), artifact_path="model")
        self.client.log_artifact(run_id, str(sig_path), artifact_path="model")
        self.client.set_terminated(run_id, status="FINISHED")

        try:
            self.client.get_registered_model(model_name)
        except Exception:
            self.client.create_registered_model(model_name)

        mv = self.client.create_model_version(
            name=model_name,
            source=onnx_file.parent.as_uri(),
            run_id=run_id,
            tags={
                "onnx_sha256": onnx_sha,
                "golden_f1": str(cand_f1),
                "parity_diff": str(parity_diff),
            },
        )
        ver_str = str(mv.version)
        self._onnx_paths_by_version[(model_name, ver_str)] = onnx_file
        self.client.set_registered_model_alias(model_name, "challenger", ver_str)

        prev_champ_ver = self.get_alias_version(model_name, "champion")
        prev_champ_f1 = 0.0
        if prev_champ_ver is not None:
            prev_mv = self.client.get_model_version(model_name, prev_champ_ver)
            prev_champ_f1 = float(prev_mv.tags.get("golden_f1", "0.0"))

        parity_ok = parity_diff <= 1e-4
        quality_ok = cand_f1 >= max(min_f1, prev_champ_f1 - max_f1_drop)
        if parity_ok and quality_ok:
            if prev_champ_ver is not None:
                self.client.set_registered_model_alias(model_name, "rollback", prev_champ_ver)
            self.client.set_registered_model_alias(model_name, "champion", ver_str)
            self.client.set_model_version_tag(model_name, ver_str, "gate_status", "promoted")
            return RetrainTriggerResponse(
                status="promoted",
                model_name=model_name,
                version=ver_str,
                champion_version=ver_str,
                rollback_version=self.get_alias_version(model_name, "rollback"),
                f1_score=cand_f1,
                onnx_parity_max_diff=parity_diff,
                onnx_sha256=onnx_sha,
                gate_reason="passed_quality_and_onnx_parity",
            )

        self.client.set_model_version_tag(model_name, ver_str, "gate_status", "rejected")
        return RetrainTriggerResponse(
            status="rejected_by_gate",
            model_name=model_name,
            version=ver_str,
            champion_version=prev_champ_ver,
            rollback_version=self.get_alias_version(model_name, "rollback"),
            f1_score=cand_f1,
            onnx_parity_max_diff=parity_diff,
            onnx_sha256=onnx_sha,
            gate_reason=f"f1_or_parity_failed:f1={cand_f1},prev={prev_champ_f1},parity={parity_diff}",
        )

    def bootstrap_initial_champion(self, model_name: str = "credit-risk-l3") -> RetrainTriggerResponse:
        """Train and register an initial @champion model if none exists yet."""
        existing = self.get_alias_version(model_name, "champion")
        if existing is not None:
            return RetrainTriggerResponse(
                status="promoted",
                model_name=model_name,
                version=existing,
                champion_version=existing,
                rollback_version=self.get_alias_version(model_name, "rollback"),
                gate_reason="already_bootstrapped",
            )
        baseline_df = build_credit_dataset(n_rows=320, seed=42, label_noise=0.05)
        return self.run_retraining(model_name, baseline_df, reason="initial_bootstrap", c_reg=0.8)

    def get_artifact_path(self, model_name: str, version: str) -> Path | None:
        return self._onnx_paths_by_version.get((model_name, version))
