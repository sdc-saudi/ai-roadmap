"""Model training, skl2onnx export, safetensors bundle, SHA-256 manifest, and isolated MLflow 3.x alias registry."""

from __future__ import annotations

import hashlib
import json
import os
import warnings
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import numpy as np
import onnxruntime as ort
from mlflow.tracking import MlflowClient
from safetensors.numpy import load_file as load_safetensors
from safetensors.numpy import save_file as save_safetensors
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def make_credit_dataset(n_rows: int = 360, *, seed: int = 42, noise: float = 0.03) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    income_k = np.clip(rng.normal(68.0, 22.0, size=n_rows), 12.0, 240.0)
    debt_ratio = np.clip(rng.beta(2.4, 3.8, size=n_rows), 0.02, 1.25)
    credit_age_yr = np.clip(rng.normal(9.5, 4.5, size=n_rows), 0.5, 35.0)
    missed_payments = np.clip(rng.poisson(1.1, size=n_rows).astype(np.float64), 0.0, 12.0)

    x = np.column_stack([income_k, debt_ratio, credit_age_yr, missed_payments]).astype(np.float32)
    logits = (
        -0.035 * (income_k - 60.0)
        + 3.6 * (debt_ratio - 0.35)
        - 0.14 * (credit_age_yr - 8.0)
        + 0.72 * missed_payments
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (probs >= 0.5).astype(int)
    if noise > 0.0:
        flip = rng.random(n_rows) < noise
        y = np.where(flip, 1 - y, y)
    return x, y


class IsolatedPlatformRegistry:
    """100% tmp_path-isolated MLflow 3.x SQLite registry + ONNX Runtime + safetensors SHA-256 verification."""

    def __init__(self, work_dir: Path, model_name: str = "sdc-credit-risk-l4") -> None:
        self.work_dir = work_dir.resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = model_name
        self.db_path = self.work_dir / "mlflow_l4_registry.db"
        self.artifacts_root = self.work_dir / "artifacts"
        self.artifacts_root.mkdir(parents=True, exist_ok=True)

        self.tracking_uri = f"sqlite:///{self.db_path.as_posix()}"
        self.client = MlflowClient(tracking_uri=self.tracking_uri)
        exp = self.client.get_experiment_by_name("l4-serving-platform")
        if exp is None:
            self.experiment_id = self.client.create_experiment(
                "l4-serving-platform",
                artifact_location=self.artifacts_root.as_uri(),
            )
        else:
            self.experiment_id = exp.experiment_id

        self.x_gold, self.y_gold = make_credit_dataset(n_rows=200, seed=999, noise=0.0)
        self._sessions: dict[str, ort.InferenceSession] = {}
        self._version_dirs: dict[str, Path] = {}

    def get_alias_version(self, alias: str) -> str | None:
        try:
            mv = self.client.get_model_version_by_alias(self.model_name, alias)
            return str(mv.version)
        except Exception:
            return None

    def train_and_register_version(
        self,
        *,
        seed: int = 42,
        noise: float = 0.03,
        alias: str = "challenger",
    ) -> dict[str, Any]:
        """Train sklearn pipeline, export ONNX + safetensors + SHA-256 manifest, and register in MLflow 3.x."""
        x_train, y_train = make_credit_dataset(n_rows=360, seed=seed, noise=noise)
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=500, random_state=seed)),
            ]
        )
        pipe.fit(x_train, y_train)
        gold_f1 = round(float(f1_score(self.y_gold, pipe.predict(self.x_gold))), 5)

        run = self.client.create_run(experiment_id=self.experiment_id)
        run_id = run.info.run_id
        ver_dir = self.artifacts_root / run_id
        ver_dir.mkdir(parents=True, exist_ok=True)

        # 1. Export ONNX via skl2onnx
        onnx_path = ver_dir / "model.onnx"
        onnx_model = convert_sklearn(
            pipe,
            initial_types=[("float_input", FloatTensorType([None, x_train.shape[1]]))],
            options={id(pipe.named_steps["clf"]): {"zipmap": False}},
            target_opset=15,
        )
        onnx_path.write_bytes(onnx_model.SerializeToString())

        # 2. Export real safetensors weight & calibration bundle (zero pickle!)
        scaler: StandardScaler = pipe.named_steps["scaler"]
        clf: LogisticRegression = pipe.named_steps["clf"]
        st_path = ver_dir / "weights.safetensors"
        save_safetensors(
            {
                "scaler_mean": np.asarray(scaler.mean_, dtype=np.float32),
                "scaler_scale": np.asarray(scaler.scale_, dtype=np.float32),
                "clf_coef": np.asarray(clf.coef_, dtype=np.float32),
                "clf_intercept": np.asarray(clf.intercept_, dtype=np.float32),
            },
            str(st_path),
        )

        # 3. Write SHA-256 supply-chain manifest
        manifest = {
            "onnx_file": onnx_path.name,
            "onnx_sha256": compute_sha256(onnx_path),
            "safetensors_file": st_path.name,
            "safetensors_sha256": compute_sha256(st_path),
            "golden_f1": gold_f1,
        }
        manifest_path = ver_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

        self.client.log_metric(run_id, "golden_f1", gold_f1)
        self.client.log_param(run_id, "onnx_sha256", manifest["onnx_sha256"])
        self.client.log_param(run_id, "safetensors_sha256", manifest["safetensors_sha256"])
        self.client.log_artifact(run_id, str(onnx_path), artifact_path="bundle")
        self.client.log_artifact(run_id, str(st_path), artifact_path="bundle")
        self.client.log_artifact(run_id, str(manifest_path), artifact_path="bundle")
        self.client.set_terminated(run_id, status="FINISHED")

        try:
            self.client.get_registered_model(self.model_name)
        except Exception:
            self.client.create_registered_model(self.model_name)

        mv = self.client.create_model_version(
            name=self.model_name,
            source=ver_dir.as_uri(),
            run_id=run_id,
            tags={
                "onnx_sha256": str(manifest["onnx_sha256"]),
                "safetensors_sha256": str(manifest["safetensors_sha256"]),
                "golden_f1": str(gold_f1),
            },
        )
        ver_str = str(mv.version)
        self._version_dirs[ver_str] = ver_dir
        self.client.set_registered_model_alias(self.model_name, alias, ver_str)

        return {
            "version": ver_str,
            "alias": alias,
            "golden_f1": gold_f1,
            "onnx_sha256": manifest["onnx_sha256"],
            "safetensors_sha256": manifest["safetensors_sha256"],
        }

    def verify_version_integrity(self, version: str) -> bool:
        """Verify both ONNX and safetensors SHA-256 digests + readable safetensors tensors against manifest."""
        ver_dir = self._version_dirs.get(version)
        if ver_dir is None:
            return False
        manifest_path = ver_dir / "manifest.json"
        if not manifest_path.is_file():
            return False
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        onnx_path = ver_dir / manifest["onnx_file"]
        st_path = ver_dir / manifest["safetensors_file"]
        if not onnx_path.is_file() or not st_path.is_file():
            return False
        if compute_sha256(onnx_path) != manifest["onnx_sha256"]:
            return False
        if compute_sha256(st_path) != manifest["safetensors_sha256"]:
            return False
        tensors = load_safetensors(str(st_path))
        return {"scaler_mean", "clf_coef"}.issubset(tensors.keys())

    def promote_challenger_to_champion(self, candidate_version: str) -> tuple[str | None, str | None]:
        """Atomically promote candidate to @champion while saving previous @champion as @rollback."""
        prev_champ = self.get_alias_version("champion")
        if prev_champ is not None and prev_champ != candidate_version:
            self.client.set_registered_model_alias(self.model_name, "rollback", prev_champ)
        self.client.set_registered_model_alias(self.model_name, "champion", candidate_version)
        return self.get_alias_version("champion"), self.get_alias_version("rollback")

    def predict_probability(self, version: str, features: list[float]) -> float:
        """Run real ONNX Runtime CPU inference for the requested registered version."""
        sess = self._sessions.get(version)
        if sess is None:
            ver_dir = self._version_dirs[version]
            so = ort.SessionOptions()
            so.intra_op_num_threads = 1
            so.inter_op_num_threads = 1
            sess = ort.InferenceSession(
                str(ver_dir / "model.onnx"), sess_options=so, providers=["CPUExecutionProvider"]
            )
            self._sessions[version] = sess
        arr = np.asarray([features], dtype=np.float32)
        in_name = sess.get_inputs()[0].name
        probs = np.asarray(sess.run(None, {in_name: arr})[1], dtype=np.float64)
        return round(float(probs[0, 1]), 6)

    def bootstrap(self) -> dict[str, Any]:
        """Idempotently seed initial @champion (v1) and @challenger (v2) versions cleanly."""
        champ = self.get_alias_version("champion")
        chall = self.get_alias_version("challenger")
        if champ is not None and chall is not None:
            return {"champion": {"version": champ}, "challenger": {"version": chall}}
        v1 = self.train_and_register_version(seed=42, noise=0.05, alias="champion")
        v2 = self.train_and_register_version(seed=77, noise=0.02, alias="challenger")
        self.client.set_registered_model_alias(self.model_name, "rollback", v1["version"])
        return {"champion": v1, "challenger": v2}
