"""Deterministic scikit-learn training, ONNX export, SHA-256 manifest, and parity gate."""

from __future__ import annotations

import hashlib
import warnings
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .contracts import (
    ALL_FEATURE_COLUMNS,
    ALLOWED_REGIONS,
    NUMERIC_FEATURES,
    validate_inference_dataframe,
    validate_training_dataframe,
)
from .schemas import ArtifactManifest, ParityReport

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message=".*enable_iterative_imputer.*", category=UserWarning)
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of an artifact file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def generate_credit_risk_dataset(n_samples: int = 560, seed: int = 42) -> pd.DataFrame:
    """Generate a deterministic credit-risk dataset validated by Pandera."""
    rng = np.random.default_rng(seed)
    debt_ratio = np.clip(rng.uniform(0.05, 1.25, size=n_samples), 0.0, 1.5)
    late_payments = rng.integers(0, 10, size=n_samples).astype(np.float64)
    income_norm = np.clip(rng.normal(0.0, 1.0, size=n_samples), -3.5, 3.5)
    credit_utilization = np.clip(rng.uniform(0.05, 0.98, size=n_samples), 0.0, 1.0)
    regions = rng.choice(ALLOWED_REGIONS, size=n_samples)

    logits = (
        2.7 * debt_ratio
        + 0.52 * late_payments
        + 1.85 * credit_utilization
        - 1.10 * income_norm
        - 4.25
        + rng.normal(0.0, 0.30, size=n_samples)
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    labels = (probs >= 0.5).astype(np.int64)

    df = pd.DataFrame(
        {
            "debt_ratio": np.round(debt_ratio, 4),
            "late_payments": late_payments,
            "income_norm": np.round(income_norm, 4),
            "credit_utilization": np.round(credit_utilization, 4),
            "region": regions.astype(str),
            "label": labels,
        }
    )
    return validate_training_dataframe(df)


def build_invariant_pipeline(seed: int = 42) -> Pipeline:
    """Build a fairness-invariant ColumnTransformer + LogisticRegression pipeline.

    Drops protected `region` explicitly while scaling the 4 causal numeric features.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric_scaler", StandardScaler(), list(NUMERIC_FEATURES)),
            ("drop_protected_region", "drop", ["region"]),
        ],
        remainder="drop",
    )
    clf = LogisticRegression(random_state=seed, max_iter=500, solver="lbfgs")
    return Pipeline([("preprocessor", preprocessor), ("classifier", clf)])


def verify_sklearn_onnx_parity(
    pipeline: Pipeline,
    onnx_path: Path | str,
    eval_features: pd.DataFrame,
    *,
    atol: float = 1e-5,
) -> ParityReport:
    """Verify numerical parity between scikit-learn and CPU ONNX Runtime."""
    validated = validate_inference_dataframe(eval_features)
    sk_probs = pipeline.predict_proba(validated).astype(np.float32)
    sk_labels = pipeline.predict(validated).astype(np.int64)

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    feed = {
        col: validated[col].to_numpy(dtype=np.float32).reshape(-1, 1)
        for col in NUMERIC_FEATURES
    }
    raw_labels, raw_probs = session.run(None, feed)
    ort_labels = np.asarray(raw_labels, dtype=np.int64)
    ort_probs = np.asarray(raw_probs, dtype=np.float32)

    max_diff = float(np.max(np.abs(sk_probs - ort_probs)))
    allclose = bool(np.allclose(sk_probs, ort_probs, atol=atol, rtol=1e-4))
    label_agreement = float(np.mean(sk_labels == ort_labels))
    return ParityReport(
        max_abs_diff=max_diff,
        allclose=allclose,
        label_agreement=label_agreement,
        samples_checked=len(validated),
    )


def train_and_export_onnx(
    artifact_dir: Path | str,
    *,
    model_version: str = "credit-risk-onnx-v1.0.0",
    seed: int = 42,
    opset_version: int = 17,
) -> tuple[Pipeline, Path, ArtifactManifest, ParityReport]:
    """Train, validate with Pandera, export ONNX + SHA-256 manifest, and prove ORT parity."""
    out_dir = Path(artifact_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = generate_credit_risk_dataset(n_samples=560, seed=seed)
    train_df = dataset.iloc[:448]
    eval_df = dataset.iloc[448:]

    pipeline = build_invariant_pipeline(seed=seed)
    pipeline.fit(train_df[list(ALL_FEATURE_COLUMNS)], train_df["label"].to_numpy(dtype=np.int64))
    eval_features = eval_df[list(ALL_FEATURE_COLUMNS)]
    eval_acc = float(
        np.mean(pipeline.predict(eval_features) == eval_df["label"].to_numpy(dtype=np.int64))
    )

    clf = pipeline.named_steps["classifier"]
    initial_types = [(col, FloatTensorType([None, 1])) for col in NUMERIC_FEATURES]
    onnx_model = convert_sklearn(
        pipeline,
        name="capstone_credit_risk_v1",
        initial_types=initial_types,
        target_opset=opset_version,
        options={id(clf): {"zipmap": False}},
    )

    onnx_filename = "credit_risk_model.onnx"
    onnx_path = out_dir / onnx_filename
    onnx_path.write_bytes(onnx_model.SerializeToString())

    parity = verify_sklearn_onnx_parity(pipeline, onnx_path, eval_features, atol=1e-5)
    if not parity.allclose or parity.label_agreement < 1.0:
        raise RuntimeError(f"ONNX numerical parity gate failed: {parity.model_dump()}")

    manifest = ArtifactManifest(
        model_version=model_version,
        onnx_filename=onnx_filename,
        sha256=compute_sha256(onnx_path),
        numeric_features=list(NUMERIC_FEATURES),
        allowed_regions=list(ALLOWED_REGIONS),
        opset_version=opset_version,
        training_seed=seed,
        eval_accuracy=round(eval_acc, 4),
    )
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return pipeline, manifest_path, manifest, parity
