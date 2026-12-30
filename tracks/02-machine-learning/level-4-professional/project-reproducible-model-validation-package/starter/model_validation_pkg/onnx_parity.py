"""scikit-learn + LightGBM training, skl2onnx export, and onnxruntime zero-skew parity verification."""

from __future__ import annotations

import warnings
from typing import Any

import lightgbm as lgb
import numpy as np
import onnxruntime as ort
import pandas as pd
from pydantic import BaseModel, ConfigDict
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .integrity import FEATURE_COLS


class OnnxParityResult(BaseModel):
    """Training-serving skew verification report between scikit-learn Pipeline and ONNX Runtime."""

    model_config = ConfigDict(extra="forbid")

    onnx_size_kb: float
    sklearn_roc_auc: float
    sklearn_pr_auc: float
    lgbm_roc_auc: float
    lgbm_pr_auc: float
    max_abs_diff: float
    threshold: float
    all_null_row_diff: float
    passed: bool
    failures: list[str]


def build_sklearn_pipeline(seed: int = 42) -> Pipeline:
    """Build a leak-free, all-null-safe ColumnTransformer + LogisticRegression Pipeline."""
    n_cols = list(range(len(FEATURE_COLS)))
    num_branch = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]
    )
    prep = ColumnTransformer(transformers=[("num", num_branch, n_cols)])
    return Pipeline(
        steps=[
            ("prep", prep),
            ("clf", LogisticRegression(max_iter=500, random_state=seed)),
        ]
    )


def export_sklearn_pipeline_to_onnx(pipe: Pipeline, n_features: int) -> bytes:
    """Export fitted scikit-learn Pipeline to ONNX bytes with upstream skl2onnx warnings isolated."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType

        onx = convert_sklearn(
            pipe,
            initial_types=[("float_input", FloatTensorType([None, n_features]))],
            options={id(pipe): {"zipmap": False}},
        )
    return bytes(onx.SerializeToString())


def create_ort_session(onnx_bytes: bytes) -> ort.InferenceSession:
    """Create a deterministic single-threaded CPU ONNX Runtime InferenceSession."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(onnx_bytes, sess_options=opts, providers=["CPUExecutionProvider"])


def predict_proba_onnx(session: ort.InferenceSession, X_f32: np.ndarray) -> np.ndarray:
    """Predict positive-class probabilities from an ONNX Runtime session (zipmap=False)."""
    in_name = session.get_inputs()[0].name
    outputs = session.run(None, {in_name: np.ascontiguousarray(X_f32, dtype=np.float32)})
    probs = np.asarray(outputs[1], dtype=np.float64)
    return probs[:, 1]


def train_and_export_onnx(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit both the ONNX-exportable scikit-learn Pipeline and a LightGBM reference classifier."""
    X_tr_f32 = np.asarray(X_train, dtype=np.float32)
    y_tr_int = np.asarray(y_train, dtype=int)

    sk_pipe = build_sklearn_pipeline(seed=seed)
    sk_pipe.fit(X_tr_f32, y_tr_int)
    onnx_bytes = export_sklearn_pipeline_to_onnx(sk_pipe, n_features=X_tr_f32.shape[1])

    lgb_clf = lgb.LGBMClassifier(
        n_estimators=80,
        learning_rate=0.05,
        num_leaves=23,
        min_child_samples=20,
        random_state=seed,
        n_jobs=1,
        verbose=-1,
    )
    lgb_clf.fit(pd.DataFrame(X_tr_f32, columns=FEATURE_COLS), y_tr_int)

    return {
        "sklearn_pipeline": sk_pipe,
        "lgbm_classifier": lgb_clf,
        "onnx_bytes": onnx_bytes,
    }


def build_corrupted_onnx_artifact(X_train: np.ndarray, y_train: np.ndarray, seed: int = 999) -> bytes:
    """Produce a real but mismatched ONNX artifact (inverted targets) to test skew gate rejection."""
    X_tr_f32 = np.asarray(X_train, dtype=np.float32)
    y_inverted = 1 - np.asarray(y_train, dtype=int)
    bad_pipe = build_sklearn_pipeline(seed=seed)
    bad_pipe.fit(X_tr_f32, y_inverted)
    return export_sklearn_pipeline_to_onnx(bad_pipe, n_features=X_tr_f32.shape[1])


def verify_onnx_parity(
    *,
    sk_pipe: Pipeline,
    lgb_clf: lgb.LGBMClassifier,
    onnx_bytes: bytes,
    X_test: np.ndarray,
    y_test: np.ndarray,
    max_skew_threshold: float = 1e-5,
) -> tuple[OnnxParityResult, np.ndarray]:
    """Verify zero training-serving skew (< 1e-5) between sklearn Pipeline and onnxruntime."""
    X_te_f32 = np.asarray(X_test, dtype=np.float32)
    y_te_int = np.asarray(y_test, dtype=int)

    probs_sk = sk_pipe.predict_proba(X_te_f32)[:, 1]
    probs_lgb = lgb_clf.predict_proba(pd.DataFrame(X_te_f32, columns=FEATURE_COLS))[:, 1]

    ort_sess = create_ort_session(onnx_bytes)
    probs_ort = predict_proba_onnx(ort_sess, X_te_f32)
    max_diff = float(np.max(np.abs(probs_sk - probs_ort)))

    # Also test an all-NaN single row for serving robustness
    all_nan = np.full((1, X_te_f32.shape[1]), np.nan, dtype=np.float32)
    p_nan_sk = float(sk_pipe.predict_proba(all_nan)[0, 1])
    p_nan_ort = float(predict_proba_onnx(ort_sess, all_nan)[0])
    nan_diff = float(abs(p_nan_sk - p_nan_ort))

    failures: list[str] = []
    if max_diff >= max_skew_threshold:
        failures.append(
            f"ONNX training-serving skew {max_diff:.3e} >= threshold {max_skew_threshold:.1e}."
        )
    if nan_diff >= max_skew_threshold:
        failures.append(
            f"ONNX all-NaN serving skew {nan_diff:.3e} >= threshold {max_skew_threshold:.1e}."
        )

    result = OnnxParityResult(
        onnx_size_kb=round(len(onnx_bytes) / 1024.0, 2),
        sklearn_roc_auc=round(float(roc_auc_score(y_te_int, probs_sk)), 4),
        sklearn_pr_auc=round(float(average_precision_score(y_te_int, probs_sk)), 4),
        lgbm_roc_auc=round(float(roc_auc_score(y_te_int, probs_lgb)), 4),
        lgbm_pr_auc=round(float(average_precision_score(y_te_int, probs_lgb)), 4),
        max_abs_diff=float(f"{max_diff:.3e}"),
        threshold=max_skew_threshold,
        all_null_row_diff=float(f"{nan_diff:.3e}"),
        passed=len(failures) == 0,
        failures=failures,
    )
    return result, probs_ort
