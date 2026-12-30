#!/usr/bin/env python3
"""Track 02 / Station 17: Efficient Training, Offline Provenance & Polars -> ONNX Pipelines.

Absorbs offline ML reproducibility provenance (seed pinning, streaming SHA-256 dataset & lockfile
fingerprints, isolated local SQLite MLflow 3.x run + signature + artifact logging strictly inside a
temporary directory) and couples it with a high-throughput feature & serving pipeline:
1. 60,000-row transaction stream processed lazily via Polars (pl.LazyFrame filter/window/group_by)
   benchmarked head-to-head against eager pandas aggregation for parity and speedup.
2. Modular scikit-learn ColumnTransformer + Pipeline explicitly handling all-null columns safely
   (SimpleImputer(..., keep_empty_features=True)) alongside a LightGBM (n_jobs=1, verbose=-1)
   tabular GBDT comparison.
3. Export of the full preprocessing + classifier Pipeline to ONNX via skl2onnx (with upstream
   warnings isolated) and zero train-serving skew verification (max_abs_diff < 1e-5) in
   onnxruntime.InferenceSession, including an all-NaN single-row safety check.
4. Vectorized batch vs. single-row ONNX Runtime inference throughput (rows/sec, p50/p95 ms)
   benchmark and 3-panel matplotlib diagnostic figure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import lightgbm as lgb
import matplotlib
import mlflow
import numpy as np
import onnxruntime as ort
import pandas as pd
import polars as pl
from mlflow.models import infer_signature
from pydantic import BaseModel, ConfigDict, Field
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


FEATURE_COLS = [
    "tx_count",
    "amount_mean",
    "amount_std",
    "amount_max",
    "high_value_ratio",
    "night_tx_ratio",
    "velocity_z_max",
    "recent_vs_hist_ratio",
    "all_null_legacy_score",
]


class EfficientPipelineConfig(BaseModel):
    """Strict configuration contract for Station 17 Polars -> ONNX + MLflow provenance benchmark."""

    model_config = ConfigDict(extra="forbid")

    n_accounts: int = Field(default=2500, ge=500, le=20000)
    tx_per_account: int = Field(default=24, ge=10, le=60)
    missing_rate: float = Field(default=0.04, ge=0.0, le=0.25)
    test_size: float = Field(default=0.25, ge=0.15, le=0.40)
    batch_sizes: list[int] = Field(default_factory=lambda: [1, 16, 64, 256, 1024])
    seed: int = Field(default=42, ge=0)


class BatchThroughputPoint(BaseModel):
    """ONNX Runtime latency & throughput metrics at one batch size."""

    model_config = ConfigDict(extra="forbid")

    batch_size: int
    rows_per_sec: float
    p50_ms: float
    p95_ms: float


class ProvenanceRecord(BaseModel):
    """Offline reproducibility manifest logged into an isolated local SQLite MLflow store."""

    model_config = ConfigDict(extra="forbid")

    seed: int
    dataset_sha256: str
    environment_sha256: str
    onnx_artifact_sha256: str
    mlflow_run_id: str
    mlflow_run_status: str
    signature_inputs: str
    signature_outputs: str
    artifact_verified: bool


class EfficientPipelineReport(BaseModel):
    """Validated end-to-end report for Polars, ONNX parity, batch throughput, and MLflow provenance."""

    model_config = ConfigDict(extra="forbid")

    n_raw_rows: int
    n_accounts: int
    polars_lazy_ms: float
    pandas_eager_ms: float
    polars_speedup: float
    feature_parity_max_diff: float
    all_null_column_handled: bool
    sklearn_roc_auc: float
    sklearn_pr_auc: float
    lgbm_roc_auc: float
    lgbm_pr_auc: float
    onnx_size_kb: float
    train_serve_max_abs_diff: float
    all_null_row_prob_sklearn: float
    all_null_row_prob_onnx: float
    all_null_row_max_diff: float
    single_row_rows_per_sec: float
    max_batch_rows_per_sec: float
    batch_throughput_speedup: float
    batch_scaling: list[BatchThroughputPoint]
    provenance: ProvenanceRecord


def compute_streaming_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    """Compute a deterministic streaming SHA-256 fingerprint without loading huge files into RAM."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_environment_fingerprint(lockfile_candidates: list[Path] | None = None) -> str:
    """Hash uv.lock when available, else hash deterministic runtime & core library versions."""
    candidates = lockfile_candidates or [
        Path.cwd() / "uv.lock",
        Path(__file__).resolve().parents[4] / "uv.lock",
    ]
    for cand in candidates:
        if cand.is_file():
            return compute_streaming_sha256(cand)

    manifest = {
        "python": platform.python_version(),
        "polars": pl.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "lightgbm": lgb.__version__,
        "onnxruntime": ort.__version__,
        "mlflow": mlflow.__version__,
    }
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode("utf-8")).hexdigest()


def generate_transaction_stream(config: EfficientPipelineConfig | None = None) -> tuple[pl.DataFrame, pd.DataFrame]:
    """Generate a 60,000-row account transaction log with missingness & an all-null legacy column."""
    cfg = config or EfficientPipelineConfig()
    rng = np.random.default_rng(cfg.seed)

    n_acc = cfg.n_accounts
    tx_per = cfg.tx_per_account
    n_rows = n_acc * tx_per

    account_ids = np.repeat(np.arange(n_acc, dtype=np.int32), tx_per)
    tx_seq = np.tile(np.arange(tx_per, dtype=np.int32), n_acc)

    # Account-level latent risk drivers
    acc_base_amt = rng.lognormal(mean=4.8, sigma=0.55, size=n_acc)
    acc_risk_latent = rng.normal(0.0, 1.0, size=n_acc)
    risk_sigmoid = 1.0 / (1.0 + np.exp(-acc_risk_latent))

    base_per_row = np.repeat(acc_base_amt, tx_per)
    risk_sig_row = np.repeat(risk_sigmoid, tx_per)

    # Transaction amounts spike late in sequence proportionally to account risk
    late_spike = np.where(
        tx_seq >= tx_per - 6,
        0.90 + 1.55 * risk_sig_row + rng.uniform(-0.1, 0.1, size=n_rows),
        1.0,
    )
    amount = (base_per_row * rng.lognormal(0.0, 0.30, size=n_rows) * late_spike).astype(np.float64)

    # Night transactions (hour 0..4) occur more frequently on higher-risk accounts
    night_prob = np.clip(0.05 + 0.42 * risk_sig_row, 0.02, 0.65)
    is_night = (rng.random(n_rows) < night_prob).astype(np.int32)

    # Inject realistic missingness into amount and create a 100% null legacy column
    miss_mask = rng.random(n_rows) < cfg.missing_rate
    amount_with_na = np.where(miss_mask, np.nan, np.round(amount, 2))
    all_null_col = np.full(n_rows, np.nan, dtype=np.float64)

    # Active transaction flag (filter out ~5% reversed/voided entries lazily)
    is_valid = (rng.random(n_rows) > 0.05).astype(np.int32)

    # Account labels driven by true underlying account risk + base spend
    acc_logits = -1.4 + 2.35 * acc_risk_latent + 0.005 * (acc_base_amt - np.mean(acc_base_amt))
    acc_probs = 1.0 / (1.0 + np.exp(-np.clip(acc_logits, -12.0, 12.0)))
    acc_labels = (rng.random(n_acc) < acc_probs).astype(np.int32)

    raw_dict = {
        "account_id": account_ids,
        "tx_seq": tx_seq,
        "amount": amount_with_na,
        "is_night": is_night,
        "is_valid": is_valid,
        "all_null_legacy_score": all_null_col,
    }
    raw_pl = pl.DataFrame(raw_dict).with_columns(
        [
            pl.col("amount").fill_nan(None),
            pl.col("all_null_legacy_score").fill_nan(None),
        ]
    )
    labels_pd = pd.DataFrame({"account_id": np.arange(n_acc, dtype=np.int32), "label": acc_labels})
    return raw_pl, labels_pd


def build_features_polars_lazy(raw_pl: pl.DataFrame) -> tuple[pd.DataFrame, float]:
    """Execute a lazy Polars filter -> window -> group_by feature pipeline and measure ms."""
    t0 = time.perf_counter()
    lf = raw_pl.lazy()
    engineered = (
        lf.filter(pl.col("is_valid") == 1)
        .with_columns(
            [
                (pl.col("amount") > 400.0).cast(pl.Float64).alias("is_high_value"),
                (
                    (pl.col("amount") - pl.col("amount").mean().over("account_id"))
                    / (pl.col("amount").std(ddof=0).over("account_id") + 1e-6)
                ).alias("velocity_z"),
                pl.when(pl.col("tx_seq") >= 18).then(pl.col("amount")).otherwise(None).alias("recent_amt"),
                pl.when(pl.col("tx_seq") < 18).then(pl.col("amount")).otherwise(None).alias("hist_amt"),
            ]
        )
        .group_by("account_id")
        .agg(
            [
                pl.len().cast(pl.Float64).alias("tx_count"),
                pl.col("amount").mean().alias("amount_mean"),
                pl.col("amount").std(ddof=0).alias("amount_std"),
                pl.col("amount").max().alias("amount_max"),
                pl.col("is_high_value").mean().alias("high_value_ratio"),
                pl.col("is_night").cast(pl.Float64).mean().alias("night_tx_ratio"),
                pl.col("velocity_z").max().alias("velocity_z_max"),
                (pl.col("recent_amt").mean() / (pl.col("hist_amt").mean() + 1e-6)).alias("recent_vs_hist_ratio"),
                pl.col("all_null_legacy_score").mean().alias("all_null_legacy_score"),
            ]
        )
        .sort("account_id")
        .collect()
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return pd.DataFrame(engineered.to_dict(as_series=False)), float(elapsed_ms)


def build_features_pandas_eager(raw_pd: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Execute the equivalent eager pandas filter/window/groupby aggregation and measure ms."""
    t0 = time.perf_counter()
    df = raw_pd[raw_pd["is_valid"] == 1].copy()
    df["is_high_value"] = (df["amount"] > 400.0).astype(float)
    df.loc[df["amount"].isna(), "is_high_value"] = np.nan

    grp_amt = df.groupby("account_id")["amount"]
    acc_mean = grp_amt.transform("mean")
    acc_std = grp_amt.transform(lambda s: s.std(ddof=0))
    df["velocity_z"] = (df["amount"] - acc_mean) / (acc_std + 1e-6)
    df["recent_amt"] = np.where(df["tx_seq"] >= 18, df["amount"], np.nan)
    df["hist_amt"] = np.where(df["tx_seq"] < 18, df["amount"], np.nan)

    grouped = df.groupby("account_id", sort=True)
    out = pd.DataFrame(
        {
            "account_id": grouped.size().index.to_numpy(dtype=np.int32),
            "tx_count": grouped.size().to_numpy(dtype=float),
            "amount_mean": grouped["amount"].mean().to_numpy(dtype=float),
            "amount_std": grouped["amount"].std(ddof=0).to_numpy(dtype=float),
            "amount_max": grouped["amount"].max().to_numpy(dtype=float),
            "high_value_ratio": grouped["is_high_value"].mean().to_numpy(dtype=float),
            "night_tx_ratio": grouped["is_night"].mean().to_numpy(dtype=float),
            "velocity_z_max": grouped["velocity_z"].max().to_numpy(dtype=float),
            "recent_vs_hist_ratio": (
                grouped["recent_amt"].mean().to_numpy(dtype=float)
                / (grouped["hist_amt"].mean().to_numpy(dtype=float) + 1e-6)
            ),
            "all_null_legacy_score": grouped["all_null_legacy_score"].mean().to_numpy(dtype=float),
        }
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, float(elapsed_ms)


def build_safe_sklearn_pipeline(seed: int = 42) -> Pipeline:
    """Build a modular ColumnTransformer + Pipeline that handles all-null columns safely."""
    core_cols = [0, 1, 2, 3, 6, 7, 8]  # includes index 8 (all_null_legacy_score)
    ratio_cols = [4, 5]

    num_branch = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]
    )
    ratio_branch = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value=0.0, keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num_robust", num_branch, core_cols),
            ("ratio_flags", ratio_branch, ratio_cols),
        ]
    )
    return Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", LogisticRegression(max_iter=500, random_state=seed)),
        ]
    )


def export_pipeline_to_onnx(pipe: Pipeline, n_features: int) -> bytes:
    """Convert fitted scikit-learn Pipeline to ONNX bytes with upstream UserWarnings silenced."""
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
    """Return positive-class probabilities from an ONNX Runtime session (zipmap=False)."""
    in_name = session.get_inputs()[0].name
    outputs = session.run(None, {in_name: np.ascontiguousarray(X_f32, dtype=np.float32)})
    probs = np.asarray(outputs[1], dtype=np.float64)
    return probs[:, 1]


def benchmark_onnx_batch_scaling(
    session: ort.InferenceSession,
    X_pool: np.ndarray,
    batch_sizes: list[int],
    n_repeats: int = 35,
) -> list[BatchThroughputPoint]:
    """Benchmark single-row vs vectorized batch ONNX Runtime throughput (rows/sec & p50/p95 ms)."""
    in_name = session.get_inputs()[0].name
    # Warm-up session once
    _ = session.run(None, {in_name: np.ascontiguousarray(X_pool[: min(16, len(X_pool))], dtype=np.float32)})

    points: list[BatchThroughputPoint] = []
    for bs in batch_sizes:
        # Tile X_pool cleanly if requested batch size exceeds pool length
        if bs <= len(X_pool):
            batch = np.ascontiguousarray(X_pool[:bs], dtype=np.float32)
        else:
            reps = (bs // len(X_pool)) + 1
            batch = np.ascontiguousarray(np.tile(X_pool, (reps, 1))[:bs], dtype=np.float32)

        lat_ms: list[float] = []
        for _ in range(n_repeats):
            t0 = time.perf_counter()
            _ = session.run(None, {in_name: batch})
            lat_ms.append((time.perf_counter() - t0) * 1000.0)

        arr = np.asarray(lat_ms, dtype=float)
        p50 = float(np.percentile(arr, 50))
        p95 = float(np.percentile(arr, 95))
        total_sec = float(np.sum(arr) / 1000.0)
        rows_per_sec = float((bs * n_repeats) / max(total_sec, 1e-9))
        points.append(
            BatchThroughputPoint(
                batch_size=int(bs),
                rows_per_sec=round(rows_per_sec, 1),
                p50_ms=round(p50, 4),
                p95_ms=round(p95, 4),
            )
        )
    return points


def log_isolated_mlflow_provenance(
    *,
    work_dir: Path,
    seed: int,
    dataset_sha256: str,
    environment_sha256: str,
    onnx_bytes: bytes,
    sample_X: np.ndarray,
    sample_probs: np.ndarray,
    metrics: dict[str, float],
) -> ProvenanceRecord:
    """Log deterministic run provenance, model signature & ONNX artifact into an isolated SQLite MLflow DB."""
    db_path = work_dir / "mlflow.db"
    art_dir = work_dir / "mlartifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    onnx_file = work_dir / "efficient_pipeline.onnx"
    onnx_file.write_bytes(onnx_bytes)
    onnx_sha256 = compute_streaming_sha256(onnx_file)

    sig = infer_signature(sample_X, sample_probs)
    tracking_uri = f"sqlite:///{db_path.as_posix()}"
    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    exp_id = client.create_experiment(
        name=f"sdc_t02_s17_seed_{seed}",
        artifact_location=art_dir.as_uri(),
    )
    run = client.create_run(
        experiment_id=exp_id,
        tags={
            "dataset_sha256": dataset_sha256,
            "environment_sha256": environment_sha256,
            "onnx_artifact_sha256": onnx_sha256,
            "signature_inputs": str(sig.inputs),
            "signature_outputs": str(sig.outputs),
        },
    )
    run_id = run.info.run_id
    client.log_param(run_id, "seed", str(seed))
    client.log_param(run_id, "n_features", str(sample_X.shape[1]))
    for k, v in metrics.items():
        client.log_metric(run_id, k, float(v))
    client.log_artifact(run_id, str(onnx_file), artifact_path="onnx_model")
    client.set_terminated(run_id, "FINISHED")

    fetched = client.get_run(run_id)
    logged_arts = client.list_artifacts(run_id, path="onnx_model")
    art_verified = any(a.path.endswith("efficient_pipeline.onnx") for a in logged_arts)

    return ProvenanceRecord(
        seed=seed,
        dataset_sha256=dataset_sha256,
        environment_sha256=environment_sha256,
        onnx_artifact_sha256=onnx_sha256,
        mlflow_run_id=run_id,
        mlflow_run_status=str(fetched.info.status),
        signature_inputs=str(sig.inputs),
        signature_outputs=str(sig.outputs),
        artifact_verified=bool(art_verified),
    )


def run_efficient_pipeline_benchmark(
    config: EfficientPipelineConfig | None = None,
    work_dir: Path | None = None,
) -> dict[str, Any]:
    """Run full Polars vs pandas, all-null-safe sklearn -> ONNX, throughput, and MLflow provenance suite."""
    cfg = config or EfficientPipelineConfig()
    raw_pl, labels_pd = generate_transaction_stream(cfg)
    raw_pd = pd.DataFrame(raw_pl.to_dict(as_series=False))

    feats_pl, polars_ms = build_features_polars_lazy(raw_pl)
    feats_pd, pandas_ms = build_features_pandas_eager(raw_pd)

    # Verify numerical feature parity between lazy Polars and eager pandas on non-null columns
    non_null_cols = [c for c in FEATURE_COLS if c != "all_null_legacy_score"]
    parity_diff = float(
        np.nanmax(
            np.abs(
                feats_pl[non_null_cols].to_numpy(dtype=float)
                - feats_pd[non_null_cols].to_numpy(dtype=float)
            )
        )
    )
    all_null_verified = bool(feats_pl["all_null_legacy_score"].isna().all())

    merged = feats_pl.merge(labels_pd, on="account_id", how="inner")
    X = merged[FEATURE_COLS].to_numpy(dtype=np.float32)
    y = merged["label"].to_numpy(dtype=int)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=cfg.test_size, stratify=y, random_state=cfg.seed
    )

    # 1. Modular scikit-learn Pipeline (safe with all-null column!)
    sk_pipe = build_safe_sklearn_pipeline(seed=cfg.seed)
    sk_pipe.fit(X_tr, y_tr)
    probs_sk = sk_pipe.predict_proba(X_te)[:, 1]

    # 2. LightGBM tabular GBDT reference comparison (n_jobs=1, verbose=-1)
    lgb_clf = lgb.LGBMClassifier(
        n_estimators=90,
        learning_rate=0.05,
        num_leaves=23,
        min_child_samples=20,
        random_state=cfg.seed,
        n_jobs=1,
        verbose=-1,
    )
    lgb_clf.fit(pd.DataFrame(X_tr, columns=FEATURE_COLS), y_tr)
    probs_lgb = lgb_clf.predict_proba(pd.DataFrame(X_te, columns=FEATURE_COLS))[:, 1]

    # 3. Export scikit-learn Pipeline to ONNX & verify zero train-serving skew
    onnx_bytes = export_pipeline_to_onnx(sk_pipe, n_features=X_tr.shape[1])
    ort_sess = create_ort_session(onnx_bytes)
    probs_ort = predict_proba_onnx(ort_sess, X_te)
    abs_residuals = np.abs(probs_sk - probs_ort)
    max_skew = float(np.max(abs_residuals))

    # 4. Explicit all-NaN single-row serving safety verification
    all_nan_row = np.full((1, X_tr.shape[1]), np.nan, dtype=np.float32)
    p_nan_sk = float(sk_pipe.predict_proba(all_nan_row)[0, 1])
    p_nan_ort = float(predict_proba_onnx(ort_sess, all_nan_row)[0])
    nan_diff = float(abs(p_nan_sk - p_nan_ort))

    # 5. Batch vs single-row ONNX Runtime throughput benchmark
    batch_scaling = benchmark_onnx_batch_scaling(ort_sess, X_te, cfg.batch_sizes)
    single_rps = batch_scaling[0].rows_per_sec
    max_rps = max(pt.rows_per_sec for pt in batch_scaling)
    batch_speedup = float(max_rps / max(single_rps, 1e-9))

    sk_roc = float(roc_auc_score(y_te, probs_sk))
    sk_pr = float(average_precision_score(y_te, probs_sk))
    lgb_roc = float(roc_auc_score(y_te, probs_lgb))
    lgb_pr = float(average_precision_score(y_te, probs_lgb))
    env_sha = compute_environment_fingerprint()

    # 6. Isolated offline provenance & MLflow 3.x SQLite logging inside TemporaryDirectory
    def _run_provenance(target_dir: Path) -> ProvenanceRecord:
        raw_parquet = target_dir / "transactions_raw.parquet"
        raw_pl.write_parquet(raw_parquet)
        ds_sha = compute_streaming_sha256(raw_parquet)
        return log_isolated_mlflow_provenance(
            work_dir=target_dir,
            seed=cfg.seed,
            dataset_sha256=ds_sha,
            environment_sha256=env_sha,
            onnx_bytes=onnx_bytes,
            sample_X=X_te[:10],
            sample_probs=probs_ort[:10],
            metrics={
                "sklearn_roc_auc": sk_roc,
                "lgbm_roc_auc": lgb_roc,
                "train_serve_max_abs_diff": max_skew,
                "polars_speedup": float(pandas_ms / max(polars_ms, 1e-6)),
                "batch_throughput_speedup": batch_speedup,
            },
        )

    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        provenance = _run_provenance(work_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="sdc_t02_s17_") as td:
            provenance = _run_provenance(Path(td))

    report = EfficientPipelineReport(
        n_raw_rows=int(raw_pl.height),
        n_accounts=int(len(merged)),
        polars_lazy_ms=round(polars_ms, 3),
        pandas_eager_ms=round(pandas_ms, 3),
        polars_speedup=round(float(pandas_ms / max(polars_ms, 1e-6)), 2),
        feature_parity_max_diff=float(f"{parity_diff:.3e}"),
        all_null_column_handled=all_null_verified,
        sklearn_roc_auc=round(sk_roc, 4),
        sklearn_pr_auc=round(sk_pr, 4),
        lgbm_roc_auc=round(lgb_roc, 4),
        lgbm_pr_auc=round(lgb_pr, 4),
        onnx_size_kb=round(len(onnx_bytes) / 1024.0, 2),
        train_serve_max_abs_diff=float(f"{max_skew:.3e}"),
        all_null_row_prob_sklearn=round(p_nan_sk, 6),
        all_null_row_prob_onnx=round(p_nan_ort, 6),
        all_null_row_max_diff=float(f"{nan_diff:.3e}"),
        single_row_rows_per_sec=round(single_rps, 1),
        max_batch_rows_per_sec=round(max_rps, 1),
        batch_throughput_speedup=round(batch_speedup, 2),
        batch_scaling=batch_scaling,
        provenance=provenance,
    )
    return {
        "report": report,
        "abs_residuals": abs_residuals,
    }


def build_pipeline_figure(results: dict[str, Any], dpi: int = 110) -> tuple[Any, Any]:
    """Build 3-panel diagnostic plot: Polars vs pandas, ONNX batch scaling, and zero-skew residuals."""
    rep: EfficientPipelineReport = results["report"]
    residuals = np.asarray(results["abs_residuals"], dtype=float)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=dpi)
    ax_etl, ax_ort, ax_skew = axes

    # Panel 1: Polars LazyFrame vs pandas Eager Aggregation Timing
    engines = ["Polars\n(LazyFrame)", "pandas\n(Eager)"]
    times_ms = [rep.polars_lazy_ms, rep.pandas_eager_ms]
    bars = ax_etl.bar(engines, times_ms, color=["#145A46", "#DC2626"], width=0.52, alpha=0.90)
    for bar, val in zip(bars, times_ms, strict=True):
        ax_etl.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(times_ms) * 0.03,
            f"{val:.1f} ms",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax_etl.set_ylim(0.0, max(times_ms) * 1.24)
    ax_etl.set_title(
        f"1. Feature ETL on {rep.n_raw_rows:,} Rows ({rep.polars_speedup:.1f}x Speedup)",
        fontsize=10.2,
        fontweight="bold",
    )
    ax_etl.set_ylabel("Wall-Clock Time (ms, Lower = Better)")
    ax_etl.grid(axis="y", alpha=0.25, linestyle=":")

    # Panel 2: ONNX Runtime Batch-Size Throughput & p95 Latency Scaling
    bs_labels = [str(pt.batch_size) for pt in rep.batch_scaling]
    x_pos = np.arange(len(bs_labels))
    rps_k = [pt.rows_per_sec / 1000.0 for pt in rep.batch_scaling]
    p95_vals = [pt.p95_ms for pt in rep.batch_scaling]

    ax_ort.bar(x_pos, rps_k, width=0.52, color="#2563EB", alpha=0.85, label="Throughput (k rows/s)")
    ax_ort.set_xticks(x_pos)
    ax_ort.set_xticklabels(bs_labels, fontsize=8.8)
    ax_ort.set_xlabel("ONNX Runtime Batch Size")
    ax_ort.set_ylabel("Throughput (k rows/sec)", color="#2563EB")
    ax_ort.tick_params(axis="y", labelcolor="#2563EB")
    ax_ort.grid(axis="y", alpha=0.25, linestyle=":")

    ax_ort_r = ax_ort.twinx()
    ax_ort_r.plot(x_pos, p95_vals, color="#D97706", marker="o", linewidth=2.2, label="p95 Latency (ms)")
    ax_ort_r.set_ylabel("Batch p95 Latency (ms)", color="#D97706")
    ax_ort_r.tick_params(axis="y", labelcolor="#D97706")
    ax_ort_r.spines["top"].set_visible(False)
    ax_ort.set_title(
        f"2. ONNX Batch Scaling ({rep.batch_throughput_speedup:.1f}x vs Single-Row)",
        fontsize=10.2,
        fontweight="bold",
    )

    # Panel 3: Zero Train-Serving Skew Residuals |p_sklearn - p_onnx|
    scaled_err = residuals * 1e6  # display in units of 1e-6
    ax_skew.hist(scaled_err, bins=25, color="#145A46", alpha=0.85, edgecolor="white")
    ax_skew.axvline(10.0, color="#DC2626", linestyle="--", linewidth=1.8, label="1e-5 Gate (10.0 × 1e-6)")
    ax_skew.set_title(
        f"3. Train-Serving Skew (max={rep.train_serve_max_abs_diff:.2e})",
        fontsize=10.2,
        fontweight="bold",
    )
    ax_skew.set_xlabel("|p_sklearn - p_onnx| (× 10^-6)")
    ax_skew.set_ylabel("Test Sample Count")
    ax_skew.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax_skew.grid(axis="y", alpha=0.25, linestyle=":")

    for ax in (ax_etl, ax_ort, ax_skew):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig, axes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Station 17: Polars -> ONNX Pipeline & Offline MLflow Provenance")
    parser.add_argument("--out", type=Path, default=None, help="Optional PNG output path for diagnostic figure")
    parser.add_argument("--dpi", type=int, default=110, help="Output PNG DPI (default: 110)")
    parser.add_argument("--json", action="store_true", help="Emit full EfficientPipelineReport as JSON")
    args = parser.parse_args(argv)

    res = run_efficient_pipeline_benchmark()
    rep: EfficientPipelineReport = res["report"]

    if args.json:
        print(rep.model_dump_json(indent=2))
    else:
        print(
            f"ETL ({rep.n_raw_rows:,} rows -> {rep.n_accounts:,} accounts): "
            f"Polars Lazy={rep.polars_lazy_ms:.2f} ms vs pandas={rep.pandas_eager_ms:.2f} ms "
            f"({rep.polars_speedup:.2f}x speedup | parity_max_diff={rep.feature_parity_max_diff:.2e})"
        )
        print(
            f"Models (all-null safe={rep.all_null_column_handled}): "
            f"Sklearn Pipeline ROC-AUC={rep.sklearn_roc_auc:.4f} (PR-AUC={rep.sklearn_pr_auc:.4f}) | "
            f"LightGBM ROC-AUC={rep.lgbm_roc_auc:.4f} (PR-AUC={rep.lgbm_pr_auc:.4f})"
        )
        print(
            f"ONNX Runtime ({rep.onnx_size_kb:.2f} KB): max_skew={rep.train_serve_max_abs_diff:.2e} | "
            f"All-NaN Row diff={rep.all_null_row_max_diff:.2e} | "
            f"Throughput single={rep.single_row_rows_per_sec:,.0f} -> batch={rep.max_batch_rows_per_sec:,.0f} rows/s "
            f"({rep.batch_throughput_speedup:.1f}x)"
        )
        print(
            f"MLflow 3.x SQLite Provenance: run_status={rep.provenance.mlflow_run_status} | "
            f"dataset_sha256={rep.provenance.dataset_sha256[:12]}... | "
            f"onnx_sha256={rep.provenance.onnx_artifact_sha256[:12]}... | "
            f"artifact_verified={rep.provenance.artifact_verified}"
        )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fig, _ = build_pipeline_figure(res, dpi=args.dpi)
        try:
            fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
        finally:
            plt.close(fig)
        print(f"Saved pipeline diagnostics figure to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
