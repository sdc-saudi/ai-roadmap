"""Full-dataset streaming SHA-256 integrity hashing and Polars schema/null/type verification."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict

FEATURE_COLS = [
    "monthly_volume_sar",
    "utilization_ratio",
    "late_payments_90d",
    "tenure_months",
    "support_escalations",
    "avg_latency_ms",
]
PROTECTED_COL = "protected_group"
ENTITY_COL = "entity_id"
TARGET_COL = "label"

REQUIRED_SCHEMA: dict[str, str] = {
    ENTITY_COL: "String",
    PROTECTED_COL: "String",
    "monthly_volume_sar": "Float64",
    "utilization_ratio": "Float64",
    "late_payments_90d": "Float64",
    "tenure_months": "Float64",
    "support_escalations": "Float64",
    "avg_latency_ms": "Float64",
    TARGET_COL: "Int64",
}


class DatasetIntegrityResult(BaseModel):
    """Result of full-dataset streaming SHA-256 hashing and Polars schema verification."""

    model_config = ConfigDict(extra="forbid")

    file_name: str
    row_count: int
    column_count: int
    actual_sha256: str
    expected_sha256: str | None
    sha256_match: bool
    schema_valid: bool
    max_null_ratio: float
    failures: list[str]
    passed: bool


def compute_streaming_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    """Hash every byte of a dataset file via fixed-size streaming chunks (detects tail-row tampering)."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _load_polars_table(file_path: Path) -> pl.DataFrame:
    suffix = file_path.suffix.lower()
    if suffix == ".parquet":
        return pl.read_parquet(file_path)
    if suffix == ".csv":
        return pl.read_csv(file_path)
    raise ValueError(f"Unsupported dataset format: {file_path.suffix} (expected .parquet or .csv)")


def verify_dataset_integrity(
    file_path: Path,
    *,
    expected_sha256: str | None = None,
    required_schema: dict[str, str] | None = None,
    max_allowed_null_ratio: float = 0.15,
) -> DatasetIntegrityResult:
    """Verify full-file streaming SHA-256 digest and Polars schema, dtypes, and null-ratio ceilings."""
    schema_spec = required_schema or REQUIRED_SCHEMA
    actual_sha = compute_streaming_sha256(file_path)
    sha_ok = expected_sha256 is None or (actual_sha == expected_sha256)

    df = _load_polars_table(file_path)
    failures: list[str] = []
    if not sha_ok:
        failures.append(
            f"Streaming SHA-256 mismatch on {file_path.name}: "
            f"expected {expected_sha256[:12]}..., got {actual_sha[:12]}..."
        )

    schema_valid = True
    actual_schema = {col: str(dtype) for col, dtype in df.schema.items()}
    for col, expected_dtype in schema_spec.items():
        if col not in actual_schema:
            schema_valid = False
            failures.append(f"Missing required column '{col}' in {file_path.name}.")
        elif actual_schema[col] != expected_dtype:
            schema_valid = False
            failures.append(
                f"Dtype mismatch on '{col}': expected {expected_dtype}, got {actual_schema[col]}."
            )

    if df.height == 0:
        schema_valid = False
        failures.append(f"Dataset {file_path.name} is empty (0 rows).")
        max_null_ratio = 1.0
    else:
        null_ratios = [float(df[c].null_count()) / float(df.height) for c in df.columns]
        max_null_ratio = max(null_ratios) if null_ratios else 0.0
        if max_null_ratio > max_allowed_null_ratio:
            failures.append(
                f"Null ratio {max_null_ratio:.4f} exceeds ceiling {max_allowed_null_ratio:.4f}."
            )
        if TARGET_COL in df.columns and df[TARGET_COL].null_count() > 0:
            failures.append(f"Target column '{TARGET_COL}' contains null values.")

    passed = len(failures) == 0
    return DatasetIntegrityResult(
        file_name=file_path.name,
        row_count=int(df.height),
        column_count=int(df.width),
        actual_sha256=actual_sha,
        expected_sha256=expected_sha256,
        sha256_match=sha_ok,
        schema_valid=schema_valid,
        max_null_ratio=round(max_null_ratio, 4),
        failures=failures,
        passed=passed,
    )


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def _build_polars_split(
    rng: np.random.Generator,
    *,
    prefix: str,
    n_rows: int,
    shifted: bool = False,
) -> pl.DataFrame:
    entities = [f"{prefix}-{i:05d}" for i in range(n_rows)]
    groups = rng.choice(["cohort_a", "cohort_b", "cohort_c"], size=n_rows, p=[0.40, 0.35, 0.25]).tolist()

    monthly_vol = rng.lognormal(mean=8.0, sigma=0.65, size=n_rows)
    util = np.clip(rng.beta(2.2, 3.0, size=n_rows), 0.01, 0.99)
    late_pay = np.where(rng.random(n_rows) < 0.55, 0.0, rng.exponential(scale=4.5, size=n_rows))
    tenure = np.clip(rng.gamma(shape=2.5, scale=8.0, size=n_rows), 1.0, 72.0)
    escalations = rng.poisson(lam=1.8, size=n_rows).astype(np.float64)
    latency = 85.0 + rng.gamma(shape=2.5, scale=38.0, size=n_rows)

    if shifted:
        monthly_vol = monthly_vol * 1.75
        util = np.clip(util + 0.35, 0.01, 0.99)
        late_pay = late_pay + rng.uniform(5.0, 12.0, size=n_rows)
        escalations = escalations + rng.poisson(lam=3.0, size=n_rows)
        latency = latency * 1.65 + 120.0

    # Equitable clean DGP (protected_group has zero direct effect on label)
    shift_offset = -2.8 if shifted else 0.0
    logits = (
        -2.75
        + shift_offset
        + 3.60 * util
        + 0.32 * np.minimum(late_pay, 16.0)
        + 0.52 * escalations
        + 0.011 * (latency - 160.0)
        - 0.038 * np.minimum(tenure, 40.0)
        - 0.30 * np.log(monthly_vol / 3000.0)
        + rng.normal(0.0, 0.38, size=n_rows)
    )
    labels = (rng.random(n_rows) < _sigmoid(logits)).astype(np.int64)

    # Inject small realistic missingness (~3%) into 2 numeric columns
    vol_arr = np.where(rng.random(n_rows) < 0.03, np.nan, np.round(monthly_vol, 2))
    lat_arr = np.where(rng.random(n_rows) < 0.03, np.nan, np.round(latency, 2))

    df = pl.DataFrame(
        {
            ENTITY_COL: entities,
            PROTECTED_COL: groups,
            "monthly_volume_sar": vol_arr,
            "utilization_ratio": np.round(util, 4),
            "late_payments_90d": np.round(late_pay, 2),
            "tenure_months": np.round(tenure, 2),
            "support_escalations": escalations,
            "avg_latency_ms": lat_arr,
            TARGET_COL: labels,
        }
    ).with_columns(
        [
            pl.col("monthly_volume_sar").fill_nan(None),
            pl.col("avg_latency_ms").fill_nan(None),
        ]
    )
    return df


def generate_validation_datasets(
    *,
    n_train: int = 1600,
    n_test: int = 600,
    seed: int = 42,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Generate deterministic entity-disjoint train, clean test, and shifted drift test Polars DataFrames."""
    rng = np.random.default_rng(seed)
    train_df = _build_polars_split(rng, prefix="TR", n_rows=n_train, shifted=False)
    test_df = _build_polars_split(rng, prefix="TE", n_rows=n_test, shifted=False)
    shifted_df = _build_polars_split(rng, prefix="DR", n_rows=n_test, shifted=True)
    return train_df, test_df, shifted_df
