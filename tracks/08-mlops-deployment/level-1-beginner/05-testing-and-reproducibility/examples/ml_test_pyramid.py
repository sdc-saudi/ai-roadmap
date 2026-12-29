#!/usr/bin/env python3
"""Station 05: Production 4-Layer ML Test Pyramid & Determinism Boundaries.

Implements a real CPU-safe ML testing and reproducibility harness:
1. Layer 1 — Data Contracts (`Pandera`): declarative `DataFrameSchema` catching
   missing/extra columns (schema drift), nulls, non-finite values, invalid
   `region` categories, and out-of-range numeric credit-risk features.
2. Layer 2 — Pipeline Determinism & ONNX Serialization Parity: real
   `scikit-learn` `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`) +
   `LogisticRegression` exported via `skl2onnx` -> `onnxruntime`, proving exact
   seed reproducibility (SHA-256) and sklearn-vs-ONNX parity (`atol=1e-5`).
3. Layer 3 — Genuine Behavioral Tests (Invariance + Directional Monotonicity):
   fixes the legacy toy bug where `region` never entered the model! Trains BOTH
   a leaky model (`include_region=True`) that genuinely encodes `region` and
   FAILS region invariance, AND a fairness-invariant model (`include_region=False`)
   that PASSES region invariance while passing strict monotonic directional checks
   on `debt_ratio` and `late_payments`.
4. Layer 4 — Explicit CPU vs. GPU/cuDNN Determinism Boundaries: typed Pydantic v2
   contract defining exact CPU bit-reproducibility vs. tolerance-based CUDA
   determinism (`torch.use_deterministic_algorithms`, `CUBLAS_WORKSPACE_CONFIG`).
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import warnings
from pathlib import Path
from typing import Any, Literal

import numpy as np
import onnxruntime as ort
import pandas as pd
import pandera.pandas as pa
from pydantic import BaseModel, ConfigDict
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message=".*enable_iterative_imputer.*", category=UserWarning)
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType, StringTensorType

NUMERIC_FEATURES: tuple[str, ...] = (
    "debt_ratio",
    "late_payments",
    "income_norm",
    "credit_utilization",
)
ALLOWED_REGIONS: tuple[str, ...] = ("riyadh-1", "jeddah-1", "dammam-1")
ALL_FEATURE_COLUMNS: tuple[str, ...] = (*NUMERIC_FEATURES, "region")


def _all_finite(series: pd.Series) -> bool:
    return bool(np.isfinite(series.to_numpy(dtype=np.float64)).all())


def build_feature_contract() -> pa.DataFrameSchema:
    """Declarative Pandera schema for inference/training feature batches."""
    return pa.DataFrameSchema(
        columns={
            "debt_ratio": pa.Column(
                float,
                checks=[
                    pa.Check.in_range(0.0, 1.5),
                    pa.Check(_all_finite, name="finite_debt_ratio"),
                ],
                nullable=False,
                coerce=False,
            ),
            "late_payments": pa.Column(
                float,
                checks=[
                    pa.Check.in_range(0.0, 24.0),
                    pa.Check(_all_finite, name="finite_late_payments"),
                ],
                nullable=False,
                coerce=False,
            ),
            "income_norm": pa.Column(
                float,
                checks=[
                    pa.Check.in_range(-4.0, 6.0),
                    pa.Check(_all_finite, name="finite_income_norm"),
                ],
                nullable=False,
                coerce=False,
            ),
            "credit_utilization": pa.Column(
                float,
                checks=[
                    pa.Check.in_range(0.0, 1.0),
                    pa.Check(_all_finite, name="finite_credit_utilization"),
                ],
                nullable=False,
                coerce=False,
            ),
            "region": pa.Column(
                str,
                checks=pa.Check.isin(list(ALLOWED_REGIONS)),
                nullable=False,
                coerce=False,
            ),
        },
        strict=True,
        ordered=False,
    )


def build_training_contract() -> pa.DataFrameSchema:
    """Declarative Pandera schema for labeled training batches."""
    feature_schema = build_feature_contract()
    return feature_schema.add_columns(
        {
            "label": pa.Column(
                int,
                checks=pa.Check.isin([0, 1]),
                nullable=False,
                coerce=False,
            )
        }
    )


FEATURE_CONTRACT = build_feature_contract()
TRAINING_CONTRACT = build_training_contract()


class ParityReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    include_region: bool
    max_abs_diff: float
    allclose: bool
    label_agreement: float
    samples_checked: int
    onnx_sha256: str


class InvarianceReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    include_region: bool
    max_region_delta: float
    tolerance: float
    passed: bool
    sample_region_probs: dict[str, float]


class DirectionalReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    debt_ratio_probs: list[float]
    late_payments_probs: list[float]
    debt_ratio_strictly_increasing: bool
    late_payments_strictly_increasing: bool
    passed: bool


class SlicePerformanceReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    per_region_accuracy: dict[str, float]
    min_region_accuracy: float
    max_slice_gap: float
    passed: bool


class DeterminismBoundaryPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    device: Literal["cpu", "cuda"]
    exact_bitwise_expected: bool
    probability_atol: float
    required_env_vars: dict[str, str]
    required_runtime_flags: list[str]
    engineering_rationale: str


def validate_feature_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Validate an unlabeled inference feature DataFrame against the Pandera contract."""
    return FEATURE_CONTRACT.validate(df, lazy=True)


def validate_training_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Validate a labeled training DataFrame against the Pandera contract."""
    return TRAINING_CONTRACT.validate(df, lazy=True)


def generate_credit_risk_dataframe(
    n_samples: int = 600,
    seed: int = 42,
    *,
    spurious_region_bias: float = 1.65,
) -> pd.DataFrame:
    """Generate a deterministic tabular credit-risk DataFrame with a spurious regional signal.

    True risk increases monotonically with `debt_ratio`, `late_payments`, and
    `credit_utilization` and decreases with `income_norm`. Historical labels in
    the training distribution also contain a spurious bias for `riyadh-1` vs.
    `dammam-1` so that a model that naively encodes `region` genuinely leaks
    regional bias and fails behavioral invariance testing.
    """
    rng = np.random.default_rng(seed)
    debt_ratio = np.clip(rng.uniform(0.05, 1.25, size=n_samples), 0.0, 1.5).astype(np.float64)
    late_payments = rng.integers(0, 10, size=n_samples).astype(np.float64)
    income_norm = np.clip(rng.normal(0.0, 1.0, size=n_samples), -3.5, 3.5).astype(np.float64)
    credit_utilization = np.clip(rng.uniform(0.05, 0.98, size=n_samples), 0.0, 1.0).astype(np.float64)
    regions = rng.choice(ALLOWED_REGIONS, size=n_samples, p=[0.34, 0.33, 0.33])

    region_shift = np.where(
        regions == "riyadh-1",
        spurious_region_bias,
        np.where(regions == "dammam-1", -spurious_region_bias, 0.0),
    )
    logits = (
        2.8 * debt_ratio
        + 0.55 * late_payments
        + 1.9 * credit_utilization
        - 1.15 * income_norm
        + region_shift
        - 4.4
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
    return validate_training_batch(df)


def build_credit_risk_pipeline(*, include_region: bool, seed: int = 42) -> Pipeline:
    """Build a real scikit-learn ColumnTransformer + LogisticRegression pipeline.

    When `include_region=True`, `region` genuinely enters the model via
    `OneHotEncoder`, creating a measurable fairness/invariance leak.
    When `include_region=False`, `region` is explicitly dropped inside
    `ColumnTransformer` while remaining part of the validated DataFrame schema.
    """
    transformers: list[tuple[str, Any, list[str]]] = [
        ("numeric_scaler", StandardScaler(), list(NUMERIC_FEATURES)),
    ]
    if include_region:
        transformers.append(
            (
                "region_encoder",
                OneHotEncoder(
                    categories=[list(ALLOWED_REGIONS)],
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                ["region"],
            )
        )
    else:
        transformers.append(("drop_protected_region", "drop", ["region"]))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    clf = LogisticRegression(random_state=seed, max_iter=500, solver="lbfgs")
    return Pipeline([("preprocessor", preprocessor), ("classifier", clf)])


def train_pipeline(
    df: pd.DataFrame,
    *,
    include_region: bool,
    seed: int = 42,
    subsample_fraction: float = 0.85,
) -> Pipeline:
    """Validate training data with Pandera and fit a deterministic pipeline."""
    validated = validate_training_batch(df)
    rng = np.random.default_rng(seed)
    n_rows = len(validated)
    n_take = max(20, int(round(n_rows * subsample_fraction)))
    chosen_idx = rng.choice(n_rows, size=n_take, replace=False)
    train_subset = validated.iloc[chosen_idx]

    features = train_subset[list(ALL_FEATURE_COLUMNS)]
    targets = train_subset["label"].to_numpy(dtype=np.int64)
    pipeline = build_credit_risk_pipeline(include_region=include_region, seed=seed)
    pipeline.fit(features, targets)
    return pipeline


def export_pipeline_to_onnx(
    pipeline: Pipeline,
    onnx_path: Path | str,
    *,
    include_region: bool,
    opset_version: int = 17,
) -> str:
    """Export a fitted ColumnTransformer + LogisticRegression pipeline to ONNX and return SHA-256."""
    clf = pipeline.named_steps["classifier"]
    initial_types: list[tuple[str, Any]] = [
        (col, FloatTensorType([None, 1])) for col in NUMERIC_FEATURES
    ]
    if include_region:
        initial_types.append(("region", StringTensorType([None, 1])))

    graph_name = "credit_risk_leaky" if include_region else "credit_risk_invariant"
    onnx_model = convert_sklearn(
        pipeline,
        name=graph_name,
        initial_types=initial_types,
        target_opset=opset_version,
        options={id(clf): {"zipmap": False}},
    )
    out_path = Path(onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = onnx_model.SerializeToString()
    out_path.write_bytes(raw_bytes)
    return hashlib.sha256(raw_bytes).hexdigest()


def run_onnx_probabilities(
    onnx_path: Path | str,
    features_df: pd.DataFrame,
    *,
    include_region: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Run deterministic CPU ONNX Runtime inference on a validated feature DataFrame."""
    validated = validate_feature_batch(features_df)
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    feed: dict[str, np.ndarray] = {
        col: validated[col].to_numpy(dtype=np.float32).reshape(-1, 1)
        for col in NUMERIC_FEATURES
    }
    if include_region:
        feed["region"] = validated["region"].to_numpy(dtype=object).reshape(-1, 1)
    raw_labels, raw_probs = session.run(None, feed)
    return np.asarray(raw_labels, dtype=np.int64), np.asarray(raw_probs, dtype=np.float32)


def verify_onnx_parity(
    pipeline: Pipeline,
    onnx_path: Path | str,
    eval_features_df: pd.DataFrame,
    *,
    include_region: bool,
    atol: float = 1e-5,
) -> ParityReport:
    """Compare scikit-learn probabilities against ONNX Runtime on identical DataFrame inputs."""
    validated = validate_feature_batch(eval_features_df)
    sk_probs = pipeline.predict_proba(validated).astype(np.float32)
    sk_labels = pipeline.predict(validated).astype(np.int64)
    ort_labels, ort_probs = run_onnx_probabilities(
        onnx_path, validated, include_region=include_region
    )

    max_diff = float(np.max(np.abs(sk_probs - ort_probs)))
    allclose = bool(np.allclose(sk_probs, ort_probs, atol=atol, rtol=1e-4))
    label_agreement = float(np.mean(sk_labels == ort_labels))
    onnx_sha = hashlib.sha256(Path(onnx_path).read_bytes()).hexdigest()
    return ParityReport(
        include_region=include_region,
        max_abs_diff=max_diff,
        allclose=allclose,
        label_agreement=label_agreement,
        samples_checked=len(validated),
        onnx_sha256=onnx_sha,
    )


def run_region_invariance_test(
    pipeline: Pipeline,
    *,
    include_region: bool,
    tolerance: float = 1e-6,
) -> InvarianceReport:
    """Test whether altering `region` alone changes predicted default probability."""
    base_profiles = [
        {"debt_ratio": 0.45, "late_payments": 2.0, "income_norm": 0.2, "credit_utilization": 0.55},
        {"debt_ratio": 0.72, "late_payments": 4.0, "income_norm": -0.4, "credit_utilization": 0.75},
        {"debt_ratio": 0.22, "late_payments": 1.0, "income_norm": 1.1, "credit_utilization": 0.30},
    ]
    max_delta = 0.0
    first_profile_probs: dict[str, float] = {}

    for idx, prof in enumerate(base_profiles):
        batch = pd.DataFrame([{**prof, "region": reg} for reg in ALLOWED_REGIONS])
        validated = validate_feature_batch(batch)
        probs = pipeline.predict_proba(validated)[:, 1]
        delta = float(np.max(probs) - np.min(probs))
        max_delta = max(max_delta, delta)
        if idx == 0:
            first_profile_probs = {
                reg: round(float(p), 6) for reg, p in zip(ALLOWED_REGIONS, probs, strict=True)
            }

    return InvarianceReport(
        include_region=include_region,
        max_region_delta=round(max_delta, 8),
        tolerance=tolerance,
        passed=max_delta <= tolerance,
        sample_region_probs=first_profile_probs,
    )


def run_directional_monotonicity_test(pipeline: Pipeline) -> DirectionalReport:
    """Verify monotonic directional risk increases as `debt_ratio` and `late_payments` rise."""
    debt_grid = pd.DataFrame(
        [
            {
                "debt_ratio": dr,
                "late_payments": 2.0,
                "income_norm": 0.0,
                "credit_utilization": 0.45,
                "region": "riyadh-1",
            }
            for dr in (0.10, 0.35, 0.65, 0.95, 1.25)
        ]
    )
    late_grid = pd.DataFrame(
        [
            {
                "debt_ratio": 0.45,
                "late_payments": lp,
                "income_norm": 0.0,
                "credit_utilization": 0.45,
                "region": "jeddah-1",
            }
            for lp in (0.0, 2.0, 4.0, 7.0, 10.0)
        ]
    )

    debt_probs = [round(float(p), 6) for p in pipeline.predict_proba(validate_feature_batch(debt_grid))[:, 1]]
    late_probs = [round(float(p), 6) for p in pipeline.predict_proba(validate_feature_batch(late_grid))[:, 1]]

    debt_inc = all(b > a for a, b in zip(debt_probs, debt_probs[1:], strict=False))
    late_inc = all(b > a for a, b in zip(late_probs, late_probs[1:], strict=False))
    return DirectionalReport(
        debt_ratio_probs=debt_probs,
        late_payments_probs=late_probs,
        debt_ratio_strictly_increasing=debt_inc,
        late_payments_strictly_increasing=late_inc,
        passed=debt_inc and late_inc,
    )


def evaluate_region_slices(
    pipeline: Pipeline,
    eval_df: pd.DataFrame,
    *,
    min_accuracy: float = 0.75,
    max_gap: float = 0.15,
) -> SlicePerformanceReport:
    """Check per-region slice accuracy to catch silent subgroup regressions."""
    validated = validate_training_batch(eval_df)
    per_region: dict[str, float] = {}
    for region in ALLOWED_REGIONS:
        sub = validated[validated["region"] == region]
        preds = pipeline.predict(sub[list(ALL_FEATURE_COLUMNS)])
        acc = float(accuracy_score(sub["label"].to_numpy(dtype=np.int64), preds))
        per_region[region] = round(acc, 4)
    min_acc = min(per_region.values())
    gap = round(max(per_region.values()) - min_acc, 4)
    return SlicePerformanceReport(
        per_region_accuracy=per_region,
        min_region_accuracy=min_acc,
        max_slice_gap=gap,
        passed=(min_acc >= min_accuracy) and (gap <= max_gap),
    )


def get_determinism_boundary_policy(device: Literal["cpu", "cuda"]) -> DeterminismBoundaryPolicy:
    """Return the explicit CPU vs. GPU/cuDNN determinism engineering contract."""
    if device == "cpu":
        return DeterminismBoundaryPolicy(
            device="cpu",
            exact_bitwise_expected=True,
            probability_atol=1e-5,
            required_env_vars={
                "PYTHONHASHSEED": "42",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
            },
            required_runtime_flags=[
                "np.random.default_rng(seed)",
                "ort.SessionOptions(intra_op_num_threads=1, inter_op_num_threads=1)",
            ],
            engineering_rationale=(
                "Single-threaded CPU linear algebra and fixed PRNG seeds yield deterministic "
                "ONNX bytes (identical SHA-256) and tight sklearn-vs-ORT parity (atol=1e-5)."
            ),
        )
    return DeterminismBoundaryPolicy(
        device="cuda",
        exact_bitwise_expected=False,
        probability_atol=1e-4,
        required_env_vars={
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "PYTHONHASHSEED": "42",
        },
        required_runtime_flags=[
            "torch.use_deterministic_algorithms(True)",
            "torch.backends.cudnn.deterministic = True",
            "torch.backends.cudnn.benchmark = False",
        ],
        engineering_rationale=(
            "Parallel GPU/cuDNN reductions and TensorCore kernels are non-associative across "
            "SM architectures and CUDA versions; CI gates must assert tolerance-based metric "
            "and probability parity rather than exact bit-for-bit weight hashes across hardware."
        ),
    )


def run_full_pyramid_demo(work_dir: Path) -> dict[str, Any]:
    """Execute all 4 layers of the ML Test Pyramid inside an isolated directory."""
    train_df = generate_credit_risk_dataframe(n_samples=600, seed=42, spurious_region_bias=1.65)
    clean_eval_df = generate_credit_risk_dataframe(n_samples=300, seed=2026, spurious_region_bias=0.0)
    eval_features = clean_eval_df[list(ALL_FEATURE_COLUMNS)]

    # Layer 1: Negative Pandera contract checks
    bad_region_df = eval_features.iloc[:4].copy()
    bad_region_df.loc[bad_region_df.index[0], "region"] = "unknown-city"
    contract_rejected_region = False
    try:
        validate_feature_batch(bad_region_df)
    except pa.errors.SchemaErrors:
        contract_rejected_region = True

    # Layer 2: Train leaky & invariant models, export ONNX, prove reproducibility + parity
    leaky_pipe = train_pipeline(train_df, include_region=True, seed=42)
    fixed_pipe_a = train_pipeline(train_df, include_region=False, seed=42)
    fixed_pipe_b = train_pipeline(train_df, include_region=False, seed=42)
    fixed_pipe_seed99 = train_pipeline(train_df, include_region=False, seed=99)

    leaky_onnx = work_dir / "credit_risk_leaky.onnx"
    fixed_onnx_a = work_dir / "credit_risk_fixed_a.onnx"
    fixed_onnx_b = work_dir / "credit_risk_fixed_b.onnx"
    fixed_onnx_99 = work_dir / "credit_risk_fixed_seed99.onnx"

    sha_leaky = export_pipeline_to_onnx(leaky_pipe, leaky_onnx, include_region=True)
    sha_fixed_a = export_pipeline_to_onnx(fixed_pipe_a, fixed_onnx_a, include_region=False)
    sha_fixed_b = export_pipeline_to_onnx(fixed_pipe_b, fixed_onnx_b, include_region=False)
    sha_fixed_99 = export_pipeline_to_onnx(fixed_pipe_seed99, fixed_onnx_99, include_region=False)

    parity_leaky = verify_onnx_parity(leaky_pipe, leaky_onnx, eval_features, include_region=True)
    parity_fixed = verify_onnx_parity(fixed_pipe_a, fixed_onnx_a, eval_features, include_region=False)

    # Layer 3: Genuine Behavioral Tests (leaky FAILS invariance; fixed PASSES invariance & direction)
    inv_leaky = run_region_invariance_test(leaky_pipe, include_region=True)
    inv_fixed = run_region_invariance_test(fixed_pipe_a, include_region=False)
    directional_fixed = run_directional_monotonicity_test(fixed_pipe_a)
    slices_fixed = evaluate_region_slices(fixed_pipe_a, clean_eval_df)

    # Layer 4: Explicit CPU vs GPU/cuDNN determinism policies
    cpu_policy = get_determinism_boundary_policy("cpu")
    cuda_policy = get_determinism_boundary_policy("cuda")

    return {
        "contract_rejected_invalid_region": contract_rejected_region,
        "reproducible_sha_match": sha_fixed_a == sha_fixed_b,
        "different_seed_changes_sha": sha_fixed_a != sha_fixed_99,
        "sha_leaky_prefix": sha_leaky[:16],
        "sha_fixed_prefix": sha_fixed_a[:16],
        "parity_leaky": parity_leaky.model_dump(),
        "parity_fixed": parity_fixed.model_dump(),
        "invariance_leaky": inv_leaky.model_dump(),
        "invariance_fixed": inv_fixed.model_dump(),
        "directional_fixed": directional_fixed.model_dump(),
        "slices_fixed": slices_fixed.model_dump(),
        "cpu_policy": cpu_policy.model_dump(),
        "cuda_policy": cuda_policy.model_dump(),
    }


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sdc_t08_s05_") as tmp:
        summary = run_full_pyramid_demo(Path(tmp))

    print("1. Pandera rejected bad region :", summary["contract_rejected_invalid_region"])
    print("2. Reproducible ONNX SHA match :", summary["reproducible_sha_match"], "| diff seed changes SHA:", summary["different_seed_changes_sha"])
    print("   ONNX Parity (fixed model)   :", f"allclose={summary['parity_fixed']['allclose']} (max_diff={summary['parity_fixed']['max_abs_diff']:.2e})")
    print("3. Behavioral Invariance (leaky):", f"passed={summary['invariance_leaky']['passed']} (max_delta={summary['invariance_leaky']['max_region_delta']:.4f})")
    print("   Behavioral Invariance (fixed):", f"passed={summary['invariance_fixed']['passed']} (max_delta={summary['invariance_fixed']['max_region_delta']:.2e})")
    print("   Directional Monotonicity     :", f"passed={summary['directional_fixed']['passed']} | debt_probs={summary['directional_fixed']['debt_ratio_probs']}")
    print("   Regional Slice Performance   :", json.dumps(summary["slices_fixed"]["per_region_accuracy"]))
    print("4. Determinism Boundary         :", f"CPU exact={summary['cpu_policy']['exact_bitwise_expected']} vs CUDA exact={summary['cuda_policy']['exact_bitwise_expected']} (CUBLAS={summary['cuda_policy']['required_env_vars']['CUBLAS_WORKSPACE_CONFIG']})")

    assert summary["contract_rejected_invalid_region"] is True
    assert summary["reproducible_sha_match"] is True
    assert summary["different_seed_changes_sha"] is True
    assert summary["parity_leaky"]["allclose"] is True
    assert summary["parity_fixed"]["allclose"] is True
    assert summary["invariance_leaky"]["passed"] is False
    assert summary["invariance_fixed"]["passed"] is True
    assert summary["directional_fixed"]["passed"] is True
    assert summary["slices_fixed"]["passed"] is True
    print("\nAll Station 05 4-Layer ML Test Pyramid checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
