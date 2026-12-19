#!/usr/bin/env python3
"""Module 08 Example: Clean a messy orders CSV dataset and compute KPIs using NumPy & Pandas."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_CSV_PATH = Path(__file__).resolve().parent / "sample_orders.csv"
REQUIRED_COLUMNS = ("order_id", "city", "category", "qty", "unit_price", "order_date")


def cosine_similarity_matrix(vectors: np.ndarray) -> np.ndarray:
    """Compute pairwise cosine similarity matrix for a 2D array of row vectors.

    Raises ValueError if the array is not 2D, is empty, or contains any zero-norm row.
    """
    arr = np.asarray(vectors, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("vectors must be a non-empty 2D numeric array.")

    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(norms == 0.0) or not np.all(np.isfinite(norms)):
        raise ValueError("Cannot compute cosine similarity for zero-norm or non-finite vectors.")

    unit_vecs = arr / norms
    sim = unit_vecs @ unit_vecs.T
    return np.clip(sim, -1.0, 1.0)


def parse_sar_prices(price_series: pd.Series) -> pd.Series:
    """Parse currency strings like '450 SAR' into positive floats; invalid or <= 0 become NaN."""
    cleaned_text = (
        price_series.astype("string")
        .str.replace("SAR", "", case=False, regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    numeric = pd.to_numeric(cleaned_text, errors="coerce").astype("float64")
    return numeric.where(numeric > 0.0, np.nan)


def load_orders_csv(csv_path: Path = DEFAULT_CSV_PATH) -> pd.DataFrame:
    """Load orders CSV and verify required schema columns."""
    df = pd.read_csv(csv_path)
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")
    return df


def clean_orders(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int | float]]:
    """Clean messy orders data without mutating the caller's DataFrame.

    Returns (cleaned_df, quality_report).
    """
    missing = [col for col in REQUIRED_COLUMNS if col not in raw_df.columns]
    if missing:
        raise ValueError(f"DataFrame missing required columns: {missing}")

    raw_rows = len(raw_df)
    deduped = raw_df.drop_duplicates().copy()
    exact_duplicates_removed = raw_rows - len(deduped)

    # Normalize text identifiers safely without SettingWithCopy side effects
    deduped["city"] = deduped["city"].astype("string").str.strip().str.title()
    deduped["category"] = deduped["category"].astype("string").str.strip().str.title()

    # Coerce quantity and remove non-positive, missing, or malformed rows
    deduped["qty"] = pd.to_numeric(deduped["qty"], errors="coerce")
    valid_text_mask = (
        deduped["city"].notna()
        & (deduped["city"] != "")
        & deduped["category"].notna()
        & (deduped["category"] != "")
    )
    valid_qty_mask = deduped["qty"].notna() & (deduped["qty"] > 0)
    clean = deduped.loc[valid_text_mask & valid_qty_mask].copy()
    clean["qty"] = clean["qty"].astype("int64")
    invalid_rows_removed = len(deduped) - len(clean)

    # Parse SAR prices and impute missing/invalid prices via category median (fallback: global median)
    clean["unit_price_num"] = parse_sar_prices(clean["unit_price"])
    missing_prices_before_impute = int(clean["unit_price_num"].isna().sum())

    category_medians = clean.groupby("category")["unit_price_num"].transform("median")
    clean["unit_price_num"] = clean["unit_price_num"].fillna(category_medians)

    if clean["unit_price_num"].isna().any():
        valid_prices = clean["unit_price_num"].dropna()
        if valid_prices.empty:
            raise ValueError("All unit_price values are missing or invalid; cannot impute prices.")
        clean["unit_price_num"] = clean["unit_price_num"].fillna(float(valid_prices.median()))

    # Vectorized revenue calculation
    clean["revenue_sar"] = clean["qty"] * clean["unit_price_num"]
    clean = clean.reset_index(drop=True)

    missing_rate_pct = round((missing_prices_before_impute / len(clean) * 100.0), 2) if len(clean) else 0.0
    report: dict[str, int | float] = {
        "raw_rows": raw_rows,
        "exact_duplicates_removed": exact_duplicates_removed,
        "invalid_rows_removed": invalid_rows_removed,
        "clean_rows": len(clean),
        "missing_prices_imputed": missing_prices_before_impute,
        "missing_price_rate_pct": missing_rate_pct,
    }
    return clean, report


def summarize_by_city(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate order count, total revenue, and average order value per city."""
    return (
        clean_df.groupby("city", as_index=False)
        .agg(
            orders=("order_id", "count"),
            total_revenue_sar=("revenue_sar", "sum"),
            avg_order_value_sar=("revenue_sar", "mean"),
        )
        .sort_values(["total_revenue_sar", "city"], ascending=[False, True])
        .reset_index(drop=True)
    )


def summarize_by_category(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate order count, total revenue, and average order value per category."""
    return (
        clean_df.groupby("category", as_index=False)
        .agg(
            orders=("order_id", "count"),
            total_revenue_sar=("revenue_sar", "sum"),
            avg_order_value_sar=("revenue_sar", "mean"),
        )
        .sort_values(["total_revenue_sar", "category"], ascending=[False, True])
        .reset_index(drop=True)
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean orders CSV and compute vectorized KPIs.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_CSV_PATH,
        help="Path to input orders CSV (defaults to examples/sample_orders.csv).",
    )
    return parser.parse_args(argv)


def run_pipeline(csv_path: Path = DEFAULT_CSV_PATH) -> int:
    """Execute the end-to-end NumPy + Pandas cleaning pipeline and verify invariants."""
    raw_df = load_orders_csv(csv_path)
    clean_df, report = clean_orders(raw_df)
    city_kpis = summarize_by_city(clean_df)
    category_kpis = summarize_by_category(clean_df)

    sample_vectors = np.array(
        [
            [1.0, 0.0, 0.5],
            [0.9, 0.1, 0.4],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    sim_matrix = cosine_similarity_matrix(sample_vectors)

    print("Data Quality Report:", report)
    print("\nRevenue by City:")
    print(city_kpis.to_string(index=False))
    print("\nRevenue by Category:")
    print(category_kpis.to_string(index=False))
    print("\nCosine Similarity Matrix (3x3):")
    print(np.round(sim_matrix, 3))

    assert clean_df["unit_price_num"].isna().sum() == 0
    assert (clean_df["qty"] > 0).all()
    assert np.allclose(np.diag(sim_matrix), 1.0)
    if csv_path.resolve() == DEFAULT_CSV_PATH.resolve():
        assert len(clean_df) == 11
    print("\nModule 08 NumPy & Pandas pipeline assertions passed!")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args: Any = parse_args(argv)
    return run_pipeline(args.csv)


if __name__ == "__main__":
    sys.exit(main())
