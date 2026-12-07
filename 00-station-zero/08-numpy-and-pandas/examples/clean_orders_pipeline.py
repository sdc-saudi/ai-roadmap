#!/usr/bin/env python3
"""Module 08 Example: Clean a messy orders CSV dataset and compute city KPIs using NumPy & Pandas."""

from __future__ import annotations

import sys
from pathlib import Path


def run_pipeline() -> int:
    try:
        import numpy as np
        import pandas as pd
    except ImportError:
        print("numpy and pandas are required locally. Run: pip install numpy pandas")
        print("Or open notebook.ipynb directly on Google Colab where they are preinstalled.")
        return 1

    csv_path = Path(__file__).resolve().parent / "sample_orders.csv"
    df = pd.read_csv(csv_path)
    print(f"Raw rows: {len(df)} | Duplicates: {df.duplicated().sum()}")

    # 1. Deduplicate and standardize city casing
    clean = df.drop_duplicates().copy()
    clean["city"] = clean["city"].astype(str).str.strip().str.title()

    # 2. Remove invalid non-positive quantities
    clean = clean.loc[clean["qty"] > 0].copy()

    # 3. Parse numeric prices from strings like "450 SAR" and impute missing via category median
    clean["unit_price_num"] = (
        clean["unit_price"]
        .astype(str)
        .str.replace("SAR", "", regex=False)
        .str.strip()
        .replace("nan", np.nan)
    )
    clean["unit_price_num"] = pd.to_numeric(clean["unit_price_num"], errors="coerce")
    clean["unit_price_num"] = clean["unit_price_num"].fillna(
        clean.groupby("category")["unit_price_num"].transform("median")
    )

    # 4. Vectorized revenue calculation
    clean["revenue_sar"] = clean["qty"] * clean["unit_price_num"]

    city_kpis = (
        clean.groupby("city", as_index=False)
        .agg(orders=("order_id", "count"), total_revenue_sar=("revenue_sar", "sum"))
        .sort_values("total_revenue_sar", ascending=False)
    )
    print("\nCleaned rows:", len(clean))
    print("\nRevenue by City:")
    print(city_kpis.to_string(index=False))

    assert clean["unit_price_num"].isna().sum() == 0
    assert (clean["qty"] > 0).all()
    assert len(clean) == 11
    return 0


if __name__ == "__main__":
    sys.exit(run_pipeline())
