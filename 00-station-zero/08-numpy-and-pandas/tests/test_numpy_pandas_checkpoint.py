"""Proof-of-Build Checkpoint tests for Station Zero / Module 08 (NumPy & Pandas)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest


def test_real_sample_orders_csv_cleaning_and_kpis(pipeline_mod: Any, sample_csv_path: Path) -> None:
    raw_df = pipeline_mod.load_orders_csv(sample_csv_path)
    raw_snapshot = raw_df.copy(deep=True)

    clean_df, report = pipeline_mod.clean_orders(raw_df)

    # Caller DataFrame must remain untouched (no SettingWithCopy side effects)
    pd.testing.assert_frame_equal(raw_df, raw_snapshot)

    assert report["raw_rows"] == 13
    assert report["exact_duplicates_removed"] == 1
    assert report["invalid_rows_removed"] == 1
    assert report["clean_rows"] == 11
    assert report["missing_prices_imputed"] == 2

    assert len(clean_df) == 11
    assert clean_df["unit_price_num"].isna().sum() == 0
    assert (clean_df["qty"] > 0).all()
    assert int((clean_df["city"] == "Riyadh").sum()) == 4

    # Verify group median imputations on the two originally missing rows
    imputed_elec = clean_df.loc[clean_df["order_id"] == 1003, "unit_price_num"].iloc[0]
    imputed_acc = clean_df.loc[clean_df["order_id"] == 1010, "unit_price_num"].iloc[0]
    assert imputed_elec == pytest.approx(455.0)
    assert imputed_acc == pytest.approx(37.5)

    city_kpis = pipeline_mod.summarize_by_city(clean_df)
    assert city_kpis.iloc[0]["city"] == "Riyadh"
    assert city_kpis.iloc[0]["total_revenue_sar"] == pytest.approx(1200.0)

    jeddah_rev = city_kpis.loc[city_kpis["city"] == "Jeddah", "total_revenue_sar"].iloc[0]
    assert jeddah_rev == pytest.approx(1065.0)

    category_kpis = pipeline_mod.summarize_by_category(clean_df)
    assert set(category_kpis["category"]) == {"Electronics", "Books", "Accessories"}


def test_adversarial_malformed_duplicate_negative_and_null_rows(pipeline_mod: Any) -> None:
    messy_df = pd.DataFrame(
        [
            {"order_id": 1, "city": "  riyadh ", "category": "electronics", "qty": "2", "unit_price": "1,200 sar", "order_date": "2026-12-01"},
            {"order_id": 1, "city": "  riyadh ", "category": "electronics", "qty": "2", "unit_price": "1,200 sar", "order_date": "2026-12-01"},
            {"order_id": 2, "city": "Jeddah", "category": "Electronics", "qty": 0, "unit_price": "500 SAR", "order_date": "2026-12-01"},
            {"order_id": 3, "city": "Jeddah", "category": "Electronics", "qty": -3, "unit_price": "500 SAR", "order_date": "2026-12-01"},
            {"order_id": 4, "city": "Jeddah", "category": "Electronics", "qty": "two", "unit_price": "500 SAR", "order_date": "2026-12-01"},
            {"order_id": 5, "city": "   ", "category": "Electronics", "qty": 1, "unit_price": "500 SAR", "order_date": "2026-12-01"},
            {"order_id": 6, "city": "Dammam", "category": "Electronics", "qty": 1, "unit_price": "-90 SAR", "order_date": "2026-12-02"},
            {"order_id": 7, "city": "Khobar", "category": "RareCat", "qty": 2, "unit_price": "TBD", "order_date": "2026-12-02"},
            {"order_id": 8, "city": "Abha", "category": "Books", "qty": 3, "unit_price": None, "order_date": "2026-12-02"},
            {"order_id": 9, "city": "Abha", "category": "Books", "qty": 1, "unit_price": "80 SAR", "order_date": "2026-12-03"},
        ]
    )

    clean_df, report = pipeline_mod.clean_orders(messy_df)

    assert report["exact_duplicates_removed"] == 1
    assert report["invalid_rows_removed"] == 4  # qty 0, -3, "two", blank city
    assert report["clean_rows"] == 5
    assert clean_df["unit_price_num"].isna().sum() == 0
    assert (clean_df["unit_price_num"] > 0).all()

    # Order 6 had negative price -> coerced to NaN -> imputed by Electronics median (1200.0)
    assert clean_df.loc[clean_df["order_id"] == 6, "unit_price_num"].iloc[0] == pytest.approx(1200.0)
    # Order 8 had None -> imputed by Books median (80.0)
    assert clean_df.loc[clean_df["order_id"] == 8, "unit_price_num"].iloc[0] == pytest.approx(80.0)
    # Order 7 belonged to a category with 0 valid prices -> falls back to global median ((1200+80)/2 = 640.0)
    assert clean_df.loc[clean_df["order_id"] == 7, "unit_price_num"].iloc[0] == pytest.approx(640.0)


def test_clean_orders_raises_when_all_prices_unrecoverable(pipeline_mod: Any) -> None:
    broken_df = pd.DataFrame(
        [
            {"order_id": 1, "city": "Riyadh", "category": "Books", "qty": 1, "unit_price": "N/A", "order_date": "2026-12-01"},
            {"order_id": 2, "city": "Jeddah", "category": "Books", "qty": 2, "unit_price": "-10 SAR", "order_date": "2026-12-01"},
        ]
    )
    with pytest.raises(ValueError, match="cannot impute prices"):
        pipeline_mod.clean_orders(broken_df)


def test_cosine_similarity_matrix_properties_and_zero_norm_guard(pipeline_mod: Any) -> None:
    vecs = np.array([[1.0, 0.0, 0.5], [0.9, 0.1, 0.4], [0.0, 1.0, 0.0]], dtype=np.float64)
    sim = pipeline_mod.cosine_similarity_matrix(vecs)

    assert sim.shape == (3, 3)
    assert np.allclose(np.diag(sim), 1.0)
    assert np.allclose(sim, sim.T)
    assert sim[0, 1] > 0.95
    assert sim[0, 2] == pytest.approx(0.0)

    # Zero-norm vector must raise explicitly instead of producing silent NaNs
    with pytest.raises(ValueError, match="zero-norm"):
        pipeline_mod.cosine_similarity_matrix(np.array([[1.0, 2.0], [0.0, 0.0]]))


def test_cli_pipeline_runs_cleanly_on_sample_csv(pipeline_mod: Any, sample_csv_path: Path) -> None:
    assert pipeline_mod.main(["--csv", str(sample_csv_path)]) == 0
