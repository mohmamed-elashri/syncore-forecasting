"""Unit tests for the V2 reproducible segmented model benchmark harness."""
from __future__ import annotations

import numpy as np
import pandas as pd

from forecasting.features import DEFAULT_VALUE_COL
from scripts.benchmark_models import (
    assign_velocity_segments,
    run_segmented_benchmark,
    select_stratified_skus,
)


def _make_tiered_panel(n_days: int = 80) -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", periods=n_days, freq="D")
    specs = [
        ("SKU_FAST", "WH_1", 12.0),
        ("SKU_MED", "WH_1", 2.5),
        ("SKU_INTER", "WH_1", 0.25),
    ]
    rows = []
    for sku, wh, mean_val in specs:
        for i, d in enumerate(dates):
            if sku == "SKU_INTER":
                qty = 1.0 if i % 4 == 0 else 0.0
            else:
                qty = mean_val + 0.5 * np.sin(2.0 * np.pi * (i % 7) / 7.0)
            rows.append(
                {
                    "date": d,
                    "product_id": sku,
                    "warehouse_id": wh,
                    "category_id": "CAT_A",
                    "gross_sales_qty": float(round(max(0.0, qty), 2)),
                    "returned_qty": np.nan,
                    "net_sales_qty": np.nan,
                    "unit_price": 10.0,
                    "stockout_flag": pd.NA,
                    "availability": np.nan,
                    "is_returns_observed": False,
                    "is_inventory_observed": False,
                }
            )
    df = pd.DataFrame(rows)
    for col in ("stockout_flag", "is_returns_observed", "is_inventory_observed"):
        df[col] = df[col].astype("boolean")
    return df


def test_assign_velocity_segments_has_zero_future_leakage() -> None:
    df = _make_tiered_panel(n_days=70)
    origin = pd.Timestamp("2026-02-20")

    segs_before = assign_velocity_segments(df, origin, target_col=DEFAULT_VALUE_COL)
    by_sku = segs_before.set_index("product_id")["velocity_segment"].to_dict()
    assert by_sku == {
        "SKU_FAST": "fast",
        "SKU_MED": "medium",
        "SKU_INTER": "intermittent",
    }

    # Perturb every row strictly after origin -> segments must be identical.
    perturbed = df.copy()
    perturbed.loc[perturbed["date"] > origin, DEFAULT_VALUE_COL] = 999999.0
    segs_after = assign_velocity_segments(
        perturbed, origin, target_col=DEFAULT_VALUE_COL
    )
    pd.testing.assert_frame_equal(segs_before, segs_after)


def test_velocity_segment_boundaries_are_mutually_exclusive_and_exhaustive() -> None:
    """Verify exact non-overlapping boundaries: <1 intermittent, [1, 5) medium, >=5 fast."""
    dates = pd.date_range("2026-01-01", periods=35, freq="D")
    boundary_specs = [
        ("SKU_ZERO", 0.0, "intermittent"),
        ("SKU_BELOW_1", 0.9999, "intermittent"),
        ("SKU_EXACT_1", 1.0, "medium"),
        ("SKU_BELOW_5", 4.9999, "medium"),
        ("SKU_EXACT_5", 5.0, "fast"),
        ("SKU_ABOVE_5", 10.0, "fast"),
    ]
    rows = [
        {
            "date": d,
            "product_id": sku,
            "warehouse_id": "WH_1",
            "category_id": "CAT_A",
            "gross_sales_qty": val,
            "returned_qty": np.nan,
            "net_sales_qty": np.nan,
            "unit_price": 10.0,
            "stockout_flag": pd.NA,
            "availability": np.nan,
            "is_returns_observed": False,
            "is_inventory_observed": False,
        }
        for sku, val, _ in boundary_specs
        for d in dates
    ]
    df = pd.DataFrame(rows)
    for col in ("stockout_flag", "is_returns_observed", "is_inventory_observed"):
        df[col] = df[col].astype("boolean")

    segs = assign_velocity_segments(df, "2026-02-01", target_col=DEFAULT_VALUE_COL)
    # Every SKU appears exactly once (no overlap) and lands in exactly one valid tier.
    assert len(segs) == len(boundary_specs)
    assert not segs.duplicated(subset=["product_id", "warehouse_id"]).any()
    assert set(segs["velocity_segment"]).issubset({"fast", "medium", "intermittent"})

    actual = segs.set_index("product_id")["velocity_segment"].to_dict()
    expected = {sku: tier for sku, _, tier in boundary_specs}
    assert actual == expected


def test_select_stratified_skus_returns_all_three_tiers() -> None:
    df = _make_tiered_panel(n_days=70)
    skus = select_stratified_skus(
        df, "2026-02-20", per_segment=1, target_col=DEFAULT_VALUE_COL
    )
    assert skus == ["SKU_FAST", "SKU_MED", "SKU_INTER"]


def test_run_segmented_benchmark_produces_overall_and_segment_metrics() -> None:
    df = _make_tiered_panel(n_days=80)
    origins = ["2026-02-20", "2026-03-06"]

    summary = run_segmented_benchmark(
        df,
        origins,
        horizon=7,
        target_col=DEFAULT_VALUE_COL,
        alpha=1.0,
        train_lookback_origins=10,
    )
    assert set(summary["segment"]) == {"all", "fast", "medium", "intermittent"}
    assert set(summary["evaluation_level"]) == {"daily_overall", "7_day_cumulative"}
    assert {"seasonal_naive", "ma7", "ma14", "ma28", "pooled_ridge"}.issubset(
        set(summary["model"])
    )
    assert summary["MAE"].notna().all()
