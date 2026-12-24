"""End-to-end Part A pipeline tests that NEVER skip in CI.

Unlike ``tests/test_real_panel.py`` (which skips when gitignored 2M-row local M5
Parquet panels are absent due to Kaggle license terms), this module always runs in CI:

1. Real UCI Online Retail II invoice slice (``tests/fixtures/online_retail_real_sample.csv``).
2. Deterministic M5-format raw CSVs constructed in ``tmp_path`` (never skipped in CI).
"""
from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd
import pytest

from forecasting.calendar_features import (
    DEFAULT_EGYPT_HOLIDAYS_PATH,
    attach_calendar_features,
    build_calendar_features,
    load_m5_calendar,
)
from forecasting.dataset_builder import build_daily_panel
from forecasting.db import SyncoreDB
from forecasting.ingestion.m5 import M5_CAPABILITIES, build_m5_sales
from forecasting.ingestion.online_retail import (
    ONLINE_RETAIL_CAPABILITIES,
    build_online_retail_sales,
)
from forecasting.schemas import (
    DAILY_PANEL_COLUMNS,
    SchemaCapabilities,
    read_sales_parquet_metadata,
    save_sales_parquet,
    validate_sales_df,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_CSV = REPO_ROOT / "tests" / "fixtures" / "online_retail_real_sample.csv"
EGYPT_HOLIDAYS_CSV = REPO_ROOT / DEFAULT_EGYPT_HOLIDAYS_PATH

EXPECTED_CALENDAR_COLUMNS: tuple[str, ...] = (
    "date",
    "day_of_week",
    "is_weekend",
    "day_of_month",
    "month",
    "is_month_start",
    "is_month_end",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "has_event",
    "event_name_1",
    "event_type_1",
    "is_egypt_holiday",
    "egypt_holiday_name",
)


def test_real_online_retail_fixture_present_and_compact(tmp_path: Path) -> None:
    """Guardrail: committed real UCI Online Retail II slice is compact and CRLF-safe."""
    assert FIXTURE_CSV.is_file(), f"Committed real-data fixture missing: {FIXTURE_CSV}"
    assert EGYPT_HOLIDAYS_CSV.is_file(), f"Egypt holidays CSV missing: {EGYPT_HOLIDAYS_CSV}"
    assert FIXTURE_CSV.stat().st_size < 60 * 1024, (
        f"Fixture exceeds 60 KB: {FIXTURE_CSV.stat().st_size} bytes"
    )

    # Read via standard text/CSV newline handling (never reject CRLF raw bytes on Windows)
    with FIXTURE_CSV.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        row_count = sum(1 for _ in reader)
    assert {"Invoice", "StockCode", "Quantity", "InvoiceDate", "Price"}.issubset(header)
    assert 400 <= row_count <= 600

    raw_df = pd.read_csv(FIXTURE_CSV, dtype={"Invoice": "string", "StockCode": "string"})
    assert len(raw_df) == row_count
    assert raw_df["StockCode"].nunique() > 1
    assert pd.to_datetime(raw_df["InvoiceDate"]).dt.date.nunique() > 1
    assert (raw_df["Quantity"] > 0).any()
    assert raw_df["Invoice"].astype("string").str.startswith("C").any()

    # Verify identical ingestion regardless of Windows CRLF vs LF line endings
    crlf_copy = tmp_path / "online_retail_crlf.csv"
    lf_text = FIXTURE_CSV.read_text(encoding="utf-8")
    crlf_copy.write_bytes(lf_text.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8"))
    pd.testing.assert_frame_equal(
        build_online_retail_sales(FIXTURE_CSV, densify=True),
        build_online_retail_sales(crlf_copy, densify=True),
    )


def test_real_ci_part_a_end_to_end_pipeline(tmp_path: Path) -> None:
    """Full Part A pipeline on real Online Retail II transactions (never skipped in CI)."""
    # 1. Verify UK-only default filtering AND explicit multi-country filtering (countries=None)
    raw_df = pd.read_csv(FIXTURE_CSV, dtype={"Invoice": "string", "StockCode": "string"})
    expected_non_uk = int(
        (raw_df["Country"].astype("string").str.strip().str.casefold() != "united kingdom").sum()
    )
    assert expected_non_uk == 34

    raw_panel, uk_report = build_online_retail_sales(
        FIXTURE_CSV, densify=True, return_report=True
    )
    assert uk_report.rows_input == len(raw_df) == 497
    assert uk_report.dropped_country_filter == expected_non_uk == 34

    all_countries_panel, all_report = build_online_retail_sales(
        FIXTURE_CSV, countries=None, densify=True, return_report=True
    )
    assert all_report.rows_input == len(raw_df) == 497
    assert all_report.dropped_country_filter == 0
    assert all_report.rows_after_cleaning - uk_report.rows_after_cleaning == expected_non_uk == 34
    assert float(all_countries_panel["gross_sales_qty"].sum()) > float(
        raw_panel["gross_sales_qty"].sum()
    )

    sparse_panel = build_online_retail_sales(FIXTURE_CSV, densify=False)
    panel = validate_sales_df(raw_panel, strict_columns=True)

    assert list(panel.columns) == list(DAILY_PANEL_COLUMNS)
    for col, expected_dtype in DAILY_PANEL_COLUMNS.items():
        assert str(panel[col].dtype) == expected_dtype, (col, str(panel[col].dtype))

    assert len(panel) > len(sparse_panel), "densify=True must insert active-span zero days"
    assert len(panel) > 50, "Fixture panel should have >50 rows to exercise paginated reads"
    # Closed Saturday 2010-12-04 has zero storewide transactions and must never be fabricated
    assert not (panel["date"] == pd.Timestamp("2010-12-04")).any()

    assert bool(panel["is_returns_observed"].all()) is True
    assert bool(panel["is_inventory_observed"].any()) is False
    assert (panel["is_inventory_observed"] == False).all()  # noqa: E712
    assert panel["availability"].isna().all()
    assert panel["stockout_flag"].isna().all()
    assert SchemaCapabilities.from_dataframe(panel, source_name="online_retail") == (
        ONLINE_RETAIL_CAPABILITIES
    )

    assert (panel["returned_qty"] > 0).any(), "Expected real non-zero return rows"
    assert (panel["net_sales_qty"] < 0).any(), "Expected unclipped negative net_sales_qty rows"

    # 2. Standalone calendar features (UK 2009-2011 range -> is_egypt_holiday must be False)
    calendar_input = pd.DataFrame({"date": panel["date"].drop_duplicates().sort_values()})
    cal_features = build_calendar_features(
        calendar_input,
        holidays_path=EGYPT_HOLIDAYS_CSV,
        weekend_days=(5, 6),
    )

    assert list(cal_features.columns) == list(EXPECTED_CALENDAR_COLUMNS)
    assert len(cal_features) == panel["date"].nunique()
    assert (cal_features["is_egypt_holiday"] == False).all()  # noqa: E712
    assert cal_features["egypt_holiday_name"].isna().all()

    enriched = attach_calendar_features(
        panel, cal_features, include_store_snap=False, country="UK"
    )
    assert len(enriched) == len(panel)
    assert (enriched["is_egypt_holiday"] == False).all()  # noqa: E712
    # Confirm 12-column panel was not mutated by attach_calendar_features
    assert list(panel.columns) == list(DAILY_PANEL_COLUMNS)

    # 3. Parquet export -> streaming SQLite import -> paginated read & weekly SQL rollups
    parquet_path = tmp_path / "online_retail_real_sample.parquet"
    save_sales_parquet(
        panel,
        parquet_path,
        strict_columns=True,
        metadata={"source": "online_retail", "source_file": FIXTURE_CSV.name},
    )
    assert parquet_path.is_file()

    db_path = tmp_path / "syncore_real_ci.db"
    dataset_id = "online_retail_real_ci"
    with SyncoreDB(db_path) as db:
        imported_rows = db.import_sales_parquet(
            parquet_path,
            dataset_id=dataset_id,
            replace_dataset=True,
            batch_size=32,
        )
        assert imported_rows == len(panel)
        assert db.get_panel_metadata(dataset_id)["row_count"] == len(panel)

        page = db.load_sales_panel(dataset_id=dataset_id, limit=50, offset=0, validate=True)
        assert len(page) == 50
        assert list(page.columns) == list(DAILY_PANEL_COLUMNS)
        assert (page["is_returns_observed"] == True).all()  # noqa: E712
        assert (page["is_inventory_observed"] == False).all()  # noqa: E712
        assert page["availability"].isna().all()
        assert page["stockout_flag"].isna().all()

        weekly = db.query_sales_aggregates(dataset_id=dataset_id, freq="W", limit=None)
        assert not weekly.empty
        assert weekly["period_start"].nunique() >= 2
        assert weekly["total_returned_qty"].notna().all()
        assert (weekly["total_returned_qty"] >= 0).all()
        assert (weekly["total_returned_qty"] > 0).any()
        assert float(weekly["total_returned_qty"].sum()) == pytest.approx(
            float(panel["returned_qty"].sum())
        )
        assert float(weekly["total_gross_sales_qty"].sum()) == pytest.approx(
            float(panel["gross_sales_qty"].sum())
        )
        assert float(weekly["total_net_sales_qty"].sum()) == pytest.approx(
            float(panel["net_sales_qty"].sum())
        )
        assert str(weekly["stockout_days"].dtype) == "Int64"
        assert weekly["stockout_days"].isna().all()


def test_ci_m5_format_end_to_end_pipeline(tmp_path: Path) -> None:
    """Deterministic, never-skipped M5-format end-to-end Part A pipeline test in CI."""
    m5_raw_dir = tmp_path / "m5_raw"
    m5_raw_dir.mkdir(parents=True, exist_ok=True)

    # 14 sales days (2015-01-03 .. 2015-01-16, spanning 2 M5 weeks + 2 calendar weeks) + 2 future days
    cal_dates = pd.date_range("2015-01-03", periods=16, freq="D")
    sales_days = [f"d_{i}" for i in range(1, 15)]
    wm_yr_wk = [11449 if i <= 7 else 11450 for i in range(1, 17)]

    event_name_1: list[str | None] = [None] * 16
    event_type_1: list[str | None] = [None] * 16
    event_name_2: list[str | None] = [None] * 16
    event_type_2: list[str | None] = [None] * 16
    event_name_1[4] = "OrthodoxChristmas"  # 2015-01-07
    event_type_1[4] = "Religious"
    event_name_1[12] = "SuperBowlPrep"  # 2015-01-15
    event_type_1[12] = "Sporting"
    event_name_2[12] = "StorePromo"
    event_type_2[12] = "Cultural"

    calendar_df = pd.DataFrame(
        {
            "date": cal_dates.strftime("%Y-%m-%d"),
            "wm_yr_wk": wm_yr_wk,
            "weekday": cal_dates.day_name(),
            "d": [f"d_{i}" for i in range(1, 17)],
            "event_name_1": event_name_1,
            "event_type_1": event_type_1,
            "event_name_2": event_name_2,
            "event_type_2": event_type_2,
            "snap_CA": [1 if i % 3 == 0 else 0 for i in range(16)],
            "snap_TX": [1 if i % 4 == 0 else 0 for i in range(16)],
            "snap_WI": [0] * 16,
        }
    )
    calendar_df.to_csv(m5_raw_dir / "calendar.csv", index=False)

    # Multiple items & stores, explicit zero-sales days, plus an extra category to verify filtering
    sales_rows = [
        {
            "id": "FOODS_1_001_CA_1_validation",
            "item_id": "FOODS_1_001",
            "dept_id": "FOODS_1",
            "cat_id": "FOODS",
            "store_id": "CA_1",
            "state_id": "CA",
            **{d: (0 if idx % 3 == 0 else idx + 2) for idx, d in enumerate(sales_days, start=1)},
        },
        {
            "id": "FOODS_1_002_CA_1_validation",
            "item_id": "FOODS_1_002",
            "dept_id": "FOODS_1",
            "cat_id": "FOODS",
            "store_id": "CA_1",
            "state_id": "CA",
            # Promotional item priced at sell_price=0.0 in week 11450 (pre-launch in week 11449)
            **{d: (0 if idx % 2 == 0 else 5) for idx, d in enumerate(sales_days, start=1)},
        },
        {
            "id": "FOODS_2_001_TX_1_validation",
            "item_id": "FOODS_2_001",
            "dept_id": "FOODS_2",
            "cat_id": "FOODS",
            "store_id": "TX_1",
            "state_id": "TX",
            **{d: (0 if idx in (2, 9) else 4) for idx, d in enumerate(sales_days, start=1)},
        },
        {
            "id": "HOBBIES_1_001_CA_1_validation",
            "item_id": "HOBBIES_1_001",
            "dept_id": "HOBBIES_1",
            "cat_id": "HOBBIES",
            "store_id": "CA_1",
            "state_id": "CA",
            **{d: 1 for d in sales_days},
        },
    ]
    pd.DataFrame(sales_rows).to_csv(m5_raw_dir / "sales_train_validation.csv", index=False)

    sell_prices_df = pd.DataFrame(
        [
            {"store_id": "CA_1", "item_id": "FOODS_1_001", "wm_yr_wk": 11449, "sell_price": 2.99},
            {"store_id": "CA_1", "item_id": "FOODS_1_001", "wm_yr_wk": 11450, "sell_price": 3.25},
            # FOODS_1_002 intentionally has no price in 11449 (pre-launch dropped) and 0.0 in 11450
            {"store_id": "CA_1", "item_id": "FOODS_1_002", "wm_yr_wk": 11450, "sell_price": 0.0},
            {"store_id": "TX_1", "item_id": "FOODS_2_001", "wm_yr_wk": 11449, "sell_price": 4.50},
            {"store_id": "TX_1", "item_id": "FOODS_2_001", "wm_yr_wk": 11450, "sell_price": 4.50},
            {"store_id": "CA_1", "item_id": "HOBBIES_1_001", "wm_yr_wk": 11449, "sell_price": 9.99},
            {"store_id": "CA_1", "item_id": "HOBBIES_1_001", "wm_yr_wk": 11450, "sell_price": 9.99},
        ]
    )
    sell_prices_df.to_csv(m5_raw_dir / "sell_prices.csv", index=False)

    # 1. Build & validate M5 daily panel (14 + 7 + 14 = 35 rows; pre-launch & HOBBIES excluded)
    raw_panel, m5_report = build_m5_sales(
        m5_raw_dir,
        stores=["CA_1", "TX_1"],
        categories=["FOODS"],
        lookback_days=None,
        return_report=True,
    )
    assert m5_report.as_dict() == {
        "rows_input": 42,
        "rows_dropped_missing_price_total": 7,
        "rows_dropped_missing_price_pre_launch": 7,
        "rows_dropped_missing_price_mid_life": 0,
        "rows_output_panel": 35,
    }
    panel = validate_sales_df(raw_panel, strict_columns=True)

    assert len(panel) == 35
    assert list(panel.columns) == list(DAILY_PANEL_COLUMNS)
    for col, expected_dtype in DAILY_PANEL_COLUMNS.items():
        assert str(panel[col].dtype) == expected_dtype, (col, str(panel[col].dtype))
    assert set(panel["warehouse_id"]) == {"CA_1", "TX_1"}
    assert set(panel["product_id"]) == {"FOODS_1_001", "FOODS_1_002", "FOODS_2_001"}
    assert (panel["gross_sales_qty"] == 0.0).any(), "Confirmed zero-sales days must be preserved"
    assert (panel["unit_price"] == 0.0).any(), "Valid sell_price=0.0 rows must be preserved"
    assert (panel["is_returns_observed"] == False).all()  # noqa: E712
    assert (panel["is_inventory_observed"] == False).all()  # noqa: E712
    assert panel["returned_qty"].isna().all()
    assert panel["net_sales_qty"].isna().all()
    assert panel["availability"].isna().all()
    assert panel["stockout_flag"].isna().all()
    assert SchemaCapabilities.from_dataframe(panel, source_name="m5") == M5_CAPABILITIES

    # 2. Standalone M5 calendar features (US weekend_days=(5, 6), SNAP flags, and event columns)
    m5_cal = load_m5_calendar(m5_raw_dir / "calendar.csv")
    cal_features = build_calendar_features(
        m5_cal,
        holidays_path=EGYPT_HOLIDAYS_CSV,
        weekend_days=(5, 6),
    )
    assert len(cal_features) == 16  # preserves 2 future calendar dates
    assert bool(cal_features["has_event"].any()) is True
    assert "OrthodoxChristmas" in cal_features["event_name_1"].dropna().tolist()
    assert "StorePromo" in cal_features["event_name_2"].dropna().tolist()
    # 2015-01-03 is Saturday (dow=5) and 2015-01-04 is Sunday (dow=6) -> US weekend True
    sat_row = cal_features.loc[cal_features["date"] == pd.Timestamp("2015-01-03")].iloc[0]
    fri_row = cal_features.loc[cal_features["date"] == pd.Timestamp("2015-01-09")].iloc[0]
    assert bool(sat_row["is_weekend"]) is True
    assert bool(fri_row["is_weekend"]) is False
    # 2015-01-07 is Coptic Christmas in egypt_holidays.csv (2014-2016 official_decree coverage)
    jan7 = cal_features.loc[cal_features["date"] == pd.Timestamp("2015-01-07")].iloc[0]
    assert bool(jan7["is_egypt_holiday"]) is True

    enriched = attach_calendar_features(
        panel, cal_features, include_store_snap=True, country="US"
    )
    assert len(enriched) == len(panel)
    assert "is_snap_day" in enriched.columns
    assert str(enriched["is_snap_day"].dtype) == "boolean"
    assert enriched["is_snap_day"].notna().all()
    assert list(panel.columns) == list(DAILY_PANEL_COLUMNS)  # original panel unmutated

    # 3. Parquet export with USD currency metadata -> streaming SQLite import -> load & weekly rollup
    parquet_path = tmp_path / "m5_ci_panel.parquet"
    save_sales_parquet(
        panel,
        parquet_path,
        strict_columns=True,
        metadata={"source": "m5", "currency": "USD"},
    )
    assert read_sales_parquet_metadata(parquet_path)["currency"] == "USD"

    # Also confirm dataset_builder automatically stamps currency="USD" and cleaning_report for M5
    builder_parquet = tmp_path / "m5_builder_panel.parquet"
    built_panel, built_caps = build_daily_panel(
        "m5",
        m5_raw_dir,
        stores=["CA_1", "TX_1"],
        categories=["FOODS"],
        lookback_days=None,
        output_path=builder_parquet,
    )
    assert built_caps == M5_CAPABILITIES
    pd.testing.assert_frame_equal(built_panel, panel)
    builder_meta = read_sales_parquet_metadata(builder_parquet)
    assert builder_meta["currency"] == "USD"
    assert builder_meta["cleaning_report"] == m5_report.as_dict()

    db_path = tmp_path / "syncore_m5_ci.db"
    dataset_id = "m5_ci_e2e"
    with SyncoreDB(db_path) as db:
        imported_rows = db.import_sales_parquet(
            parquet_path,
            dataset_id=dataset_id,
            replace_dataset=True,
            batch_size=8,
        )
        assert imported_rows == len(panel)
        assert db.get_panel_metadata(dataset_id)["row_count"] == len(panel)

        loaded = db.load_sales_panel(dataset_id=dataset_id, limit=None, validate=True)
        assert len(loaded) == len(panel)
        assert list(loaded.columns) == list(DAILY_PANEL_COLUMNS)
        assert (loaded["unit_price"] == 0.0).any()
        assert loaded["returned_qty"].isna().all()
        assert loaded["net_sales_qty"].isna().all()
        assert loaded["availability"].isna().all()
        assert loaded["stockout_flag"].isna().all()

        weekly = db.query_sales_aggregates(dataset_id=dataset_id, freq="W", limit=None)
        assert not weekly.empty
        assert weekly["period_start"].nunique() >= 2
        assert (weekly["returns_observed_days"] == 0).all()
        assert (weekly["inventory_observed_days"] == 0).all()
        assert weekly["total_returned_qty"].isna().all()
        assert weekly["total_net_sales_qty"].isna().all()
        assert str(weekly["stockout_days"].dtype) == "Int64"
        assert weekly["stockout_days"].isna().all()
        assert float(weekly["total_gross_sales_qty"].sum()) == pytest.approx(
            float(panel["gross_sales_qty"].sum())
        )
