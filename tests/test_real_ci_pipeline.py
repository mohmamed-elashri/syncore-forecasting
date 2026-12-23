"""End-to-end Part A pipeline test on a real UCI Online Retail II invoice slice.

Unlike ``tests/test_real_panel.py`` (which skips when gitignored full panels are absent),
this module runs on the committed ~500-row real fixture under
``tests/fixtures/online_retail_real_sample.csv`` and is NEVER skipped in CI.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from forecasting.calendar_features import (
    DEFAULT_EGYPT_HOLIDAYS_PATH,
    attach_calendar_features,
    build_calendar_features,
)
from forecasting.db import SyncoreDB
from forecasting.ingestion.online_retail import (
    ONLINE_RETAIL_CAPABILITIES,
    build_online_retail_sales,
)
from forecasting.schemas import (
    DAILY_PANEL_COLUMNS,
    SchemaCapabilities,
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


def test_real_online_retail_fixture_present_and_compact() -> None:
    """Guardrail: the committed real UCI Online Retail II slice exists and stays compact."""
    assert FIXTURE_CSV.is_file(), f"Committed real-data fixture missing: {FIXTURE_CSV}"
    assert EGYPT_HOLIDAYS_CSV.is_file(), f"Egypt holidays CSV missing: {EGYPT_HOLIDAYS_CSV}"
    raw_bytes = FIXTURE_CSV.read_bytes()
    assert len(raw_bytes) < 60 * 1024, f"Fixture exceeds 60 KB: {len(raw_bytes)} bytes"
    assert b"\r\n" not in raw_bytes, "Fixture must use LF line endings"

    raw_df = pd.read_csv(FIXTURE_CSV, dtype={"Invoice": "string", "StockCode": "string"})
    assert 400 <= len(raw_df) <= 600
    assert raw_df["StockCode"].nunique() > 1
    assert pd.to_datetime(raw_df["InvoiceDate"]).dt.date.nunique() > 1
    assert (raw_df["Quantity"] > 0).any()
    assert raw_df["Invoice"].astype("string").str.startswith("C").any()


def test_real_ci_part_a_end_to_end_pipeline(tmp_path: Path) -> None:
    """Full Part A pipeline on real Online Retail II transactions (never skipped in CI)."""
    # 1. Ingest with active-span open-days densification and strict v0.3 validation
    raw_panel = build_online_retail_sales(FIXTURE_CSV, densify=True)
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

    enriched = attach_calendar_features(panel, cal_features, include_store_snap=False)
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
