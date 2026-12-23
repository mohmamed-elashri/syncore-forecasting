from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from forecasting.ingestion.m5 import (
    DEFAULT_CATEGORIES,
    DEFAULT_LOOKBACK_DAYS,
    DEFAULT_OUTPUT_PATH,
    DEFAULT_STORES,
    M5_CAPABILITIES,
    build_m5_sales,
    find_sales_file,
    ingest_m5,
    main,
    parse_lookback,
    select_day_columns,
)
from forecasting.schemas import (
    DAILY_PANEL_COLUMNS,
    SchemaCapabilities,
    load_sales_parquet,
    validate_sales_df,
)

ROWS_FULL = 10 + 3 + 10  # FOODS_1_001 (CA_1) + FOODS_1_002 post-launch (CA_1) + FOODS_2_001 (TX_1)


def dates_of(df: pd.DataFrame, product: str) -> list[str]:
    return df.loc[df["product_id"] == product, "date"].dt.strftime("%Y-%m-%d").tolist()


# ============================================================ defaults
def test_module_defaults():
    assert DEFAULT_STORES == ("CA_1", "TX_1")
    assert DEFAULT_CATEGORIES == ("FOODS",)
    assert DEFAULT_LOOKBACK_DAYS == 730
    assert DEFAULT_OUTPUT_PATH == Path("data/processed/m5_sample_panel.parquet")


def test_m5_capabilities():
    assert M5_CAPABILITIES == SchemaCapabilities(
        returns_observed=False, inventory_observed=False, source_name="m5"
    )


# ====================================================== file detection
def test_prefers_evaluation_over_validation(make_m5_raw):
    raw = make_m5_raw()
    (raw / "sales_train_validation.csv").write_text("garbage", encoding="utf-8")
    assert find_sales_file(raw).name == "sales_train_evaluation.csv"


def test_falls_back_to_validation(make_m5_raw):
    raw = make_m5_raw(sales_name="sales_train_validation.csv")
    assert find_sales_file(raw).name == "sales_train_validation.csv"
    assert len(build_m5_sales(raw)) == ROWS_FULL


def test_missing_sales_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_sales_file(tmp_path)


# ================================================ filtering & launch
def test_default_stores_ca1_tx1(m5_raw_dir):
    df = build_m5_sales(m5_raw_dir)
    assert set(df["warehouse_id"]) == {"CA_1", "TX_1"}
    assert set(df["product_id"]) == {"FOODS_1_001", "FOODS_1_002", "FOODS_2_001"}
    assert len(df) == ROWS_FULL


def test_store_and_category_override(m5_raw_dir):
    df = build_m5_sales(m5_raw_dir, stores=["CA_1", "CA_2"], categories=["FOODS", "HOBBIES"])
    assert set(df["product_id"]) == {"FOODS_1_001", "FOODS_1_002", "HOBBIES_1_001", "FOODS_1_003"}
    assert "TX_1" not in set(df["warehouse_id"])


def test_no_matching_rows_raises(m5_raw_dir):
    with pytest.raises(ValueError, match="No rows"):
        build_m5_sales(m5_raw_dir, stores=["WI_9"])


def test_drops_pre_launch_rows(m5_raw_dir):
    df = build_m5_sales(m5_raw_dir, lookback_days=None)
    assert dates_of(df, "FOODS_1_002") == ["2011-02-05", "2011-02-06", "2011-02-07"]
    assert df["unit_price"].notna().all()
    assert (df["unit_price"] > 0).all()


def test_prices_mapped_by_week(m5_raw_dir):
    df = build_m5_sales(m5_raw_dir, lookback_days=None)
    item1 = df[df["product_id"] == "FOODS_1_001"]
    assert item1["unit_price"].tolist() == [2.50] * 7 + [2.75] * 3
    # qty(item_index=1, day) = 0 on every 4th day, else 1 + day
    assert item1["gross_sales_qty"].tolist() == [2.0, 3.0, 4.0, 0.0, 6.0, 7.0, 8.0, 0.0, 10.0, 11.0]


# =================================================== lookback slicing
def test_lookback_none_is_full_history(m5_raw_dir):
    df = build_m5_sales(m5_raw_dir, lookback_days=None)
    assert df["date"].min() == pd.Timestamp("2011-01-29")
    assert df["date"].max() == pd.Timestamp("2011-02-07")
    assert len(df) == ROWS_FULL


def test_default_lookback_730_covers_short_history(m5_raw_dir):
    assert len(build_m5_sales(m5_raw_dir)) == ROWS_FULL


def test_lookback_window_is_inclusive_and_anchored_on_sales_file(m5_raw_dir):
    # Calendar extends 2 days past the sales file; the anchor must be d_10 (2011-02-07).
    df = build_m5_sales(m5_raw_dir, lookback_days=4)
    assert sorted(df["date"].dt.strftime("%Y-%m-%d").unique()) == [
        "2011-02-04", "2011-02-05", "2011-02-06", "2011-02-07"
    ]
    assert len(df) == 4 + 3 + 4


def test_lookback_one_day(m5_raw_dir):
    df = build_m5_sales(m5_raw_dir, lookback_days=1)
    assert df["date"].nunique() == 1
    assert df["date"].iloc[0] == pd.Timestamp("2011-02-07")


def test_select_day_columns_unit():
    calendar = pd.DataFrame(
        {"d": [f"d_{i}" for i in range(1, 8)],
         "date": pd.date_range("2020-01-01", periods=7).strftime("%Y-%m-%d")}
    )
    days = [f"d_{i}" for i in range(1, 6)]
    assert select_day_columns(days, calendar, 2) == ["d_4", "d_5"]
    assert select_day_columns(days, calendar, None) == days
    assert select_day_columns(days, calendar, 100) == days


def test_slicing_and_filtering_happen_before_melt(m5_raw_dir, monkeypatch):
    seen: list[pd.DataFrame] = []
    original_melt = pd.DataFrame.melt

    def spy(self, *args, **kwargs):
        seen.append(self.copy())
        return original_melt(self, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "melt", spy)
    build_m5_sales(m5_raw_dir, lookback_days=3)

    assert len(seen) == 1
    wide = seen[0]
    assert [c for c in wide.columns if c.startswith("d_")] == ["d_8", "d_9", "d_10"]
    assert set(wide["store_id"]) == {"CA_1", "TX_1"}
    assert set(wide["cat_id"]) == {"FOODS"}
    assert len(wide) == 3


@pytest.mark.parametrize("bad", [0, -5])
def test_invalid_lookback_value(m5_raw_dir, bad):
    with pytest.raises(ValueError, match="lookback_days"):
        build_m5_sales(m5_raw_dir, lookback_days=bad)


@pytest.mark.parametrize("bad", ["7", 7.5, True])
def test_invalid_lookback_type(m5_raw_dir, bad):
    with pytest.raises(TypeError, match="lookback_days"):
        build_m5_sales(m5_raw_dir, lookback_days=bad)


def test_parse_lookback():
    assert parse_lookback("730") == 730
    assert parse_lookback("none") is None
    assert parse_lookback("ALL") is None


def test_sales_day_missing_from_calendar(make_m5_raw):
    raw = make_m5_raw(drop_calendar_day="d_3")
    with pytest.raises(ValueError, match="missing from calendar"):
        build_m5_sales(raw)


# ======================================================== merge safety
def test_duplicate_price_row_raises(make_m5_raw):
    raw = make_m5_raw(
        extra_price_rows=[
            {"store_id": "CA_1", "item_id": "FOODS_1_001", "wm_yr_wk": 11102, "sell_price": 2.60}
        ]
    )
    with pytest.raises(pd.errors.MergeError):
        build_m5_sales(raw)


def test_duplicate_calendar_day_raises(make_m5_raw):
    raw = make_m5_raw(duplicate_calendar_day=True)
    with pytest.raises(pd.errors.MergeError):
        build_m5_sales(raw)


def test_merge_does_not_change_row_count(m5_raw_dir):
    df = build_m5_sales(m5_raw_dir, lookback_days=None)
    assert not df.duplicated(["product_id", "warehouse_id", "date"]).any()


# ================================================ contract v0.3 output
def test_output_columns_and_conditional_nulls(m5_raw_dir):
    df = build_m5_sales(m5_raw_dir)
    assert list(df.columns) == list(DAILY_PANEL_COLUMNS)
    assert set(df["category_id"]) == {"FOODS"}
    assert df["returned_qty"].isna().all()
    assert df["net_sales_qty"].isna().all()
    assert df["availability"].isna().all()
    assert str(df["stockout_flag"].dtype) == "boolean"
    assert df["stockout_flag"].isna().all()
    assert str(df["is_returns_observed"].dtype) == "boolean"
    assert str(df["is_inventory_observed"].dtype) == "boolean"
    assert not df["is_returns_observed"].any()
    assert not df["is_inventory_observed"].any()
    assert df["gross_sales_qty"].notna().all()


def test_zero_sales_not_flagged_as_stockout(m5_raw_dir):
    df = build_m5_sales(m5_raw_dir)
    zeros = df[df["gross_sales_qty"] == 0]
    assert len(zeros) > 0
    assert zeros["stockout_flag"].isna().all()


def test_output_passes_strict_validation(m5_raw_dir):
    validated = validate_sales_df(build_m5_sales(m5_raw_dir), strict_columns=True)
    for col, dtype in DAILY_PANEL_COLUMNS.items():
        assert str(validated[col].dtype) == dtype
    assert SchemaCapabilities.from_dataframe(validated, "m5") == M5_CAPABILITIES


def test_ingest_writes_valid_parquet(m5_raw_dir, tmp_path):
    out = tmp_path / "processed" / "m5_sample_panel.parquet"
    summary = ingest_m5(m5_raw_dir, out)
    loaded = load_sales_parquet(out, strict_columns=True)
    for col, dtype in DAILY_PANEL_COLUMNS.items():
        assert str(loaded[col].dtype) == dtype
    assert loaded["stockout_flag"].isna().all()
    assert summary["rows"] == ROWS_FULL
    assert summary["unique_products"] == 3
    assert summary["warehouses"] == ["CA_1", "TX_1"]
    assert summary["date_min"] == "2011-01-29"
    assert summary["date_max"] == "2011-02-07"
    assert summary["unit_price_min"] == 1.00
    assert summary["unit_price_max"] == 4.25
    assert summary["file_size_mb"] > 0
    assert summary["capabilities"] == M5_CAPABILITIES


@pytest.mark.parametrize("flag", ["--output", "--output-path"])
def test_cli_main(m5_raw_dir, tmp_path, capsys, flag):
    out = tmp_path / "cli" / "out.parquet"
    rc = main(["--raw-dir", str(m5_raw_dir), flag, str(out), "--lookback-days", "4"])
    assert rc == 0
    assert out.exists()
    printed = capsys.readouterr().out
    assert "Rows:            11" in printed
    assert "Warehouses:      CA_1, TX_1" in printed
    assert "returns_observed=False" in printed


def test_cli_full_history(m5_raw_dir, tmp_path, capsys):
    out = tmp_path / "full.parquet"
    assert main(["--raw-dir", str(m5_raw_dir), "--output", str(out), "--lookback-days", "none"]) == 0
    assert f"Rows:            {ROWS_FULL}" in capsys.readouterr().out


def test_cli_rejects_bad_lookback(m5_raw_dir, tmp_path):
    with pytest.raises(SystemExit):
        main(["--raw-dir", str(m5_raw_dir), "--lookback-days", "0"])
