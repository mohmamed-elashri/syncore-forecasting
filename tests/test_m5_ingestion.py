from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from forecasting.ingestion.m5 import build_m5_sales, find_sales_file, ingest_m5, main
from forecasting.schemas import STANDARD_SALES_SCHEMA, load_sales_parquet

DAYS = ["d_1", "d_2", "d_3", "d_4"]


def _write_raw(
    raw_dir: Path,
    *,
    sales_name: str = "sales_train_evaluation.csv",
    sales_values: dict[str, list[int]] | None = None,
    extra_price_rows: list[dict] | None = None,
    duplicate_calendar_day: bool = False,
) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)

    calendar = pd.DataFrame(
        {
            "date": ["2011-01-29", "2011-01-30", "2011-02-05", "2011-02-06"],
            "wm_yr_wk": [11101, 11101, 11102, 11102],
            "weekday": ["Saturday", "Sunday", "Saturday", "Sunday"],
            "d": DAYS,
            "event_name_1": [None, None, "SuperBowl", None],
            "snap_CA": [0, 0, 1, 1],
        }
    )
    if duplicate_calendar_day:
        calendar = pd.concat([calendar, calendar.iloc[[0]]], ignore_index=True)
    calendar.to_csv(raw_dir / "calendar.csv", index=False)

    values = sales_values or {
        "FOODS_1_001": [3, 0, 5, 2],  # launched week 11101
        "FOODS_1_002": [0, 0, 4, 1],  # launched week 11102 (pre-launch week 11101)
        "HOBBIES_1_001": [9, 9, 9, 9],  # other category
        "FOODS_1_003": [7, 7, 7, 7],  # other store (CA_2)
    }
    meta = {
        "FOODS_1_001": ("FOODS_1", "FOODS", "CA_1"),
        "FOODS_1_002": ("FOODS_1", "FOODS", "CA_1"),
        "HOBBIES_1_001": ("HOBBIES_1", "HOBBIES", "CA_1"),
        "FOODS_1_003": ("FOODS_1", "FOODS", "CA_2"),
    }
    rows = []
    for item, qty in values.items():
        dept, cat, store = meta[item]
        rows.append(
            {
                "id": f"{item}_{store}_evaluation",
                "item_id": item,
                "dept_id": dept,
                "cat_id": cat,
                "store_id": store,
                "state_id": "CA",
                **dict(zip(DAYS, qty)),
            }
        )
    pd.DataFrame(rows).to_csv(raw_dir / sales_name, index=False)

    prices = [
        {"store_id": "CA_1", "item_id": "FOODS_1_001", "wm_yr_wk": 11101, "sell_price": 2.50},
        {"store_id": "CA_1", "item_id": "FOODS_1_001", "wm_yr_wk": 11102, "sell_price": 2.75},
        {"store_id": "CA_1", "item_id": "FOODS_1_002", "wm_yr_wk": 11102, "sell_price": 1.00},
        {"store_id": "CA_1", "item_id": "HOBBIES_1_001", "wm_yr_wk": 11101, "sell_price": 9.99},
        {"store_id": "CA_1", "item_id": "HOBBIES_1_001", "wm_yr_wk": 11102, "sell_price": 9.99},
        {"store_id": "CA_2", "item_id": "FOODS_1_003", "wm_yr_wk": 11101, "sell_price": 3.00},
        {"store_id": "CA_2", "item_id": "FOODS_1_003", "wm_yr_wk": 11102, "sell_price": 3.00},
    ]
    prices += extra_price_rows or []
    pd.DataFrame(prices).to_csv(raw_dir / "sell_prices.csv", index=False)
    return raw_dir


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    return _write_raw(tmp_path / "raw")


# ------------------------------------------------------------ file detection
def test_prefers_evaluation_over_validation(tmp_path):
    raw = _write_raw(tmp_path / "raw")
    _write_raw(raw, sales_name="sales_train_validation.csv")
    assert find_sales_file(raw).name == "sales_train_evaluation.csv"


def test_falls_back_to_validation(tmp_path):
    raw = _write_raw(tmp_path / "raw", sales_name="sales_train_validation.csv")
    assert find_sales_file(raw).name == "sales_train_validation.csv"
    assert len(build_m5_sales(raw)) == 6


def test_missing_sales_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_sales_file(tmp_path)


# ------------------------------------------------------- filtering & launch
def test_filters_store_and_category(raw_dir):
    df = build_m5_sales(raw_dir)
    assert set(df["warehouse_id"]) == {"CA_1"}
    assert set(df["category_id"]) == {"FOODS"}
    assert set(df["product_id"]) == {"FOODS_1_001", "FOODS_1_002"}


def test_multiple_stores_and_categories(raw_dir):
    df = build_m5_sales(raw_dir, stores=["CA_1", "CA_2"], categories=["FOODS", "HOBBIES"])
    assert df["product_id"].nunique() == 4


def test_no_matching_rows_raises(raw_dir):
    with pytest.raises(ValueError, match="No rows"):
        build_m5_sales(raw_dir, stores=["TX_1"])


def test_drops_pre_launch_rows(raw_dir):
    df = build_m5_sales(raw_dir)
    item2 = df[df["product_id"] == "FOODS_1_002"]
    assert item2["date"].dt.strftime("%Y-%m-%d").tolist() == ["2011-02-05", "2011-02-06"]
    assert len(df[df["product_id"] == "FOODS_1_001"]) == 4
    assert len(df) == 6
    assert df["unit_price"].notna().all()
    assert (df["unit_price"] > 0).all()


def test_prices_mapped_by_week(raw_dir):
    df = build_m5_sales(raw_dir)
    item1 = df[df["product_id"] == "FOODS_1_001"]
    assert item1["unit_price"].tolist() == [2.50, 2.50, 2.75, 2.75]
    assert item1["gross_sales_qty"].tolist() == [3.0, 0.0, 5.0, 2.0]


# ------------------------------------------------------------- merge safety
def test_duplicate_price_row_raises(tmp_path):
    raw = _write_raw(
        tmp_path / "raw",
        extra_price_rows=[
            {"store_id": "CA_1", "item_id": "FOODS_1_001", "wm_yr_wk": 11101, "sell_price": 2.60}
        ],
    )
    with pytest.raises(pd.errors.MergeError):
        build_m5_sales(raw)


def test_duplicate_calendar_day_raises(tmp_path):
    raw = _write_raw(tmp_path / "raw", duplicate_calendar_day=True)
    with pytest.raises(pd.errors.MergeError):
        build_m5_sales(raw)


# ------------------------------------------------------ contract compliance
def test_contract_constants_and_provenance(raw_dir):
    df = build_m5_sales(raw_dir)
    assert (df["returned_qty"] == 0.0).all()
    assert (df["availability"] == 1.0).all()
    assert not df["stockout_flag"].any()
    assert (df["net_sales_qty"] == df["gross_sales_qty"]).all()
    assert not df["is_returns_observed"].any()
    assert not df["is_inventory_observed"].any()


def test_zero_sales_not_flagged_as_stockout(raw_dir):
    df = build_m5_sales(raw_dir)
    zeros = df[df["gross_sales_qty"] == 0]
    assert len(zeros) > 0
    assert not zeros["stockout_flag"].any()


def test_ingest_writes_valid_parquet(raw_dir, tmp_path):
    out = tmp_path / "processed" / "m5.parquet"
    summary = ingest_m5(raw_dir, out)
    assert out.exists()
    loaded = load_sales_parquet(out)
    for col, dtype in STANDARD_SALES_SCHEMA.items():
        assert str(loaded[col].dtype) == dtype
    assert list(loaded.columns[-2:]) == ["is_returns_observed", "is_inventory_observed"]
    assert not loaded.duplicated(["date", "product_id", "warehouse_id"]).any()
    assert summary["rows"] == 6
    assert summary["unique_products"] == 2
    assert summary["date_min"] == "2011-01-29"
    assert summary["date_max"] == "2011-02-06"
    assert summary["unit_price_min"] == 1.00
    assert summary["unit_price_max"] == 2.75
    assert summary["file_size_mb"] > 0


def test_cli_main(raw_dir, tmp_path, capsys):
    out = tmp_path / "cli" / "out.parquet"
    rc = main(["--raw-dir", str(raw_dir), "--output-path", str(out),
               "--stores", "CA_1", "--categories", "FOODS"])
    assert rc == 0
    assert out.exists()
    printed = capsys.readouterr().out
    assert "Rows:            6" in printed
    assert "Unique products: 2" in printed
