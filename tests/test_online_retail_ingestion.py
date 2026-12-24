"""Unit tests for forecasting.ingestion.online_retail (self-contained synthetic fixtures)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from forecasting.dataset_builder import build_daily_panel
from forecasting.ingestion.online_retail import (
    DEFAULT_CATEGORY_ID,
    DEFAULT_COUNTRIES,
    DEFAULT_WAREHOUSE_ID,
    NON_PRODUCT_STOCK_CODES,
    NON_PRODUCT_STOCK_PREFIXES,
    ONLINE_RETAIL_CAPABILITIES,
    OnlineRetailCleaningReport,
    build_online_retail_sales,
    discover_raw_file,
    ingest_online_retail,
    load_online_retail_raw,
    main,
    normalize_countries,
)
from forecasting.schemas import (
    DAILY_PANEL_COLUMNS,
    PRIMARY_KEY_COLUMNS,
    SchemaCapabilities,
    load_sales_parquet,
    read_sales_parquet_metadata,
)


def _base_rows() -> list[dict]:
    """Synthetic UCI Online Retail II transactions exercising sales, returns, and cleaning."""
    return [
        # 2010-12-01: mixed sales + return for 85123A (case + whitespace normalization + median price)
        {
            "Invoice": "536365",
            "StockCode": " 85123a ",
            "Description": "WHITE HANGING HEART",
            "Quantity": 5,
            "InvoiceDate": "2010-12-01 08:26:00",
            "Price": 1.00,
            "Customer ID": 17850.0,
            "Country": "United Kingdom",
        },
        {
            "Invoice": "536366",
            "StockCode": "85123A",
            "Description": "WHITE HANGING HEART",
            "Quantity": 3,
            "InvoiceDate": "2010-12-01 11:00:00",
            "Price": 2.00,
            "Customer ID": np.nan,  # null Customer ID MUST be preserved
            "Country": "United Kingdom",
        },
        {
            "Invoice": "C536367",
            "StockCode": "85123A",
            "Description": "WHITE HANGING HEART",
            "Quantity": -2,
            "InvoiceDate": "2010-12-01 14:15:00",
            "Price": 10.00,
            "Customer ID": 17850.0,
            "Country": "United Kingdom",
        },
        # 2010-12-02: return-only day -> gross=0.0, returned=4.0, net=-4.0 (NO clipping)
        {
            "Invoice": "C536400",
            "StockCode": "85123A",
            "Description": "WHITE HANGING HEART",
            "Quantity": -4,
            "InvoiceDate": "2010-12-02 09:00:00",
            "Price": 2.50,
            "Customer ID": 17850.0,
            "Country": "United Kingdom",
        },
        # 2010-12-02: valid alphanumeric SKU starting with 'D' (must NOT be dropped by 'D' exact code)
        {
            "Invoice": "536401",
            "StockCode": "DCGS0076",
            "Description": "VALID ALPHANUMERIC SKU",
            "Quantity": 6,
            "InvoiceDate": "2010-12-02 10:30:00",
            "Price": 4.50,
            "Customer ID": 13047.0,
            "Country": "France",
        },
        # 2010-12-05: gap (Dec 3-4 missing -> no densification), leading zero SKU, negative qty without 'C'
        {
            "Invoice": "00536500",
            "StockCode": "00123",
            "Description": "LEADING ZERO SKU",
            "Quantity": 2,
            "InvoiceDate": "2010-12-05 12:00:00",
            "Price": 3.00,
            "Customer ID": np.nan,
            "Country": "United Kingdom",
        },
        {
            "Invoice": "00536501",
            "StockCode": "00123",
            "Description": "LEADING ZERO SKU",
            "Quantity": -5,
            "InvoiceDate": "2010-12-05 16:00:00",
            "Price": 3.00,
            "Customer ID": np.nan,
            "Country": "United Kingdom",
        },
    ]


def _write_csv(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _multi_sku_gap_rows() -> list[dict]:
    """Multi-SKU fixture with store-open gaps, closed days (Dec 9, Dec 11), and price changes."""
    return [
        # Mon 2010-12-06 (open): SKU_A starts at price 2.00
        {
            "Invoice": "600001",
            "StockCode": "SKU_A",
            "Quantity": 5,
            "InvoiceDate": "2010-12-06 09:00:00",
            "Price": 2.00,
            "Country": "United Kingdom",
        },
        # Tue 2010-12-07 (open): SKU_B starts at price 10.00; SKU_A has an open-day gap
        {
            "Invoice": "600002",
            "StockCode": "SKU_B",
            "Quantity": 2,
            "InvoiceDate": "2010-12-07 10:00:00",
            "Price": 10.00,
            "Country": "United Kingdom",
        },
        # Wed 2010-12-08 (open): SKU_A price rises to 2.50; SKU_B ends at price 12.00
        {
            "Invoice": "600003",
            "StockCode": "SKU_A",
            "Quantity": 3,
            "InvoiceDate": "2010-12-08 11:00:00",
            "Price": 2.50,
            "Country": "United Kingdom",
        },
        {
            "Invoice": "600004",
            "StockCode": "SKU_B",
            "Quantity": 1,
            "InvoiceDate": "2010-12-08 12:00:00",
            "Price": 12.00,
            "Country": "United Kingdom",
        },
        # Thu 2010-12-09: CLOSED (zero storewide transactions)
        # Fri 2010-12-10 (open): SKU_C single-day activity; SKU_A has open-day gap; SKU_B already ended
        {
            "Invoice": "600005",
            "StockCode": "SKU_C",
            "Quantity": 1,
            "InvoiceDate": "2010-12-10 14:00:00",
            "Price": 7.00,
            "Country": "United Kingdom",
        },
        # Sat 2010-12-11: CLOSED (zero storewide transactions)
        # Sun 2010-12-12 (open): SKU_A ends at price 4.00
        {
            "Invoice": "600006",
            "StockCode": "SKU_A",
            "Quantity": 4,
            "InvoiceDate": "2010-12-12 15:00:00",
            "Price": 4.00,
            "Country": "United Kingdom",
        },
    ]


def test_schema_v03_compliance(tmp_path: Path):
    csv_path = _write_csv(tmp_path / "online_retail_II.csv", _base_rows())
    panel = build_online_retail_sales(csv_path)

    assert list(panel.columns) == list(DAILY_PANEL_COLUMNS)
    for col, dtype in DAILY_PANEL_COLUMNS.items():
        assert str(panel[col].dtype) == dtype, f"{col}: expected {dtype}, got {panel[col].dtype}"

    assert not panel.duplicated(PRIMARY_KEY_COLUMNS).any()
    assert panel["warehouse_id"].unique().tolist() == [DEFAULT_WAREHOUSE_ID]
    assert panel["category_id"].unique().tolist() == [DEFAULT_CATEGORY_ID]

    # Inventory unobserved -> strictly NULL (no v0.2 fabricated defaults)
    assert panel["availability"].isna().all()
    assert panel["stockout_flag"].isna().all()
    assert (panel["is_returns_observed"] == True).all()  # noqa: E712
    assert (panel["is_inventory_observed"] == False).all()  # noqa: E712

    caps = SchemaCapabilities.from_dataframe(panel, source_name="online_retail")
    assert caps == ONLINE_RETAIL_CAPABILITIES

    # Closed days (Dec 3 and Dec 4 have zero storewide transactions) must never be fabricated
    assert panel["date"].dt.strftime("%Y-%m-%d").unique().tolist() == [
        "2010-12-01",
        "2010-12-02",
        "2010-12-05",
    ]
    # Default countries=("United Kingdom",) filters out the France row (DCGS0076) -> 3 UK rows
    assert DEFAULT_COUNTRIES == ("United Kingdom",)
    assert len(panel) == 3
    assert "DCGS0076" not in set(panel["product_id"])

    # Explicit countries=None or countries="all" keeps multi-country rows (including France DCGS0076)
    all_countries_panel = build_online_retail_sales(csv_path, countries=None)
    assert len(all_countries_panel) == 4
    assert "DCGS0076" in set(all_countries_panel["product_id"])
    pd.testing.assert_frame_equal(
        all_countries_panel,
        build_online_retail_sales(csv_path, countries="all"),
    )


def test_active_span_open_days_densification_default(tmp_path: Path):
    csv_path = _write_csv(tmp_path / "online_retail_II.csv", _multi_sku_gap_rows())
    panel = build_online_retail_sales(csv_path)  # densify=True by default

    # Closed store days (Dec 9, Dec 11) must NEVER appear for any SKU
    observed_dates = panel["date"].dt.strftime("%Y-%m-%d").unique().tolist()
    assert observed_dates == [
        "2010-12-06",
        "2010-12-07",
        "2010-12-08",
        "2010-12-10",
        "2010-12-12",
    ]

    # SKU_A active span [Dec 6, Dec 12]: 5 open days (Dec 7 & Dec 10 inserted as zero-sales)
    sku_a = panel[panel["product_id"] == "SKU_A"].sort_values("date").reset_index(drop=True)
    assert sku_a["date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2010-12-06",
        "2010-12-07",
        "2010-12-08",
        "2010-12-10",
        "2010-12-12",
    ]
    assert sku_a["gross_sales_qty"].tolist() == [5.0, 0.0, 3.0, 0.0, 4.0]
    assert sku_a["returned_qty"].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0]
    assert sku_a["net_sales_qty"].tolist() == [5.0, 0.0, 3.0, 0.0, 4.0]
    # unit_price uses per-product ffill ONLY (Dec 7 = 2.00 not 2.50; Dec 10 = 2.50 not 4.00)
    assert sku_a["unit_price"].tolist() == [2.0, 2.0, 2.5, 2.5, 4.0]

    # SKU_B active span [Dec 7, Dec 8]: never filled before Dec 7 or after Dec 8
    sku_b = panel[panel["product_id"] == "SKU_B"].sort_values("date").reset_index(drop=True)
    assert sku_b["date"].dt.strftime("%Y-%m-%d").tolist() == ["2010-12-07", "2010-12-08"]
    assert sku_b["unit_price"].tolist() == [10.0, 12.0]

    # SKU_C active span [Dec 10, Dec 10]: single-day SKU stays 1 row
    sku_c = panel[panel["product_id"] == "SKU_C"].reset_index(drop=True)
    assert sku_c["date"].dt.strftime("%Y-%m-%d").tolist() == ["2010-12-10"]

    assert len(panel) == 8
    assert panel["unit_price"].notna().all()
    assert (panel["unit_price"] > 0).all()

    # Contract v0.3 conditional nullability unchanged on all rows (observed + inserted)
    assert panel["availability"].isna().all()
    assert panel["stockout_flag"].isna().all()
    assert (panel["is_returns_observed"] == True).all()  # noqa: E712
    assert (panel["is_inventory_observed"] == False).all()  # noqa: E712

    with pytest.raises(TypeError, match="densify"):
        build_online_retail_sales(csv_path, densify="false")  # type: ignore[arg-type]


def test_densify_false_preserves_sparse_rows_and_cli_no_densify(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    csv_path = _write_csv(raw_dir / "online_retail_II.csv", _multi_sku_gap_rows())

    sparse = build_online_retail_sales(csv_path, densify=False)
    assert len(sparse) == 6
    sku_a = sparse[sparse["product_id"] == "SKU_A"].sort_values("date")
    assert sku_a["date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2010-12-06",
        "2010-12-08",
        "2010-12-12",
    ]

    ingested_sparse = ingest_online_retail(raw_dir, densify=False)
    pd.testing.assert_frame_equal(ingested_sparse, sparse)

    # CLI default (densified) vs --no-densify (sparse)
    dense_out = tmp_path / "dense.parquet"
    sparse_out = tmp_path / "sparse.parquet"
    assert main(["--raw-dir", str(raw_dir), "--output", str(dense_out)]) == 0
    assert main(["--raw-dir", str(raw_dir), "--output", str(sparse_out), "--no-densify"]) == 0
    assert len(load_sales_parquet(dense_out, strict_columns=True)) == 8
    assert len(load_sales_parquet(sparse_out, strict_columns=True)) == 6


def test_sales_returns_negative_net_and_median_price(tmp_path: Path):
    csv_path = _write_csv(tmp_path / "online_retail_II.csv", _base_rows())
    panel = build_online_retail_sales(csv_path)

    # 2010-12-01, 85123A: +5, +3, -2 -> gross=8, returned=2, net=6; prices [1.0, 2.0, 10.0] -> median 2.0 (NOT sum 13.0)
    r1 = panel[(panel["date"] == "2010-12-01") & (panel["product_id"] == "85123A")].iloc[0]
    assert r1["gross_sales_qty"] == pytest.approx(8.0)
    assert r1["returned_qty"] == pytest.approx(2.0)
    assert r1["net_sales_qty"] == pytest.approx(6.0)
    assert r1["unit_price"] == pytest.approx(2.0)

    # 2010-12-02, 85123A: return-only day -> gross=0, returned=4, net=-4 (no clipping)
    r2 = panel[(panel["date"] == "2010-12-02") & (panel["product_id"] == "85123A")].iloc[0]
    assert r2["gross_sales_qty"] == pytest.approx(0.0)
    assert r2["returned_qty"] == pytest.approx(4.0)
    assert r2["net_sales_qty"] == pytest.approx(-4.0)

    # 2010-12-05, 00123: leading zeros preserved, returns > sales -> net=-3.0
    r3 = panel[(panel["date"] == "2010-12-05") & (panel["product_id"] == "00123")].iloc[0]
    assert r3["gross_sales_qty"] == pytest.approx(2.0)
    assert r3["returned_qty"] == pytest.approx(5.0)
    assert r3["net_sales_qty"] == pytest.approx(-3.0)


def test_non_product_stock_codes_and_prefixes_filtered(tmp_path: Path):
    rows = [
        # Valid SKUs that MUST survive
        {
            "Invoice": "500001",
            "StockCode": "85123A",
            "Quantity": 2,
            "InvoiceDate": "2010-12-01 10:00:00",
            "Price": 2.5,
            "Customer ID": 10001,
            "Country": "United Kingdom",
        },
        {
            "Invoice": "500002",
            "StockCode": "DCGS0076",
            "Quantity": 3,
            "InvoiceDate": "2010-12-01 11:00:00",
            "Price": 5.0,
            "Customer ID": 10002,
            "Country": "United Kingdom",
        },
    ]
    bad_codes = sorted(NON_PRODUCT_STOCK_CODES) + [
        "m",  # lowercase exact match
        " post ",  # whitespace + lowercase
        "ADJUST",
        "ADJUST2",
        "TEST001",
        "test99",
        "GIFT_0001_10",
        "gift_0001_50",
    ]
    for i, code in enumerate(bad_codes, start=1):
        rows.append(
            {
                "Invoice": f"5001{i:02d}",
                "StockCode": code,
                "Quantity": 1,
                "InvoiceDate": "2010-12-01 12:00:00",
                "Price": 10.0,
                "Customer ID": 10003,
                "Country": "United Kingdom",
            }
        )

    csv_path = _write_csv(tmp_path / "codes.csv", rows)
    panel = build_online_retail_sales(csv_path)
    assert sorted(panel["product_id"].tolist()) == ["85123A", "DCGS0076"]
    assert NON_PRODUCT_STOCK_PREFIXES == ("ADJUST", "TEST", "GIFT_")


def test_dirty_rows_filtered_and_null_customer_preserved(tmp_path: Path):
    rows = [
        # Valid row with null Customer ID (must be kept)
        {
            "Invoice": "510001",
            "StockCode": "85123A",
            "Quantity": 4,
            "InvoiceDate": "2010-12-01 10:00:00",
            "Price": 1.5,
            "Customer ID": None,
            "Country": "United Kingdom",
        },
        # Zero price -> dropped
        {
            "Invoice": "510002",
            "StockCode": "85123A",
            "Quantity": 10,
            "InvoiceDate": "2010-12-01 10:05:00",
            "Price": 0.0,
            "Customer ID": 12345,
            "Country": "United Kingdom",
        },
        # Negative price -> dropped
        {
            "Invoice": "510003",
            "StockCode": "85123A",
            "Quantity": 10,
            "InvoiceDate": "2010-12-01 10:10:00",
            "Price": -5.0,
            "Customer ID": 12345,
            "Country": "United Kingdom",
        },
        # Zero quantity -> dropped
        {
            "Invoice": "510004",
            "StockCode": "85123A",
            "Quantity": 0,
            "InvoiceDate": "2010-12-01 10:15:00",
            "Price": 2.0,
            "Customer ID": 12345,
            "Country": "United Kingdom",
        },
        # Adjustment invoice starting with A / a -> dropped
        {
            "Invoice": "A563185",
            "StockCode": "85123A",
            "Quantity": 1,
            "InvoiceDate": "2010-12-01 10:20:00",
            "Price": 100.0,
            "Customer ID": 12345,
            "Country": "United Kingdom",
        },
        {
            "Invoice": "a563186",
            "StockCode": "85123A",
            "Quantity": -1,
            "InvoiceDate": "2010-12-01 10:21:00",
            "Price": 100.0,
            "Customer ID": 12345,
            "Country": "United Kingdom",
        },
        # Anomalous cancellation invoice C* with positive Quantity -> dropped
        {
            "Invoice": "C510005",
            "StockCode": "85123A",
            "Quantity": 5,
            "InvoiceDate": "2010-12-01 10:25:00",
            "Price": 1.5,
            "Customer ID": 12345,
            "Country": "United Kingdom",
        },
        # Null / blank keys or bad date -> dropped
        {
            "Invoice": None,
            "StockCode": "85123A",
            "Quantity": 2,
            "InvoiceDate": "2010-12-01 10:30:00",
            "Price": 1.5,
            "Customer ID": 12345,
            "Country": "United Kingdom",
        },
        {
            "Invoice": "510006",
            "StockCode": "   ",
            "Quantity": 2,
            "InvoiceDate": "2010-12-01 10:35:00",
            "Price": 1.5,
            "Customer ID": 12345,
            "Country": "United Kingdom",
        },
        {
            "Invoice": "510007",
            "StockCode": "85123A",
            "Quantity": 2,
            "InvoiceDate": "not-a-date",
            "Price": 1.5,
            "Customer ID": 12345,
            "Country": "United Kingdom",
        },
    ]
    csv_path = _write_csv(tmp_path / "dirty.csv", rows)
    panel = build_online_retail_sales(csv_path)
    assert len(panel) == 1
    assert panel.loc[0, "gross_sales_qty"] == pytest.approx(4.0)
    assert panel.loc[0, "returned_qty"] == pytest.approx(0.0)


def test_column_aliases_and_directory_discovery(tmp_path: Path):
    rows = [
        {
            "InvoiceNo": "00536365",
            "StockCode": "0085123a",
            "Quantity": 7,
            "InvoiceDate": "2010-12-01 09:00:00",
            "UnitPrice": 2.25,
            "CustomerID": np.nan,
            "Country": "United Kingdom",
        }
    ]
    _write_csv(tmp_path / "custom_export.csv", rows)
    panel = build_online_retail_sales(tmp_path)  # directory auto-discovery
    assert len(panel) == 1
    assert panel.loc[0, "product_id"] == "0085123A"
    assert panel.loc[0, "gross_sales_qty"] == pytest.approx(7.0)
    assert panel.loc[0, "unit_price"] == pytest.approx(2.25)


def test_multisheet_xlsx_overlap_later_sheet_wins_no_double_count(tmp_path: Path):
    sheet_2009_2010 = pd.DataFrame(
        [
            # Strictly before Sheet 2 min date (2010-12-01) -> MUST be kept
            {
                "Invoice": "489434",
                "StockCode": "0085123A",
                "Quantity": 10,
                "InvoiceDate": "2010-11-30 16:00:00",
                "Price": 2.0,
                "Country": "United Kingdom",
            },
            # Overlapping date 2010-12-01 (even earlier time-of-day than Sheet 2!) -> MUST be dropped
            {
                "Invoice": "536365",
                "StockCode": "0085123A",
                "Quantity": 99,
                "InvoiceDate": "2010-12-01 07:00:00",
                "Price": 2.0,
                "Country": "United Kingdom",
            },
            # Overlapping date 2010-12-05 -> MUST be dropped
            {
                "Invoice": "536999",
                "StockCode": "0085123A",
                "Quantity": 50,
                "InvoiceDate": "2010-12-05 12:00:00",
                "Price": 2.0,
                "Country": "United Kingdom",
            },
        ]
    )
    sheet_2010_2011 = pd.DataFrame(
        [
            # Authoritative rows for 2010-12-01 .. 2010-12-10
            {
                "Invoice": "536365",
                "StockCode": "0085123A",
                "Quantity": 12,
                "InvoiceDate": "2010-12-01 08:26:00",
                "Price": 2.5,
                "Country": "United Kingdom",
            },
            {
                "Invoice": "537100",
                "StockCode": "0085123A",
                "Quantity": 8,
                "InvoiceDate": "2010-12-10 10:00:00",
                "Price": 2.5,
                "Country": "United Kingdom",
            },
        ]
    )

    xlsx_path = tmp_path / "online_retail_II.xlsx"
    # Intentionally write later sheet first + an empty sheet to verify chronological sorting
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        sheet_2010_2011.to_excel(writer, sheet_name="Year 2010-2011", index=False)
        pd.DataFrame().to_excel(writer, sheet_name="EmptySheet", index=False)
        sheet_2009_2010.to_excel(writer, sheet_name="Year 2009-2010", index=False)

    raw = load_online_retail_raw(tmp_path)
    assert len(raw) == 3  # 1 pre-overlap row from Sheet 1 + 2 rows from Sheet 2

    panel = build_online_retail_sales(tmp_path)
    assert panel["date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2010-11-30",
        "2010-12-01",
        "2010-12-10",
    ]
    assert panel["product_id"].unique().tolist() == ["0085123A"]
    assert panel["gross_sales_qty"].tolist() == [10.0, 12.0, 8.0]  # no 99 or 50 double-count!
    assert panel["unit_price"].tolist() == [2.0, 2.5, 2.5]


def test_lookback_days_and_full_history(tmp_path: Path):
    rows = [
        {
            "Invoice": f"50000{i}",
            "StockCode": "85123A",
            "Quantity": i,
            "InvoiceDate": f"2010-12-0{i} 10:00:00",
            "Price": 1.0,
            "Country": "United Kingdom",
        }
        for i in range(1, 6)  # Dec 1..5
    ]
    csv_path = _write_csv(tmp_path / "lookback.csv", rows)

    full = build_online_retail_sales(csv_path, lookback_days=None)
    assert len(full) == 5

    sliced = build_online_retail_sales(csv_path, lookback_days=3)
    assert sliced["date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2010-12-03",
        "2010-12-04",
        "2010-12-05",
    ]

    with pytest.raises(ValueError, match="lookback_days"):
        build_online_retail_sales(csv_path, lookback_days=0)
    with pytest.raises(TypeError, match="lookback_days"):
        build_online_retail_sales(csv_path, lookback_days=True)


def test_countries_filter_and_missing_country_error(tmp_path: Path):
    csv_path = _write_csv(tmp_path / "countries.csv", _base_rows())

    # Default filters strictly to United Kingdom (dropping 1 France row)
    uk_panel, uk_report = build_online_retail_sales(csv_path, return_report=True)
    assert len(uk_panel) == 3
    assert uk_report.dropped_country_filter == 1
    assert "DCGS0076" not in set(uk_panel["product_id"])

    # Explicit None / "all" / ["all"] disables filtering
    all_panel, all_report = build_online_retail_sales(csv_path, countries=None, return_report=True)
    assert len(all_panel) == 4
    assert all_report.dropped_country_filter == 0
    pd.testing.assert_frame_equal(all_panel, build_online_retail_sales(csv_path, countries="all"))
    pd.testing.assert_frame_equal(all_panel, build_online_retail_sales(csv_path, countries=["ALL"]))
    assert normalize_countries("all") is None
    assert normalize_countries([" all "]) is None
    with pytest.raises(ValueError, match="cannot combine 'all'"):
        normalize_countries(["United Kingdom", "all"])

    france_only = build_online_retail_sales(csv_path, countries=[" france "])
    assert france_only["product_id"].tolist() == ["DCGS0076"]

    # Missing Country column raises under default UK filter, succeeds with countries=None / "all"
    no_country_rows = [{k: v for k, v in r.items() if k != "Country"} for r in _base_rows()]
    no_country_csv = _write_csv(tmp_path / "no_country.csv", no_country_rows)
    with pytest.raises(ValueError, match="Country"):
        build_online_retail_sales(no_country_csv)
    with pytest.raises(ValueError, match="Country"):
        build_online_retail_sales(no_country_csv, countries=["United Kingdom"])
    assert len(build_online_retail_sales(no_country_csv, countries=None)) == 4
    assert len(build_online_retail_sales(no_country_csv, countries="all")) == 4


def test_error_handling_missing_files_and_columns(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_online_retail_raw(tmp_path)  # empty dir
    with pytest.raises(FileNotFoundError):
        load_online_retail_raw(tmp_path / "does_not_exist.xlsx")

    bad_ext = tmp_path / "data.json"
    bad_ext.write_text("{}")
    with pytest.raises(ValueError, match="Unsupported"):
        load_online_retail_raw(bad_ext)

    bad_cols = _write_csv(tmp_path / "bad.csv", [{"Invoice": "1", "StockCode": "A"}])
    with pytest.raises(ValueError, match="Missing required Online Retail columns"):
        load_online_retail_raw(bad_cols)


def test_ingest_parquet_roundtrip_and_cli(tmp_path: Path, capsys):
    raw_dir = tmp_path / "raw"
    _write_csv(raw_dir / "online_retail_II.csv", _base_rows())
    out_path = tmp_path / "processed" / "online_retail_sample_panel.parquet"

    panel = ingest_online_retail(raw_dir, output_path=out_path, lookback_days=None)
    assert out_path.exists()

    loaded = load_sales_parquet(out_path, strict_columns=True)
    pd.testing.assert_frame_equal(loaded, panel)
    assert str(loaded["date"].dtype) == "datetime64[us]"
    assert str(loaded["stockout_flag"].dtype) == "boolean"
    assert loaded["stockout_flag"].isna().all()
    assert str(loaded["is_returns_observed"].dtype) == "boolean"
    assert (loaded["net_sales_qty"] < 0).any()

    # CLI check (read-only and with --output)
    cli_out = tmp_path / "cli" / "panel.parquet"
    rc = main(
        [
            "--raw-dir",
            str(raw_dir),
            "--output",
            str(cli_out),
            "--warehouse-id",
            "UK_MAIN",
            "--category-id",
            "GENERAL",
            "--lookback-days",
            "none",
        ]
    )
    assert rc == 0
    assert cli_out.exists()
    printed = capsys.readouterr().out
    assert "Online Retail II ingestion complete" in printed
    assert "Negative net:    2 rows" in printed


def test_cleaning_report_counts_and_reconciliation(tmp_path: Path):
    """Every cleaning/filtering rule is counted exactly and reconciles with input/output rows."""
    rows = [
        # --- Kept rows (3 transactions across 2 dates, 2 SKUs; SKU_A has an open-day gap if densified) ---
        # 2010-12-08: SKU_A sale
        {
            "Invoice": "520001",
            "StockCode": "SKU_A",
            "Quantity": 4,
            "InvoiceDate": "2010-12-08 10:00:00",
            "Price": 2.50,
            "Country": "United Kingdom",
        },
        # 2010-12-09: SKU_B sale (store open -> creates an active-span gap day for SKU_A)
        {
            "Invoice": "520002",
            "StockCode": "SKU_B",
            "Quantity": 2,
            "InvoiceDate": "2010-12-09 11:00:00",
            "Price": 5.00,
            "Country": "United Kingdom",
        },
        # 2010-12-10: SKU_A return (valid C* with negative quantity)
        {
            "Invoice": "C520003",
            "StockCode": "SKU_A",
            "Quantity": -1,
            "InvoiceDate": "2010-12-10 12:00:00",
            "Price": 2.50,
            "Country": "United Kingdom",
        },
        # --- Rule 1: missing keys or invalid dates (3 rows) ---
        {
            "Invoice": None,
            "StockCode": "SKU_A",
            "Quantity": 1,
            "InvoiceDate": "2010-12-10 09:00:00",
            "Price": 2.50,
            "Country": "United Kingdom",
        },
        {
            "Invoice": "520004",
            "StockCode": "   ",
            "Quantity": 1,
            "InvoiceDate": "2010-12-10 09:05:00",
            "Price": 2.50,
            "Country": "United Kingdom",
        },
        {
            "Invoice": "520005",
            "StockCode": "SKU_A",
            "Quantity": 1,
            "InvoiceDate": "not-a-valid-date",
            "Price": 2.50,
            "Country": "United Kingdom",
        },
        # --- Rule 2: country filter (2 rows excluded when countries=["United Kingdom"]) ---
        {
            "Invoice": "520006",
            "StockCode": "SKU_A",
            "Quantity": 3,
            "InvoiceDate": "2010-12-10 09:10:00",
            "Price": 2.50,
            "Country": "France",
        },
        {
            "Invoice": "520007",
            "StockCode": "SKU_A",
            "Quantity": 3,
            "InvoiceDate": "2010-12-10 09:15:00",
            "Price": 2.50,
            "Country": "Germany",
        },
        # --- Rule 3a: adjustment invoices A* (2 rows) ---
        {
            "Invoice": "A563185",
            "StockCode": "SKU_A",
            "Quantity": 1,
            "InvoiceDate": "2010-12-10 09:20:00",
            "Price": 100.0,
            "Country": "United Kingdom",
        },
        {
            "Invoice": "a563186",
            "StockCode": "POST",  # hits adjustment first -> counted once, never double-counted
            "Quantity": -1,
            "InvoiceDate": "2010-12-10 09:21:00",
            "Price": 100.0,
            "Country": "United Kingdom",
        },
        # --- Rule 3b: non-product stock codes / prefixes (3 rows) ---
        {
            "Invoice": "520008",
            "StockCode": "POST",
            "Quantity": 1,
            "InvoiceDate": "2010-12-10 09:25:00",
            "Price": 18.0,
            "Country": "United Kingdom",
        },
        {
            "Invoice": "520009",
            "StockCode": "GIFT_0001_20",
            "Quantity": 1,
            "InvoiceDate": "2010-12-10 09:26:00",
            "Price": 20.0,
            "Country": "United Kingdom",
        },
        {
            "Invoice": "520010",
            "StockCode": "TEST001",
            "Quantity": 1,
            "InvoiceDate": "2010-12-10 09:27:00",
            "Price": 1.0,
            "Country": "United Kingdom",
        },
        # --- Rule 4a: invalid / non-finite quantity (2 rows) ---
        {
            "Invoice": "520011",
            "StockCode": "SKU_A",
            "Quantity": "bad_qty",
            "InvoiceDate": "2010-12-10 09:30:00",
            "Price": 2.50,
            "Country": "United Kingdom",
        },
        {
            "Invoice": "520012",
            "StockCode": "SKU_A",
            "Quantity": np.inf,
            "InvoiceDate": "2010-12-10 09:31:00",
            "Price": 2.50,
            "Country": "United Kingdom",
        },
        # --- Rule 4b: zero quantity (1 row) ---
        {
            "Invoice": "520013",
            "StockCode": "SKU_A",
            "Quantity": 0,
            "InvoiceDate": "2010-12-10 09:35:00",
            "Price": 2.50,
            "Country": "United Kingdom",
        },
        # --- Rule 4c: invalid or non-positive price (4 rows) ---
        {
            "Invoice": "520014",
            "StockCode": "SKU_A",
            "Quantity": 2,
            "InvoiceDate": "2010-12-10 09:40:00",
            "Price": 0.0,
            "Country": "United Kingdom",
        },
        {
            "Invoice": "520015",
            "StockCode": "SKU_A",
            "Quantity": 2,
            "InvoiceDate": "2010-12-10 09:41:00",
            "Price": -3.5,
            "Country": "United Kingdom",
        },
        {
            "Invoice": "520016",
            "StockCode": "SKU_A",
            "Quantity": 2,
            "InvoiceDate": "2010-12-10 09:42:00",
            "Price": "not_a_price",
            "Country": "United Kingdom",
        },
        {
            "Invoice": "520017",
            "StockCode": "SKU_A",
            "Quantity": 2,
            "InvoiceDate": "2010-12-10 09:43:00",
            "Price": np.inf,
            "Country": "United Kingdom",
        },
        # --- Rule 4d: anomalous positive-quantity cancellation C* (1 row) ---
        {
            "Invoice": "C520018",
            "StockCode": "SKU_A",
            "Quantity": 5,
            "InvoiceDate": "2010-12-10 09:45:00",
            "Price": 2.50,
            "Country": "United Kingdom",
        },
        # --- Rule 6: outside lookback window (2 rows before 2010-12-08 when lookback_days=3) ---
        {
            "Invoice": "519998",
            "StockCode": "SKU_A",
            "Quantity": 6,
            "InvoiceDate": "2010-12-01 10:00:00",
            "Price": 2.00,
            "Country": "United Kingdom",
        },
        {
            "Invoice": "519999",
            "StockCode": "SKU_B",
            "Quantity": 7,
            "InvoiceDate": "2010-12-07 10:00:00",
            "Price": 4.00,
            "Country": "United Kingdom",
        },
    ]

    csv_path = _write_csv(tmp_path / "online_retail_II.csv", rows)
    assert discover_raw_file(tmp_path) == csv_path

    # Default return_report=False preserves 100% backward compatibility (returns DataFrame only)
    default_panel = build_online_retail_sales(
        csv_path, countries=["United Kingdom"], lookback_days=3, densify=True
    )
    assert isinstance(default_panel, pd.DataFrame)

    panel_dense, report_dense = build_online_retail_sales(
        csv_path,
        countries=["United Kingdom"],
        lookback_days=3,
        densify=True,
        return_report=True,
    )
    pd.testing.assert_frame_equal(panel_dense, default_panel)
    assert isinstance(report_dense, OnlineRetailCleaningReport)

    assert report_dense.rows_input == len(rows) == 23
    assert report_dense.dropped_missing_keys_or_dates == 3
    assert report_dense.dropped_country_filter == 2
    assert report_dense.dropped_adjustment_invoices == 2
    assert report_dense.dropped_non_product_stock_codes == 3
    assert report_dense.dropped_invalid_quantity == 2
    assert report_dense.dropped_zero_quantity == 1
    assert report_dense.dropped_invalid_or_non_positive_price == 4
    assert report_dense.dropped_anomalous_cancellations == 1
    assert report_dense.dropped_outside_lookback == 2
    assert report_dense.total_dropped == 20
    assert report_dense.rows_after_cleaning == 3
    assert report_dense.rows_input - report_dense.total_dropped == report_dense.rows_after_cleaning
    # Densified output adds 1 zero-activity row for SKU_A on 2010-12-09 -> 4 panel rows
    assert report_dense.rows_output_panel == len(panel_dense) == 4

    as_dict = report_dense.as_dict()
    assert as_dict == {
        "rows_input": 23,
        "dropped_missing_keys_or_dates": 3,
        "dropped_country_filter": 2,
        "dropped_adjustment_invoices": 2,
        "dropped_non_product_stock_codes": 3,
        "dropped_invalid_quantity": 2,
        "dropped_zero_quantity": 1,
        "dropped_invalid_or_non_positive_price": 4,
        "dropped_anomalous_cancellations": 1,
        "dropped_outside_lookback": 2,
        "total_dropped": 20,
        "rows_after_cleaning": 3,
        "rows_output_panel": 4,
    }

    # Sparse mode has identical cleaning drops, with rows_output_panel == 3
    panel_sparse, report_sparse = build_online_retail_sales(
        csv_path,
        countries=["United Kingdom"],
        lookback_days=3,
        densify=False,
        return_report=True,
    )
    assert report_sparse.total_dropped == 20
    assert report_sparse.rows_after_cleaning == 3
    assert report_sparse.rows_output_panel == len(panel_sparse) == 3

    # Frozen dataclass & reconciliation guardrails
    with pytest.raises(AttributeError):
        report_dense.rows_input = 99  # type: ignore[misc]
    with pytest.raises(ValueError, match="reconciliation mismatch"):
        OnlineRetailCleaningReport(
            rows_input=10,
            dropped_missing_keys_or_dates=1,
            dropped_country_filter=0,
            dropped_adjustment_invoices=0,
            dropped_non_product_stock_codes=0,
            dropped_invalid_quantity=0,
            dropped_zero_quantity=0,
            dropped_invalid_or_non_positive_price=0,
            dropped_anomalous_cancellations=0,
            dropped_outside_lookback=0,
            rows_after_cleaning=8,  # should be 9
            rows_output_panel=8,
        )
    with pytest.raises(TypeError, match="return_report"):
        build_online_retail_sales(csv_path, return_report="yes")  # type: ignore[arg-type]

    # dataset_builder stamps currency="GBP", countries=["United Kingdom"], and cleaning_report by default
    parquet_out = tmp_path / "processed" / "or_report_meta.parquet"
    panel_built, _ = build_daily_panel(
        "online_retail", tmp_path, lookback_days=3, output_path=parquet_out
    )
    meta = read_sales_parquet_metadata(parquet_out)
    assert meta["currency"] == "GBP"
    assert meta["countries"] == ["United Kingdom"]
    assert meta["densified"] is True
    assert isinstance(meta["cleaning_report"], dict)
    assert meta["cleaning_report"]["rows_input"] == 23
    assert meta["cleaning_report"]["dropped_country_filter"] == 2
    assert meta["cleaning_report"]["rows_output_panel"] == len(panel_built) == 4
    assert (
        meta["cleaning_report"]["rows_input"] - meta["cleaning_report"]["total_dropped"]
        == meta["cleaning_report"]["rows_after_cleaning"]
    )

    # Explicit countries="all" disables country filter in dataset_builder metadata too
    parquet_all = tmp_path / "processed" / "or_report_all.parquet"
    panel_all, _ = build_daily_panel(
        "online_retail", tmp_path, countries="all", lookback_days=3, output_path=parquet_all
    )
    meta_all = read_sales_parquet_metadata(parquet_all)
    assert meta_all["countries"] is None
    assert meta_all["cleaning_report"]["dropped_country_filter"] == 0
    assert meta_all["cleaning_report"]["rows_output_panel"] == len(panel_all)
