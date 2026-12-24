from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from forecasting import dataset_builder
from forecasting.dataset_builder import (
    _build_daily_panel_with_report,
    build_daily_panel,
    main,
)
from forecasting.ingestion import m5
from forecasting.ingestion.m5 import M5_CAPABILITIES
from forecasting.ingestion.online_retail import ONLINE_RETAIL_CAPABILITIES
from forecasting.schemas import (
    CONTRACT_VERSION,
    DAILY_PANEL_COLUMNS,
    PRIMARY_KEY_COLUMNS,
    SchemaCapabilities,
    load_sales_parquet,
    read_sales_parquet_metadata,
)

ROWS_FULL = 23


def _write_online_retail_fixture(raw_dir) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "Invoice": "536365",
                "StockCode": "85123A",
                "Quantity": 10,
                "InvoiceDate": "2010-12-01 09:00:00",
                "Price": 2.50,
                "Customer ID": 17850.0,
                "Country": "United Kingdom",
            },
            {
                "Invoice": "C536366",
                "StockCode": "85123A",
                "Quantity": -3,
                "InvoiceDate": "2010-12-01 12:00:00",
                "Price": 2.50,
                "Customer ID": 17850.0,
                "Country": "United Kingdom",
            },
            {
                "Invoice": "C536400",
                "StockCode": "85123A",
                "Quantity": -4,
                "InvoiceDate": "2010-12-02 10:00:00",
                "Price": 2.50,
                "Customer ID": np.nan,
                "Country": "United Kingdom",
            },
            {
                "Invoice": "536401",
                "StockCode": "POST",  # non-product -> filtered out
                "Quantity": 1,
                "InvoiceDate": "2010-12-02 11:00:00",
                "Price": 18.00,
                "Customer ID": 17850.0,
                "Country": "United Kingdom",
            },
        ]
    ).to_csv(raw_dir / "online_retail_II.csv", index=False)


def test_build_m5_end_to_end(m5_raw_dir):
    panel, caps = build_daily_panel("m5", m5_raw_dir)
    assert caps == M5_CAPABILITIES
    assert isinstance(caps, SchemaCapabilities)
    assert list(panel.columns) == list(DAILY_PANEL_COLUMNS)
    for col, dtype in DAILY_PANEL_COLUMNS.items():
        assert str(panel[col].dtype) == dtype
    assert not panel.duplicated(PRIMARY_KEY_COLUMNS).any()
    assert set(panel["warehouse_id"]) == {"CA_1", "TX_1"}
    assert len(panel) == ROWS_FULL


def test_build_saves_parquet_roundtrip(m5_raw_dir, tmp_path):
    out = tmp_path / "processed" / "m5_sample_panel.parquet"
    panel, _ = build_daily_panel("m5", m5_raw_dir, output_path=out)
    assert out.exists()
    loaded = load_sales_parquet(out, strict_columns=True)
    pd.testing.assert_frame_equal(loaded, panel)
    assert str(loaded["stockout_flag"].dtype) == "boolean"

    meta = read_sales_parquet_metadata(out)
    assert meta["source"] == "m5"
    assert meta["source_file"] == "sales_train_evaluation.csv"
    assert meta["lookback_days"] == 730
    assert meta["stores"] == ["CA_1", "TX_1"]
    assert meta["categories"] == ["FOODS"]
    assert meta["contract_version"] == CONTRACT_VERSION
    assert meta["cleaning_report"] == {
        "rows_input": 30,
        "rows_dropped_missing_price_total": 7,
        "rows_dropped_missing_price_pre_launch": 7,
        "rows_dropped_missing_price_mid_life": 0,
        "rows_output_panel": ROWS_FULL,
    }
    assert datetime.fromisoformat(meta["generated_at"]).tzinfo is not None


def test_build_m5_validation_filename_recorded_in_metadata(make_m5_raw, tmp_path):
    raw_dir = make_m5_raw(sales_name="sales_train_validation.csv")
    out = tmp_path / "processed" / "m5_val.parquet"
    build_daily_panel(
        "m5", raw_dir, stores=["TX_1"], categories=["FOODS"], lookback_days=4, output_path=out
    )
    meta = read_sales_parquet_metadata(out)
    assert meta["source"] == "m5"
    assert meta["source_file"] == "sales_train_validation.csv"
    assert meta["lookback_days"] == 4
    assert meta["stores"] == ["TX_1"]
    assert meta["categories"] == ["FOODS"]
    assert meta["contract_version"] == CONTRACT_VERSION
    assert datetime.fromisoformat(meta["generated_at"]).tzinfo is not None


def test_no_output_path_writes_nothing(m5_raw_dir, tmp_path):
    build_daily_panel("m5", m5_raw_dir)
    assert not list(tmp_path.rglob("*.parquet"))


def test_lookback_and_store_passthrough(m5_raw_dir):
    panel, _ = build_daily_panel("m5", m5_raw_dir, stores=["TX_1"], lookback_days=4)
    assert set(panel["warehouse_id"]) == {"TX_1"}
    assert panel["date"].nunique() == 4


def test_full_history_option(m5_raw_dir):
    panel, _ = build_daily_panel("m5", m5_raw_dir, lookback_days=None)
    assert panel["date"].nunique() == 10


def test_source_name_is_case_insensitive(m5_raw_dir):
    _, caps = build_daily_panel(" M5 ", m5_raw_dir)
    assert caps.source_name == "m5"


def test_build_online_retail_end_to_end_and_roundtrip(tmp_path):
    raw_dir = tmp_path / "raw" / "online_retail"
    _write_online_retail_fixture(raw_dir)
    out = tmp_path / "processed" / "online_retail_sample_panel.parquet"

    panel, caps = build_daily_panel("online_retail", raw_dir, output_path=out)
    assert caps == ONLINE_RETAIL_CAPABILITIES
    assert list(panel.columns) == list(DAILY_PANEL_COLUMNS)
    for col, dtype in DAILY_PANEL_COLUMNS.items():
        assert str(panel[col].dtype) == dtype
    assert not panel.duplicated(PRIMARY_KEY_COLUMNS).any()
    assert panel["warehouse_id"].unique().tolist() == ["UK_MAIN"]
    assert panel["category_id"].unique().tolist() == ["GENERAL"]
    assert panel["net_sales_qty"].tolist() == [7.0, -4.0]  # negative net preserved

    assert out.exists()
    loaded = load_sales_parquet(out, strict_columns=True)
    pd.testing.assert_frame_equal(loaded, panel)
    assert str(loaded["stockout_flag"].dtype) == "boolean"
    assert loaded["stockout_flag"].isna().all()

    meta = read_sales_parquet_metadata(out)
    assert meta["source"] == "online_retail"
    assert meta["source_file"] == "online_retail_II.csv"
    assert meta["lookback_days"] == 730
    assert meta["stores"] == ["UK_MAIN"]
    assert meta["categories"] == ["GENERAL"]
    assert meta["countries"] == ["United Kingdom"]
    assert meta["densified"] is True
    assert meta["contract_version"] == CONTRACT_VERSION
    assert datetime.fromisoformat(meta["generated_at"]).tzinfo is not None


def test_build_online_retail_densify_metadata_and_cli_no_densify(m5_raw_dir, tmp_path):
    raw_dir = tmp_path / "raw" / "online_retail_gaps"
    raw_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "Invoice": "600001",
                "StockCode": "SKU_A",
                "Quantity": 5,
                "InvoiceDate": "2010-12-06 09:00:00",
                "Price": 2.00,
                "Country": "United Kingdom",
            },
            {
                "Invoice": "600002",
                "StockCode": "SKU_B",
                "Quantity": 2,
                "InvoiceDate": "2010-12-07 10:00:00",
                "Price": 10.00,
                "Country": "United Kingdom",
            },
            # Dec 8 closed; Dec 9 open -> SKU_A has 1 open-day gap on Dec 7
            {
                "Invoice": "600003",
                "StockCode": "SKU_A",
                "Quantity": 4,
                "InvoiceDate": "2010-12-09 11:00:00",
                "Price": 3.00,
                "Country": "United Kingdom",
            },
        ]
    ).to_csv(raw_dir / "online_retail_II.csv", index=False)

    out_dense = tmp_path / "processed" / "or_dense.parquet"
    dense_panel, _ = build_daily_panel("online_retail", raw_dir, output_path=out_dense)
    assert len(dense_panel) == 4  # 3 observed + 1 inserted open-day zero row for SKU_A on Dec 7
    dense_meta = read_sales_parquet_metadata(out_dense)
    assert dense_meta["densified"] is True

    out_sparse = tmp_path / "processed" / "or_sparse.parquet"
    sparse_panel, _ = build_daily_panel(
        "online_retail", raw_dir, output_path=out_sparse, densify=False
    )
    assert len(sparse_panel) == 3
    sparse_meta = read_sales_parquet_metadata(out_sparse)
    assert sparse_meta["densified"] is False

    out_cli_sparse = tmp_path / "processed" / "or_cli_sparse.parquet"
    rc = main(
        [
            "--source",
            "online_retail",
            "--raw-dir",
            str(raw_dir),
            "--output",
            str(out_cli_sparse),
            "--no-densify",
        ]
    )
    assert rc == 0
    assert len(load_sales_parquet(out_cli_sparse, strict_columns=True)) == 3
    assert read_sales_parquet_metadata(out_cli_sparse)["densified"] is False

    # M5 remains backward compatible by default, and rejects explicit densify=False cleanly
    with pytest.raises(ValueError, match="online_retail"):
        build_daily_panel("m5", m5_raw_dir, densify=False)


def test_build_online_retail_xlsx_filename_recorded_in_metadata(tmp_path):
    raw_dir = tmp_path / "raw" / "online_retail_xlsx"
    raw_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "Invoice": "536365",
                "StockCode": "85123A",
                "Quantity": 5,
                "InvoiceDate": "2010-12-01 09:00:00",
                "Price": 2.50,
            }
        ]
    ).to_excel(raw_dir / "custom_retail.xlsx", index=False)
    out = tmp_path / "processed" / "or_xlsx.parquet"
    build_daily_panel(
        "online_retail",
        raw_dir,
        stores=["EU_MAIN"],
        categories=["GIFTS"],
        countries="all",
        lookback_days=None,
        output_path=out,
    )
    meta = read_sales_parquet_metadata(out)
    assert meta["source"] == "online_retail"
    assert meta["source_file"] == "custom_retail.xlsx"
    assert meta["lookback_days"] is None
    assert meta["stores"] == ["EU_MAIN"]
    assert meta["categories"] == ["GIFTS"]
    assert meta["countries"] is None
    assert meta["contract_version"] == CONTRACT_VERSION
    assert datetime.fromisoformat(meta["generated_at"]).tzinfo is not None


def test_build_online_retail_countries_cli_and_metadata(m5_raw_dir, tmp_path):
    raw_dir = tmp_path / "raw" / "online_retail_countries"
    raw_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "Invoice": "536365",
                "StockCode": "SKU_UK",
                "Quantity": 5,
                "InvoiceDate": "2010-12-01 09:00:00",
                "Price": 2.50,
                "Country": "United Kingdom",
            },
            {
                "Invoice": "536366",
                "StockCode": "SKU_FR",
                "Quantity": 3,
                "InvoiceDate": "2010-12-01 10:00:00",
                "Price": 4.00,
                "Country": "France",
            },
            {
                "Invoice": "536367",
                "StockCode": "SKU_DE",
                "Quantity": 2,
                "InvoiceDate": "2010-12-01 11:00:00",
                "Price": 3.00,
                "Country": "Germany",
            },
        ]
    ).to_csv(raw_dir / "online_retail_II.csv", index=False)

    # Default CLI filters to United Kingdom only
    out_uk = tmp_path / "processed" / "or_uk.parquet"
    assert main(["--source", "online_retail", "--raw-dir", str(raw_dir), "--output", str(out_uk)]) == 0
    assert load_sales_parquet(out_uk)["product_id"].tolist() == ["SKU_UK"]
    meta_uk = read_sales_parquet_metadata(out_uk)
    assert meta_uk["countries"] == ["United Kingdom"]
    assert meta_uk["cleaning_report"]["dropped_country_filter"] == 2

    # --countries all disables country filtering
    out_all = tmp_path / "processed" / "or_all.parquet"
    assert (
        main(
            [
                "--source",
                "online_retail",
                "--raw-dir",
                str(raw_dir),
                "--output",
                str(out_all),
                "--countries",
                "all",
            ]
        )
        == 0
    )
    assert sorted(load_sales_parquet(out_all)["product_id"].tolist()) == ["SKU_DE", "SKU_FR", "SKU_UK"]
    meta_all = read_sales_parquet_metadata(out_all)
    assert meta_all["countries"] is None
    assert meta_all["cleaning_report"]["dropped_country_filter"] == 0

    # Explicit multi-country list
    out_multi = tmp_path / "processed" / "or_multi.parquet"
    assert (
        main(
            [
                "--source",
                "online_retail",
                "--raw-dir",
                str(raw_dir),
                "--output",
                str(out_multi),
                "--countries",
                "United Kingdom",
                "France",
            ]
        )
        == 0
    )
    assert sorted(load_sales_parquet(out_multi)["product_id"].tolist()) == ["SKU_FR", "SKU_UK"]
    meta_multi = read_sales_parquet_metadata(out_multi)
    assert meta_multi["countries"] == ["United Kingdom", "France"]
    assert meta_multi["cleaning_report"]["dropped_country_filter"] == 1

    # Any explicit countries argument (even "United Kingdom") rejected for m5 via API and CLI
    with pytest.raises(ValueError, match="online_retail"):
        build_daily_panel("m5", m5_raw_dir, countries=["France"])
    with pytest.raises(ValueError, match="online_retail"):
        build_daily_panel("m5", m5_raw_dir, countries=("United Kingdom",))
    with pytest.raises(ValueError, match="online_retail"):
        main(["--source", "m5", "--raw-dir", str(m5_raw_dir), "--countries", "United Kingdom"])


def test_online_retail_report_profiles_missing_vs_zero(tmp_path):
    raw_dir = tmp_path / "raw" / "online_retail"
    _write_online_retail_fixture(raw_dir)

    panel, caps, report = _build_daily_panel_with_report("online_retail", raw_dir)
    assert caps == ONLINE_RETAIL_CAPABILITIES
    assert report.loc["returned_qty", "pct_missing"] == 0.0
    assert report.loc["net_sales_qty", "pct_missing"] == 0.0
    assert report.loc["availability", "pct_missing"] == 100.0
    assert report.loc["stockout_flag", "pct_missing"] == 100.0
    assert report.loc["gross_sales_qty", "n_zero"] == 1  # return-only day
    assert (report["n_rows"] == len(panel)).all()


def test_online_retail_multi_store_and_category_rejected(tmp_path):
    raw_dir = tmp_path / "raw" / "online_retail"
    _write_online_retail_fixture(raw_dir)

    with pytest.raises(ValueError, match="single-warehouse"):
        build_daily_panel("online_retail", raw_dir, stores=["UK_1", "UK_2"])
    with pytest.raises(ValueError, match="single-warehouse"):
        build_daily_panel("online_retail", raw_dir, stores=[])
    with pytest.raises(ValueError, match="single-category"):
        build_daily_panel("online_retail", raw_dir, categories=["A", "B"])

    custom, _ = build_daily_panel(
        "online_retail", raw_dir, stores=["EU_MAIN"], categories=["GIFTS"]
    )
    assert custom["warehouse_id"].unique().tolist() == ["EU_MAIN"]
    assert custom["category_id"].unique().tolist() == ["GIFTS"]


def test_unknown_source(tmp_path):
    with pytest.raises(ValueError, match="Unknown source"):
        build_daily_panel("favorita", tmp_path)


def test_report_profiles_missing_vs_zero(m5_raw_dir):
    panel, caps, report = _build_daily_panel_with_report("m5", m5_raw_dir)
    for col in ["returned_qty", "net_sales_qty", "availability", "stockout_flag"]:
        assert report.loc[col, "pct_missing"] == 100.0
    assert report.loc["gross_sales_qty", "n_missing"] == 0
    assert report.loc["gross_sales_qty", "n_zero"] == int((panel["gross_sales_qty"] == 0).sum()) > 0
    assert (report["n_rows"] == len(panel)).all()


def test_capability_mismatch_is_rejected(m5_raw_dir, monkeypatch):
    def fake_build(*args, **kwargs):
        df = pd.DataFrame(
            {
                "date": ["2026-01-01"],
                "product_id": ["A"],
                "warehouse_id": ["CA_1"],
                "category_id": ["FOODS"],
                "gross_sales_qty": [1.0],
                "returned_qty": [0.0],
                "net_sales_qty": [1.0],
                "unit_price": [1.0],
                "stockout_flag": pd.array([pd.NA], dtype="boolean"),
                "availability": [np.nan],
                "is_returns_observed": pd.array([True], dtype="boolean"),
                "is_inventory_observed": pd.array([False], dtype="boolean"),
            }
        )
        if kwargs.get("return_report"):
            return df, m5.M5CleaningReport(1, 0, 0, 0, 1)
        return df

    monkeypatch.setattr(m5, "build_m5_sales", fake_build)
    with pytest.raises(ValueError, match="contradict declared capabilities"):
        build_daily_panel("m5", m5_raw_dir)


def test_invalid_panel_is_not_saved(m5_raw_dir, tmp_path, monkeypatch):
    original = m5.build_m5_sales

    def corrupt(*args, **kwargs):
        result = original(*args, **kwargs)
        if kwargs.get("return_report"):
            df, report = result
            df["availability"] = 1.0  # v0.2-style fabricated default
            return df, report
        result["availability"] = 1.0  # v0.2-style fabricated default
        return result

    monkeypatch.setattr(m5, "build_m5_sales", corrupt)
    out = tmp_path / "bad.parquet"
    with pytest.raises(ValueError, match="is_inventory_observed == False"):
        build_daily_panel("m5", m5_raw_dir, output_path=out)
    assert not out.exists()


def test_cli_prints_summary(m5_raw_dir, tmp_path, capsys):
    out = tmp_path / "cli" / "m5_sample_panel.parquet"
    rc = main(["--source", "m5", "--raw-dir", str(m5_raw_dir), "--output", str(out)])
    assert rc == 0
    assert out.exists()
    printed = capsys.readouterr().out
    assert f"Shape:        ({ROWS_FULL}, 12)" in printed
    assert "2011-01-29 -> 2011-02-07" in printed
    assert "SchemaCapabilities(returns_observed=False, inventory_observed=False, source_name='m5')" in printed
    assert "missing_vs_zero_report" in printed
    assert "pct_missing" in printed


def test_cli_online_retail_prints_summary(tmp_path, capsys):
    raw_dir = tmp_path / "raw" / "online_retail"
    _write_online_retail_fixture(raw_dir)
    out = tmp_path / "cli" / "online_retail_sample_panel.parquet"

    rc = main(["--source", "online_retail", "--raw-dir", str(raw_dir), "--output", str(out)])
    assert rc == 0
    assert out.exists()
    printed = capsys.readouterr().out
    assert "Daily panel built (source=online_retail)" in printed
    assert "Shape:        (2, 12)" in printed
    assert (
        "SchemaCapabilities(returns_observed=True, inventory_observed=False, "
        "source_name='online_retail')" in printed
    )
    assert "missing_vs_zero_report" in printed


def test_public_api():
    assert dataset_builder.SUPPORTED_SOURCES == ("m5", "online_retail")
    assert dataset_builder.UPCOMING_SOURCES == {}
