from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from forecasting.schemas import (
    ALWAYS_NON_NULL_COLUMNS,
    ALWAYS_REQUIRED_SALES_COLUMNS,
    CONTRACT_VERSION,
    DAILY_PANEL_COLUMNS,
    FORECAST_OUTPUT_SCHEMA,
    FORECAST_PRIMARY_KEY_COLUMNS,
    OBSERVATION_FLAG_COLUMNS,
    PRIMARY_KEY_COLUMNS,
    STANDARD_SALES_SCHEMA,
    TARGET_COLUMN,
    ForecastOutputRow,
    SchemaCapabilities,
    _observed_rows,
    contract_columns,
    load_forecast_parquet,
    load_sales_parquet,
    missing_vs_zero_report,
    read_sales_parquet_metadata,
    save_forecast_parquet,
    save_sales_parquet,
    validate_forecast_df,
    validate_sales_df,
)

EXPECTED_PANEL = {
    "date": "datetime64[us]",
    "product_id": "string",
    "warehouse_id": "string",
    "category_id": "string",
    "gross_sales_qty": "float64",
    "returned_qty": "float64",
    "net_sales_qty": "float64",
    "unit_price": "float64",
    "stockout_flag": "boolean",
    "availability": "float64",
    "is_returns_observed": "boolean",
    "is_inventory_observed": "boolean",
}


# =============================================================== fixtures
def make_observed() -> pd.DataFrame:
    """Fully observed panel (returns + inventory), e.g. an ERP source."""
    return pd.DataFrame(
        {
            "date": ["2026-01-01", "2026-01-02", "2026-01-03"],
            "product_id": ["SKU_001"] * 3,
            "warehouse_id": ["WH_CAIRO"] * 3,
            "category_id": ["FOODS"] * 3,
            "gross_sales_qty": [20.0, 15.0, 0.0],
            "returned_qty": [2.0, 0.0, 0.0],
            "net_sales_qty": [18.0, 15.0, 0.0],
            "unit_price": [45.5, 45.5, 45.5],
            "stockout_flag": pd.array([False, False, True], dtype="boolean"),
            "availability": [1.0, 0.85, 0.0],
            "is_returns_observed": pd.array([True] * 3, dtype="boolean"),
            "is_inventory_observed": pd.array([True] * 3, dtype="boolean"),
        }
    )


def make_unobserved() -> pd.DataFrame:
    """M5-style panel: returns and inventory unobserved -> NULL."""
    n = 3
    return pd.DataFrame(
        {
            "date": ["2026-01-01", "2026-01-02", "2026-01-03"],
            "product_id": ["FOODS_1_001"] * n,
            "warehouse_id": ["CA_1"] * n,
            "category_id": ["FOODS"] * n,
            "gross_sales_qty": [3.0, 0.0, 5.0],
            "returned_qty": [np.nan] * n,
            "net_sales_qty": [np.nan] * n,
            "unit_price": [2.5, 2.5, 2.75],
            "stockout_flag": pd.array([pd.NA] * n, dtype="boolean"),
            "availability": [np.nan] * n,
            "is_returns_observed": pd.array([False] * n, dtype="boolean"),
            "is_inventory_observed": pd.array([False] * n, dtype="boolean"),
        }
    )


def make_mixed() -> pd.DataFrame:
    """Rows with observed and unobserved flags in the same panel."""
    return pd.DataFrame(
        {
            "date": ["2026-01-01", "2026-01-01", "2026-01-02", "2026-01-02"],
            "product_id": ["A", "B", "A", "B"],
            "warehouse_id": ["WH1"] * 4,
            "category_id": ["FOODS"] * 4,
            "gross_sales_qty": [5.0, 4.0, 2.0, 1.0],
            "returned_qty": [1.0, np.nan, 7.0, np.nan],
            "net_sales_qty": [4.0, np.nan, -5.0, np.nan],
            "unit_price": [1.0, 2.0, 1.0, 2.0],
            "stockout_flag": pd.array([pd.NA, False, pd.NA, True], dtype="boolean"),
            "availability": [np.nan, 0.5, np.nan, 0.0],
            "is_returns_observed": pd.array([True, False, True, False], dtype="boolean"),
            "is_inventory_observed": pd.array([False, True, False, True], dtype="boolean"),
        }
    )


def make_forecast() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": ["2026-02-01", "2026-02-02"],
            "product_id": ["SKU_001", "SKU_001"],
            "warehouse_id": ["WH_CAIRO", "WH_CAIRO"],
            "predicted_demand": [10.0, 12.0],
            "lower_bound": [8.0, 12.0],
            "upper_bound": [12.0, 12.0],
            "reorder_point": [20.0, 0.0],
            "is_anomaly": [False, True],
        }
    )


def assert_panel_dtypes(df: pd.DataFrame) -> None:
    for col, dtype in EXPECTED_PANEL.items():
        assert str(df[col].dtype) == dtype, (col, str(df[col].dtype))


# ======================================================= contract symbols
def test_daily_panel_columns_exact():
    assert DAILY_PANEL_COLUMNS == EXPECTED_PANEL
    assert len(DAILY_PANEL_COLUMNS) == 12


def test_standard_schema_matches_daily_panel():
    assert STANDARD_SALES_SCHEMA == DAILY_PANEL_COLUMNS
    assert "is_returns_observed" in STANDARD_SALES_SCHEMA
    assert "is_inventory_observed" in STANDARD_SALES_SCHEMA


def test_string_dtype_consistent():
    assert DAILY_PANEL_COLUMNS["product_id"] == DAILY_PANEL_COLUMNS["warehouse_id"]
    assert DAILY_PANEL_COLUMNS["product_id"] == FORECAST_OUTPUT_SCHEMA["product_id"]


def test_primary_key_and_target():
    assert PRIMARY_KEY_COLUMNS == ["date", "product_id", "warehouse_id"]
    assert PRIMARY_KEY_COLUMNS == FORECAST_PRIMARY_KEY_COLUMNS
    assert TARGET_COLUMN == "gross_sales_qty"
    assert FORECAST_OUTPUT_SCHEMA["date"] == "datetime64[us]"


def test_part_b_agreed_symbols():
    assert OBSERVATION_FLAG_COLUMNS == {
        "is_inventory_observed": ("availability", "stockout_flag"),
        "is_returns_observed": ("returned_qty", "net_sales_qty"),
    }
    assert ALWAYS_REQUIRED_SALES_COLUMNS == [
        "date",
        "product_id",
        "warehouse_id",
        "category_id",
        "gross_sales_qty",
        "unit_price",
        "is_returns_observed",
        "is_inventory_observed",
    ]
    assert ALWAYS_NON_NULL_COLUMNS == ALWAYS_REQUIRED_SALES_COLUMNS
    assert contract_columns(make_observed()) == list(DAILY_PANEL_COLUMNS)
    mixed = validate_sales_df(make_mixed())
    assert _observed_rows(mixed, "is_returns_observed").tolist() == [True, False, True, False]
    assert _observed_rows(mixed, "is_inventory_observed").tolist() == [False, True, False, True]


# ===================================================== SchemaCapabilities
def test_capabilities_frozen_and_defaults():
    caps = SchemaCapabilities(returns_observed=False, inventory_observed=True)
    assert caps.source_name == ""
    with pytest.raises(Exception):
        caps.returns_observed = True  # type: ignore[misc]


def test_capabilities_from_uniform_frames():
    assert SchemaCapabilities.from_dataframe(make_observed()) == SchemaCapabilities(True, True)
    assert SchemaCapabilities.from_dataframe(make_unobserved()) == SchemaCapabilities(False, False)


def test_capabilities_from_mixed_frame_uses_any():
    caps = SchemaCapabilities.from_dataframe(make_mixed(), source_name="mixed")
    assert caps == SchemaCapabilities(True, True, "mixed")


def test_capabilities_missing_columns():
    with pytest.raises(ValueError, match="missing observation flag columns"):
        SchemaCapabilities.from_dataframe(make_observed().drop(columns=["is_inventory_observed"]))


def test_capabilities_null_flags():
    df = make_observed()
    df["is_returns_observed"] = [True, None, True]
    with pytest.raises(ValueError, match="contains nulls"):
        SchemaCapabilities.from_dataframe(df)


# ====================================================== ForecastOutputRow
def test_forecast_output_row_roundtrip_into_validator():
    rows = [
        ForecastOutputRow("2026-02-01", "SKU_001", "WH_CAIRO", 10.0, 8.0, 12.0, 20.0),
        ForecastOutputRow(
            pd.Timestamp("2026-02-02"), "SKU_001", "WH_CAIRO", 12, 12, 12, 0,
            is_anomaly=True, model_version="ridge-v1", generated_at="2026-02-01T06:00:00",
        ),
    ]
    assert isinstance(rows[0].date, pd.Timestamp)
    assert rows[0].model_version is None and rows[0].generated_at is None
    assert isinstance(rows[1].generated_at, pd.Timestamp)
    out = validate_forecast_df(pd.DataFrame([r.to_dict() for r in rows]))
    for col, dtype in FORECAST_OUTPUT_SCHEMA.items():
        assert str(out[col].dtype) == dtype
    assert list(out.columns[-2:]) == ["model_version", "generated_at"]


def test_forecast_output_row_fields_cover_schema():
    fields = set(ForecastOutputRow.__dataclass_fields__)
    assert set(FORECAST_OUTPUT_SCHEMA) <= fields
    assert {"model_version", "generated_at"} <= fields


def test_forecast_output_row_frozen():
    row = ForecastOutputRow("2026-02-01", "A", "W", 1.0, 0.0, 2.0, 0.0)
    with pytest.raises(Exception):
        row.predicted_demand = 5.0  # type: ignore[misc]


@pytest.mark.parametrize(
    "pred, lo, hi, rop",
    [(5.0, 6.0, 9.0, 0.0), (5.0, 1.0, 4.0, 0.0), (5.0, -1.0, 9.0, 0.0),
     (5.0, 1.0, 9.0, -1.0), (float("nan"), 0.0, 1.0, 0.0)],
)
def test_forecast_output_row_invalid(pred, lo, hi, rop):
    with pytest.raises(ValueError):
        ForecastOutputRow("2026-02-01", "A", "W", pred, lo, hi, rop)


# ================================================== missing_vs_zero_report
def test_missing_vs_zero_report_counts():
    report = missing_vs_zero_report(validate_sales_df(make_mixed()))
    assert list(report.columns) == ["n_rows", "n_missing", "pct_missing", "n_zero", "pct_zero"]
    assert "date" not in report.index and "product_id" not in report.index
    assert report.loc["returned_qty", "n_missing"] == 2
    assert report.loc["returned_qty", "pct_missing"] == 50.0
    assert report.loc["availability", "n_zero"] == 1
    assert report.loc["stockout_flag", "n_missing"] == 2
    assert report.loc["stockout_flag", "n_zero"] == 1  # one False
    assert report.loc["is_returns_observed", "n_zero"] == 2
    assert (report["n_rows"] == 4).all()


def test_missing_vs_zero_report_unobserved_panel():
    report = missing_vs_zero_report(validate_sales_df(make_unobserved()))
    for col in ["returned_qty", "net_sales_qty", "availability", "stockout_flag"]:
        assert report.loc[col, "pct_missing"] == 100.0
        assert report.loc[col, "n_zero"] == 0
    assert report.loc["gross_sales_qty", "n_zero"] == 1
    assert report.loc["gross_sales_qty", "n_missing"] == 0


def test_missing_vs_zero_report_includes_extra_numeric():
    df = make_observed()
    df["promo_depth"] = [0.0, np.nan, 0.2]
    report = missing_vs_zero_report(df)
    assert report.index[-1] == "promo_depth"
    assert report.loc["promo_depth", "n_zero"] == 1


# ============================================================ valid panels
@pytest.mark.parametrize("factory", [make_observed, make_unobserved, make_mixed])
def test_valid_panels_dtypes(factory):
    assert_panel_dtypes(validate_sales_df(factory()))


def test_ns_input_cast_to_us():
    df = make_observed()
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    assert str(validate_sales_df(df)["date"].dtype) == "datetime64[us]"


def test_object_columns_from_none_are_coerced():
    df = make_unobserved()
    for col in ["returned_qty", "net_sales_qty", "availability", "stockout_flag"]:
        df[col] = pd.Series([None] * len(df), dtype=object)
    assert_panel_dtypes(validate_sales_df(df))


def test_extra_columns_kept_and_strict_drops():
    df = make_observed()
    df["promo_flag"] = False
    assert list(validate_sales_df(df).columns)[-1] == "promo_flag"
    strict = validate_sales_df(df, strict_columns=True)
    assert list(strict.columns) == list(DAILY_PANEL_COLUMNS)


def test_negative_net_allowed_when_returns_observed():
    df = make_observed()
    df.loc[1, ["gross_sales_qty", "returned_qty", "net_sales_qty"]] = [2.0, 10.0, -8.0]
    out = validate_sales_df(df)
    assert out.loc[1, "net_sales_qty"] == -8.0


def test_net_tolerance():
    df = make_observed()
    df.loc[0, "net_sales_qty"] = 18.0 + 5e-7
    validate_sales_df(df)


def test_mixed_panel_valid():
    out = validate_sales_df(make_mixed())
    assert out["stockout_flag"].isna().sum() == 2
    assert out["net_sales_qty"].min() == -5.0


# ================================================= invalid: generic checks
def test_empty():
    with pytest.raises(ValueError, match="empty"):
        validate_sales_df(make_observed().iloc[0:0])


@pytest.mark.parametrize("col", list(DAILY_PANEL_COLUMNS))
def test_missing_column(col):
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_sales_df(make_observed().drop(columns=[col]))


@pytest.mark.parametrize("col", ALWAYS_REQUIRED_SALES_COLUMNS)
def test_always_non_null(col):
    df = make_observed()
    df[col] = df[col].astype(object)
    df.loc[0, col] = None
    with pytest.raises(ValueError, match="Null values"):
        validate_sales_df(df)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_bad_date():
    df = make_observed()
    df.loc[0, "date"] = "not-a-date"
    with pytest.raises((ValueError, TypeError)):
        validate_sales_df(df)


@pytest.mark.parametrize("col", ["is_returns_observed", "is_inventory_observed"])
def test_strict_bool_rejects_junk(col):
    df = make_observed()
    df[col] = df[col].astype(object)
    df.loc[0, col] = "yes"
    with pytest.raises(ValueError, match="boolean"):
        validate_sales_df(df)


@pytest.mark.parametrize("col", ["gross_sales_qty", "unit_price"])
def test_negative_gross_or_price(col):
    df = make_observed()
    df.loc[1, col] = -1.0
    if col == "gross_sales_qty":
        df.loc[1, "net_sales_qty"] = -1.0
    with pytest.raises(ValueError, match=col):
        validate_sales_df(df)


def test_duplicate_key():
    df = pd.concat([make_observed(), make_observed().iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        validate_sales_df(df)


# =========================================== invalid: inventory branches
@pytest.mark.parametrize(
    "col, fake", [("availability", 1.0), ("stockout_flag", False), ("availability", 0.0)]
)
def test_inventory_unobserved_rejects_fake_defaults(col, fake):
    df = make_unobserved()
    df[col] = df[col].astype(object)
    df.loc[0, col] = fake
    with pytest.raises(ValueError, match=f"{col} must be null"):
        validate_sales_df(df)


def test_inventory_unobserved_rejects_v02_defaults_on_all_rows():
    df = make_unobserved()
    df["availability"] = 1.0
    df["stockout_flag"] = False
    with pytest.raises(ValueError, match="no fabricated defaults"):
        validate_sales_df(df)


@pytest.mark.parametrize("col", ["availability", "stockout_flag"])
def test_inventory_observed_requires_values(col):
    df = make_observed()
    df[col] = df[col].astype(object)
    df.loc[1, col] = None
    with pytest.raises(ValueError, match="is_inventory_observed == True"):
        validate_sales_df(df)


@pytest.mark.parametrize("bad", [-0.1, 1.01, 5.0])
def test_inventory_observed_availability_range(bad):
    df = make_observed()
    df.loc[1, "availability"] = bad
    with pytest.raises(ValueError, match="availability"):
        validate_sales_df(df)


def test_inventory_observed_stockout_true_but_available():
    df = make_observed()
    df.loc[0, "stockout_flag"] = True
    with pytest.raises(ValueError, match="stockout_flag"):
        validate_sales_df(df)


def test_inventory_observed_stockout_false_but_zero_availability():
    df = make_observed()
    df.loc[2, "stockout_flag"] = False
    with pytest.raises(ValueError, match="stockout_flag"):
        validate_sales_df(df)


def test_mixed_panel_inventory_violation_on_unobserved_row():
    df = make_mixed()
    df.loc[0, "availability"] = 1.0  # row 0 has is_inventory_observed == False
    with pytest.raises(ValueError, match="is_inventory_observed == False"):
        validate_sales_df(df)


# ============================================= invalid: returns branches
@pytest.mark.parametrize("col", ["returned_qty", "net_sales_qty"])
def test_returns_unobserved_rejects_fake_zero(col):
    df = make_unobserved()
    df.loc[0, col] = 0.0
    with pytest.raises(ValueError, match=f"{col} must be null"):
        validate_sales_df(df)


def test_returns_unobserved_rejects_v02_defaults_on_all_rows():
    df = make_unobserved()
    df["returned_qty"] = 0.0
    df["net_sales_qty"] = df["gross_sales_qty"]
    with pytest.raises(ValueError, match="no fabricated defaults"):
        validate_sales_df(df)


@pytest.mark.parametrize("col", ["returned_qty", "net_sales_qty"])
def test_returns_observed_requires_values(col):
    df = make_observed()
    df.loc[1, col] = np.nan
    with pytest.raises(ValueError, match="is_returns_observed == True"):
        validate_sales_df(df)


def test_returns_observed_negative_returned():
    df = make_observed()
    df.loc[0, ["returned_qty", "net_sales_qty"]] = [-1.0, 21.0]
    with pytest.raises(ValueError, match="returned_qty"):
        validate_sales_df(df)


def test_returns_observed_net_mismatch():
    df = make_observed()
    df.loc[0, "net_sales_qty"] = 99.0
    with pytest.raises(ValueError, match="net_sales_qty"):
        validate_sales_df(df)


def test_negative_net_rejected_if_not_consistent():
    df = make_observed()
    df.loc[1, ["gross_sales_qty", "returned_qty", "net_sales_qty"]] = [2.0, 10.0, 0.0]
    with pytest.raises(ValueError, match="net_sales_qty"):
        validate_sales_df(df)


def test_mixed_panel_returns_violation_on_unobserved_row():
    df = make_mixed()
    df.loc[1, "returned_qty"] = 0.0  # row 1 has is_returns_observed == False
    with pytest.raises(ValueError, match="is_returns_observed == False"):
        validate_sales_df(df)


# ================================================== Parquet round-trips
@pytest.mark.parametrize("factory", [make_observed, make_mixed])
def test_parquet_roundtrip(factory, tmp_path):
    path = save_sales_parquet(factory(), tmp_path / "sub" / "panel.parquet")
    assert path.exists()
    loaded = load_sales_parquet(path)
    pd.testing.assert_frame_equal(loaded, validate_sales_df(factory()))
    assert_panel_dtypes(loaded)


def test_parquet_roundtrip_all_null_m5_style(tmp_path):
    path = save_sales_parquet(make_unobserved(), tmp_path / "m5.parquet", strict_columns=True)
    loaded = load_sales_parquet(path)
    assert str(loaded["stockout_flag"].dtype) == "boolean"
    assert loaded["stockout_flag"].isna().all()
    assert loaded["stockout_flag"].iloc[0] is pd.NA
    assert_panel_dtypes(loaded)
    strict = validate_sales_df(loaded, strict_columns=True)
    assert list(strict.columns) == list(DAILY_PANEL_COLUMNS)
    pd.testing.assert_frame_equal(strict, validate_sales_df(make_unobserved()))


def test_raw_pyarrow_null_columns_are_repaired(tmp_path):
    """Simulate a writer that stored unobserved columns as pyarrow `null` type."""
    df = make_unobserved()
    for col in ["returned_qty", "net_sales_qty", "availability", "stockout_flag"]:
        df[col] = pd.Series([None] * len(df), dtype=object)
    path = tmp_path / "null_typed.parquet"
    df.to_parquet(path, index=False)
    assert pd.read_parquet(path)["stockout_flag"].dtype == object
    loaded = load_sales_parquet(path, strict_columns=True)
    assert_panel_dtypes(loaded)


def test_save_invalid_writes_nothing(tmp_path):
    df = make_unobserved()
    df["availability"] = 1.0
    path = tmp_path / "bad.parquet"
    with pytest.raises(ValueError):
        save_sales_parquet(df, path)
    assert not path.exists()


def test_load_invalid_parquet(tmp_path):
    df = make_observed()
    df.loc[0, "availability"] = 2.0
    path = tmp_path / "bad.parquet"
    df.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="availability"):
        load_sales_parquet(path)


def test_parquet_metadata_absent_by_default(tmp_path):
    path = save_sales_parquet(make_unobserved(), tmp_path / "no_meta.parquet")
    assert read_sales_parquet_metadata(path) == {}
    schema_meta = pq.read_schema(path).metadata or {}
    assert b"pandas" in schema_meta
    assert b"syncore_metadata" not in schema_meta
    loaded = load_sales_parquet(path, strict_columns=True)
    assert_panel_dtypes(loaded)


def test_parquet_metadata_roundtrip_preserves_pandas_and_dtypes(tmp_path):
    path = save_sales_parquet(
        make_unobserved(),
        tmp_path / "with_meta.parquet",
        strict_columns=True,
        metadata={"source": "m5", "stores": ["CA_1"], "lookback_days": 730},
    )
    schema_meta = pq.read_schema(path).metadata or {}
    assert b"pandas" in schema_meta
    assert b"syncore_metadata" in schema_meta

    meta = read_sales_parquet_metadata(path)
    assert meta["source"] == "m5"
    assert meta["stores"] == ["CA_1"]
    assert meta["lookback_days"] == 730
    assert meta["contract_version"] == CONTRACT_VERSION
    parsed_ts = datetime.fromisoformat(meta["generated_at"])
    assert parsed_ts.tzinfo is not None

    loaded = load_sales_parquet(path, strict_columns=True)
    assert_panel_dtypes(loaded)
    pd.testing.assert_frame_equal(loaded, validate_sales_df(make_unobserved(), strict_columns=True))


def test_parquet_metadata_empty_dict_still_populates_defaults(tmp_path):
    path = save_sales_parquet(make_observed(), tmp_path / "empty_meta.parquet", metadata={})
    meta = read_sales_parquet_metadata(path)
    assert meta["contract_version"] == CONTRACT_VERSION
    assert datetime.fromisoformat(meta["generated_at"]).tzinfo is not None


def test_parquet_metadata_preserves_explicit_contract_and_timestamp(tmp_path):
    custom_ts = "2026-01-15T12:00:00+00:00"
    path = save_sales_parquet(
        make_mixed(),
        tmp_path / "custom_meta.parquet",
        metadata={"contract_version": "0.3-custom", "generated_at": custom_ts},
    )
    meta = read_sales_parquet_metadata(path)
    assert meta["contract_version"] == "0.3-custom"
    assert meta["generated_at"] == custom_ts
    assert_panel_dtypes(load_sales_parquet(path))


# ======================================================= forecast output
def test_forecast_valid_dtypes():
    out = validate_forecast_df(make_forecast())
    for col, dtype in FORECAST_OUTPUT_SCHEMA.items():
        assert str(out[col].dtype) == dtype


def test_forecast_parquet_roundtrip(tmp_path):
    path = save_forecast_parquet(make_forecast(), tmp_path / "out" / "fc.parquet")
    loaded = load_forecast_parquet(path)
    pd.testing.assert_frame_equal(loaded, validate_forecast_df(make_forecast()))


def test_forecast_strict_columns():
    df = make_forecast()
    df["model_version"] = "v1"
    assert "model_version" in validate_forecast_df(df).columns
    assert "model_version" not in validate_forecast_df(df, strict_columns=True).columns


def test_forecast_empty():
    with pytest.raises(ValueError, match="empty"):
        validate_forecast_df(make_forecast().iloc[0:0])


def test_forecast_missing_column():
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_forecast_df(make_forecast().drop(columns=["reorder_point"]))


@pytest.mark.parametrize("col", list(FORECAST_OUTPUT_SCHEMA))
def test_forecast_nulls(col):
    df = make_forecast()
    df[col] = df[col].astype(object)
    df.loc[0, col] = None
    with pytest.raises(ValueError, match="Null values"):
        validate_forecast_df(df)


def test_forecast_duplicate_key():
    df = pd.concat([make_forecast(), make_forecast().iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        validate_forecast_df(df)


@pytest.mark.parametrize(
    "updates, match",
    [
        ({"lower_bound": -0.5, "predicted_demand": 1.0}, "lower_bound"),
        ({"predicted_demand": 7.0}, "predicted_demand"),
        ({"upper_bound": 9.0}, "upper_bound"),
        ({"reorder_point": -1.0}, "reorder_point"),
    ],
)
def test_forecast_bound_violations(updates, match):
    df = make_forecast()
    for col, value in updates.items():
        df.loc[0, col] = value
    with pytest.raises(ValueError, match=match):
        validate_forecast_df(df)


def test_forecast_nan_float():
    df = make_forecast()
    df.loc[0, "predicted_demand"] = np.nan
    with pytest.raises(ValueError, match="Null values"):
        validate_forecast_df(df)


def test_save_forecast_invalid_writes_nothing(tmp_path):
    df = make_forecast()
    df.loc[0, "reorder_point"] = -1.0
    path = tmp_path / "bad.parquet"
    with pytest.raises(ValueError):
        save_forecast_parquet(df, path)
    assert not path.exists()


def test_load_forecast_invalid_parquet(tmp_path):
    df = make_forecast()
    df.loc[0, "upper_bound"] = 1.0
    path = tmp_path / "bad_fc.parquet"
    df.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="upper_bound"):
        load_forecast_parquet(path)


# ========================================= Core Integrity (A2, A3, A5, A8)
def test_a2_sales_date_allows_midnight_and_rejects_intraday():
    df_date_only = make_observed()
    df_date_only["date"] = ["2026-12-24", "2026-12-25", "2026-12-26"]
    assert str(validate_sales_df(df_date_only)["date"].dtype) == "datetime64[us]"

    df_midnight = make_observed()
    df_midnight["date"] = [
        "2026-12-24 00:00:00",
        "2026-12-25 00:00:00",
        "2026-12-26 00:00:00",
    ]
    assert str(validate_sales_df(df_midnight)["date"].dtype) == "datetime64[us]"

    bad_time = make_observed()
    bad_time["date"] = [
        "2026-12-24 10:30:00",
        "2026-12-25 00:00:00",
        "2026-12-26 00:00:00",
    ]
    with pytest.raises(ValueError, match="midnight"):
        validate_sales_df(bad_time)

    same_day_diff_times = make_observed().iloc[:2].copy()
    same_day_diff_times["date"] = ["2026-12-24 00:00:00", "2026-12-24 12:00:00"]
    with pytest.raises(ValueError, match="midnight"):
        validate_sales_df(same_day_diff_times)


def test_a2_forecast_date_allows_midnight_and_rejects_intraday():
    df_date_only = make_forecast()
    df_date_only["date"] = ["2026-12-24", "2026-12-25"]
    assert str(validate_forecast_df(df_date_only)["date"].dtype) == "datetime64[us]"

    df_midnight = make_forecast()
    df_midnight["date"] = ["2026-12-24 00:00:00", "2026-12-25 00:00:00"]
    assert str(validate_forecast_df(df_midnight)["date"].dtype) == "datetime64[us]"

    bad_time = make_forecast()
    bad_time["date"] = ["2026-12-24 08:15:00", "2026-12-25 00:00:00"]
    with pytest.raises(ValueError, match="midnight"):
        validate_forecast_df(bad_time)

    same_day_diff_times = make_forecast()
    same_day_diff_times["date"] = ["2026-12-24 00:00:00", "2026-12-24 23:59:59"]
    with pytest.raises(ValueError, match="midnight"):
        validate_forecast_df(same_day_diff_times)


@pytest.mark.parametrize(
    "col",
    ["gross_sales_qty", "unit_price", "returned_qty", "net_sales_qty", "availability"],
)
@pytest.mark.parametrize("bad_val", [np.inf, -np.inf])
def test_a3_sales_rejects_non_finite_numeric_values(col, bad_val):
    df = make_observed()
    df.loc[0, col] = bad_val
    with pytest.raises(ValueError, match="non-finite"):
        validate_sales_df(df)


def test_a3_sales_allows_contract_permitted_nulls():
    # Contract-permitted NaN on unobserved rows remains valid alongside finite check
    out = validate_sales_df(make_unobserved())
    assert out["returned_qty"].isna().all()
    assert out["availability"].isna().all()


@pytest.mark.parametrize(
    "col",
    ["predicted_demand", "lower_bound", "upper_bound", "reorder_point"],
)
@pytest.mark.parametrize("bad_val", [np.inf, -np.inf])
def test_a3_forecast_rejects_non_finite_numeric_values(col, bad_val):
    df = make_forecast()
    df.loc[0, col] = bad_val
    with pytest.raises(ValueError, match="non-finite"):
        validate_forecast_df(df)


@pytest.mark.parametrize(
    "bad_values",
    [
        ["False", "True"],
        ["True", "False"],
        ["0", "1"],
        [0.0, 1.0],
        [0, 1],
        pd.Series([0.0, 1.0], dtype=object),
        pd.Series([0, 1], dtype=object),
        pd.Series([object(), True], dtype=object),
    ],
)
def test_a5_forecast_is_anomaly_strict_bool_rejects_non_booleans(bad_values):
    df = make_forecast()
    df["is_anomaly"] = bad_values
    with pytest.raises(ValueError, match="is_anomaly"):
        validate_forecast_df(df)


@pytest.mark.parametrize(
    "good_values",
    [
        [False, True],
        pd.array([False, True], dtype="boolean"),
        pd.Series([np.bool_(False), np.bool_(True)], dtype=object),
        pd.Series([False, True], dtype=object),
    ],
)
def test_a5_forecast_is_anomaly_accepts_true_booleans(good_values):
    df = make_forecast()
    df["is_anomaly"] = good_values
    out = validate_forecast_df(df)
    assert str(out["is_anomaly"].dtype) == "bool"
    assert out["is_anomaly"].tolist() == [False, True]


def test_a8_save_sales_parquet_atomic_preserves_existing_and_cleans_tmp(tmp_path, monkeypatch):
    path = tmp_path / "sales.parquet"
    original = make_observed()
    save_sales_parquet(original, path)
    original_bytes = path.read_bytes()

    def _boom(*args, **kwargs):
        raise OSError("simulated disk full")

    monkeypatch.setattr(pq, "write_table", _boom)

    updated = make_mixed()
    with pytest.raises(OSError, match="simulated disk full"):
        save_sales_parquet(updated, path)

    # Original file must be completely intact and zero temp files left behind
    assert path.read_bytes() == original_bytes
    assert list(tmp_path.glob("*.tmp")) == []


def test_a8_save_forecast_parquet_atomic_preserves_existing_and_cleans_tmp(tmp_path, monkeypatch):
    path = tmp_path / "forecast.parquet"
    original = make_forecast()
    save_forecast_parquet(original, path)
    original_bytes = path.read_bytes()

    def _boom(*args, **kwargs):
        raise OSError("simulated forecast write failure")

    monkeypatch.setattr(pq, "write_table", _boom)

    updated = make_forecast()
    updated.loc[0, "predicted_demand"] = 11.0
    with pytest.raises(OSError, match="simulated forecast write failure"):
        save_forecast_parquet(updated, path)

    assert path.read_bytes() == original_bytes
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.parametrize("currency", ["EGP", "USD", "GBP", "EUR"])
def test_a8_save_sales_parquet_valid_currency_metadata(tmp_path, currency):
    path = save_sales_parquet(
        make_observed(),
        tmp_path / f"panel_{currency}.parquet",
        metadata={"currency": currency},
    )
    meta = read_sales_parquet_metadata(path)
    assert meta["currency"] == currency


@pytest.mark.parametrize("bad_currency", ["egp", "US", "USDD", "E1P", "", None, 123, "USD\n"])
def test_a8_save_sales_parquet_invalid_currency_metadata_rejected(tmp_path, bad_currency):
    path = tmp_path / "bad_currency.parquet"
    with pytest.raises(ValueError, match="currency"):
        save_sales_parquet(
            make_observed(),
            path,
            metadata={"currency": bad_currency},
        )
    assert not path.exists()
