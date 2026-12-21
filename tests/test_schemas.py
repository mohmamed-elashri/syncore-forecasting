from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from forecasting.schemas import (
    FORECAST_OUTPUT_SCHEMA,
    STANDARD_SALES_SCHEMA,
    load_forecast_parquet,
    load_sales_parquet,
    save_forecast_parquet,
    save_sales_parquet,
    validate_forecast_df,
    validate_sales_df,
)


def make_sales() -> pd.DataFrame:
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
            "stockout_flag": [False, False, True],
            "availability": [1.0, 0.85, 0.0],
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


# ---------------------------------------------------------------- sales: valid
def test_schema_date_dtype_is_us():
    assert STANDARD_SALES_SCHEMA["date"] == "datetime64[us]"
    assert FORECAST_OUTPUT_SCHEMA["date"] == "datetime64[us]"


def test_sales_valid_dtypes():
    out = validate_sales_df(make_sales())
    assert str(out["date"].dtype) == "datetime64[us]"
    for col, dtype in STANDARD_SALES_SCHEMA.items():
        assert str(out[col].dtype) == dtype


def test_sales_ns_input_cast_to_us():
    df = make_sales()
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    assert str(validate_sales_df(df)["date"].dtype) == "datetime64[us]"


def test_sales_parquet_roundtrip(tmp_path):
    path = save_sales_parquet(make_sales(), tmp_path / "sub" / "sales.parquet")
    assert path.exists()
    loaded = load_sales_parquet(path)
    expected = validate_sales_df(make_sales())
    pd.testing.assert_frame_equal(loaded, expected)
    assert str(loaded["date"].dtype) == "datetime64[us]"


def test_sales_extra_columns_kept_and_strict_drops():
    df = make_sales()
    df["promo"] = 1
    assert list(validate_sales_df(df).columns)[-1] == "promo"
    assert "promo" not in validate_sales_df(df, strict_columns=True).columns


# -------------------------------------------------------------- sales: invalid
def test_sales_empty():
    with pytest.raises(ValueError, match="empty"):
        validate_sales_df(make_sales().iloc[0:0])


def test_sales_missing_column():
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_sales_df(make_sales().drop(columns=["availability"]))


@pytest.mark.parametrize(
    "col",
    list(STANDARD_SALES_SCHEMA.keys()),
)
def test_sales_nulls(col):
    df = make_sales()
    df[col] = df[col].astype(object)
    df.loc[0, col] = None
    with pytest.raises(ValueError, match="Null values"):
        validate_sales_df(df)


def test_sales_bad_date():
    df = make_sales()
    df.loc[0, "date"] = "not-a-date"
    with pytest.raises(Exception):
        validate_sales_df(df)


@pytest.mark.parametrize(
    "col", ["gross_sales_qty", "returned_qty", "unit_price"]
)
def test_sales_negative_values(col):
    df = make_sales()
    df.loc[1, col] = -1.0
    with pytest.raises(ValueError):
        validate_sales_df(df)


def test_sales_net_mismatch():
    df = make_sales()
    df.loc[0, "net_sales_qty"] = 99.0
    with pytest.raises(ValueError, match="net_sales_qty"):
        validate_sales_df(df)


@pytest.mark.parametrize("bad", [-0.1, 1.01, 5.0])
def test_sales_availability_out_of_range(bad):
    df = make_sales()
    df.loc[1, "availability"] = bad
    with pytest.raises(ValueError, match="availability"):
        validate_sales_df(df)


def test_sales_stockout_true_but_available():
    df = make_sales()
    df.loc[0, "stockout_flag"] = True
    with pytest.raises(ValueError, match="stockout_flag"):
        validate_sales_df(df)


def test_sales_stockout_false_but_zero_availability():
    df = make_sales()
    df.loc[2, "stockout_flag"] = False
    with pytest.raises(ValueError, match="stockout_flag"):
        validate_sales_df(df)


def test_sales_duplicate_key():
    df = pd.concat([make_sales(), make_sales().iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        validate_sales_df(df)


def test_save_sales_invalid_writes_nothing(tmp_path):
    df = make_sales()
    df.loc[0, "availability"] = 2.0
    path = tmp_path / "bad.parquet"
    with pytest.raises(ValueError):
        save_sales_parquet(df, path)
    assert not path.exists()


def test_load_sales_invalid_parquet(tmp_path):
    df = make_sales()
    df.loc[0, "availability"] = 2.0
    path = tmp_path / "bad.parquet"
    df.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="availability"):
        load_sales_parquet(path)


# ------------------------------------------------------------- forecast: valid
def test_forecast_valid_dtypes():
    out = validate_forecast_df(make_forecast())
    for col, dtype in FORECAST_OUTPUT_SCHEMA.items():
        assert str(out[col].dtype) == dtype


def test_forecast_parquet_roundtrip(tmp_path):
    path = save_forecast_parquet(make_forecast(), tmp_path / "out" / "fc.parquet")
    assert path.exists()
    loaded = load_forecast_parquet(path)
    pd.testing.assert_frame_equal(loaded, validate_forecast_df(make_forecast()))
    assert str(loaded["date"].dtype) == "datetime64[us]"


def test_forecast_strict_columns():
    df = make_forecast()
    df["model_version"] = "v1"
    assert "model_version" in validate_forecast_df(df).columns
    assert "model_version" not in validate_forecast_df(df, strict_columns=True).columns


# ----------------------------------------------------------- forecast: invalid
def test_forecast_empty():
    with pytest.raises(ValueError, match="empty"):
        validate_forecast_df(make_forecast().iloc[0:0])


def test_forecast_missing_column():
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_forecast_df(make_forecast().drop(columns=["reorder_point"]))


@pytest.mark.parametrize("col", list(FORECAST_OUTPUT_SCHEMA.keys()))
def test_forecast_nulls(col):
    df = make_forecast()
    df[col] = df[col].astype(object)
    df.loc[0, col] = None
    with pytest.raises(ValueError, match="Null values"):
        validate_forecast_df(df)


def test_forecast_nan_float():
    df = make_forecast()
    df.loc[0, "predicted_demand"] = np.nan
    with pytest.raises(ValueError, match="Null values"):
        validate_forecast_df(df)


def test_forecast_duplicate_key():
    df = pd.concat([make_forecast(), make_forecast().iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        validate_forecast_df(df)


def test_forecast_negative_lower_bound():
    df = make_forecast()
    df.loc[0, "lower_bound"] = -0.5
    df.loc[0, "predicted_demand"] = 1.0
    with pytest.raises(ValueError, match="lower_bound"):
        validate_forecast_df(df)


def test_forecast_pred_below_lower():
    df = make_forecast()
    df.loc[0, "predicted_demand"] = 7.0
    with pytest.raises(ValueError, match="predicted_demand"):
        validate_forecast_df(df)


def test_forecast_upper_below_pred():
    df = make_forecast()
    df.loc[0, "upper_bound"] = 9.0
    with pytest.raises(ValueError, match="upper_bound"):
        validate_forecast_df(df)


def test_forecast_negative_reorder_point():
    df = make_forecast()
    df.loc[0, "reorder_point"] = -1.0
    with pytest.raises(ValueError, match="reorder_point"):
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
    path = tmp_path / "bad.parquet"
    df.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="upper_bound"):
        load_forecast_parquet(path)
