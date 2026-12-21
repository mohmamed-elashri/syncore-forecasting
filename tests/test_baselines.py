import pandas as pd
import pytest

from src.forecasting.baselines import (
    SEASONAL_LAG_DAYS,
    min_numeric_days,
    moving_average_forecast,
    run_all_baselines,
    seasonal_naive_forecast,
)
from src.forecasting.features import DEFAULT_VALUE_COL, build_direct_features


def make_sample_data():
    dates = pd.date_range("2026-01-01", periods=35, freq="D")

    return pd.DataFrame({
        "date": dates,
        "product_id": ["SKU_001"] * 35,
        "warehouse_id": ["WH_001"] * 35,
        "net_sales_qty": [float(x) for x in range(1, 36)],
        "stockout_flag": [False] * 35,
    })


def test_all_baselines_return_seven_days():
    df = make_sample_data()

    result = all_baselines(
        df,
        origin_date="2026-02-04",
        horizon=7,
    )

    assert len(result) == 28
    assert result["horizon_day"].nunique() == 7
    assert set(result["model"]) == {
        "seasonal_naive",
        "ma7",
        "ma14",
        "ma28",
    }


def test_moving_average_uses_correct_window():
    df = make_sample_data()

    result = ma(
        df,
        origin_date="2026-02-04",
        window=7,
    )

    expected = df["net_sales_qty"].tail(7).mean()

    assert abs(
        result["predicted_demand"].iloc[0] - expected
    ) < 1e-9


def test_future_data_does_not_change_forecast():
    df = make_sample_data()
    origin = "2026-01-28"

    original = ma(
        df, origin, window=7
    )

    modified_df = df.copy()
    modified_df.loc[
        modified_df["date"] > pd.Timestamp(origin),
        "net_sales_qty"
    ] = 999999.0

    modified = ma(
        modified_df, origin, window=7
    )

    assert original["predicted_demand"].equals(
        modified["predicted_demand"]
    )


def test_stockout_rows_are_excluded():
    df = make_sample_data()
    df.loc[df.index[-1], "stockout_flag"] = True

    result = ma(
        df,
        origin_date="2026-02-04",
        window=7,
    )

    # Calendar window 2026-01-29 .. 2026-02-04 with the stockout day dropped.
    window = df[
        (df["date"] >= pd.Timestamp("2026-01-29"))
        & (df["date"] <= pd.Timestamp("2026-02-04"))
        & (~df["stockout_flag"])
    ]
    expected = window["net_sales_qty"].mean()

    assert abs(
        result["predicted_demand"].iloc[0] - expected
    ) < 1e-9


def test_moving_average_window_is_calendar_days_not_rows():
    """A gap must shorten the window, not reach further back in rows."""
    df = make_sample_data()
    df = df[df["date"] != pd.Timestamp("2026-01-30")].copy()

    result = ma(
        df,
        origin_date="2026-02-04",
        window=7,
    )

    window = df[
        (df["date"] >= pd.Timestamp("2026-01-29"))
        & (df["date"] <= pd.Timestamp("2026-02-04"))
    ]
    expected = window["net_sales_qty"].mean()

    assert len(window) == 6
    assert abs(result["predicted_demand"].iloc[0] - expected) < 1e-9


def test_moving_average_returns_nan_below_minimum_numeric_days():
    df = make_sample_data()
    stockout_days = ["2026-01-29", "2026-01-30", "2026-01-31"]
    df.loc[
        df["date"].isin(pd.to_datetime(stockout_days)), "stockout_flag"
    ] = True

    result = ma(
        df, origin_date="2026-02-04", window=7
    )

    # 4 valid days out of 7 is below the 5-day minimum.
    assert pd.isna(result["predicted_demand"].iloc[0])


def test_minimum_numeric_days_match_the_feature_thresholds():
    assert min_numeric_days(7) == 5
    assert min_numeric_days(14) == 10
    assert min_numeric_days(28) == 20


def test_ma14_equals_rolling_mean_14():
    """MA14 and features.rolling_mean_14 must be the same number."""
    dates = pd.date_range("2026-01-01", periods=40, freq="D")
    df = pd.DataFrame({
        "date": dates,
        "product_id": ["SKU_001"] * 40,
        "warehouse_id": ["WH_001"] * 40,
        "net_sales_qty": [float(x * 2 + 3) for x in range(40)],
        "stockout_flag": [False] * 40,
    })
    df.loc[df["date"] == "2026-01-25", "stockout_flag"] = True
    df = df[df["date"] != pd.Timestamp("2026-01-20")].copy()

    features = loop_features(df, origin_date="2026-02-05")
    ma14 = ma(df, origin_date="2026-02-05", window=14)

    assert features["rolling_mean_14"].iloc[0] == pytest.approx(
        ma14["predicted_demand"].iloc[0]
    )


def test_seasonal_naive_is_the_exact_seven_day_lag():
    df = make_sample_data()
    origin = pd.Timestamp("2026-02-04")

    result = sn(df, origin_date=origin, horizon=7)

    assert SEASONAL_LAG_DAYS == 7
    for horizon_day, prediction in zip(
        result["horizon_day"], result["predicted_demand"]
    ):
        seasonal_date = origin + pd.Timedelta(days=int(horizon_day)) - pd.Timedelta(
            days=SEASONAL_LAG_DAYS
        )
        expected = df.loc[df["date"] == seasonal_date, "net_sales_qty"].iloc[0]
        assert prediction == expected


def test_seasonal_naive_falls_back_to_the_last_usable_value():
    df = make_sample_data()
    # The exact seasonal reference day for h=1 (2026-01-29) is a stockout day,
    # so the documented fallback applies: the last usable value before it.
    df.loc[df["date"] == "2026-01-29", "stockout_flag"] = True

    result = sn(
        df, origin_date="2026-02-04", horizon=1
    )

    expected = df.loc[df["date"] == "2026-01-28", "net_sales_qty"].iloc[0]

    assert result["predicted_demand"].iloc[0] == expected


def test_seasonal_naive_is_nan_without_usable_history():
    df = make_sample_data()
    # The series only starts on the origin day, so nothing exists at or before
    # the seasonal reference date.
    df = df[df["date"] >= "2026-02-04"]

    result = sn(
        df, origin_date="2026-02-04", horizon=1
    )

    assert pd.isna(result["predicted_demand"].iloc[0])


def ma(frame, origin_date, window, horizon=7, target_col=DEFAULT_VALUE_COL):
    """Thin wrapper so the provisional target column is always explicit."""
    return moving_average_forecast(
        frame, origin_date, window, horizon=horizon, target_col=target_col
    )


def sn(frame, origin_date, horizon=7, target_col=DEFAULT_VALUE_COL):
    return seasonal_naive_forecast(
        frame, origin_date, horizon=horizon, target_col=target_col
    )


def all_baselines(frame, origin_date, horizon=7, target_col=DEFAULT_VALUE_COL):
    return run_all_baselines(
        frame, origin_date, horizon=horizon, target_col=target_col
    )


def loop_features(frame, origin_date, horizon=7, value_col=DEFAULT_VALUE_COL):
    return build_direct_features(
        frame, origin_date, horizon, value_col=value_col
    )


# --- direct entry points apply the same rules as the backtester -------------
# The baselines are public functions, so these tests call them directly with
# bad input instead of relying on the backtester to validate first.


def test_direct_baselines_strip_padded_ids():
    df = make_sample_data()
    padded = df.copy()
    padded["product_id"] = " " + padded["product_id"].astype(str) + " "

    plain_ma = moving_average_forecast(
        df, "2026-02-04", 7, target_col=DEFAULT_VALUE_COL
    )
    padded_ma = moving_average_forecast(
        padded, "2026-02-04", 7, target_col=DEFAULT_VALUE_COL
    )
    plain_sn = seasonal_naive_forecast(
        df, "2026-02-04", target_col=DEFAULT_VALUE_COL
    )
    padded_sn = seasonal_naive_forecast(
        padded, "2026-02-04", target_col=DEFAULT_VALUE_COL
    )

    # One series, keyed by the stripped id, with the same predictions.
    assert padded_ma["product_id"].unique().tolist() == ["SKU_001"]
    assert padded_sn["product_id"].unique().tolist() == ["SKU_001"]
    pd.testing.assert_series_equal(
        padded_ma["predicted_demand"], plain_ma["predicted_demand"]
    )
    pd.testing.assert_series_equal(
        padded_sn["predicted_demand"], plain_sn["predicted_demand"]
    )


def test_direct_baselines_reject_a_nat_origin():
    df = make_sample_data()

    for call in (
        lambda: seasonal_naive_forecast(df, pd.NaT, target_col=DEFAULT_VALUE_COL),
        lambda: moving_average_forecast(df, pd.NaT, 7, target_col=DEFAULT_VALUE_COL),
        lambda: run_all_baselines(df, pd.NaT, target_col=DEFAULT_VALUE_COL),
    ):
        with pytest.raises(ValueError, match="origin_date is null: NaT"):
            call()


def test_direct_baselines_reject_an_unparseable_origin():
    df = make_sample_data()

    for call in (
        lambda: seasonal_naive_forecast(df, "nope", target_col=DEFAULT_VALUE_COL),
        lambda: moving_average_forecast(df, "nope", 7, target_col=DEFAULT_VALUE_COL),
        lambda: run_all_baselines(df, "nope", target_col=DEFAULT_VALUE_COL),
    ):
        with pytest.raises(ValueError, match="origin_date is not a valid date"):
            call()


def test_direct_baselines_reject_a_blank_id():
    df = make_sample_data()
    df.loc[df.index[-1], "product_id"] = "   "

    with pytest.raises(ValueError, match="blank product_id"):
        seasonal_naive_forecast(df, "2026-02-04", target_col=DEFAULT_VALUE_COL)
    with pytest.raises(ValueError, match="blank product_id"):
        moving_average_forecast(df, "2026-02-04", 7, target_col=DEFAULT_VALUE_COL)
    with pytest.raises(ValueError, match="blank product_id"):
        run_all_baselines(df, "2026-02-04", target_col=DEFAULT_VALUE_COL)


def test_direct_baselines_reject_a_null_id():
    df = make_sample_data()
    df.loc[df.index[-1], "warehouse_id"] = None

    with pytest.raises(ValueError, match="null warehouse_id"):
        seasonal_naive_forecast(df, "2026-02-04", target_col=DEFAULT_VALUE_COL)
    with pytest.raises(ValueError, match="null warehouse_id"):
        moving_average_forecast(df, "2026-02-04", 7, target_col=DEFAULT_VALUE_COL)


def test_direct_baselines_reject_a_null_date():
    df = make_sample_data()
    df.loc[df.index[-1], "date"] = pd.NaT

    with pytest.raises(ValueError, match="null or unparseable date"):
        moving_average_forecast(df, "2026-02-04", 7, target_col=DEFAULT_VALUE_COL)
