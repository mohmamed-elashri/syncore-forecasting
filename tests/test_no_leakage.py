import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.forecasting.features import DEFAULT_VALUE_COL, build_direct_features


def make_sample_data(days=30):
    dates = pd.date_range("2026-01-01", periods=days, freq="D")

    return pd.DataFrame({
        "date": dates,
        "product_id": ["SKU_001"] * days,
        "warehouse_id": ["WH_001"] * days,
        "net_sales_qty": [float(x + 10) for x in range(days)],
        "gross_sales_qty": [float(x + 10) for x in range(days)],
        "stockout_flag": [False] * days,
        "is_returns_observed": [True] * days,
        "is_inventory_observed": [True] * days,
    })


def get_origin_features(df, origin="2026-01-20"):
    return build_direct_features(
        df,
        origin_date=origin,
        horizon=7,
        value_col=DEFAULT_VALUE_COL,
    )


def test_future_data_does_not_change_features():
    df = make_sample_data()

    original = get_origin_features(df)

    modified = df.copy()
    modified.loc[
        modified["date"] > pd.Timestamp("2026-01-20"),
        "net_sales_qty",
    ] = 999999.0

    result = get_origin_features(modified)

    assert_frame_equal(original, result)


def test_horizon_has_seven_rows():
    features = get_origin_features(make_sample_data())

    assert len(features) == 7
    assert features["horizon_day"].tolist() == list(range(1, 8))


def test_lag_1_uses_origin_date():
    features = get_origin_features(make_sample_data())

    assert (features["lag_1"] == 29.0).all()


def test_lag_7_uses_exact_calendar_date():
    features = get_origin_features(make_sample_data())

    # Origin Jan 20, so lag_7 must use Jan 13.
    assert (features["lag_7"] == 22.0).all()


def test_rolling_windows_use_calendar_days():
    features = get_origin_features(make_sample_data())

    expected_7 = sum(range(23, 30)) / 7
    expected_14 = sum(range(16, 30)) / 14

    assert (features["rolling_mean_7"] == expected_7).all()
    assert (features["rolling_mean_14"] == expected_14).all()


def test_stockout_is_masked_only_in_features():
    df = make_sample_data()

    stockout_date = pd.Timestamp("2026-01-18")
    original_value = df.loc[
        df["date"] == stockout_date,
        "net_sales_qty",
    ].iloc[0]

    df.loc[df["date"] == stockout_date, "stockout_flag"] = True

    features = get_origin_features(df)

    assert (features["stockout_observations_7"] == 1).all()
    assert (features["numeric_observations_7"] == 6).all()

    # Original stored sales are not changed.
    assert (
        df.loc[df["date"] == stockout_date, "net_sales_qty"].iloc[0]
        == original_value
    )


def test_stockout_does_not_count_as_missing():
    df = make_sample_data()

    df.loc[
        df["date"] == pd.Timestamp("2026-01-18"),
        "stockout_flag",
    ] = True

    features = get_origin_features(df)

    assert (features["stockout_observations_7"] == 1).all()
    assert (features["missing_observations_7"] == 0).all()


def test_missing_calendar_day_is_counted_separately():
    df = make_sample_data()

    df = df[df["date"] != pd.Timestamp("2026-01-18")].copy()

    features = get_origin_features(df)

    assert (features["missing_observations_7"] == 1).all()
    assert (features["stockout_observations_7"] == 0).all()
    assert (features["numeric_observations_7"] == 6).all()


def test_seven_day_threshold_requires_five_valid_days():
    df = make_sample_data()

    stockout_dates = [
        "2026-01-15",
        "2026-01-16",
        "2026-01-17",
    ]

    df.loc[
        df["date"].isin(pd.to_datetime(stockout_dates)),
        "stockout_flag",
    ] = True

    features = get_origin_features(df)

    assert (features["numeric_observations_7"] == 4).all()
    assert features["rolling_mean_7"].isna().all()


def test_seven_day_threshold_accepts_five_valid_days():
    df = make_sample_data()

    stockout_dates = [
        "2026-01-16",
        "2026-01-17",
    ]

    df.loc[
        df["date"].isin(pd.to_datetime(stockout_dates)),
        "stockout_flag",
    ] = True

    features = get_origin_features(df)

    assert (features["numeric_observations_7"] == 5).all()
    assert features["rolling_mean_7"].notna().all()


def test_fourteen_day_threshold_requires_ten_valid_days():
    df = make_sample_data()

    stockout_dates = [
        "2026-01-08",
        "2026-01-09",
        "2026-01-10",
        "2026-01-11",
        "2026-01-12",
    ]

    df.loc[
        df["date"].isin(pd.to_datetime(stockout_dates)),
        "stockout_flag",
    ] = True

    features = get_origin_features(df)

    assert (features["numeric_observations_14"] == 9).all()
    assert features["rolling_mean_14"].isna().all()


def test_fourteen_day_threshold_accepts_ten_valid_days():
    df = make_sample_data()

    stockout_dates = [
        "2026-01-08",
        "2026-01-09",
        "2026-01-10",
        "2026-01-11",
    ]

    df.loc[
        df["date"].isin(pd.to_datetime(stockout_dates)),
        "stockout_flag",
    ] = True

    features = get_origin_features(df)

    assert (features["numeric_observations_14"] == 10).all()
    assert features["rolling_mean_14"].notna().all()


def test_prelaunch_days_are_not_counted_as_missing():
    df = make_sample_data()

    df = df[df["date"] >= pd.Timestamp("2026-01-15")].copy()

    features = get_origin_features(df)

    # Only Jan 15-20 are active days in the 7-day window.
    assert (features["numeric_observations_7"] == 6).all()
    assert (features["missing_observations_7"] == 0).all()


def test_provenance_flags_are_preserved():
    df = make_sample_data()

    features = get_origin_features(df)

    assert (features["is_returns_observed"] == True).all()
    assert (features["is_inventory_observed"] == True).all()


def test_duplicate_records_are_rejected():
    df = make_sample_data()
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="Duplicate"):
        get_origin_features(df)


def test_stockout_flag_missing_is_a_state_not_a_rejection():
    df = make_sample_data()
    # A nullable boolean is the portable way to put a missing value in this
    # column: pandas 3 refuses to assign None into a numpy bool block.
    df["stockout_flag"] = df["stockout_flag"].astype("boolean")
    origin_day = df["date"] == pd.Timestamp("2026-01-20")
    df.loc[origin_day, "stockout_flag"] = pd.NA
    # An unknown verdict means the day was not observed, so inventory cannot
    # have been observed either: that is the one consistent pairing the
    # contract allows.
    df.loc[origin_day, "is_inventory_observed"] = False

    features = get_origin_features(df)

    row = features.iloc[0]
    # The unknown verdict survives instead of being collapsed to False, and the
    # day is reported as unobserved rather than as a clean observation.
    assert pd.isna(row["stockout_flag"])
    assert row["demand_observation"] == "unobserved_inventory"
    assert row["unobserved_observations_7"] == 1
    assert row["observed_observations_7"] == 6


def test_fallback_forecast_ignores_values_after_the_origin():
    """The ma28 fallback must be computable from history alone.

    Changing every value after the origin, including making some of them
    missing, must leave the forecasts and their sources identical.
    """
    from src.forecasting.baselines import apply_ma28_fallback, run_all_baselines

    dates = pd.date_range("2026-01-01", periods=40, freq="D")
    rows = []
    for pid, length in [("FULL", 40), ("NINETEEN", 19), ("NINE", 9)]:
        for day in dates[-length:]:
            rows.append({
                "date": day, "product_id": pid, "warehouse_id": "WH_001",
                "net_sales_qty": float((day - dates[0]).days % 7 + 1),
                "gross_sales_qty": float((day - dates[0]).days % 7 + 1),
                "stockout_flag": False,
                "is_inventory_observed": True,
            })
    df = pd.DataFrame(rows)
    origin = dates[-1]

    original = apply_ma28_fallback(run_all_baselines(df, origin, target_col=DEFAULT_VALUE_COL))

    modified = df.copy()
    future = modified["date"] > origin
    modified.loc[future, "net_sales_qty"] = modified.loc[future, "net_sales_qty"] * 10
    modified.loc[modified.index[future][::2], "net_sales_qty"] = None

    result = apply_ma28_fallback(run_all_baselines(modified, origin, target_col=DEFAULT_VALUE_COL))

    assert_frame_equal(original, result)
