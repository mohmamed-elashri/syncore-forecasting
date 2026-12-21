import pandas as pd
import pytest

from src.forecasting.features import DATE_DTYPE, DEFAULT_VALUE_COL
from src.forecasting.backtesting import (
    ACTIVITY_WINDOW_DAYS,
    HEADLINE_ORIGINS,
    calculate_metrics,
    rolling_origin_backtest,
    weekly_sweep_origins,
)

ORIGINS = ["2026-01-28", "2026-02-07", "2026-02-17", "2026-02-27"]


def make_sample_data(series=("SKU_001", "SKU_002")):
    dates = pd.date_range("2026-01-01", periods=90, freq="D")

    frames = []
    for offset, sku in enumerate(series):
        frames.append(pd.DataFrame({
            "date": dates,
            "product_id": sku,
            "warehouse_id": "WH_001",
            "net_sales_qty": [float(x + 10 + 10 * offset) for x in range(90)],
            "stockout_flag": False,
        }))
    return pd.concat(frames, ignore_index=True)


def test_calculate_metrics():
    actual = pd.Series([10.0, 20.0, 30.0])
    predicted = pd.Series([12.0, 18.0, 33.0])

    result = calculate_metrics(actual, predicted)

    assert result["MAE"] == pytest.approx(7 / 3)
    assert result["WAPE"] == pytest.approx(7 / 60)
    assert result["Forecast_Bias"] == pytest.approx(3 / 60)


def test_metrics_reject_null_values():
    actual = pd.Series([10.0, None])
    predicted = pd.Series([12.0, 15.0])

    with pytest.raises(ValueError):
        calculate_metrics(actual, predicted)


def test_rejects_origin_without_full_target_window():
    df = make_sample_data()

    with pytest.raises(ValueError, match="full 7-day target window"):
        backtest(df, ["2026-03-28"])


def test_rejects_duplicate_origins():
    df = make_sample_data()

    with pytest.raises(ValueError, match="must be unique"):
        backtest(df, ["2026-02-07", "2026-02-07"])


def test_rejects_non_seven_day_horizon():
    df = make_sample_data()

    with pytest.raises(ValueError):
        backtest(df, ORIGINS, horizon=5)


def test_rejects_duplicate_rows():
    df = make_sample_data()
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError):
        backtest(df, ORIGINS)


def test_backtesting_returns_expected_levels():
    result = backtest(make_sample_data(), ORIGINS)

    assert not result.empty
    assert set(result["evaluation_level"]) == {
        "daily_overall",
        "daily_by_horizon",
        "7_day_cumulative",
    }
    assert set(result["model"]) == {
        "seasonal_naive",
        "ma7",
        "ma14",
        "ma28",
    }
    assert str(result["origin_date"].dtype) == DATE_DTYPE


def test_all_models_are_scored_on_the_same_keys():
    result = backtest(make_sample_data(), ORIGINS)

    daily = result[result["evaluation_level"] == "daily_overall"]
    per_origin = daily.groupby("origin_date")["n_observations"].nunique()
    assert (per_origin == 1).all()

    by_horizon = result[result["evaluation_level"] == "daily_by_horizon"]
    per_day = by_horizon.groupby(
        ["origin_date", "horizon_day"]
    )["n_observations"].nunique()
    assert (per_day == 1).all()


def test_cumulative_level_survives_several_origins():
    df = make_sample_data()

    diagnostics = {}
    result = backtest(df, ORIGINS, diagnostics=diagnostics)

    cumulative = result[result["evaluation_level"] == "7_day_cumulative"]
    assert set(pd.to_datetime(cumulative["origin_date"]).dt.normalize()) == {
        pd.Timestamp(o).normalize() for o in ORIGINS
    }
    # Two series, one complete window each, per origin and model.
    assert (cumulative["n_observations"] == 2).all()
    assert diagnostics["coverage"]["n_cumulative_windows"].tolist() == [2, 2, 2, 2]


def test_partial_window_is_excluded_and_counted():
    df = make_sample_data()
    # Censor one target day for one series at the first origin.
    mask = (
        (df["product_id"] == "SKU_001")
        & (df["date"] == pd.Timestamp("2026-01-30"))
    )
    df.loc[mask, "stockout_flag"] = True

    diagnostics = {}
    result = backtest(
        df, ["2026-01-28"], diagnostics=diagnostics
    )

    coverage = diagnostics["coverage"].iloc[0]
    assert coverage["n_target_stockout"] == 1
    assert coverage["n_valid_target"] == coverage["n_target_rows"] - 1

    cumulative = result[result["evaluation_level"] == "7_day_cumulative"]
    # Only the untouched series still has a complete seven-day window.
    assert (cumulative["n_observations"] == 1).all()

    daily = result[result["evaluation_level"] == "daily_overall"]
    # The censored day is gone for every model, not just some of them.
    assert (daily["n_observations"] == 13).all()


def test_target_stockout_is_not_scored_as_demand():
    df = make_sample_data()
    df.loc[
        (df["product_id"] == "SKU_001")
        & (df["date"] == pd.Timestamp("2026-01-29")),
        "stockout_flag",
    ] = True

    diagnostics = {}
    result = backtest(
        df, ["2026-01-28"], diagnostics=diagnostics
    )

    assert diagnostics["coverage"]["n_target_stockout"].iloc[0] == 1
    # The censored target day contributes no scored row.
    assert (
        result.loc[result["evaluation_level"] == "daily_overall", "n_observations"]
        == 13
    ).all()


def test_dormant_series_is_excluded_without_aborting_the_run():
    df = make_sample_data()
    dead = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=10, freq="D"),
        "product_id": "SKU_DEAD",
        "warehouse_id": "WH_001",
        "net_sales_qty": [5.0] * 10,
        "stockout_flag": False,
    })
    df = pd.concat([df, dead], ignore_index=True)

    diagnostics = {}
    result = backtest(
        df, ["2026-02-07"], diagnostics=diagnostics
    )

    assert not result.empty
    excluded = diagnostics["excluded_series"]
    reasons = excluded.loc[
        excluded["product_id"] == "SKU_DEAD", "reason"
    ].unique()
    assert list(reasons) == ["dormant"]


def test_missing_origin_record_is_a_logged_data_quality_exclusion():
    df = make_sample_data()
    df = df[
        ~(
            (df["product_id"] == "SKU_001")
            & (df["date"] == pd.Timestamp("2026-02-07"))
        )
    ].copy()

    diagnostics = {}
    result = backtest(
        df, ["2026-02-07"], diagnostics=diagnostics
    )

    assert not result.empty
    excluded = diagnostics["excluded_series"]
    reasons = excluded.loc[
        excluded["product_id"] == "SKU_001", "reason"
    ].unique()
    assert list(reasons) == ["missing_origin_record"]


def test_activity_window_constant_is_used():
    assert ACTIVITY_WINDOW_DAYS == 14

    df = make_sample_data()
    # A record exactly ACTIVITY_WINDOW_DAYS - 1 days before the origin is
    # inside the window; one day older is not.
    df.loc[
        (df["product_id"] == "SKU_002")
        & (df["date"] >= pd.Timestamp("2026-01-25")),
        "stockout_flag",
    ] = False

    diagnostics = {}
    backtest(df, ["2026-02-07"], diagnostics=diagnostics)
    assert diagnostics["excluded_series"].empty


def test_target_column_is_a_parameter():
    df = make_sample_data()
    df["gross_sales_qty"] = df["net_sales_qty"] * 2

    net = backtest(df, ["2026-02-07"], target_col="net_sales_qty")
    gross = backtest(
        df, ["2026-02-07"], target_col="gross_sales_qty"
    )

    net_cum = net.loc[
        net["evaluation_level"] == "7_day_cumulative", "MAE"
    ].to_numpy()
    gross_cum = gross.loc[
        gross["evaluation_level"] == "7_day_cumulative", "MAE"
    ].to_numpy()
    assert not (net_cum == gross_cum).all()


def test_empty_result_is_typed():
    df = make_sample_data()
    # Nothing in the 14 days before the origin: every series is dormant.
    df = df[
        ~(
            (df["date"] >= pd.Timestamp("2026-01-19"))
            & (df["date"] <= pd.Timestamp("2026-02-01"))
        )
    ].copy()

    diagnostics = {}
    result = backtest(
        df, ["2026-02-01"], diagnostics=diagnostics
    )

    assert result.empty
    assert "evaluation_level" in result.columns
    assert "MAE" in result.columns


def test_weekly_sweep_is_off_by_default_and_optional():
    df = make_sample_data()

    default = backtest(df, ORIGINS)
    swept = backtest(df, ORIGINS, weekly_sweep=True)

    assert set(default["origin_date"]) < set(swept["origin_date"])


def test_weekly_sweep_origins_are_seven_days_apart():
    df = make_sample_data()

    origins = weekly_sweep_origins(df)

    assert len(origins) > 1
    stamps = pd.to_datetime(origins)
    assert (stamps[1:] - stamps[:-1] == pd.Timedelta(days=7)).all()


def test_model_coverage_is_reported_per_model_and_origin():
    diagnostics = {}
    backtest(make_sample_data(), ORIGINS, diagnostics=diagnostics)

    coverage = diagnostics["model_coverage"]

    assert set(coverage["model"]) == {
        "seasonal_naive", "ma7", "ma14", "ma28",
    }
    assert len(coverage) == 4 * len(ORIGINS)
    for _, group in coverage.groupby("origin_date"):
        assert group["n_scored_keys"].nunique() == 1
        assert (group["n_dropped_missing_prediction"] == 0).all()
        assert (group["n_stockout_target"] == 0).all()
        assert (group["n_absent_target"] == 0).all()


def test_coverage_shows_which_model_was_missing_predictions():
    df = make_sample_data()
    # A series whose history starts 5 days before the origin: seasonal naive has
    # nothing at or before origin-6 for h=1, while the moving averages do.
    new = pd.DataFrame({
        "date": pd.date_range("2026-02-02", periods=13, freq="D"),
        "product_id": "SKU_NEW",
        "warehouse_id": "WH_001",
        "net_sales_qty": [4.0] * 13,
        "stockout_flag": False,
    })
    df = pd.concat([df, new], ignore_index=True)

    diagnostics = {}
    result = backtest(
        df, ["2026-02-07"], diagnostics=diagnostics
    )

    coverage = diagnostics["model_coverage"].set_index("model")

    # The per-model cost is visible: seasonal naive misses one horizon for the
    # new series, and MA14/MA28 miss all seven because six usable days is below
    # their 10-day and 20-day minimums.
    assert coverage.loc["seasonal_naive", "n_dropped_missing_prediction"] == 1
    assert coverage.loc["ma7", "n_dropped_missing_prediction"] == 0
    assert coverage.loc["ma14", "n_dropped_missing_prediction"] == 7
    assert coverage.loc["ma28", "n_dropped_missing_prediction"] == 7

    # The union is dropped for every model, which is the point of the common
    # mask, and the coverage table says so instead of leaving it to inference.
    assert coverage["n_scored_keys"].nunique() == 1
    n_valid = int(diagnostics["coverage"]["n_valid_target"].iloc[0])
    assert int(coverage["n_scored_keys"].iloc[0]) == n_valid - 7
    assert not result.empty


def test_stockout_censoring_is_reported_when_inventory_is_not_observed():
    diagnostics = {}
    backtest(make_sample_data(), ORIGINS, diagnostics=diagnostics)

    status = diagnostics["stockout_censoring"]

    assert status["modelled"] is False
    assert "not modelled" in status["reason"].lower()
    assert (diagnostics["coverage"]["stockout_censoring_modelled"] == False).all()  # noqa: E712


def test_stockout_censoring_is_modelled_when_inventory_is_observed():
    df = make_sample_data()
    df["is_inventory_observed"] = True

    diagnostics = {}
    backtest(df, ORIGINS, diagnostics=diagnostics)

    assert diagnostics["stockout_censoring"]["modelled"] is True


def test_headline_origins_are_the_four_agreed_dates():
    assert HEADLINE_ORIGINS == (
        "2015-06-01",
        "2015-11-02",
        "2016-02-01",
        "2016-05-09",
    )


def backtest(frame, origins, target_col=DEFAULT_VALUE_COL, **kwargs):
    """Every test calls the backtest through here.

    The target column is provisional (gross versus net is still open with Part
    A), so it is passed explicitly everywhere rather than inherited from the
    default; tests/test_value_col.py enforces that for the whole repository.
    """
    return rolling_origin_backtest(
        frame, origins, target_col=target_col, **kwargs
    )
