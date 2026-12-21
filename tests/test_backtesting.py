
import pandas as pd
import pytest

from src.forecasting.backtesting import (
    calculate_metrics,
    rolling_origin_backtest,
)


def make_sample_data():
    dates = pd.date_range("2026-01-01", periods=90, freq="D")

    return pd.DataFrame({
        "date": list(dates) * 2,
        "product_id": ["SKU_001"] * 90 + ["SKU_002"] * 90,
        "warehouse_id": ["WH_001"] * 180,
        "net_sales_qty": (
            [float(x + 10) for x in range(90)]
            + [float(x + 20) for x in range(90)]
        ),
        "stockout_flag": [False] * 180,
    })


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


def test_requires_four_origins():
    df = make_sample_data()

    with pytest.raises(ValueError):
        rolling_origin_backtest(
            df,
            ["2026-02-01", "2026-02-10"],
        )


def test_backtesting_returns_expected_levels():
    df = make_sample_data()

    origins = [
        "2026-01-28",
        "2026-02-07",
        "2026-02-17",
        "2026-02-27",
    ]

    result = rolling_origin_backtest(df, origins)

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


def test_rejects_duplicate_rows():
    df = make_sample_data()
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError):
        rolling_origin_backtest(
            df,
            [
                "2026-01-28",
                "2026-02-07",
                "2026-02-17",
                "2026-02-27",
            ],
        )


def test_rejects_non_seven_day_horizon():
    df = make_sample_data()

    with pytest.raises(ValueError):
        rolling_origin_backtest(
            df,
            [
                "2026-01-28",
                "2026-02-07",
                "2026-02-17",
                "2026-02-27",
            ],
            horizon=5,
        )
