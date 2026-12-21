
import pandas as pd

from src.forecasting.baselines import (
    seasonal_naive_forecast,
    moving_average_forecast,
    run_all_baselines,
)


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

    result = run_all_baselines(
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

    result = moving_average_forecast(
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

    original = moving_average_forecast(
        df, origin, window=7
    )

    modified_df = df.copy()
    modified_df.loc[
        modified_df["date"] > pd.Timestamp(origin),
        "net_sales_qty"
    ] = 999999.0

    modified = moving_average_forecast(
        modified_df, origin, window=7
    )

    assert original["predicted_demand"].equals(
        modified["predicted_demand"]
    )


def test_stockout_rows_are_excluded():
    df = make_sample_data()
    df.loc[df.index[-1], "stockout_flag"] = True

    result = moving_average_forecast(
        df,
        origin_date="2026-02-04",
        window=7,
    )

    expected = df.loc[
        ~df["stockout_flag"], "net_sales_qty"
    ].tail(7).mean()

    assert abs(
        result["predicted_demand"].iloc[0] - expected
    ) < 1e-9
