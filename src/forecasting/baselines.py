
from __future__ import annotations

import pandas as pd


def _prepare_data(
    df: pd.DataFrame,
    origin_date: str | pd.Timestamp,
    target_col: str = "net_sales_qty",
) -> pd.DataFrame:
    """Keep only observations available on or before the forecast origin."""

    required = [
        "date",
        "product_id",
        "warehouse_id",
        target_col,
        "stockout_flag",
    ]

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    data = df[required].copy()
    data["date"] = pd.to_datetime(data["date"])
    origin = pd.Timestamp(origin_date)

    # Prevent future observations from entering the forecast.
    data = data[data["date"] <= origin]

    # Stockout sales may be censored and should not be treated
    # as reliable demand observations in these initial baselines.
    data = data[data["stockout_flag"] == False]

    data = data.dropna(subset=[target_col])
    data = data.sort_values(
        ["product_id", "warehouse_id", "date"]
    )

    return data


def seasonal_naive_forecast(
    df: pd.DataFrame,
    origin_date: str | pd.Timestamp,
    horizon: int = 7,
    target_col: str = "net_sales_qty",
) -> pd.DataFrame:
    """Forecast each horizon using the latest available same weekday."""

    if horizon < 1:
        raise ValueError("horizon must be at least 1.")

    data = _prepare_data(df, origin_date, target_col)
    origin = pd.Timestamp(origin_date)

    results = []

    for (product_id, warehouse_id), group in data.groupby(
        ["product_id", "warehouse_id"]
    ):
        for h in range(1, horizon + 1):
            target_date = origin + pd.Timedelta(days=h)

            matching_days = group[
                group["date"].dt.dayofweek == target_date.dayofweek
            ]

            prediction = (
                matching_days[target_col].iloc[-1]
                if not matching_days.empty
                else float("nan")
            )

            results.append({
                "product_id": product_id,
                "warehouse_id": warehouse_id,
                "origin_date": origin,
                "target_date": target_date,
                "horizon_day": h,
                "model": "seasonal_naive",
                "predicted_demand": prediction,
            })

    return pd.DataFrame(results)


def moving_average_forecast(
    df: pd.DataFrame,
    origin_date: str | pd.Timestamp,
    window: int,
    horizon: int = 7,
    target_col: str = "net_sales_qty",
) -> pd.DataFrame:
    """Forecast using the mean of the latest available observations."""

    if window < 1:
        raise ValueError("window must be at least 1.")

    if horizon < 1:
        raise ValueError("horizon must be at least 1.")

    data = _prepare_data(df, origin_date, target_col)
    origin = pd.Timestamp(origin_date)

    results = []

    for (product_id, warehouse_id), group in data.groupby(
        ["product_id", "warehouse_id"]
    ):
        recent_values = group[target_col].tail(window)
        prediction = (
            recent_values.mean()
            if not recent_values.empty
            else float("nan")
        )

        for h in range(1, horizon + 1):
            results.append({
                "product_id": product_id,
                "warehouse_id": warehouse_id,
                "origin_date": origin,
                "target_date": origin + pd.Timedelta(days=h),
                "horizon_day": h,
                "model": f"ma{window}",
                "predicted_demand": prediction,
            })

    return pd.DataFrame(results)


def run_all_baselines(
    df: pd.DataFrame,
    origin_date: str | pd.Timestamp,
    horizon: int = 7,
) -> pd.DataFrame:
    """Run Seasonal Naive and MA7, MA14, MA28."""

    forecasts = [
        seasonal_naive_forecast(df, origin_date, horizon),
        moving_average_forecast(df, origin_date, 7, horizon),
        moving_average_forecast(df, origin_date, 14, horizon),
        moving_average_forecast(df, origin_date, 28, horizon),
    ]

    return pd.concat(forecasts, ignore_index=True)
