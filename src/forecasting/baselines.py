"""Naive baselines: the comparison every model has to beat.

All baselines are stateless and calendar-based:

* Seasonal naive repeats the latest observation that falls on the target's
  weekday, looking back from the origin only.
* Moving averages average the last ``window`` *calendar* days ending at the
  origin, under the same missing/stockout rules the feature builder uses.

The earlier MA implementation took the last ``window`` non-stockout *rows*,
which silently stretched the window across gaps (13 calendar days for a 14-row
window in one measured case). Calendar windows make MA14 and
``features.rolling_mean_14`` the same number by construction.
"""
from __future__ import annotations

import math

import pandas as pd

from .features import DEFAULT_VALUE_COL
from .schemas import DATE_DTYPE

# A window is usable only when this share of its calendar days carries a valid
# observation. 5/7 reproduces features.MIN_VALID_7 (5 of 7) and
# features.MIN_VALID_14 (10 of 14) exactly, and gives 20 of 28 for MA28.
MIN_VALID_FRACTION = 5 / 7


def min_valid_days(window: int) -> int:
    """Minimum number of valid calendar days for a rolling window."""
    return math.ceil(window * MIN_VALID_FRACTION)


def _prepare_data(
    df: pd.DataFrame,
    origin_date: str | pd.Timestamp,
    target_col: str = DEFAULT_VALUE_COL,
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
    data["date"] = (
        pd.to_datetime(data["date"]).dt.normalize().astype(DATE_DTYPE)
    )
    for col in ("product_id", "warehouse_id"):
        data[col] = data[col].astype("string")

    origin = pd.Timestamp(origin_date).normalize()

    # Prevent future observations from entering the forecast.
    data = data[data["date"] <= origin]

    # Stockout sales may be censored and should not be treated
    # as reliable demand observations in these initial baselines.
    data = data[data["stockout_flag"] == False]  # noqa: E712

    data = data.dropna(subset=[target_col])
    data = data.sort_values(["product_id", "warehouse_id", "date"])

    return data


def seasonal_naive_forecast(
    df: pd.DataFrame,
    origin_date: str | pd.Timestamp,
    horizon: int = 7,
    target_col: str = DEFAULT_VALUE_COL,
) -> pd.DataFrame:
    """Forecast each horizon using the latest available same weekday."""

    if horizon < 1:
        raise ValueError("horizon must be at least 1.")

    data = _prepare_data(df, origin_date, target_col)
    origin = pd.Timestamp(origin_date).normalize()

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

    frame = pd.DataFrame(results)
    if frame.empty:
        return frame
    frame["origin_date"] = frame["origin_date"].astype(DATE_DTYPE)
    frame["target_date"] = frame["target_date"].astype(DATE_DTYPE)
    frame["horizon_day"] = frame["horizon_day"].astype("int64")
    frame["predicted_demand"] = frame["predicted_demand"].astype("float64")
    for col in ("product_id", "warehouse_id"):
        frame[col] = frame[col].astype("string")
    return frame


def moving_average_forecast(
    df: pd.DataFrame,
    origin_date: str | pd.Timestamp,
    window: int,
    horizon: int = 7,
    target_col: str = DEFAULT_VALUE_COL,
) -> pd.DataFrame:
    """Forecast using the mean of the last ``window`` calendar days.

    The window is ``origin - (window - 1) .. origin`` in calendar days, not the
    last ``window`` rows. Days with no record and stockout days are simply not
    part of the average; the prediction is NaN when fewer than
    ``min_valid_days(window)`` days are valid, which is the same threshold the
    feature builder uses.
    """

    if window < 1:
        raise ValueError("window must be at least 1.")

    if horizon < 1:
        raise ValueError("horizon must be at least 1.")

    data = _prepare_data(df, origin_date, target_col)
    origin = pd.Timestamp(origin_date).normalize()
    window_start = origin - pd.Timedelta(days=window - 1)
    minimum = min_valid_days(window)

    results = []

    for (product_id, warehouse_id), group in data.groupby(
        ["product_id", "warehouse_id"]
    ):
        in_window = group.loc[
            (group["date"] >= window_start) & (group["date"] <= origin),
            target_col,
        ]
        valid_days = int(in_window.notna().sum())
        prediction = (
            float(in_window.mean())
            if valid_days >= minimum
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

    frame = pd.DataFrame(results)
    if frame.empty:
        return frame
    frame["origin_date"] = frame["origin_date"].astype(DATE_DTYPE)
    frame["target_date"] = frame["target_date"].astype(DATE_DTYPE)
    frame["horizon_day"] = frame["horizon_day"].astype("int64")
    frame["predicted_demand"] = frame["predicted_demand"].astype("float64")
    for col in ("product_id", "warehouse_id"):
        frame[col] = frame[col].astype("string")
    return frame


def run_all_baselines(
    df: pd.DataFrame,
    origin_date: str | pd.Timestamp,
    horizon: int = 7,
    target_col: str = DEFAULT_VALUE_COL,
) -> pd.DataFrame:
    """Run Seasonal Naive and MA7, MA14, MA28."""

    forecasts = [
        seasonal_naive_forecast(df, origin_date, horizon, target_col),
        moving_average_forecast(df, origin_date, 7, horizon, target_col),
        moving_average_forecast(df, origin_date, 14, horizon, target_col),
        moving_average_forecast(df, origin_date, 28, horizon, target_col),
    ]

    frames = [f for f in forecasts if not f.empty]
    if not frames:
        return pd.DataFrame(
            columns=[
                "product_id", "warehouse_id", "origin_date", "target_date",
                "horizon_day", "model", "predicted_demand",
            ]
        )
    return pd.concat(frames, ignore_index=True)
