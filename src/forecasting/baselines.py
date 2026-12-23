"""Naive baselines: the comparison every model has to beat.

All baselines are stateless and calendar-based:

* Seasonal naive is y(t + h - 7): the value exactly one week before the target
  date. When that calendar day has no usable observation the fallback is the
  most recent usable observation at or before it (see
  ``seasonal_naive_forecast``).
* Moving averages average the last ``window`` *calendar* days ending at the
  origin, under the same missing/stockout rules the feature builder uses.

The value column is ``target_col``, and V1 predicts gross demand:
``features.DEFAULT_VALUE_COL`` is ``gross_sales_qty``, settled with Part A.
``net_sales_qty`` and ``returned_qty`` stay in the input contract for
accounting; a return-heavy day can leave net negative and it is never clipped.

The earlier MA implementation took the last ``window`` non-stockout *rows*,
which silently stretched the window across gaps (13 calendar days for a 14-row
window in one measured case). Calendar windows make MA14 and
``features.rolling_mean_14`` the same number by construction.
"""
from __future__ import annotations

import math

import pandas as pd

from .features import (
    DATE_DTYPE,
    DEFAULT_VALUE_COL,
    validate_origin,
    validate_series_frame,
)

# A window is usable only when this share of its calendar days carries a
# numeric sales value (the same meaning as features.numeric_observations_*).
# 5/7 reproduces features.MIN_NUMERIC_7 (5 of 7) and features.MIN_NUMERIC_14
# (10 of 14) exactly, and gives 20 of 28 for MA28.
MIN_NUMERIC_FRACTION = 5 / 7

# The fallback for ma28. When a series has too little numeric history for a
# 28-day window, ma14 and then ma7 can still speak for it. The fallback never
# overwrites a number ma28 produced, and it records which window produced each
# filled value so a forecast can be traced without inference.
FORECAST_SOURCE_COLUMN = "forecast_source"
SOURCE_MA28 = "ma28"
SOURCE_MA14_FALLBACK = "ma14_fallback"
SOURCE_MA7_FALLBACK = "ma7_fallback"
SOURCE_INSUFFICIENT_HISTORY = "insufficient_history"

FALLBACK_ORDER = (("ma14", SOURCE_MA14_FALLBACK), ("ma7", SOURCE_MA7_FALLBACK))

# One row per key and model is the contract the fallback pivots on. A repeated
# key is a defect upstream, so it is rejected by name rather than collapsed:
# keeping one of two rows would hide a wrong answer behind a right-looking one.
FALLBACK_KEY_COLUMNS = [
    "product_id", "warehouse_id", "origin_date", "target_date", "horizon_day",
]


def assert_unique_forecast_keys(forecasts: pd.DataFrame) -> None:
    """Raise ``ValueError`` if a key and model appear more than once.

    The message names how many rows repeat a key, how many distinct keys they
    cover, and a few examples, so a caller that assembled the frame wrongly can
    find the cause. Nothing is dropped: a duplicate is reported, never merged.
    """

    repeated = forecasts.duplicated(
        subset=FALLBACK_KEY_COLUMNS + ["model"], keep=False
    )
    if not repeated.any():
        return

    examples = (
        forecasts.loc[repeated, FALLBACK_KEY_COLUMNS + ["model"]]
        .head(3)
        .to_dict(orient="records")
    )
    n_keys = int(
        forecasts.loc[repeated, FALLBACK_KEY_COLUMNS].drop_duplicates().shape[0]
    )
    raise ValueError(
        "forecast frame repeats a key: "
        f"{int(repeated.sum())} rows across {n_keys} distinct "
        f"{'key' if n_keys == 1 else 'keys'}, and one row per key and model is "
        f"required; examples: {examples}"
    )


def min_numeric_days(window: int) -> int:
    """Minimum number of valid calendar days for a rolling window."""
    return math.ceil(window * MIN_NUMERIC_FRACTION)


def _prepare_data(
    df: pd.DataFrame,
    origin_date: str | pd.Timestamp,
    target_col: str = DEFAULT_VALUE_COL,
) -> pd.DataFrame:
    """Keep only observations available on or before the forecast origin.

    The baselines are public entry points, so they apply the same rules as the
    feature builders rather than trusting the caller: the origin goes through
    ``validate_origin`` (a NaT or an unparseable value raises instead of
    quietly emptying the history) and the frame goes through
    ``validate_series_frame``, which rejects null dates and null or blank ids
    and strips the ids. Without this, calling a baseline directly on
    ``" SKU_001 "`` would produce a key that is not the same series as
    ``"SKU_001"``.
    """

    required = [
        "date",
        "product_id",
        "warehouse_id",
        target_col,
        "stockout_flag",
        # The verdict is only legal where the observation licenses it, and
        # validate_series_frame is where that is checked, so the flag has to
        # travel with the frame.
        "is_inventory_observed",
    ]

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    origin = validate_origin(origin_date)

    data = validate_series_frame(df[required], value_col=target_col).copy()
    data["date"] = (
        pd.to_datetime(data["date"]).dt.normalize().astype(DATE_DTYPE)
    )

    # Prevent future observations from entering the forecast.
    data = data[data["date"] <= origin]

    # A confirmed stockout censors that day's sales, so those rows are not
    # usable observations for these baselines. The verdict is tri-state, and
    # pd.NA is kept rather than dropped: it means the day was never observed,
    # which is not a confirmed stockout, and on a dataset that never observes
    # inventory (M5) dropping those rows would leave nothing to forecast from.
    # Keeping a pd.NA row is a proxy policy and nothing more: the available
    # sales number is used as a demand proxy with censoring not modelled. It
    # does NOT mean inventory was observed, or that the number is uncensored
    # demand, and no baseline result may be read that way. The backtest states
    # the same basis as diagnostics["demand_proxy_basis"] and counts
    # n_valid_observed_targets separately, which is 0 on M5. Only a confirmed
    # True is dropped, by name rather than by comparing the column to False,
    # which a nullable boolean cannot do.
    data = data[~data["stockout_flag"].fillna(False).astype(bool)]

    data = data.dropna(subset=[target_col])
    data = data.sort_values(["product_id", "warehouse_id", "date"])

    return data


SEASONAL_LAG_DAYS = 7


def _latest_value_on_or_before(
    group: pd.DataFrame,
    date: pd.Timestamp,
    target_col: str,
) -> float:
    """Most recent usable observation at or before ``date``, else NaN.

    ``group`` is already restricted to the origin and to usable rows (no
    stockouts, no nulls), so this cannot reach into the future.
    """
    eligible = group.loc[group["date"] <= date, target_col]
    if eligible.empty:
        return float("nan")
    return float(eligible.iloc[-1])


def seasonal_naive_forecast(
    df: pd.DataFrame,
    origin_date: str | pd.Timestamp,
    horizon: int = 7,
    target_col: str = DEFAULT_VALUE_COL,
) -> pd.DataFrame:
    """Seasonal naive: y(t + h - 7), the value one week before the target day.

    The definition is exact, not "the latest same weekday": for horizon h the
    seasonal reference date is ``target_date - 7``.

    Documented fallback, because the exact day can be absent. When the seasonal
    reference date has no usable observation (no record that day, a stockout
    day, or a null value), the forecast is the most recent usable observation
    at or before that date. It never looks past the seasonal reference date and
    never past the origin, so it cannot leak. When there is no usable
    observation on or before that date at all, the forecast is NaN, and the
    backtest drops that key for every model through the common evaluation mask
    and counts it.
    """

    if horizon < 1:
        raise ValueError("horizon must be at least 1.")

    data = _prepare_data(df, origin_date, target_col)
    origin = validate_origin(origin_date)

    results = []

    for (product_id, warehouse_id), group in data.groupby(
        ["product_id", "warehouse_id"]
    ):
        for h in range(1, horizon + 1):
            target_date = origin + pd.Timedelta(days=h)
            seasonal_date = target_date - pd.Timedelta(days=SEASONAL_LAG_DAYS)

            prediction = _latest_value_on_or_before(
                group, seasonal_date, target_col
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
    ``min_numeric_days(window)`` days are valid, which is the same threshold the
    feature builder uses.
    """

    if window < 1:
        raise ValueError("window must be at least 1.")

    if horizon < 1:
        raise ValueError("horizon must be at least 1.")

    data = _prepare_data(df, origin_date, target_col)
    origin = validate_origin(origin_date)
    window_start = origin - pd.Timedelta(days=window - 1)
    minimum = min_numeric_days(window)

    results = []

    for (product_id, warehouse_id), group in data.groupby(
        ["product_id", "warehouse_id"]
    ):
        in_window = group.loc[
            (group["date"] >= window_start) & (group["date"] <= origin),
            target_col,
        ]
        numeric_days = int(in_window.notna().sum())
        prediction = (
            float(in_window.mean())
            if numeric_days >= minimum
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
        seasonal_naive_forecast(
            df, origin_date, horizon, target_col=target_col
        ),
        moving_average_forecast(
            df, origin_date, 7, horizon, target_col=target_col
        ),
        moving_average_forecast(
            df, origin_date, 14, horizon, target_col=target_col
        ),
        moving_average_forecast(
            df, origin_date, 28, horizon, target_col=target_col
        ),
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


def apply_ma28_fallback(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Fill ma28 rows that have no forecast, from ma14 and then ma7.

    Only ``model == "ma28"`` rows are touched, and only where
    ``predicted_demand`` is already null: an existing number is never
    overwritten. The model name stays ``ma28``, so nothing is renamed or
    hidden; ``forecast_source`` records which window actually produced the
    value, one of ``ma28``, ``ma14_fallback``, ``ma7_fallback`` or
    ``insufficient_history``. The last of those keeps the row with a null
    prediction, so a refusal is still visible as a refusal rather than
    deleted.

    The other three models are returned untouched and their
    ``forecast_source`` is NA, because the model column already names them.
    The input frame is copied, never modified in place.

    Raises
    ------
    ValueError
        If a key and model appear more than once. The message names the repeat
        count, the distinct keys involved and a few examples.
    """

    required = [
        "product_id", "warehouse_id", "origin_date", "target_date",
        "horizon_day", "model", "predicted_demand",
    ]
    missing = [c for c in required if c not in forecasts.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    frame = forecasts.copy()
    frame[FORECAST_SOURCE_COLUMN] = pd.Series(pd.NA, index=frame.index, dtype="string")

    assert_unique_forecast_keys(frame)
    keys = FALLBACK_KEY_COLUMNS
    wide = frame.pivot(index=keys, columns="model", values="predicted_demand")

    if "ma28" not in wide.columns:
        return frame

    filled = wide["ma28"].astype("float64")
    source = pd.Series(SOURCE_MA28, index=wide.index, dtype="object")
    waiting = filled.isna()

    for model, label in FALLBACK_ORDER:
        if model not in wide.columns:
            continue
        take = waiting & wide[model].notna()
        filled = filled.mask(take, wide[model])
        source = source.mask(take, label)
        waiting = waiting & ~take

    source = source.mask(waiting, SOURCE_INSUFFICIENT_HISTORY)

    patch = pd.DataFrame(
        {
            "predicted_demand_fallback": filled.to_numpy(),
            "forecast_source_patch": source.to_numpy(),
        },
        index=wide.index,
    ).reset_index()

    merged = frame.merge(patch, on=keys, how="left")
    is_ma28 = merged["model"].eq("ma28")
    merged.loc[is_ma28, "predicted_demand"] = merged.loc[
        is_ma28, "predicted_demand_fallback"
    ]
    merged.loc[is_ma28, FORECAST_SOURCE_COLUMN] = merged.loc[
        is_ma28, "forecast_source_patch"
    ]
    merged = merged.drop(
        columns=["predicted_demand_fallback", "forecast_source_patch"]
    )
    merged["predicted_demand"] = merged["predicted_demand"].astype("float64")
    return merged
