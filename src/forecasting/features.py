from __future__ import annotations

import pandas as pd

# Date resolution. The contract (schemas.STANDARD_SALES_SCHEMA) declares
# datetime64[us] and Part A casts to it explicitly; pandas >= 3.0 also returns
# [us] from pd.to_datetime. Part B keeps the resolution in this one constant so
# a contract change stays a single edit; tests/test_schemas_contract.py asserts
# that this constant and the contract still agree.
DATE_DTYPE = "datetime64[us]"

REQUIRED_COLUMNS = {
    "date",
    "product_id",
    "warehouse_id",
    "net_sales_qty",
    "stockout_flag",
}

OPTIONAL_FLAGS = {
    "is_returns_observed",
    "is_inventory_observed",
}

MIN_VALID_7 = 5
MIN_VALID_14 = 10

# The value column the features are built from. Net sales is the default, but
# the gross-vs-net target question is still open with Part A, so callers pass it.
DEFAULT_VALUE_COL = "net_sales_qty"

# Feature columns: the model inputs. Anything derived from the target
# (target_value, target_available, target_stockout_flag) is deliberately absent.
FEATURE_COLUMNS = [
    "lag_1",
    "lag_7",
    "rolling_mean_7",
    "valid_observations_7",
    "stockout_observations_7",
    "missing_observations_7",
    "rolling_mean_14",
    "valid_observations_14",
    "stockout_observations_14",
    "missing_observations_14",
    "stockout_flag",
]

KEY_COLUMNS = [
    "product_id",
    "warehouse_id",
    "origin_date",
    "target_date",
    "horizon_day",
]


def empty_frame(schema: dict[str, str]) -> pd.DataFrame:
    """An empty DataFrame that still carries the given column names and dtypes."""
    return pd.DataFrame({col: pd.Series(dtype=dtype) for col, dtype in schema.items()})


def empty_features_frame(with_flags: bool = True) -> pd.DataFrame:
    """An empty but typed feature frame, so downstream steps never see a
    column-less DataFrame."""
    schema: dict[str, str] = {
        "product_id": "string",
        "warehouse_id": "string",
        "origin_date": DATE_DTYPE,
        "target_date": DATE_DTYPE,
        "horizon_day": "int64",
        "lag_1": "float64",
        "lag_7": "float64",
        "rolling_mean_7": "float64",
        "valid_observations_7": "int64",
        "stockout_observations_7": "int64",
        "missing_observations_7": "int64",
        "rolling_mean_14": "float64",
        "valid_observations_14": "int64",
        "stockout_observations_14": "int64",
        "missing_observations_14": "int64",
        "stockout_flag": "boolean",
    }
    if with_flags:
        for flag in sorted(OPTIONAL_FLAGS):
            schema[flag] = "boolean"
    return empty_frame(schema)


def build_direct_features(
    df: pd.DataFrame,
    origin_date: str | pd.Timestamp,
    horizon: int = 7,
    value_col: str = DEFAULT_VALUE_COL,
) -> pd.DataFrame:
    """
    Build calendar-based Direct Multi-Step forecasting features.

    Raw sales values are never modified.
    Stockout observations are masked only inside feature calculations.

    Rolling windows include the origin date:
      - rolling_mean_7: origin_date - 6 days through origin_date
      - rolling_mean_14: origin_date - 13 days through origin_date

    Minimum valid observations:
      - 5 for the 7-day window
      - 10 for the 14-day window
    """

    if not 1 <= horizon <= 7:
        raise ValueError("horizon must be between 1 and 7.")

    required = (REQUIRED_COLUMNS - {"net_sales_qty"}) | {value_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    data = df.copy()
    data["date"] = pd.to_datetime(data["date"]).dt.normalize()

    origin = pd.Timestamp(origin_date).normalize()

    if data["stockout_flag"].isna().any():
        raise ValueError("stockout_flag cannot contain missing values.")

    if data.duplicated(
        subset=["date", "product_id", "warehouse_id"]
    ).any():
        raise ValueError(
            "Duplicate date/product_id/warehouse_id records found."
        )

    history = data[data["date"] <= origin].copy()

    rows = []

    for (product_id, warehouse_id), group in history.groupby(
        ["product_id", "warehouse_id"]
    ):
        group = group.sort_values("date").copy()

        if group.empty:
            continue

        first_date = group["date"].min()

        # Do not create artificial history for products
        # that had not launched by the forecast origin.
        if first_date > origin:
            continue

        indexed = group.set_index("date")

        # A daily calendar makes missing dates explicit.
        calendar = pd.date_range(
            start=first_date,
            end=origin,
            freq="D",
        )

        daily = indexed.reindex(calendar)

        sales = pd.to_numeric(
            daily[value_col],
            errors="coerce",
        )

        stockout = (
            daily["stockout_flag"].astype("boolean").fillna(False).astype(bool)
        )

        # Mask stockout values only in the feature calculation.
        # The original input DataFrame remains unchanged.
        usable_demand = sales.mask(stockout)

        def window_stats(days: int, minimum_valid: int):
            start = origin - pd.Timedelta(days=days - 1)
            window_dates = pd.date_range(
                start=max(start, first_date),
                end=origin,
freq="D",
            )

            window_sales = usable_demand.reindex(window_dates)
            window_stockout = stockout.reindex(
                window_dates
            ).fillna(False)

            valid_count = int(window_sales.notna().sum())
            stockout_count = int(window_stockout.sum())

            # Missing means an active calendar day with no usable
            # sales observation and no known stockout.
            missing_count = int(
                (
                    window_sales.isna()
                    & ~window_stockout
                ).sum()
            )

            mean_value = (
                float(window_sales.mean())
                if valid_count >= minimum_valid
                else float("nan")
            )

            return (
                mean_value,
                valid_count,
                stockout_count,
                missing_count,
            )

        rolling_7 = window_stats(7, MIN_VALID_7)
        rolling_14 = window_stats(14, MIN_VALID_14)

        lag_1 = usable_demand.get(origin, float("nan"))

        lag_7_date = origin - pd.Timedelta(days=7)
        lag_7 = usable_demand.get(lag_7_date, float("nan"))

        origin_row_exists = origin in indexed.index

        origin_flags = {}
        for flag in OPTIONAL_FLAGS:
            if flag in data.columns and origin_row_exists:
                origin_flags[flag] = indexed.loc[origin, flag]
            else:
                origin_flags[flag] = pd.NA

        origin_stockout = (
            bool(stockout.loc[origin])
            if origin in stockout.index
            else pd.NA
        )

        for horizon_day in range(1, horizon + 1):
            target_date = origin + pd.Timedelta(days=horizon_day)

            rows.append({
                "product_id": product_id,
                "warehouse_id": warehouse_id,
                "origin_date": origin,
                "target_date": target_date,
                "horizon_day": horizon_day,

                "lag_1": lag_1,
                "lag_7": lag_7,

                "rolling_mean_7": rolling_7[0],
                "valid_observations_7": rolling_7[1],
                "stockout_observations_7": rolling_7[2],
                "missing_observations_7": rolling_7[3],

                "rolling_mean_14": rolling_14[0],
                "valid_observations_14": rolling_14[1],
                "stockout_observations_14": rolling_14[2],
                "missing_observations_14": rolling_14[3],

                "stockout_flag": origin_stockout,
                **origin_flags,
            })

    if not rows:
        return empty_features_frame()

    frame = pd.DataFrame(rows)
    frame["origin_date"] = frame["origin_date"].astype(DATE_DTYPE)
    frame["target_date"] = frame["target_date"].astype(DATE_DTYPE)
    frame["horizon_day"] = frame["horizon_day"].astype("int64")
    for col in ("product_id", "warehouse_id"):
        frame[col] = frame[col].astype("string")
    for col in ("lag_1", "lag_7", "rolling_mean_7", "rolling_mean_14"):
        frame[col] = frame[col].astype("float64")
    for col in (
        "valid_observations_7",
        "stockout_observations_7",
        "missing_observations_7",
        "valid_observations_14",
        "stockout_observations_14",
        "missing_observations_14",
    ):
        frame[col] = frame[col].astype("int64")
    frame["stockout_flag"] = frame["stockout_flag"].astype("boolean")
    for flag in sorted(OPTIONAL_FLAGS):
        if flag in frame.columns:
            frame[flag] = frame[flag].astype("boolean")
    return frame
