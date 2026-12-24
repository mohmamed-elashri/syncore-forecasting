"""Calendar-based direct multi-step feature builder (loop reference).

Two things here are deliberate and easy to get wrong:

**Demand observation is tri-state, not boolean.** A stored ``stockout_flag``
of False only means "no stockout" when inventory was actually observed. In a
dataset that never observes inventory (M5, Rossmann) the flag is a placeholder
and a zero is not evidence of real demand. Every feature row therefore carries
``demand_observation`` for the origin day, one of:

* ``observed`` - inventory observed, no stockout, value present: a real demand
  observation
* ``censored_stockout`` - a confirmed stockout: the value is censored demand
* ``unobserved_inventory`` - a record exists but inventory was not observed:
  the value can be neither confirmed demand nor confirmed censoring
* ``missing_record`` - no record for that day
* ``missing_value`` - inventory observed, no stockout, but no value

and per-window counts for the observed, censored, unobserved and missing days.
``numeric_observations_*`` keeps its narrower meaning: days that carry a number.
It is not the same as ``observed_observations_*`` and the difference is the
whole point.

**Rows that would vanish are rejected.** A NaT date drops out of the
``date <= origin`` filter and a null id disappears from ``groupby``. Both fail
loudly in :func:`validate_series_frame` with the row count and examples.
"""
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
    "is_inventory_observed",
}

OPTIONAL_FLAGS = {
    "is_returns_observed",
    "is_inventory_observed",
}

MIN_NUMERIC_7 = 5
MIN_NUMERIC_14 = 10

# The value column the features are built from. V1 predicts gross demand: the
# target was settled with Part A, so gross_sales_qty is the default and net and
# returned stay in the contract for accounting. It is still a parameter, never
# a hard-coded assumption, and every caller in this repository passes it
# explicitly; tests/test_value_col.py enforces that.
DEFAULT_VALUE_COL = "gross_sales_qty"

# Demand observation states (see the module docstring).
OBSERVATION_OBSERVED = "observed"
OBSERVATION_CENSORED = "censored_stockout"
OBSERVATION_UNOBSERVED = "unobserved_inventory"
OBSERVATION_MISSING_RECORD = "missing_record"
OBSERVATION_MISSING_VALUE = "missing_value"

DEMAND_OBSERVATION_STATES = (
    OBSERVATION_OBSERVED,
    OBSERVATION_CENSORED,
    OBSERVATION_UNOBSERVED,
    OBSERVATION_MISSING_RECORD,
    OBSERVATION_MISSING_VALUE,
)

# Feature columns: the model inputs. Anything derived from the target
# (target_value, target_available, target_stockout_flag, target_observation) is
# deliberately absent.
FEATURE_COLUMNS = [
    "lag_1",
    "lag_7",
    "rolling_mean_7",
    "numeric_observations_7",
    "stockout_observations_7",
    "observed_observations_7",
    "unobserved_observations_7",
    "missing_observations_7",
    "rolling_mean_14",
    "numeric_observations_14",
    "stockout_observations_14",
    "observed_observations_14",
    "unobserved_observations_14",
    "missing_observations_14",
    "stockout_flag",
    "demand_observation",
]

COUNT_COLUMNS = [
    "numeric_observations_7",
    "stockout_observations_7",
    "observed_observations_7",
    "unobserved_observations_7",
    "missing_observations_7",
    "numeric_observations_14",
    "stockout_observations_14",
    "observed_observations_14",
    "unobserved_observations_14",
    "missing_observations_14",
]

KEY_COLUMNS = [
    "product_id",
    "warehouse_id",
    "origin_date",
    "target_date",
    "horizon_day",
]


def observation_state(
    *,
    has_record: bool,
    stockout: bool,
    inventory_observed: bool,
    has_value: bool,
) -> str:
    """One day's demand observation state.

    The contract allows a stockout verdict only where inventory was observed
    (``stockout_flag`` is pd.NA otherwise), and every entry point enforces that
    before a frame gets here (see :func:`validate_series_frame`). So the order
    below is the rule itself: an unobserved day is unobserved whatever the
    verdict column says, and it can never be a confirmed stockout.
    """
    if not has_record:
        return OBSERVATION_MISSING_RECORD
    if not inventory_observed:
        return OBSERVATION_UNOBSERVED
    if stockout:
        return OBSERVATION_CENSORED
    if not has_value:
        return OBSERVATION_MISSING_VALUE
    return OBSERVATION_OBSERVED


def validate_origin(origin_date) -> pd.Timestamp:
    """Reject an origin that is not a real date.

    ``pd.Timestamp(None)`` and ``pd.Timestamp("nope")`` raise something cryptic,
    and ``pd.Timestamp(pd.NaT)`` yields NaT, which silently empties the history
    and returns an empty frame. All three fail here with a clear message. A
    valid origin that is simply outside the data keeps its own, separate error.
    """
    try:
        origin = pd.Timestamp(origin_date)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"origin_date is not a valid date: {origin_date!r}"
        ) from error

    if pd.isna(origin):
        raise ValueError(f"origin_date is null: {origin_date!r}")

    return origin.normalize()


def _examples(subset: pd.DataFrame, limit: int = 3) -> list[dict]:
    columns = [c for c in ("date", "product_id", "warehouse_id") if c in subset.columns]
    return subset[columns].head(limit).to_dict("records")


def normalize_series_ids(
    df: pd.DataFrame,
    columns: tuple[str, ...] = ("product_id", "warehouse_id"),
) -> pd.DataFrame:
    """Strip the series ids, rejecting null and empty-after-strip values.

    Every path that keys rows by a series id goes through here, so one rule
    decides what a series is: ``" P001 "`` and ``"P001"`` are the same key.
    A null id or an id that is empty after stripping is a missing id, not a
    series, and raises with the row count and examples instead of becoming a
    key that looks like data.
    """
    normalized = df.copy()

    for column in columns:
        bad = df[column].isna()
        if bad.any():
            raise ValueError(
                f"{int(bad.sum())} rows have a null {column}. "
                f"Examples: {_examples(df.loc[bad])}"
            )

        # Ids are normalized, not trusted: surrounding whitespace is stripped
        # so " P001 " and "P001" are the same series and cannot become two keys.
        # A value that is empty after stripping is a missing id, not a series.
        stripped = df[column].astype("string").str.strip()
        blank = stripped.eq("").fillna(False)
        if blank.any():
            raise ValueError(
                f"{int(blank.sum())} rows have a blank {column}. "
                f"Examples: {_examples(df.loc[blank])}"
            )
        normalized[column] = stripped

    return normalized


def validate_series_frame(
    df: pd.DataFrame,
    value_col: str = DEFAULT_VALUE_COL,
) -> pd.DataFrame:
    """Reject the rows that would otherwise disappear without a trace.

    Null or unparseable dates and null product or warehouse ids are dropped
    silently by the history filter and by ``groupby`` respectively, which
    changes the panel without anyone noticing. They raise here instead, with
    the row count and a few examples.

    Product and warehouse ids are stripped of surrounding whitespace and the
    stripped value becomes the key, so ``" P001 "`` cannot become a second
    series next to ``"P001"``. An id that is empty after stripping raises.
    The returned frame is the normalized one; callers must use it.

    It is also where the stockout verdict is checked against the observation
    that licenses it, because every entry point (the loop builder, the
    vectorized builder, the baselines and the backtest) goes through here. A
    frame that carries a verdict on a day whose inventory was not observed is
    rejected once, at the boundary, instead of each consumer inventing its own
    answer for the combination.
    """
    required = (REQUIRED_COLUMNS - {"net_sales_qty"}) | {value_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    parsed = pd.to_datetime(df["date"], errors="coerce")
    bad_dates = parsed.isna()
    if bad_dates.any():
        raise ValueError(
            f"{int(bad_dates.sum())} rows have a null or unparseable date. "
            f"Examples: {_examples(df.loc[bad_dates])}"
        )

    normalized = normalize_series_ids(df)

    # The verdict is tri-state and stays nullable: pd.NA is a day whose
    # inventory was not observed. Which value is legal where is the contract's
    # rule, checked right here.
    normalized["stockout_flag"] = normalized["stockout_flag"].astype("boolean")
    inventory_observed = normalized["is_inventory_observed"].astype("boolean")
    if inventory_observed.isna().any():
        raise ValueError(
            "is_inventory_observed cannot contain missing values: say True or "
            "False for every row."
        )
    observed = inventory_observed.astype(bool)
    claimed = (~observed) & normalized["stockout_flag"].notna()
    if claimed.any():
        raise ValueError(
            f"{int(claimed.sum())} rows carry a stockout verdict on a day whose "
            "inventory was not observed. stockout_flag must be pd.NA there: an "
            "unobserved day is not a confirmed stockout, and it is not a "
            "confirmed non-stockout either."
        )
    missing_verdict = observed & normalized["stockout_flag"].isna()
    if missing_verdict.any():
        raise ValueError(
            f"{int(missing_verdict.sum())} rows observed inventory but carry no "
            "stockout verdict. stockout_flag must be True or False there."
        )

    return normalized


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
        "numeric_observations_7": "int64",
        "stockout_observations_7": "int64",
        "observed_observations_7": "int64",
        "unobserved_observations_7": "int64",
        "missing_observations_7": "int64",
        "rolling_mean_14": "float64",
        "numeric_observations_14": "int64",
        "stockout_observations_14": "int64",
        "observed_observations_14": "int64",
        "unobserved_observations_14": "int64",
        "missing_observations_14": "int64",
        "stockout_flag": "boolean",
        "demand_observation": "string",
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

    Minimum numeric observations:
      - 5 for the 7-day window
      - 10 for the 14-day window

    ``numeric_observations_*`` counts days that carry a sales number. On a
    dataset where inventory was never observed that number is a sales proxy for
    demand with censoring not modelled, not confirmed uncensored demand; the
    backtest states that basis as ``demand_proxy_basis``.

    ``demand_observation`` says what the origin day's number means; the
    observed/censored/unobserved/missing counts say the same for the windows.
    """

    if not 1 <= horizon <= 7:
        raise ValueError("horizon must be between 1 and 7.")

    data = validate_series_frame(df, value_col=value_col).copy()
    data["date"] = pd.to_datetime(data["date"]).dt.normalize()

    origin = validate_origin(origin_date)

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

        # history is filtered to date <= origin, so the first record of every
        # group is necessarily on or before the origin. No extra guard needed.
        first_date = group["date"].min()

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

        # The stockout verdict is tri-state. True is a confirmed stockout and
        # the day's sales are censored demand; False is a confirmed "no
        # stockout"; pd.NA means the day was never observed, which the calendar
        # reindex also produces for a day with no record. A verdict is only
        # read where the observation licenses it: an unobserved day is
        # unobserved whatever the column says, and validate_series_frame has
        # already rejected a frame that carries one there.
        stockout_verdict = daily["stockout_flag"].astype("boolean")
        stockout = stockout_verdict.fillna(False).astype(bool)

        inventory_observed = (
            daily["is_inventory_observed"].astype("boolean").fillna(False).astype(bool)
        )

        present = pd.Series(calendar.isin(indexed.index), index=calendar)

        # Mask stockout values only in the feature calculation.
        # The original input DataFrame remains unchanged.
        usable_demand = sales.mask(stockout)

        def window_stats(
            days: int,
            minimum_valid: int,
            *,
            _first_date=first_date,
            _usable_demand=usable_demand,
            _stockout_verdict=stockout_verdict,
            _present=present,
            _inventory_observed=inventory_observed,
            _sales=sales,
        ):
            start = origin - pd.Timedelta(days=days - 1)
            window_dates = pd.date_range(
                start=max(start, _first_date),
                end=origin,
                freq="D",
            )

            window_sales = _usable_demand.reindex(window_dates)
            window_verdict = _stockout_verdict.reindex(window_dates)
            window_present = _present.reindex(window_dates).fillna(False)
            window_inventory = _inventory_observed.reindex(window_dates).fillna(False)
            window_has_value = _sales.reindex(window_dates).notna()

            # One partition of the window, the same in both builders: censored
            # needs a confirmed verdict and the observation that licenses it,
            # and everything else is unobserved, observed or missing.
            censored_mask = (
                window_present & window_verdict.fillna(False) & window_inventory
            )
            unobserved_mask = window_present & ~censored_mask & (
                ~window_inventory | window_verdict.isna()
            )
            observed_mask = (
                window_present
                & ~censored_mask
                & ~unobserved_mask
                & window_has_value
            )
            missing_mask = ~window_present | (
                window_present
                & ~censored_mask
                & ~unobserved_mask
                & ~window_has_value
            )

            valid_count = int(window_sales.notna().sum())

            mean_value = (
                float(window_sales.mean())
                if valid_count >= minimum_valid
                else float("nan")
            )

            return (
                mean_value,
                valid_count,
                int(censored_mask.sum()),
                int(observed_mask.sum()),
                int(unobserved_mask.sum()),
                int(missing_mask.sum()),
            )

        rolling_7 = window_stats(7, MIN_NUMERIC_7)
        rolling_14 = window_stats(14, MIN_NUMERIC_14)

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

        origin_stockout_confirmed = bool(stockout.loc[origin])
        # The origin row carries the verdict itself, so an unobserved day stays
        # pd.NA instead of being reported as a confirmed non-stockout.
        origin_stockout = stockout_verdict.loc[origin]

        demand_observation = observation_state(
            has_record=bool(origin_row_exists),
            stockout=origin_stockout_confirmed,
            inventory_observed=bool(inventory_observed.loc[origin]),
            has_value=bool(pd.notna(sales.loc[origin])),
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
                "numeric_observations_7": rolling_7[1],
                "stockout_observations_7": rolling_7[2],
                "observed_observations_7": rolling_7[3],
                "unobserved_observations_7": rolling_7[4],
                "missing_observations_7": rolling_7[5],

                "rolling_mean_14": rolling_14[0],
                "numeric_observations_14": rolling_14[1],
                "stockout_observations_14": rolling_14[2],
                "observed_observations_14": rolling_14[3],
                "unobserved_observations_14": rolling_14[4],
                "missing_observations_14": rolling_14[5],

                "stockout_flag": origin_stockout,
                "demand_observation": demand_observation,
                **origin_flags,
            })

    if not rows:
        return empty_features_frame()

    frame = pd.DataFrame(rows)
    frame["origin_date"] = frame["origin_date"].astype(DATE_DTYPE)
    frame["target_date"] = frame["target_date"].astype(DATE_DTYPE)
    frame["horizon_day"] = frame["horizon_day"].astype("int64")
    for col in ("product_id", "warehouse_id", "demand_observation"):
        frame[col] = frame[col].astype("string")
    for col in ("lag_1", "lag_7", "rolling_mean_7", "rolling_mean_14"):
        frame[col] = frame[col].astype("float64")
    for col in COUNT_COLUMNS:
        frame[col] = frame[col].astype("int64")
    frame["stockout_flag"] = frame["stockout_flag"].astype("boolean")
    for flag in sorted(OPTIONAL_FLAGS):
        if flag in frame.columns:
            frame[flag] = frame[flag].astype("boolean")
    return frame
