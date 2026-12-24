"""Vectorized direct multi-step feature builder.

The same feature definitions as ``features.build_direct_features`` (the loop
reference), computed once over a calendar-complete panel and then sliced per
origin instead of being recomputed for every origin.

Everything here is deliberately dtype-explicit: dates are cast to
``features.DATE_DTYPE`` rather than inherited from the pandas default, because
pandas >= 3.0 returns ``datetime64[us]`` from ``pd.to_datetime``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import (
    DATE_DTYPE,
    FEATURE_COLUMNS,
    KEY_COLUMNS,
    OBSERVATION_CENSORED,
    OBSERVATION_MISSING_RECORD,
    OBSERVATION_MISSING_VALUE,
    OBSERVATION_OBSERVED,
    OBSERVATION_UNOBSERVED,
    OPTIONAL_FLAGS,
    empty_frame,
    normalize_series_ids,
    validate_origin,
    validate_series_frame,
)

MIN_NUMERIC_7 = 5
MIN_NUMERIC_14 = 10
SERIES = ["product_id", "warehouse_id"]

# The actual-demand column the backtest scores against. V1 predicts gross
# demand: the target was settled with Part A, so gross_sales_qty is the default
# and net and returned stay in the contract for accounting. It is still a
# parameter and every caller passes it explicitly.
DEFAULT_TARGET_COL = "gross_sales_qty"

# Columns that describe the answer. They must never reach a feature matrix.
TARGET_COLUMNS = [
    "target_value",
    "target_available",
    "target_stockout_flag",
    "target_observation",
]

FEATURES_SCHEMA: dict[str, str] = {
    "product_id": "string",
    "warehouse_id": "string",
    "origin_date": DATE_DTYPE,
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


def _empty_features_frame(flags: list[str] | None = None) -> pd.DataFrame:
    """Empty but typed: callers get the columns they expect, not a bare frame."""
    schema = dict(FEATURES_SCHEMA)
    for flag in flags or []:
        schema[flag] = "boolean"
    return empty_frame(schema)


def feature_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    """The model-input view of an expanded frame.

    Keys (including ``horizon_day``, which is a real direct-multi-step input)
    plus feature columns only. ``target_value``, ``target_available`` and
    ``target_stockout_flag`` are excluded by construction.
    """
    cols = [c for c in KEY_COLUMNS if c in frame.columns]
    cols += [c for c in FEATURE_COLUMNS if c in frame.columns]
    cols += [c for c in sorted(OPTIONAL_FLAGS) if c in frame.columns]
    return frame[cols].copy()


def build_feature_matrix(df: pd.DataFrame, value_col: str = DEFAULT_TARGET_COL):
    """One calendar-complete panel (dates x series), computed once."""
    d = validate_series_frame(df, value_col=value_col).copy()
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()

    if d.duplicated(subset=["date", *SERIES]).any():
        raise ValueError("Duplicate date/product_id/warehouse_id records found.")

    keys = pd.MultiIndex.from_frame(d[SERIES].drop_duplicates())
    d["__present"] = 1.0
    first = d.groupby(SERIES)["date"].min().reindex(keys)
    dates = pd.date_range(first.min(), d["date"].max(), freq="D")

    sales = d.pivot_table(index="date", columns=SERIES, values=value_col, aggfunc="first")
    sales = sales.reindex(index=dates, columns=keys)
    stock = d.pivot_table(index="date", columns=SERIES, values="stockout_flag", aggfunc="first")
    # The verdict is tri-state and stays nullable: pd.NA is a day whose
    # inventory was never observed, which is neither a confirmed stockout nor a
    # confirmed non-stockout. Only a confirmed True censors the value, and an
    # unknown verdict is counted as unobserved rather than assumed clean.
    stock = stock.reindex(index=dates, columns=keys).astype("boolean")
    stock_unknown = stock.isna()
    stock_confirmed = stock.fillna(False).astype(bool)

    active = pd.DataFrame(
        dates.values[:, None] >= first.values[None, :],
        index=dates,
        columns=keys,
    )

    present = (
        d.pivot_table(index="date", columns=SERIES, values="__present", aggfunc="first")
        .reindex(index=dates, columns=keys)
        .notna()
    )

    usable = sales.mask(stock_confirmed)
    has_value = sales.notna()

    if "is_inventory_observed" in d.columns:
        inventory_observed = (
            d.pivot_table(index="date", columns=SERIES, values="is_inventory_observed", aggfunc="first")
            .reindex(index=dates, columns=keys)
            .astype("boolean")
            .fillna(False)
            .astype(bool)
        )
    else:
        # No inventory observation column means inventory was never observed.
        # That is a state, not a default.
        inventory_observed = pd.DataFrame(False, index=dates, columns=keys)

    # The same partition of a window the loop builder uses: a censored day needs
    # a confirmed verdict and the observation that licenses it, and everything
    # else is unobserved, observed or missing.
    censored_day = present & stock_confirmed & inventory_observed
    unobserved_day = present & ~censored_day & (
        ~inventory_observed | stock_unknown
    )
    observed_day = present & ~censored_day & ~unobserved_day & has_value
    missing_day = ~present | (
        present & ~censored_day & ~unobserved_day & ~has_value
    )

    def window_stats(days: int, minimum: int):
        def roll(mask):
            return (mask & active).astype("float64").rolling(days, min_periods=1).sum()

        valid = roll(usable.notna())
        censored = roll(censored_day)
        observed = roll(observed_day)
        unobserved = roll(unobserved_day)
        missing = roll(missing_day)
        total = usable.fillna(0.0).rolling(days, min_periods=1).sum()
        mean = (total / valid.replace(0.0, np.nan)).where(valid >= minimum)
        return mean, valid, censored, observed, unobserved, missing

    m7, v7, c7, o7, u7, x7 = window_stats(7, MIN_NUMERIC_7)
    m14, v14, c14, o14, u14, x14 = window_stats(14, MIN_NUMERIC_14)

    demand_observation = pd.DataFrame(
        np.select(
            [
                ~present.values,
                (~inventory_observed | stock_unknown).values,
                stock_confirmed.values,
                ~has_value.values,
            ],
            [
                OBSERVATION_MISSING_RECORD,
                OBSERVATION_UNOBSERVED,
                OBSERVATION_CENSORED,
                OBSERVATION_MISSING_VALUE,
            ],
            default=OBSERVATION_OBSERVED,
        ),
        index=present.index,
        columns=present.columns,
    )

    return {
        "usable": usable, "stock": stock, "active": active, "present": present,
        "has_value": has_value, "inventory_observed": inventory_observed,
        "demand_observation": demand_observation,
        "lag_1": usable, "lag_7": usable.shift(7),
        "m7": m7, "v7": v7, "c7": c7, "o7": o7, "u7": u7, "x7": x7,
        "m14": m14, "v14": v14, "c14": c14, "o14": o14, "u14": u14, "x14": x14,
    }


def build_direct_features_vectorized(
    df: pd.DataFrame,
    origins,
    value_col: str = DEFAULT_TARGET_COL,
    require_origin_record: bool = True,
    require_origins_in_range: bool = True,
) -> pd.DataFrame:
    """One row per (series, origin). Targets are joined separately.

    require_origin_record: the contract says every active series has a record on
    the origin date. When True, a series that is active but has no record at the
    origin raises instead of producing a row with lag_1 = NaN. The backtest path
    passes False and applies the series-activity policy instead, so one bad
    series cannot abort a run.
    """
    mats = build_feature_matrix(df, value_col=value_col)
    dates = mats["usable"].index

    flags = [c for c in ("is_returns_observed", "is_inventory_observed") if c in df.columns]
    flag_w = {}
    if flags:
        d = df.copy()
        d["date"] = pd.to_datetime(d["date"]).dt.normalize()
        for f in flags:
            flag_w[f] = (
                d.pivot_table(index="date", columns=SERIES, values=f, aggfunc="first")
                .reindex(index=dates, columns=mats["usable"].columns)
            )

    origin_list = pd.DatetimeIndex([validate_origin(origin) for origin in origins])
    if origin_list.duplicated().any():
        dup_o = list(origin_list[origin_list.duplicated()][:5])
        raise ValueError("duplicate origins passed in: " + str(dup_o))
    oor = [o for o in origin_list if o not in dates]
    if oor and require_origins_in_range:
        raise ValueError(str(len(oor)) + " origins outside the data range: " + str([str(o.date()) for o in oor[:5]]))
    out = []
    for origin in origin_list:
        if origin not in dates:
            continue
        active = mats["active"].loc[origin].fillna(False)
        present = mats["present"].loc[origin].fillna(False)
        missing_record = active & ~present
        if require_origin_record and bool(missing_record.any()):
            offenders = list(missing_record.index[missing_record.values][:5])
            raise ValueError(
                f"{int(missing_record.sum())} active series have no record at origin "
                f"{origin.date()}: {offenders}"
            )
        idx = active.index[active.values]
        if len(idx) == 0:
            continue
        block = pd.DataFrame({
            "product_id": idx.get_level_values(0),
            "warehouse_id": idx.get_level_values(1),
            "origin_date": origin,
            "lag_1": mats["lag_1"].loc[origin].reindex(idx).values,
            "lag_7": mats["lag_7"].loc[origin].reindex(idx).values,
            "rolling_mean_7": mats["m7"].loc[origin].reindex(idx).values,
            "numeric_observations_7": mats["v7"].loc[origin].reindex(idx).values,
            "stockout_observations_7": mats["c7"].loc[origin].reindex(idx).values,
            "observed_observations_7": mats["o7"].loc[origin].reindex(idx).values,
            "unobserved_observations_7": mats["u7"].loc[origin].reindex(idx).values,
            "missing_observations_7": mats["x7"].loc[origin].reindex(idx).values,
            "rolling_mean_14": mats["m14"].loc[origin].reindex(idx).values,
            "numeric_observations_14": mats["v14"].loc[origin].reindex(idx).values,
            "stockout_observations_14": mats["c14"].loc[origin].reindex(idx).values,
            "observed_observations_14": mats["o14"].loc[origin].reindex(idx).values,
            "unobserved_observations_14": mats["u14"].loc[origin].reindex(idx).values,
            "missing_observations_14": mats["x14"].loc[origin].reindex(idx).values,
            "stockout_flag": mats["stock"].loc[origin].reindex(idx).values,
            "demand_observation": mats["demand_observation"].loc[origin].reindex(idx).values,
        })
        for f in flags:
            block[f] = flag_w[f].loc[origin].reindex(idx).values
        out.append(block)

    if not out:
        return _empty_features_frame(flags)

    result = pd.concat(out, ignore_index=True)
    result["origin_date"] = result["origin_date"].astype(DATE_DTYPE)
    for c in SERIES:
        result[c] = result[c].astype("string")
    for c in ("numeric_observations_7", "stockout_observations_7", "observed_observations_7",
              "unobserved_observations_7", "missing_observations_7",
              "numeric_observations_14", "stockout_observations_14", "observed_observations_14",
              "unobserved_observations_14", "missing_observations_14"):
        result[c] = result[c].astype("int64")
    result["demand_observation"] = result["demand_observation"].astype("string")
    for c in ("stockout_flag", "is_returns_observed", "is_inventory_observed"):
        if c in result:
            result[c] = result[c].astype("boolean")
    for c in ("lag_1", "lag_7", "rolling_mean_7", "rolling_mean_14"):
        result[c] = result[c].astype("float64")
    return result


def expand_to_direct_multi_step(
    features: pd.DataFrame,
    horizon: int = 7,
    targets: pd.DataFrame | None = None,
    target_col: str = DEFAULT_TARGET_COL,
) -> pd.DataFrame:
    """Turn the feature matrix (one row per series/origin) into horizon rows.

    Adds horizon_day and target_date. When ``targets`` is given it also joins
    the actual for that target date under ``target_value`` - never under the
    feature source column name - plus ``target_available`` (a target row exists)
    and ``target_stockout_flag`` (that target day was censored). A frame that
    carries the answer under the feature's own name is a training-time footgun;
    the rename is the point of this function.
    """
    if not 1 <= horizon <= 7:
        raise ValueError("horizon must be between 1 and 7.")
    if features.empty:
        return features.copy()

    dup = int(features.duplicated(subset=[*SERIES, 'origin_date']).sum())
    if dup:
        raise ValueError(str(dup) + ' duplicate product/warehouse/origin_date rows; deduplicate first')

    base = features.loc[features.index.repeat(horizon)].reset_index(drop=True)
    base["horizon_day"] = np.tile(np.arange(1, horizon + 1), len(features))
    base["target_date"] = (
        base["origin_date"] + pd.to_timedelta(base["horizon_day"], unit="D")
    ).astype(DATE_DTYPE)

    if targets is not None:
        if "stockout_flag" not in targets.columns:
            raise ValueError(
                "targets must include stockout_flag so target_stockout_flag "
                "can be built for the target day."
            )
        t = targets.copy()
        missing = [
            c for c in [*SERIES, "date", target_col, "stockout_flag"]
            if c not in t.columns
        ]
        if missing:
            raise ValueError(f"targets are missing required columns: {missing}")
        # The target ids get the same rule as the feature ids: stripped, with a
        # null or empty-after-strip id rejected. A target row whose id is
        # invalid must raise here, not vanish as an unmatched key in the join
        # below, which would look like a day with no target.
        t = normalize_series_ids(t)
        t["date"] = pd.to_datetime(t["date"], errors="coerce").dt.normalize().astype(DATE_DTYPE)
        bad_dates = t["date"].isna()
        if bad_dates.any():
            raise ValueError(
                f"{int(bad_dates.sum())} target rows have a null or unparseable "
                f"date. Examples: {t.loc[bad_dates, [*SERIES, 'date']].head(3).to_dict('records')}"
            )
        if "is_inventory_observed" in t.columns:
            t["is_inventory_observed"] = t["is_inventory_observed"].astype("boolean")
        else:
            t["is_inventory_observed"] = pd.Series(pd.NA, index=t.index, dtype="boolean")
        t = t[
            [*SERIES, "date", target_col, "stockout_flag", "is_inventory_observed"]
        ].rename(
            columns={
                "date": "target_date",
                target_col: "target_value",
                "stockout_flag": "target_stockout_flag",
                "is_inventory_observed": "target_inventory_observed",
            }
        )
        duplicated = t.duplicated(subset=[*SERIES, "target_date"], keep=False)
        if duplicated.any():
            # Checked after normalization: " P1 " and "P1" on the same date are
            # the same key and must not both be joined.
            keys = (
                t.loc[duplicated, [*SERIES, "target_date"]]
                .head(3)
                .to_dict("records")
            )
            raise ValueError(
                "targets contain duplicate series/date rows after id "
                f"normalization: {int(duplicated.sum())} rows, e.g. {keys}"
            )
        base = base.merge(t, on=[*SERIES, "target_date"], how="left", indicator="__target")

        base["target_available"] = base["__target"].eq("both")
        base = base.drop(columns="__target")
        base["target_available"] = base["target_available"].astype(bool)
        # Nullable on purpose: NA means "no target row at all", which is a
        # different thing from a target row that is not a stockout.
        base["target_stockout_flag"] = base["target_stockout_flag"].astype("boolean")
        base["target_value"] = base["target_value"].astype("float64")

        # What the target day's number means, using the same tri-state
        # vocabulary as the feature frame. A missing verdict is a day that was
        # never observed, not a confirmed non-stockout, so it lands in
        # unobserved_inventory rather than in observed.
        target_inventory_verdict = base["target_inventory_observed"].astype("boolean")
        target_stock_verdict = base["target_stockout_flag"].astype("boolean")
        target_inventory = target_inventory_verdict.fillna(False)
        target_stock = target_stock_verdict.fillna(False)
        base["target_observation"] = np.select(
            [
                ~base["target_available"].to_numpy(dtype=bool),
                target_stock.to_numpy(dtype=bool),
                (
                    ~target_inventory
                    | target_inventory_verdict.isna()
                    | target_stock_verdict.isna()
                ).to_numpy(dtype=bool),
                base["target_value"].isna().to_numpy(),
            ],
            [
                OBSERVATION_MISSING_RECORD,
                OBSERVATION_CENSORED,
                OBSERVATION_UNOBSERVED,
                OBSERVATION_MISSING_VALUE,
            ],
            default=OBSERVATION_OBSERVED,
        )
        base["target_observation"] = base["target_observation"].astype("string")
        base = base.drop(columns=["target_inventory_observed"])
    return base
