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
    OPTIONAL_FLAGS,
    empty_frame,
)

MIN_VALID_7 = 5
MIN_VALID_14 = 10
SERIES = ["product_id", "warehouse_id"]

# The actual-demand column the backtest scores against. Parameterised because
# gross-vs-net is still open with Part A; net is the default.
DEFAULT_TARGET_COL = "net_sales_qty"

# Columns that describe the answer. They must never reach a feature matrix.
TARGET_COLUMNS = ["target_value", "target_available", "target_stockout_flag"]

FEATURES_SCHEMA: dict[str, str] = {
    "product_id": "string",
    "warehouse_id": "string",
    "origin_date": DATE_DTYPE,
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
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()

    if d["stockout_flag"].isna().any():
        raise ValueError("stockout_flag cannot contain missing values.")
    if d.duplicated(subset=["date"] + SERIES).any():
        raise ValueError("Duplicate date/product_id/warehouse_id records found.")

    keys = pd.MultiIndex.from_frame(d[SERIES].drop_duplicates())
    d["__present"] = 1.0
    first = d.groupby(SERIES)["date"].min().reindex(keys)
    dates = pd.date_range(first.min(), d["date"].max(), freq="D")

    sales = d.pivot_table(index="date", columns=SERIES, values=value_col, aggfunc="first")
    sales = sales.reindex(index=dates, columns=keys)
    stock = d.pivot_table(index="date", columns=SERIES, values="stockout_flag", aggfunc="first")
    stock = stock.reindex(index=dates, columns=keys).astype("boolean").fillna(False).astype(bool)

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

    usable = sales.mask(stock)

    def window_stats(days: int, minimum: int):
        valid = (usable.notna() & active).astype("float64").rolling(days, min_periods=1).sum()
        so = (stock & active).astype("float64").rolling(days, min_periods=1).sum()
        miss = (usable.isna() & ~stock & active).astype("float64").rolling(days, min_periods=1).sum()
        total = usable.fillna(0.0).rolling(days, min_periods=1).sum()
        mean = (total / valid.replace(0.0, np.nan)).where(valid >= minimum)
        return mean, valid, so, miss

    m7, v7, s7, x7 = window_stats(7, MIN_VALID_7)
    m14, v14, s14, x14 = window_stats(14, MIN_VALID_14)

    return {
        "usable": usable, "stock": stock, "active": active, "present": present,
        "lag_1": usable, "lag_7": usable.shift(7),
        "m7": m7, "v7": v7, "s7": s7, "x7": x7,
        "m14": m14, "v14": v14, "s14": s14, "x14": x14,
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
    mats = build_feature_matrix(df, value_col)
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

    origin_list = pd.DatetimeIndex(pd.to_datetime(list(origins)).normalize())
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
            "valid_observations_7": mats["v7"].loc[origin].reindex(idx).values,
            "stockout_observations_7": mats["s7"].loc[origin].reindex(idx).values,
            "missing_observations_7": mats["x7"].loc[origin].reindex(idx).values,
            "rolling_mean_14": mats["m14"].loc[origin].reindex(idx).values,
            "valid_observations_14": mats["v14"].loc[origin].reindex(idx).values,
            "stockout_observations_14": mats["s14"].loc[origin].reindex(idx).values,
            "missing_observations_14": mats["x14"].loc[origin].reindex(idx).values,
            "stockout_flag": mats["stock"].loc[origin].reindex(idx).values,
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
    for c in ("valid_observations_7", "stockout_observations_7", "missing_observations_7",
              "valid_observations_14", "stockout_observations_14", "missing_observations_14"):
        result[c] = result[c].astype("int64")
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

    dup = int(features.duplicated(subset=SERIES + ['origin_date']).sum())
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
        t["date"] = pd.to_datetime(t["date"]).dt.normalize().astype(DATE_DTYPE)
        t = t[SERIES + ["date", target_col, "stockout_flag"]].rename(
            columns={
                "date": "target_date",
                target_col: "target_value",
                "stockout_flag": "target_stockout_flag",
            }
        )
        for c in SERIES:
            t[c] = t[c].astype("string")
        if t.duplicated(subset=SERIES + ["target_date"]).any():
            raise ValueError("targets contain duplicate series/date rows.")
        base = base.merge(t, on=SERIES + ["target_date"], how="left", indicator="__target")

        base["target_available"] = base["__target"].eq("both")
        base = base.drop(columns="__target")
        base["target_available"] = base["target_available"].astype(bool)
        # Nullable on purpose: NA means "no target row at all", which is a
        # different thing from a target row that is not a stockout.
        base["target_stockout_flag"] = base["target_stockout_flag"].astype("boolean")
        base["target_value"] = base["target_value"].astype("float64")
    return base
