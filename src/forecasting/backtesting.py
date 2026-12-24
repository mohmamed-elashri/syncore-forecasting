"""Rolling-origin backtest for the V1 baselines.

The integrity rules this module carries:

1. **Target/feature separation.** Features come from
   ``features_vec.build_direct_features_vectorized``; the actual demand is
   joined by ``features_vec.expand_to_direct_multi_step`` under
   ``target_value``, with ``target_available`` and ``target_stockout_flag`` for
   the *target* day. No frame that carries a target is ever used as a feature
   matrix (``features_vec.feature_matrix`` enforces that). The target column is
   ``gross_sales_qty`` by default, settled with Part A; ``net_sales_qty`` and
   ``returned_qty`` stay in the input contract for accounting and are scored
   only when a caller asks for them by name.
2. **Built once, sliced per origin.** The feature panel and the horizon
   expansion happen once for all origins; the origin loop only slices
   ``origin_date``. Baselines stay per-origin because they are the comparison.
3. **One evaluation mask.** A key (origin_date, product_id, warehouse_id,
   target_date) is scored only when the target day exists, is not a confirmed
   stockout, and carries a value. Every model is then scored on exactly the same
   keys; keys where any model has no prediction are dropped for all models and
   counted, instead of each model being scored on a different population.
   A day whose stockout verdict is unknown enters that mask as a sales proxy
   under the policy above, and it is never reported as observed inventory or as
   a confirmed non-stockout: ``target_observation`` calls it
   ``unobserved_inventory``, ``n_valid_observed_targets`` counts only the days
   that really were observed (0 on M5), and
   ``diagnostics["stockout_censoring"]["n_rows_stockout_unknown"]`` says how
   many rows carry no verdict at all.
4. **Cumulative by origin.** The 7-day cumulative level groups by
   ``origin_date`` as well as model/product/warehouse and requires seven valid
   target days, so several origins at once no longer make it silently vanish,
   and a partial window can never be summed and reported as complete.
5. **Series activity.** A series is active at an origin when it has at least
   one record in the ``ACTIVITY_WINDOW_DAYS`` calendar days before it. Dormant
   series and series with records in the window but none on the origin day are
   excluded with a logged reason and a diagnostics row. One bad series never
   aborts the run.
"""
from __future__ import annotations

import logging
from collections.abc import Sequence

import pandas as pd

from .baselines import (
    FORECAST_SOURCE_COLUMN,
    SOURCE_INSUFFICIENT_HISTORY,
    SOURCE_MA14_FALLBACK,
    SOURCE_MA28,
    SOURCE_MA7_FALLBACK,
    apply_ma28_fallback,
    run_all_baselines,
)
from .features_vec import (
    DEFAULT_TARGET_COL,
    build_direct_features_vectorized,
    expand_to_direct_multi_step,
)
from .features import (
    DATE_DTYPE,
    DEMAND_OBSERVATION_STATES,
    OBSERVATION_OBSERVED,
    empty_frame,
    validate_origin,
    validate_series_frame,
)

logger = logging.getLogger(__name__)

HORIZON = 7

# A series is active at an origin when it has at least one record in this many
# calendar days before the origin. Named so the policy is one edit away.
ACTIVITY_WINDOW_DAYS = 14

# The four headline origins: spread across the sample, each with a full 7-day
# target window inside the data.
HEADLINE_ORIGINS: tuple[str, ...] = (
    "2015-06-01",
    "2015-11-02",
    "2016-02-01",
    "2016-05-09",
)

RESULTS_SCHEMA: dict[str, str] = {
    "origin_date": DATE_DTYPE,
    "model": "string",
    "evaluation_level": "string",
    "horizon_day": "Int64",
    "n_observations": "int64",
    "MAE": "float64",
    "WAPE": "float64",
    "Forecast_Bias": "float64",
}

KEY_COLUMNS = ["origin_date", "product_id", "warehouse_id", "target_date"]

ACTIVITY_DIAGNOSTICS_COLUMNS = [
    "origin_date",
    "product_id",
    "warehouse_id",
    "reason",
]

COVERAGE_COLUMNS = [
    "origin_date",
    "n_series",
    "n_target_rows",
    "n_target_missing_row",
    "n_target_stockout",
    "n_target_null_value",
    "n_valid_target",
    "n_valid_observed_targets",
    "n_scored_keys",
    "n_dropped_missing_prediction",
    "n_cumulative_windows",
    "stockout_censoring_modelled",
]

# Per model and per origin: what the common mask cost, and why.
MODEL_COVERAGE_COLUMNS = [
    "origin_date",
    "model",
    "n_target_rows",
    # The denominator n_forecast_available and n_forecast_unavailable partition.
    "n_valid_target",
    "n_scored_keys",
    "n_valid_observed_targets",
    "n_dropped_missing_prediction",
    "n_stockout_target",
    "n_absent_target",
    "n_null_value_target",
    "stockout_censoring_modelled",
    # What the model could and could not do, separated from what the common
    # comparison excluded on its behalf.
    "n_forecast_available",
    "n_forecast_unavailable",
    "unavailable_reason",
    "n_excluded_only_for_comparability",
]

# The fallback is measured outside the headline comparison, on exactly the rows
# it fills, so it can never widen the shared evaluation set.
FALLBACK_EVALUATION_COLUMNS = [
    "origin_date",
    "n_keys_filled",
    "n_filled_ma14",
    "n_filled_ma7",
    "n_insufficient",
    "n_shared_rows",
    "n_common_scored",
    "mae_ma28_fallback",
    "mae_ma14",
    "mae_ma7",
    "n_keys_without_ma14",
    "n_keys_without_ma7",
    "mae_original_ma28",
    "n_scored_original_ma28",
    "coverage_gained_rows",
    "fallback_note",
]

FALLBACK_NOTE = "outside_headline_comparison"

OBSERVATION_STATE_COLUMNS = ["origin_date", "demand_observation", "n_origin_rows"]

# What the scored numbers are. On a dataset where inventory was never observed
# the sales number is a proxy for demand with censoring not modelled, and every
# report has to carry that basis rather than imply the demand was observed.
DEMAND_PROXY_BASIS = "sales_numbers_unadjusted"


def calculate_metrics(
    actual: pd.Series,
    predicted: pd.Series,
) -> dict:
    """Calculate MAE, WAPE and Forecast Bias."""

    actual = pd.Series(actual, dtype="float64")
    predicted = pd.Series(predicted, dtype="float64")

    if len(actual) != len(predicted):
        raise ValueError("Actual and predicted must have equal lengths.")

    if actual.empty:
        raise ValueError("Cannot calculate metrics on empty data.")

    if actual.isna().any() or predicted.isna().any():
        raise ValueError("Metrics cannot contain null values.")

    errors = predicted - actual
    denominator = actual.abs().sum()

    mae = errors.abs().mean()

    if denominator == 0:
        wape = float("nan")
        bias = float("nan")
    else:
        wape = errors.abs().sum() / denominator
        bias = errors.sum() / denominator

    return {
        "MAE": float(mae),
        "WAPE": float(wape),
        "Forecast_Bias": float(bias),
    }


def weekly_sweep_origins(
    df: pd.DataFrame,
    sweep_start: str | pd.Timestamp | None = None,
    sweep_end: str | pd.Timestamp | None = None,
    horizon: int = HORIZON,
) -> list[str]:
    """Non-overlapping 7-day origins between two dates (off by default).

    Defaults to the widest span that has ``ACTIVITY_WINDOW_DAYS`` of history
    behind the first origin and a full ``horizon``-day target window after the
    last one.
    """
    dates = pd.to_datetime(df["date"]).dt.normalize()
    first_allowed = dates.min() + pd.Timedelta(days=ACTIVITY_WINDOW_DAYS - 1)
    last_allowed = dates.max() - pd.Timedelta(days=horizon)

    start = first_allowed if sweep_start is None else pd.Timestamp(sweep_start).normalize()
    end = last_allowed if sweep_end is None else pd.Timestamp(sweep_end).normalize()
    start = max(start, first_allowed)
    end = min(end, last_allowed)

    if start > end:
        return []

    return [str(stamp.date()) for stamp in pd.date_range(start, end, freq="7D")]


def _confirmed_stockout(verdict: pd.Series) -> pd.Series:
    """True only where a stockout was confirmed.

    The verdict is tri-state. True is a confirmed stockout, False is a
    confirmed non-stockout, and pd.NA means the day was never observed. NA is
    not evidence of uncensored demand, so it is never read as a confirmed
    non-stockout: the day stays visible as
    ``target_observation == unobserved_inventory``, and the number of rows
    where the verdict is unknown is reported in
    ``diagnostics["stockout_censoring"]``.
    """
    return verdict.astype("boolean").fillna(False).astype(bool)


def stockout_censoring_status(
    data: pd.DataFrame,
) -> tuple[bool, str, int]:
    """Was stockout censoring actually modelled for this dataset?

    A stockout flag only means something when inventory was observed. In M5 it
    was not: every row carries ``stockout_flag = False`` as a placeholder, and
    that is not evidence that no stockout occurred. Returning this explicitly
    keeps a clean-looking coverage table from being read as a clean dataset.
    """
    if "is_inventory_observed" not in data.columns:
        return (
            False,
            "is_inventory_observed is absent, so inventory is not observed: "
            "stockout_flag is a placeholder and is not evidence that no "
            "stockout occurred. Stockout censoring was NOT modelled.",
            0,
        )

    # True is the only claim that inventory was observed. False and pd.NA both
    # mean it was not, and NA is not permission to assume it was.
    observed = data["is_inventory_observed"].astype("boolean").fillna(False)
    n_observed = int(observed.sum())
    if n_observed == 0:
        return (
            False,
            "is_inventory_observed is False for every row: stockout_flag is a "
            "placeholder and is not evidence that no stockout occurred. "
            "Stockout censoring was NOT modelled.",
            0,
        )

    return (
        True,
        f"inventory is observed on {n_observed} of {len(data)} rows",
        n_observed,
    )


def series_activity(
    data: pd.DataFrame,
    origins: Sequence[pd.Timestamp],
    window_days: int = ACTIVITY_WINDOW_DAYS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Which series are active at each origin, and why the rest are not.

    Returns ``(included, excluded)``. ``included`` holds the
    (origin_date, product_id, warehouse_id) keys that may be evaluated.
    ``excluded`` holds one row per excluded key with ``reason``:
    ``dormant`` (no record anywhere in the window) or ``missing_origin_record``
    (records in the window but none on the origin day, a data-quality error).
    """
    present = data[["product_id", "warehouse_id", "date"]].drop_duplicates()
    keys = pd.MultiIndex.from_frame(
        present[["product_id", "warehouse_id"]].drop_duplicates()
    )

    included_rows: list[tuple] = []
    excluded_rows: list[tuple] = []

    for origin in origins:
        window_start = origin - pd.Timedelta(days=window_days - 1)
        window_keys = pd.MultiIndex.from_frame(
            present.loc[
                (present["date"] >= window_start) & (present["date"] <= origin),
                ["product_id", "warehouse_id"],
            ].drop_duplicates()
        )
        origin_keys = pd.MultiIndex.from_frame(
            present.loc[
                present["date"] == origin, ["product_id", "warehouse_id"]
            ]
        )

        missing_origin = keys.difference(origin_keys)
        dormant = missing_origin.difference(window_keys)
        data_quality = missing_origin.difference(dormant)

        for key in origin_keys:
            included_rows.append((origin, *key))
        for key in dormant:
            excluded_rows.append((origin, *key, "dormant"))
        for key in data_quality:
            excluded_rows.append((origin, *key, "missing_origin_record"))

        if len(dormant):
            logger.warning(
                "%s: %d series dormant (no record in the %d days before the origin)",
                origin.date(),
                len(dormant),
                window_days,
            )
        if len(data_quality):
            logger.error(
                "%s: %d series have records in the activity window but none on "
                "the origin day; excluded as a data-quality issue",
                origin.date(),
                len(data_quality),
            )

    included = pd.DataFrame(
        included_rows, columns=["origin_date", "product_id", "warehouse_id"]
    )
    excluded = pd.DataFrame(excluded_rows, columns=ACTIVITY_DIAGNOSTICS_COLUMNS)

    for frame in (included, excluded):
        if not frame.empty:
            frame["origin_date"] = frame["origin_date"].astype(DATE_DTYPE)
            for col in ("product_id", "warehouse_id"):
                frame[col] = frame[col].astype("string")

    return included, excluded


def _prepare_input(
    df: pd.DataFrame,
    target_col: str,
) -> pd.DataFrame:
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

    # Normalizes ids (stripped) and rejects rows that would vanish; the
    # normalized frame is what the whole backtest uses, so the feature panel,
    # the activity rule and the target join all agree on the same keys.
    data = validate_series_frame(df, value_col=target_col).copy()
    data["date"] = (
        pd.to_datetime(data["date"]).dt.normalize().astype(DATE_DTYPE)
    )
    for col in ("product_id", "warehouse_id"):
        data[col] = data[col].astype("string")
    data[target_col] = data[target_col].astype("float64")

    # The verdict stays nullable: pd.NA is a day whose inventory was never
    # observed, and it is not collapsed to False here. validate_series_frame
    # (called just above) is what refuses a stockout verdict without the
    # corresponding inventory observation on this path.
    data["stockout_flag"] = data["stockout_flag"].astype("boolean")

    if data.duplicated(["date", "product_id", "warehouse_id"]).any():
        raise ValueError("Duplicate date/product/warehouse rows found.")

    return data


def _resolve_origins(
    data: pd.DataFrame,
    origin_dates: Sequence[str | pd.Timestamp] | None,
    horizon: int,
    weekly_sweep: bool,
    sweep_start: str | pd.Timestamp | None,
    sweep_end: str | pd.Timestamp | None,
) -> pd.DatetimeIndex:
    if origin_dates is None:
        origin_dates = HEADLINE_ORIGINS

    origins = pd.DatetimeIndex(
        [validate_origin(origin) for origin in origin_dates]
    )

    if len(origins) == 0:
        raise ValueError("At least one rolling origin is required.")

    if origins.duplicated().any():
        duplicates = sorted({str(o.date()) for o in origins[origins.duplicated()]})
        raise ValueError(f"Origin dates must be unique. Duplicated: {duplicates}")

    if weekly_sweep:
        extra = pd.DatetimeIndex(
            pd.to_datetime(
                weekly_sweep_origins(data, sweep_start, sweep_end, horizon)
            )
        )
        # The sweep is additive; an origin that already appears collapses.
        origins = origins.union(extra)

    origins = origins.sort_values()

    first_date = data["date"].min()
    last_usable = data["date"].max() - pd.Timedelta(days=horizon)

    bad = [
        str(o.date())
        for o in origins
        if o < first_date or o > last_usable
    ]
    if bad:
        raise ValueError(
            "Origins without a full "
            f"{horizon}-day target window inside the data "
            f"({first_date.date()} .. {data['date'].max().date()}): {bad}"
        )

    return origins


def _unavailable_reason(model_name: str, missing: int) -> str:
    """Why a model produced no forecast, as far as the backtester can tell.

    A moving average is missing only when the window holds too few numeric
    days, which is the same rule the feature builder applies. Seasonal naive is
    missing when the series has no usable value on or before the seasonal
    reference date. Anything else is reported as not evaluable rather than
    guessed at.
    """
    if not missing:
        return "none"
    if model_name.startswith("ma"):
        return "fewer_numeric_days_than_minimum"
    if model_name == "seasonal_naive":
        return "no_usable_history"
    return "not_evaluable"


def _evaluate_ma28_fallback(
    forecasts: pd.DataFrame,
    block: pd.DataFrame,
    origin: pd.Timestamp,
    target_col: str,
) -> dict:
    """Measure the ma28 fallback on exactly the rows it fills.

    This runs after the headline numbers for the origin have been computed, and
    it reads a copy of the raw forecasts, so nothing here can widen the common
    evaluation mask or move a headline number. Every model is scored on the
    same rows: the keys where ma28 had no forecast and the target is a valid,
    uncensored observation. The original ma28 is reported as not computable on
    those keys, because that is exactly where it had no number, and reporting a
    figure for it would invent one.

    Every counter is in keys, not rows. ``n_keys_filled`` is the keys a shorter
    window forecast. ``n_insufficient`` is the keys every window refused, and
    the two are disjoint. ``n_shared_rows`` is the candidate keys, the ones
    ma28 could not forecast where a valid target existed, so
    ``n_shared_rows == coverage_gained_rows + n_insufficient`` and it is never
    itself a coverage figure. ``coverage_gained_rows`` counts the candidates a
    shorter window actually forecast. ``n_common_scored`` is the denominator of
    all three MAE columns: the rows where every compared model has a number.
    """

    filled = apply_ma28_fallback(forecasts)
    keys = ["product_id", "warehouse_id", "target_date"]

    ma28_rows = filled.loc[filled["model"].eq("ma28")]
    # The rows ma28 itself could not forecast. Two different things live here:
    # rows a shorter window filled, and rows every window refused. Only the
    # first is coverage the fallback gained, so they are counted apart.
    unforecastable = ma28_rows.loc[
        ma28_rows[FORECAST_SOURCE_COLUMN].ne(SOURCE_MA28)
    ]
    gained = unforecastable.loc[
        unforecastable[FORECAST_SOURCE_COLUMN].isin(
            [SOURCE_MA14_FALLBACK, SOURCE_MA7_FALLBACK]
        )
        & unforecastable["predicted_demand"].notna()
    ]

    targets = block.loc[
        block["target_available"].astype(bool)
        & ~_confirmed_stockout(block["target_stockout_flag"])
        & block["target_value"].notna(),
        keys + ["target_value"],
    ]

    # Candidate keys: ma28 had no number there and the target is a valid,
    # uncensored observation, so a forecast there would have been scorable.
    # Each candidate either gained a forecast or was refused, and the two
    # counters below add up to this one.
    candidates = unforecastable[keys + [FORECAST_SOURCE_COLUMN]].merge(
        targets, on=keys, how="inner"
    )
    shared = gained[keys + ["predicted_demand", FORECAST_SOURCE_COLUMN]].merge(
        targets, on=keys, how="inner"
    )
    insufficient = int(
        candidates.loc[
            candidates[FORECAST_SOURCE_COLUMN].eq(SOURCE_INSUFFICIENT_HISTORY),
            keys,
        ]
        .drop_duplicates()
        .shape[0]
    )

    # apply_ma28_fallback above has already rejected a repeated key and model,
    # so this pivot cannot quietly collapse two rows into one either.
    raw = (
        forecasts.pivot(index=keys, columns="model", values="predicted_demand")
        .reset_index()
    )
    keep = keys + [c for c in ("ma14", "ma7") if c in raw.columns]
    shared = shared.merge(raw[keep], on=keys, how="left")

    def mae(actual: pd.Series, predicted: pd.Series):
        if len(actual) == 0:
            return None
        return float((predicted - actual).abs().mean())

    def column_or_nan(name: str) -> pd.Series:
        if name in shared.columns:
            return shared[name]
        return pd.Series(float("nan"), index=shared.index, dtype="float64")

    common = shared.loc[
        shared["predicted_demand"].notna()
        & column_or_nan("ma14").notna()
        & column_or_nan("ma7").notna()
    ]

    return {
        "origin_date": origin,
        "n_keys_filled": int(gained[keys].drop_duplicates().shape[0]),
        "n_filled_ma14": int(
            gained[FORECAST_SOURCE_COLUMN].eq(SOURCE_MA14_FALLBACK).sum()
        ),
        "n_filled_ma7": int(
            gained[FORECAST_SOURCE_COLUMN].eq(SOURCE_MA7_FALLBACK).sum()
        ),
        "n_insufficient": insufficient,
        "n_shared_rows": int(candidates[keys].drop_duplicates().shape[0]),
        "n_common_scored": int(len(common)),
        "mae_ma28_fallback": mae(common["target_value"], common["predicted_demand"]),
        "mae_ma14": mae(common["target_value"], common["ma14"]) if "ma14" in common else None,
        "mae_ma7": mae(common["target_value"], common["ma7"]) if "ma7" in common else None,
        "n_keys_without_ma14": int(column_or_nan("ma14").isna().sum()),
        "n_keys_without_ma7": int(column_or_nan("ma7").isna().sum()),
        "mae_original_ma28": None,
        "n_scored_original_ma28": 0,
        "coverage_gained_rows": int(shared[keys].drop_duplicates().shape[0]),
        "fallback_note": FALLBACK_NOTE,
    }


def rolling_origin_backtest(
    df: pd.DataFrame,
    origin_dates: Sequence[str | pd.Timestamp] | None = None,
    horizon: int = HORIZON,
    target_col: str = DEFAULT_TARGET_COL,
    weekly_sweep: bool = False,
    sweep_start: str | pd.Timestamp | None = None,
    sweep_end: str | pd.Timestamp | None = None,
    diagnostics: dict | None = None,
) -> pd.DataFrame:
    """Evaluate the baselines on chronological rolling origins.

    Daily metrics: pooled across the seven forecast days, and per horizon day.
    Cumulative metrics: the seven-day total per series and origin, complete
    windows only.

    ``origin_dates`` defaults to ``HEADLINE_ORIGINS``. ``weekly_sweep=True``
    adds non-overlapping 7-day origins (see ``weekly_sweep_origins``); it is off
    by default.

    When ``diagnostics`` is a dict it is filled in place with
    ``excluded_series`` (per-origin activity exclusions with reasons),
    ``coverage`` (per-origin target validity and scoring counts),
    ``model_coverage`` (per model and origin: what the common mask cost, and
    why) and ``origins``. Nothing is hidden: censored and excluded targets are
    counted there instead of disappearing.

    ``model_coverage`` counts one population. ``n_forecast_available`` and
    ``n_forecast_unavailable`` partition the rows with a scorable target -
    available, not a confirmed stockout, non-null value - so they add up to
    ``n_valid_target``, never to every row in the horizon. ``n_target_rows`` is
    reported beside them as the full horizon denominator, and the difference
    between the two is exactly the rows no model could have been scored on:
    absent target rows, censored stockouts and null target values.
    """
    if horizon != HORIZON:
        raise ValueError("V1 backtesting requires a 7-day horizon.")

    data = _prepare_input(df, target_col)
    # Days whose stockout verdict is unknown: the dataset never observed
    # inventory there. Counted and reported, never assumed away.
    n_stockout_unknown = int(data["stockout_flag"].isna().sum())
    origins = _resolve_origins(
        data, origin_dates, horizon, weekly_sweep, sweep_start, sweep_end
    )

    censoring_modelled, censoring_reason, n_inventory_observed = (
        stockout_censoring_status(data)
    )
    if not censoring_modelled:
        logger.warning("stockout censoring not modelled: %s", censoring_reason)

    included, excluded = series_activity(data, origins)

    # One feature build, one expansion, then slice per origin.
    features = build_direct_features_vectorized(
        data,
        origins,
        value_col=target_col,
        require_origin_record=False,
    )
    panel = expand_to_direct_multi_step(
        features,
        horizon=horizon,
        targets=data,
        target_col=target_col,
    )

    if panel.empty or included.empty:
        if diagnostics is not None:
            diagnostics.update(
                {
                    "excluded_series": excluded,
                    "coverage": empty_frame(
                        {c: "object" for c in COVERAGE_COLUMNS}
                    ),
                    "model_coverage": empty_frame(
                        {c: "object" for c in MODEL_COVERAGE_COLUMNS}
                    ),
                    "fallback_evaluation": empty_frame(
                        {c: "object" for c in FALLBACK_EVALUATION_COLUMNS}
                    ),
                    "observation_state": empty_frame(
                        {c: "object" for c in OBSERVATION_STATE_COLUMNS}
                    ),
                    "stockout_censoring": {
                        "modelled": censoring_modelled,
                        "reason": censoring_reason,
                        "n_rows_inventory_observed": n_inventory_observed,
                        "n_rows_stockout_unknown": n_stockout_unknown,
                    },
                    "demand_proxy_basis": DEMAND_PROXY_BASIS,
                    "origins": [str(o.date()) for o in origins],
                }
            )
        return empty_frame(RESULTS_SCHEMA)

    panel = panel.merge(
        included,
        on=["origin_date", "product_id", "warehouse_id"],
        how="inner",
    )

    all_results: list[dict] = []
    coverage_rows: list[dict] = []
    model_coverage_rows: list[dict] = []
    observation_state_rows: list[dict] = []
    fallback_rows: list[dict] = []

    for origin in origins:

        block = panel.loc[panel["origin_date"] == origin].copy()
        if block.empty:
            continue

        # ---- one mask for every model -------------------------------------
        # Only a confirmed stockout censors a target day. pd.NA means the day
        # was never observed, which is not a confirmed non-stockout either, so
        # it is reported through target_observation (unobserved_inventory)
        # instead of being read as uncensored demand. The mask still includes
        # those days, which is the policy it has always had, and
        # diagnostics["stockout_censoring"]["n_rows_stockout_unknown"] counts
        # them.
        target_stockout_verdict = block["target_stockout_flag"].astype("boolean")
        target_stockout = _confirmed_stockout(target_stockout_verdict)
        valid_target = (
            block["target_available"].astype(bool)
            & ~target_stockout
            & block["target_value"].notna()
        )

        n_target_rows = len(block)
        n_missing_row = int((~block["target_available"].astype(bool)).sum())
        n_stockout = int((block["target_available"].astype(bool) & target_stockout).sum())
        n_null_value = int(
            (
                block["target_available"].astype(bool)
                & ~target_stockout
                & block["target_value"].isna()
            ).sum()
        )
        n_valid_target = int(valid_target.sum())
        n_valid_observed_targets = int(
            (valid_target & (block["target_observation"] == OBSERVATION_OBSERVED)).sum()
        )

        forecasts = run_all_baselines(
            data,
            origin_date=origin,
            horizon=horizon,
            target_col=target_col,
        )

        if forecasts.empty:
            logger.error("%s: no baseline forecasts produced", origin.date())
            continue

        n_models = int(forecasts["model"].nunique())

        evaluated = block.loc[valid_target].merge(
            forecasts.drop(columns=["origin_date"]),
            on=["product_id", "warehouse_id", "target_date", "horizon_day"],
            how="inner",
        )

        expected_rows = n_valid_target * n_models
        if len(evaluated) != expected_rows:
            logger.error(
                "%s: %d of %d expected model/target rows matched the forecasts",
                origin.date(),
                len(evaluated),
                expected_rows,
            )

        # Per-model count of keys that model could not forecast. The union is
        # what gets dropped below, but this is what makes the cost visible per
        # model instead of inferred.
        #
        # Counted on the valid-target key set, not on ``evaluated``: a key is
        # unavailable to a model when that model has no non-null prediction for
        # it, whether the model returned a null or returned no row at all. The
        # denominator is therefore n_valid_target, so the coverage table's
        # available and unavailable counts partition one population instead of
        # crediting a model with rows that have no scorable target.
        valid_keys = block.loc[valid_target, KEY_COLUMNS].drop_duplicates()
        predicted_keys = forecasts.loc[
            forecasts["predicted_demand"].notna(), ["model", *KEY_COLUMNS]
        ].drop_duplicates()
        per_model_missing: dict[str, int] = {}
        missing_keys_by_model: dict[str, pd.DataFrame] = {}
        for model_name in sorted(str(m) for m in forecasts["model"].unique()):
            have = predicted_keys.loc[
                predicted_keys["model"] == model_name, KEY_COLUMNS
            ]
            merged = valid_keys.merge(
                have, on=KEY_COLUMNS, how="left", indicator=True
            )
            absent = merged.loc[merged["_merge"] == "left_only", KEY_COLUMNS]
            per_model_missing[model_name] = int(len(absent))
            missing_keys_by_model[model_name] = absent

        # Keys where any model has no prediction are dropped for every model,
        # so the comparison stays like-for-like.
        missing_prediction = (
            pd.concat(list(missing_keys_by_model.values())).drop_duplicates()
            if missing_keys_by_model
            else valid_keys.iloc[0:0]
        )
        n_dropped = len(missing_prediction)
        if n_dropped:
            logger.warning(
                "%s: %d keys dropped for every model because at least one model "
                "had no prediction there",
                origin.date(),
                n_dropped,
            )
            evaluated = evaluated.merge(
                missing_prediction.assign(__drop=True),
                on=KEY_COLUMNS,
                how="left",
            )
            evaluated = evaluated.loc[evaluated["__drop"].isna()].drop(
                columns="__drop"
            )

        evaluated = evaluated.rename(
            columns={"target_value": "actual_demand"}
        ).dropna(subset=["actual_demand", "predicted_demand"])

        if evaluated.empty:
            logger.error("%s: nothing left to score", origin.date())
            continue

        n_scored_keys = int(
            evaluated[KEY_COLUMNS].drop_duplicates().shape[0]
        )

        # ---- daily pooled and per-horizon ---------------------------------
        for model, group in evaluated.groupby("model", observed=True):

            metrics = calculate_metrics(
                group["actual_demand"],
                group["predicted_demand"],
            )

            all_results.append({
                "origin_date": origin,
                "model": model,
                "evaluation_level": "daily_overall",
                "horizon_day": None,
                "n_observations": len(group),
                **metrics,
            })

            for day, day_group in group.groupby("horizon_day"):

                day_metrics = calculate_metrics(
                    day_group["actual_demand"],
                    day_group["predicted_demand"],
                )

                all_results.append({
                    "origin_date": origin,
                    "model": model,
                    "evaluation_level": "daily_by_horizon",
                    "horizon_day": int(day),
                    "n_observations": len(day_group),
                    **day_metrics,
                })

        # ---- 7-day cumulative ---------------------------------------------
        complete = evaluated.groupby(
            ["origin_date", "model", "product_id", "warehouse_id"],
            observed=True,
        ).filter(
            lambda group: (
                group["horizon_day"].nunique() == horizon
                and len(group) == horizon
            )
        )

        cumulative = (
            complete.groupby(
                ["origin_date", "model", "product_id", "warehouse_id"],
                as_index=False,
                observed=True,
            )
            .agg(
                actual_demand=("actual_demand", "sum"),
                predicted_demand=("predicted_demand", "sum"),
            )
        )

        n_windows = 0
        for model, group in cumulative.groupby("model", observed=True):

            metrics = calculate_metrics(
                group["actual_demand"],
                group["predicted_demand"],
            )

            # Complete windows are the same for every model (same keys), so
            # report the per-model count rather than models x windows.
            n_windows = max(n_windows, len(group))
            all_results.append({
                "origin_date": origin,
                "model": model,
                "evaluation_level": "7_day_cumulative",
                "horizon_day": None,
                "n_observations": len(group),
                **metrics,
            })

        for model_name in sorted(str(m) for m in evaluated["model"].unique()):
            model_missing = per_model_missing.get(model_name, 0)
            model_coverage_rows.append({
                "origin_date": origin,
                "model": model_name,
                "n_target_rows": n_target_rows,
                "n_valid_target": n_valid_target,
                "n_scored_keys": n_scored_keys,
                "n_valid_observed_targets": n_valid_observed_targets,
                "n_dropped_missing_prediction": model_missing,
                "n_stockout_target": n_stockout,
                "n_absent_target": n_missing_row,
                "n_null_value_target": n_null_value,
                "stockout_censoring_modelled": censoring_modelled,
                "n_forecast_available": n_valid_target - model_missing,
                "n_forecast_unavailable": model_missing,
                "unavailable_reason": _unavailable_reason(model_name, model_missing),
                "n_excluded_only_for_comparability": max(0, n_dropped - model_missing),
            })

        if diagnostics is not None:
            fallback_rows.append(
                _evaluate_ma28_fallback(forecasts, block, origin, target_col)
            )

        # One row per series and origin: the expanded panel repeats the origin
        # state on every horizon row.
        series_states = block[
            ["product_id", "warehouse_id", "demand_observation"]
        ].drop_duplicates()
        state_counts = series_states["demand_observation"].value_counts()
        for state in DEMAND_OBSERVATION_STATES:
            observation_state_rows.append({
                "origin_date": origin,
                "demand_observation": state,
                "n_origin_rows": int(state_counts.get(state, 0)),
            })

        coverage_rows.append({
            "origin_date": origin,
            "n_series": int(
                block[["product_id", "warehouse_id"]].drop_duplicates().shape[0]
            ),
            "n_target_rows": n_target_rows,
            "n_target_missing_row": n_missing_row,
            "n_target_stockout": n_stockout,
            "n_target_null_value": n_null_value,
            "n_valid_target": n_valid_target,
            "n_valid_observed_targets": n_valid_observed_targets,
            "n_scored_keys": n_scored_keys,
            "n_dropped_missing_prediction": n_dropped,
            "n_cumulative_windows": n_windows,
            "stockout_censoring_modelled": censoring_modelled,
        })

    if diagnostics is not None:
        diagnostics.update(
            {
                "excluded_series": excluded,
                "coverage": pd.DataFrame(
                    coverage_rows, columns=COVERAGE_COLUMNS
                ),
                "model_coverage": pd.DataFrame(
                    model_coverage_rows, columns=MODEL_COVERAGE_COLUMNS
                ),
                "fallback_evaluation": pd.DataFrame(
                    fallback_rows, columns=FALLBACK_EVALUATION_COLUMNS
                ),
                "observation_state": pd.DataFrame(
                    observation_state_rows, columns=OBSERVATION_STATE_COLUMNS
                ),
                "stockout_censoring": {
                    "modelled": censoring_modelled,
                    "reason": censoring_reason,
                    "n_rows_inventory_observed": n_inventory_observed,
                    "n_rows_stockout_unknown": n_stockout_unknown,
                },
                "demand_proxy_basis": DEMAND_PROXY_BASIS,
                "origins": [str(o.date()) for o in origins],
            }
        )

    if not all_results:
        return empty_frame(RESULTS_SCHEMA)

    results = pd.DataFrame(all_results)
    results["origin_date"] = results["origin_date"].astype(DATE_DTYPE)
    results["model"] = results["model"].astype("string")
    results["evaluation_level"] = results["evaluation_level"].astype("string")
    results["horizon_day"] = results["horizon_day"].astype("Int64")
    results["n_observations"] = results["n_observations"].astype("int64")
    for col in ("MAE", "WAPE", "Forecast_Bias"):
        results[col] = results[col].astype("float64")

    return results[list(RESULTS_SCHEMA.keys())]
